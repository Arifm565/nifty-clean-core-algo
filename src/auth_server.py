"""
FYERS API v3 1-Click OAuth 2.0 Service (SEBI 2026 Compliant)
- Sends daily 10:45 AM IST Telegram login link on Mon/Tue/Thu/Fri if today's token is missing
- /login redirects to official FYERS OAuth page
- /fyers/callback exchanges auth_code for access_token and writes /app/data/token.json atomically
- /health exposes service and daily token readiness
"""

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime

import pytz
import requests
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fyers_apiv3 import fyersModel

IST = pytz.timezone("Asia/Kolkata")

FYERS_CLIENT_ID = os.getenv("FYERS_CLIENT_ID", "").strip()
FYERS_SECRET_KEY = os.getenv("FYERS_SECRET_KEY", "").strip()
FYERS_REDIRECT_URI = os.getenv("FYERS_REDIRECT_URI", "").strip()
ALGO_BASE_URL = os.getenv("ALGO_BASE_URL", "").strip().rstrip("/")
TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "").strip()

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
LOG_DIR = os.getenv("LOG_DIR", "/app/logs")
TOKEN_PATH = os.path.join(DATA_DIR, "token.json")

ALLOWED_WEEKDAYS = {0, 1, 3, 4}  # Mon, Tue, Thu, Fri (Wed OFF)
REMINDER_HOUR = 10
REMINDER_MINUTE = 45

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [auth] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "auth_server.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("fyers_auth")


def now_ist() -> datetime:
    return datetime.now(IST)


def today_ist_str() -> str:
    return now_ist().strftime("%Y-%m-%d")


def is_placeholder(value: str) -> bool:
    return (not value) or ("YOUR_" in value)


def send_telegram(message: str, retries: int = 3) -> bool:
    """Send Telegram HTML message with retry."""
    if is_placeholder(TG_BOT_TOKEN) or is_placeholder(TG_CHAT_ID):
        logger.warning("Telegram credentials not configured; skipping alert.")
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=8)
            if resp.status_code == 200:
                return True
            logger.warning(f"Telegram HTTP {resp.status_code} (attempt {attempt}/{retries}): {resp.text}")
        except Exception as exc:
            logger.warning(f"Telegram error (attempt {attempt}/{retries}): {exc}")
        if attempt < retries:
            time.sleep(2)
    return False


def read_token_data() -> dict:
    if not os.path.exists(TOKEN_PATH):
        return {}
    try:
        with open(TOKEN_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.error(f"Failed reading {TOKEN_PATH}: {exc}")
        return {}


def is_today_token_ready() -> bool:
    data = read_token_data()
    return (
        data.get("date") == today_ist_str()
        and bool(str(data.get("access_token", "")).strip())
    )


def write_token_atomic(access_token: str) -> dict:
    """Atomically persist today's FYERS access token so clean-core-algo can hot-reload safely."""
    os.makedirs(DATA_DIR, exist_ok=True)
    ts_ist = now_ist()
    payload = {
        "date": ts_ist.strftime("%Y-%m-%d"),
        "updated_at": ts_ist.isoformat(),
        "access_token": access_token,
    }
    tmp_path = f"{TOKEN_PATH}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, TOKEN_PATH)
    logger.info(f"Token saved atomically for {payload['date']} -> {TOKEN_PATH}")
    return payload


def build_fyers_session() -> fyersModel.SessionModel:
    if is_placeholder(FYERS_CLIENT_ID) or is_placeholder(FYERS_SECRET_KEY) or not FYERS_REDIRECT_URI:
        raise ValueError("Missing FYERS_CLIENT_ID, FYERS_SECRET_KEY, or FYERS_REDIRECT_URI.")
    return fyersModel.SessionModel(
        client_id=FYERS_CLIENT_ID,
        secret_key=FYERS_SECRET_KEY,
        redirect_uri=FYERS_REDIRECT_URI,
        response_type="code",
        grant_type="authorization_code",
    )


async def reminder_loop():
    """Sends a 1-Click Login link to Telegram at 10:45 AM IST on Mon/Tue/Thu/Fri if token is missing."""
    last_reminded_date = None
    logger.info("10:45 AM IST OAuth reminder loop started.")

    while True:
        try:
            current = now_ist()
            today_str = current.strftime("%Y-%m-%d")

            if (
                current.weekday() in ALLOWED_WEEKDAYS
                and (current.hour, current.minute) >= (REMINDER_HOUR, REMINDER_MINUTE)
                and current.hour < 13
                and last_reminded_date != today_str
            ):
                if not is_today_token_ready():
                    login_url = f"{ALGO_BASE_URL}/login" if ALGO_BASE_URL else "/login"
                    msg = (
                        "🔐 <b>Clean Core v3.2 — Daily FYERS Login Required</b>\n"
                        f"Date: <code>{today_str}</code>\n"
                        f"Tap to authenticate before 11:00 AM IST:\n"
                        f"<a href=\"{login_url}\">👉 1-Click FYERS Login</a>\n"
                        f"<code>{login_url}</code>"
                    )
                    sent = await asyncio.to_thread(send_telegram, msg)
                    if sent:
                        logger.info(f"Sent 10:45 AM IST login reminder for {today_str}")
                    last_reminded_date = today_str
                else:
                    last_reminded_date = today_str

            await asyncio.sleep(20)
        except asyncio.CancelledError:
            logger.info("Reminder loop cancelled; shutting down.")
            break
        except Exception as exc:
            logger.exception(f"Reminder loop error: {exc}")
            await asyncio.sleep(30)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(reminder_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="FYERS OAuth Auth Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return JSONResponse(
        {
            "status": "ok",
            "today_token_ready": is_today_token_ready(),
            "ist_time": now_ist().isoformat(),
        }
    )


@app.get("/login")
async def login():
    try:
        session = build_fyers_session()
        auth_url = await asyncio.to_thread(session.generate_authcode)
        logger.info("Redirecting user to FYERS OAuth login.")
        return RedirectResponse(url=auth_url, status_code=302)
    except Exception as exc:
        logger.exception(f"/login failed: {exc}")
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=500)


@app.get("/fyers/callback", response_class=HTMLResponse)
async def fyers_callback(
    auth_code: str | None = Query(default=None),
    s: str | None = Query(default=None),
    code: int | None = Query(default=None),
    message: str | None = Query(default=None),
):
    if not auth_code:
        detail = message or f"Missing auth_code (s={s}, code={code})"
        logger.error(f"OAuth callback error: {detail}")
        await asyncio.to_thread(send_telegram, f"❌ <b>FYERS Login Callback Failed</b>\n{detail}")
        return HTMLResponse(
            content=f"<h2>FYERS Authentication Failed</h2><p>{detail}</p>",
            status_code=400,
        )

    try:
        session = build_fyers_session()
        session.set_token(auth_code)
        token_resp = await asyncio.to_thread(session.generate_token)

        access_token = token_resp.get("access_token") if isinstance(token_resp, dict) else None
        if not access_token:
            logger.error(f"Token generation failed: {token_resp}")
            await asyncio.to_thread(send_telegram, f"❌ <b>FYERS Token Generation Failed</b>\n{token_resp}")
            return HTMLResponse(
                content=f"<h2>Token Generation Failed</h2><pre>{token_resp}</pre>",
                status_code=502,
            )

        saved = write_token_atomic(access_token)
        await asyncio.to_thread(
            send_telegram,
            f"✅ <b>FYERS Token Updated</b>\nDate: <code>{saved['date']}</code>\nBot will hot-reload automatically.",
        )
        return HTMLResponse(
            content=(
                "<html><body style='font-family:sans-serif;max-width:520px;margin:40px auto;'>"
                "<h2>✅ FYERS Login Successful</h2>"
                f"<p>Access token saved for <b>{saved['date']}</b> (IST).</p>"
                "<p><code>clean-core-algo</code> will hot-reload it automatically. You can close this window.</p>"
                "</body></html>"
            ),
            status_code=200,
        )
    except Exception as exc:
        logger.exception(f"Callback exception: {exc}")
        await asyncio.to_thread(send_telegram, f"❌ <b>FYERS Callback Exception</b>\n{exc}")
        return HTMLResponse(content=f"<h2>Server Error</h2><p>{exc}</p>", status_code=500)
