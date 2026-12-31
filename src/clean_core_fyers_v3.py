"""
Clean Core v3.3 (Test B) - Production-Hardened Standalone FYERS API v3 Algo Bot
Asset      : NIFTY 50 Options (Signals on NSE:NIFTY50-INDEX 15m)
Capital    : Rs 20,000 | Qty: 65 (1 Nifty Lot)
Schedule   : Mon, Tue, Thu, Fri | 11:00 AM - 12:59 PM IST (Wed OFF)
Safety     : Env-controlled Paper Mode default, hot token reload, persistent state,
             strict Rs 95-185 budget guard, orderbook fill verification,
             Market-sell exit fallback, 2-Stage Late Profit-Lock Trailing SL,
             -Rs 2,000 Hard Kill-Switch, 3:15 PM EOD Exit
Audit      : Zero-impact Index + Option signal audit on connect and via --audit CLI
"""

import argparse
import csv
import html
import json
import logging
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytz
import requests
from fyers_apiv3 import fyersModel

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
import cpr_scanner  # noqa: E402

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
LIVE_MODE = os.getenv("LIVE_MODE", "false").strip().lower() == "true"
BROADCAST_ALL_SIGNALS = os.getenv("BROADCAST_ALL_SIGNALS", "true").strip().lower() == "true"

CLIENT_ID = os.getenv("FYERS_CLIENT_ID", "").strip()
ENV_ACCESS_TOKEN = os.getenv("FYERS_ACCESS_TOKEN", "").strip()

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
LOG_DIR = os.getenv("LOG_DIR", "/app/logs")
TOKEN_PATH = os.path.join(DATA_DIR, "token.json")
STATE_PATH = os.path.join(DATA_DIR, "bot_state.json")

# Telegram Alerts
ENABLE_TELEGRAM = True
TELEGRAM_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TG_CHAT_ID", "").strip()

# Market & Capital Settings
SPOT_SYMBOL = "NSE:NIFTY50-INDEX"
LOT_SIZE = 65                     # 2026 Nifty 50 Lot Size
LOTS = 1
ORDER_QTY = LOT_SIZE * LOTS       # 65 Qty
MIN_OPTION_PREMIUM = 95.0         # Strict Rs 20,000 capital premium floor
MAX_OPTION_PREMIUM = float(os.getenv("MAX_OPTION_PREMIUM", "250.0"))  # Allow ATM strikes within Rs 20k (65*250=16,250)
MAX_LOSS_RUPEES = 2000.0          # Daily / per-trade hard loss cap (-Rs 2,000)
LIMIT_BUFFER_PTS = 2.5            # Market-Protection Limit Order buffer
ORDER_FILL_TIMEOUT_SEC = 6.0      # Orderbook fill polling timeout

# Strategy Parameters (Clean Core v3.2 - Test B Locked)
ALLOWED_WEEKDAYS = {0, 1, 3, 4}   # 0=Mon, 1=Tue, 3=Thu, 4=Fri (2=Wed BLOCKED)
ALLOWED_HOURS = {11, 12}          # 11:00-11:59 & 12:00-12:59 (Bar Open Hour)
EOD_HOUR, EOD_MINUTE = 15, 15     # 3:15 PM IST mandatory Square-Off

CE_SL_MULT, CE_TP_MULT = 1.4, 1.5
PE_SL_MULT, PE_TP_MULT = 1.6, 2.2
USE_CE_VWAP = True
USE_PE_VWAP = False
USE_BB_SQUEEZE = True
MAX_BUY_RSI = 75.0
MIN_SELL_RSI = 25.0

# 2-Stage Late Profit-Lock Trailing SL (v3.3)
TRAIL_SL_ENABLED = os.getenv("TRAIL_SL_ENABLED", "true").strip().lower() == "true"
TRAIL_STAGE1_TP_PCT = float(os.getenv("TRAIL_STAGE1_TP_PCT", "0.65"))
TRAIL_STAGE1_ATR_BUF = float(os.getenv("TRAIL_STAGE1_ATR_BUF", "0.15"))
TRAIL_STAGE2_TP_PCT = float(os.getenv("TRAIL_STAGE2_TP_PCT", "0.85"))
TRAIL_STAGE2_ATR_BUF = float(os.getenv("TRAIL_STAGE2_ATR_BUF", "0.50"))

# Buyer Health Gate (Option Chain + Greeks) - Shadow Mode by default
HEALTH_GATE_ENABLED = os.getenv("HEALTH_GATE_ENABLED", "true").strip().lower() == "true"
HEALTH_GATE_BLOCK = os.getenv("HEALTH_GATE_BLOCK", "false").strip().lower() == "true"
MAX_THETA_PCT_DAY = float(os.getenv("MAX_THETA_PCT_DAY", "0.25"))
MIN_DELTA = float(os.getenv("MIN_DELTA", "0.45"))
MAX_DELTA = float(os.getenv("MAX_DELTA", "0.65"))
MAX_SPREAD_RS = float(os.getenv("MAX_SPREAD_RS", "1.50"))
HEALTH_JOURNAL_CSV = os.path.join(DATA_DIR, "health_gate_journal.csv")

# Rate-limit / quota protection (FYERS Standard Plan: 5,000 req/day)
MONITOR_POLL_SEC = max(2.0, float(os.getenv("MONITOR_POLL_SEC", "10")))
DAILY_QUOTA_BACKOFF_SEC = int(os.getenv("DAILY_QUOTA_BACKOFF_SEC", "1800"))

# CPR Scanner / Gate #2 - Shadow Mode by default
CPR_SCANNER_ENABLED = os.getenv("CPR_SCANNER_ENABLED", "true").strip().lower() == "true"
CPR_GATE_BLOCK = os.getenv("CPR_GATE_BLOCK", "false").strip().lower() == "true"
CPR_SYMBOLS = [s.strip() for s in os.getenv("CPR_SYMBOLS", "NSE:NIFTY50-INDEX,BSE:SENSEX-INDEX").split(",") if s.strip()]
CPR_BLUEPRINT_HOUR = int(os.getenv("CPR_BLUEPRINT_HOUR", "9"))
CPR_BLUEPRINT_MINUTE = int(os.getenv("CPR_BLUEPRINT_MINUTE", "10"))
CPR_MIN_OBSTACLE_ATR = float(os.getenv("CPR_MIN_OBSTACLE_ATR", "0.75"))
ALERT_SCAN_SYMBOLS = [
    s.strip() for s in os.getenv("ALERT_SCAN_SYMBOLS", "NSE:NIFTY50-INDEX,BSE:SENSEX-INDEX").split(",") if s.strip()
]
CPR_MAX_CHASE_ATR = float(os.getenv("CPR_MAX_CHASE_ATR", "1.20"))
FOMO_LOCK_ENABLED = os.getenv("FOMO_LOCK_ENABLED", "true").strip().lower() == "true"

# Read-only 10:55 AM Option Chain Weather Card (reuses MAX_THETA_PCT_DAY)
WEATHER_CARD_ENABLED = os.getenv("WEATHER_CARD_ENABLED", "true").strip().lower() == "true"
WEATHER_CARD_HOUR = int(os.getenv("WEATHER_CARD_HOUR", "10"))
WEATHER_CARD_MINUTE = int(os.getenv("WEATHER_CARD_MINUTE", "55"))
WEATHER_MIN_WALL_ROOM_PTS = float(os.getenv("WEATHER_MIN_WALL_ROOM_PTS", "150.0"))
WEATHER_CAUTIOUS_ROOM_PTS = float(os.getenv("WEATHER_CAUTIOUS_ROOM_PTS", "250.0"))
WEATHER_IV_CRUSH_VIX_CHP = float(os.getenv("WEATHER_IV_CRUSH_VIX_CHP", "-8.0"))
MARKET_HOLIDAYS = {d.strip() for d in os.getenv("MARKET_HOLIDAYS", "2026-12-25").split(",") if d.strip()}
TELEGRAM_SAFE_MAX_CHARS = 3500

IST = pytz.timezone("Asia/Kolkata")


def is_market_holiday(dt_ist: datetime) -> bool:
    """Return True if dt_ist's IST calendar date is listed in MARKET_HOLIDAYS."""
    return dt_ist.strftime("%Y-%m-%d") in MARKET_HOLIDAYS


# =====================================================================
# 2. LOGGING & TELEGRAM HELPER
# =====================================================================
def setup_logging():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(os.path.join(LOG_DIR, "clean_core_algo.log")),
                logging.StreamHandler(),
            ],
        )


def is_placeholder(val: str) -> bool:
    return (not val) or ("YOUR_" in val) or ("PASTE_" in val)


def _prepare_telegram_payloads(message: str, max_chars: int = TELEGRAM_SAFE_MAX_CHARS) -> list[dict]:
    """
    Keep valid HTML messages <= max_chars untouched. If oversized, strip HTML tags and split
    strictly on line boundaries as plain text (no parse_mode) to prevent mid-tag HTTP 400 drops.
    """
    if len(message) <= max_chars:
        return [{"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}]

    plain = html.unescape(re.sub(r"<[^>]+>", "", message))
    chunks: list[str] = []
    cur = ""
    for line in plain.splitlines(keepends=True):
        if len(line) > max_chars:
            if cur:
                chunks.append(cur.rstrip("\n"))
                cur = ""
            for start in range(0, len(line), max_chars):
                chunks.append(line[start : start + max_chars].rstrip("\n"))
        elif len(cur) + len(line) > max_chars:
            chunks.append(cur.rstrip("\n"))
            cur = line
        else:
            cur += line
    if cur:
        chunks.append(cur.rstrip("\n"))
    return [{"chat_id": TELEGRAM_CHAT_ID, "text": chunk} for chunk in chunks if chunk]


def send_telegram(message: str, retries: int = 3) -> bool:
    if not ENABLE_TELEGRAM or is_placeholder(TELEGRAM_BOT_TOKEN) or is_placeholder(TELEGRAM_CHAT_ID):
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payloads = _prepare_telegram_payloads(message)
    all_ok = True
    for payload in payloads:
        sent = False
        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=8)
                if resp.status_code == 200:
                    sent = True
                    break
                logging.warning(f"Telegram HTTP {resp.status_code} (attempt {attempt}/{retries}): {resp.text}")
            except Exception as exc:
                logging.error(f"Telegram alert failed (attempt {attempt}/{retries}): {exc}")
            if attempt < retries:
                time.sleep(2)
        if not sent:
            all_ok = False
    return all_ok


# =====================================================================
# 3. ATOMIC STATE & HOT TOKEN RELOAD
# =====================================================================
def atomic_write_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def read_json_safe(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except Exception as exc:
        logging.error(f"Failed reading {path}: {exc}")
        return {}


def _normalize_alert_dirs(raw) -> dict[str, dict[str, bool]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, bool]] = {}
    for sym, entry in raw.items():
        if isinstance(entry, dict):
            out[str(sym)] = {"CE": bool(entry.get("CE", False)), "PE": bool(entry.get("PE", False))}
    return out


def _normalize_fomo_state(raw) -> dict[str, dict[str, bool]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, bool]] = {}
    for sym, entry in raw.items():
        if isinstance(entry, dict):
            out[str(sym)] = {
                "bull_done": bool(entry.get("bull_done", False)),
                "bear_done": bool(entry.get("bear_done", False)),
                "bull_alerted": bool(entry.get("bull_alerted", False)),
                "bear_alerted": bool(entry.get("bear_alerted", False)),
            }
    return out


def _default_bot_state(today_str: str) -> dict:
    return {
        "date": today_str,
        "active_trade": None,
        "daily_locked": False,
        "last_checked_bar": None,
        "last_journal_bar": None,
        "last_cpr_date": None,
        "last_cpr_attempt_date": None,
        "cpr_blueprints": {},
        "last_weather_date": None,
        "last_weather_regime": None,
        "daily_quota_alert_date": None,
        "last_alert_bar_by_symbol": {},
        "alerted_dirs_by_symbol": {},
        "fomo_state": {},
    }


def load_bot_state(today_str: str) -> dict:
    saved = read_json_safe(STATE_PATH)
    if saved.get("date") == today_str:
        raw_bars = saved.get("last_alert_bar_by_symbol")
        return {
            "date": today_str,
            "active_trade": saved.get("active_trade"),
            "daily_locked": bool(saved.get("daily_locked", False)),
            "last_checked_bar": saved.get("last_checked_bar"),
            "last_journal_bar": saved.get("last_journal_bar"),
            "last_cpr_date": saved.get("last_cpr_date"),
            "last_cpr_attempt_date": saved.get("last_cpr_attempt_date"),
            "cpr_blueprints": saved.get("cpr_blueprints") if isinstance(saved.get("cpr_blueprints"), dict) else {},
            "last_weather_date": saved.get("last_weather_date"),
            "last_weather_regime": saved.get("last_weather_regime"),
            "daily_quota_alert_date": saved.get("daily_quota_alert_date"),
            "last_alert_bar_by_symbol": {str(k): str(v) for k, v in raw_bars.items() if v is not None} if isinstance(raw_bars, dict) else {},
            "alerted_dirs_by_symbol": _normalize_alert_dirs(saved.get("alerted_dirs_by_symbol")),
            "fomo_state": _normalize_fomo_state(saved.get("fomo_state")),
        }
    fresh = _default_bot_state(today_str)
    atomic_write_json(STATE_PATH, fresh)
    return fresh


def save_bot_state(state: dict):
    atomic_write_json(STATE_PATH, state)


def format_ready_banner(now_ist: datetime, live_mode: bool | None = None) -> str:
    """Format the crisp 3-line Telegram Startup / Ready Banner."""
    is_live = LIVE_MODE if live_mode is None else bool(live_mode)
    mode_lbl = "🔴 LIVE" if is_live else "🟡 PAPER"
    date_lbl = now_ist.strftime("%d %b %Y")
    if is_market_holiday(now_ist):
        trade_today = "🚫 NO (Market Holiday)"
    elif now_ist.weekday() == 2:
        trade_today = "🚫 NO (Wednesday — Test-B Off)"
    elif now_ist.weekday() in ALLOWED_WEEKDAYS:
        trade_today = "✅ YES (11:00–12:59 IST)"
    else:
        trade_today = "🚫 NO (Weekend — Market Closed)"
    pl_lbl = "ON" if TRAIL_SL_ENABLED else "OFF"
    return (
        f"<b>✅ BOT READY ({mode_lbl})</b> | {date_lbl}\n"
        f"Token: OK | Trade Today: {trade_today}\n"
        f"Max Risk Rule: {LOTS} Lot ({ORDER_QTY} Qty) | Hard SL: -₹{MAX_LOSS_RUPEES:,.0f} | ProfitLocker: {pl_lbl}"
    )


class TokenManager:
    """Hot-reloads /app/data/token.json without restarting the container."""

    def __init__(self):
        self.client = None
        self.loaded_token = None
        self.loaded_date = None
        self.bad_token = None
        self.waiting_notified_date = None

    def invalidate(self):
        if self.loaded_token:
            self.bad_token = self.loaded_token
        self.client = None
        self.loaded_token = None
        self.loaded_date = None

    def _read_candidate_token(self, today_str: str) -> str | None:
        token_data = read_json_safe(TOKEN_PATH)
        if token_data.get("date") == today_str:
            tok = str(token_data.get("access_token", "")).strip()
            if tok and tok != self.bad_token:
                return tok
        if not is_placeholder(ENV_ACCESS_TOKEN) and ENV_ACCESS_TOKEN != self.bad_token:
            return ENV_ACCESS_TOKEN
        return None

    def ensure_valid_fyers_client(self, now_ist: datetime, notify_telegram: bool = True):
        if is_placeholder(CLIENT_ID):
            logging.error("FYERS_CLIENT_ID is missing or placeholder.")
            return None

        today_str = now_ist.strftime("%Y-%m-%d")
        candidate = self._read_candidate_token(today_str)

        if self.client is not None and self.loaded_date == today_str:
            if candidate is None or candidate == self.loaded_token:
                return self.client

        if not candidate:
            if (
                self.waiting_notified_date != today_str
                and now_ist.weekday() in ALLOWED_WEEKDAYS
                and now_ist.hour >= 9
            ):
                logging.info(f"Waiting for today's FYERS token ({today_str}) in {TOKEN_PATH}...")
                self.waiting_notified_date = today_str
            return None

        client = fyersModel.FyersModel(
            client_id=CLIENT_ID,
            is_async=False,
            token=candidate,
            log_path="",
        )
        try:
            resp = client.get_profile()
        except Exception as exc:
            logging.error(f"FYERS profile check exception: {exc}")
            return None

        if resp.get("s") == "ok":
            name = resp.get("data", {}).get("name", "Trader")
            mode_lbl = "🔴 LIVE" if LIVE_MODE else "🟡 PAPER"
            self.client = client
            self.loaded_token = candidate
            self.loaded_date = today_str
            self.bad_token = None
            logging.info(f"Connected to FYERS v3 as {name} ({mode_lbl})")
            if notify_telegram:
                send_telegram(format_ready_banner(now_ist, live_mode=LIVE_MODE))
            return self.client

        logging.error(f"FYERS Auth Failed for candidate token: {resp}")
        self.bad_token = candidate
        if notify_telegram:
            send_telegram(f"❌ <b>FYERS Auth Failed!</b>\n{html.escape(str(resp))}\nPlease re-login via OAuth link.")
        return None


def is_auth_error(resp_or_err) -> bool:
    if isinstance(resp_or_err, dict):
        code = resp_or_err.get("code")
        msg = str(resp_or_err).lower()
        return code in (401, 403, -99, -15, -16, -17) or "token" in msg or "unauth" in msg
    msg = str(resp_or_err).lower()
    return "401" in msg or "403" in msg or "token" in msg or "unauth" in msg


def is_daily_limit_error(resp_or_err) -> bool:
    """Returns True for FYERS Standard daily quota exhaustion (-360 requests/day)."""
    msg = str(resp_or_err).lower()
    return ("-360" in msg or "limit" in msg) and ("requests/day" in msg or "per day" in msg or "5,000" in msg)


def is_rate_limit_error(resp_or_err) -> bool:
    """Returns True for transient FYERS per-second rate limits (-360 requests/second)."""
    msg = str(resp_or_err).lower()
    return ("-360" in msg or "requests/second" in msg) and not is_daily_limit_error(resp_or_err)


# =====================================================================
# 4. MARKET DATA & PINE-EXACT INDICATOR ENGINE
# =====================================================================
def wilder_rma(series: pd.Series, length: int) -> pd.Series:
    """TradingView Pine Script ta.rma() exact implementation."""
    return series.ewm(alpha=1.0 / length, adjust=False).mean()


def compute_rsi(close: pd.Series, length: int = 5) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = wilder_rma(gain, length)
    avg_loss = wilder_rma(loss, length)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - df["close"].shift(1)).abs()
    low_pc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    return wilder_rma(tr, length).clip(lower=0.0001)


def compute_session_vwap(df: pd.DataFrame) -> pd.Series:
    """Volume VWAP with automatic equal-weight intraday fallback for Spot Index."""
    hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
    dates = df["dt"].dt.date
    if df["volume"].sum() > 0:
        cum_pv = (hlc3 * df["volume"]).groupby(dates).cumsum()
        cum_v = df["volume"].groupby(dates).cumsum().replace(0, np.nan)
        return cum_pv / cum_v
    return hlc3.groupby(dates).expanding().mean().reset_index(level=0, drop=True)


def fetch_completed_15m_candles(fyers, symbol: str = SPOT_SYMBOL, lookback_days: int = 10) -> pd.DataFrame:
    """Fetches completed 15m candles from FYERS history() and strips any incomplete bar."""
    now_ist = datetime.now(IST)
    range_from = (now_ist - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    range_to = now_ist.strftime("%Y-%m-%d")

    payload = {
        "symbol": symbol,
        "resolution": "15",
        "date_format": "1",
        "range_from": range_from,
        "range_to": range_to,
        "cont_flag": "1",
    }
    resp = fyers.history(data=payload)
    if resp.get("s") != "ok" or not resp.get("candles"):
        raise RuntimeError(f"History API error for {symbol}: {resp}")

    df = pd.DataFrame(resp["candles"], columns=["ts", "open", "high", "low", "close", "volume"])
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(IST)
    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    # Keep only closed 15-minute candles (Zero-Repainting Guard)
    completed_cutoff = now_ist - timedelta(minutes=15)
    df = df[df["dt"] <= completed_cutoff].copy().reset_index(drop=True)
    return df


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes all Clean Core v3.2 indicators once across the full DataFrame."""
    out = df.copy()
    out["ema5"] = out["close"].ewm(span=5, adjust=False).mean()
    out["ema15"] = out["close"].ewm(span=15, adjust=False).mean()
    out["rsi5"] = compute_rsi(out["close"], 5)
    out["atr14"] = compute_atr(out, 14)

    # Bollinger Bands (20, 2.0) using TradingView population std (ddof=0)
    out["bb_basis"] = out["close"].rolling(20).mean()
    bb_std = out["close"].rolling(20).std(ddof=0)
    out["bb_upper"] = out["bb_basis"] + (2.0 * bb_std)
    out["bb_lower"] = out["bb_basis"] - (2.0 * bb_std)
    out["bb_width"] = np.where(
        out["bb_basis"] > 0, ((out["bb_upper"] - out["bb_lower"]) / out["bb_basis"]) * 100.0, 0.0
    )
    out["bb_width_avg"] = out["bb_width"].rolling(14).mean()
    out["eff_vwap"] = compute_session_vwap(out)
    return out


def _describe_time_slot(bar_dt) -> tuple[bool, str]:
    wd = bar_dt.weekday()
    hr = bar_dt.hour
    if wd == 2:
        return False, "BLOCKED: Wed OFF"
    if wd not in ALLOWED_WEEKDAYS:
        return False, f"BLOCKED: {bar_dt.strftime('%a')} OFF"
    if hr not in ALLOWED_HOURS:
        return False, f"BLOCKED: Hour {hr:02d} outside 11-12"
    return True, "OK"


def evaluate_bar(df: pd.DataFrame, idx: int) -> dict:
    """
    Evaluates Clean Core v3.2 strategy conditions on bar `idx` separately from the
    Test-B day/time filter so diagnostics can inspect out-of-slot signals as well.
    """
    curr = df.iloc[idx]
    prev = df.iloc[idx - 1]
    bar_dt = curr["dt"]
    in_time_slot, slot_reason = _describe_time_slot(bar_dt)

    base = {
        "raw_signal": None,
        "bar_dt": bar_dt,
        "spot_entry": float(curr["close"]),
        "spot_sl": None,
        "spot_tp": None,
        "atr": float(curr["atr14"]) if pd.notna(curr["atr14"]) else 0.0,
        "rsi5": float(curr["rsi5"]) if pd.notna(curr["rsi5"]) else 50.0,
        "ema5": float(curr["ema5"]) if pd.notna(curr["ema5"]) else float(curr["close"]),
        "ema15": float(curr["ema15"]) if pd.notna(curr["ema15"]) else float(curr["close"]),
        "vwap": float(curr["eff_vwap"]) if pd.notna(curr["eff_vwap"]) else float(curr["close"]),
        "in_time_slot": in_time_slot,
        "slot_reason": slot_reason,
        "failed_checks": [],
    }

    if idx < 34 or pd.isna(curr["bb_basis"]) or pd.isna(curr["atr14"]):
        base["failed_checks"] = ["warmup<35"]
        return base

    ema15_up = curr["ema15"] > prev["ema15"]
    ema15_dn = curr["ema15"] < prev["ema15"]

    trend_bull = (curr["ema5"] >= curr["ema15"]) and ema15_up and (curr["close"] > curr["bb_basis"]) and (curr["close"] > curr["ema15"])
    trend_bear = (curr["ema5"] <= curr["ema15"]) and ema15_dn and (curr["close"] < curr["bb_basis"]) and (curr["close"] < curr["ema15"])

    dipped_bull = (curr["low"] <= curr["ema5"]) or (prev["low"] <= prev["ema5"]) or (prev["close"] < prev["open"]) or (prev["rsi5"] < 55.0)
    bounce_bull = (curr["close"] > curr["open"]) and (curr["close"] > curr["ema5"]) and (curr["close"] > prev["close"]) and (curr["rsi5"] > prev["rsi5"]) and (50.0 <= curr["rsi5"] <= MAX_BUY_RSI)

    dipped_bear = (curr["high"] >= curr["ema5"]) or (prev["high"] >= prev["ema5"]) or (prev["close"] > prev["open"]) or (prev["rsi5"] > 45.0)
    bounce_bear = (curr["close"] < curr["open"]) and (curr["close"] < curr["ema5"]) and (curr["close"] < prev["close"]) and (curr["rsi5"] < prev["rsi5"]) and (MIN_SELL_RSI <= curr["rsi5"] <= 50.0)

    bb_avg = curr["bb_width_avg"] if pd.notna(curr["bb_width_avg"]) else curr["bb_width"]
    bb_active = True if not USE_BB_SQUEEZE else ((curr["bb_width"] > prev["bb_width"]) or (curr["bb_width"] >= bb_avg * 0.85))
    bb_bull_ok = bb_active and (curr["open"] < curr["bb_upper"]) and (curr["close"] < curr["bb_upper"] + (curr["atr14"] * 0.25))
    bb_bear_ok = bb_active and (curr["open"] > curr["bb_lower"]) and (curr["close"] > curr["bb_lower"] - (curr["atr14"] * 0.25))

    ce_vwap_ok = (not USE_CE_VWAP) or (curr["close"] > curr["eff_vwap"])
    pe_vwap_ok = (not USE_PE_VWAP) or (curr["close"] < curr["eff_vwap"])

    bull_checks = {
        "trend_bull": bool(trend_bull),
        "dipped_bull": bool(dipped_bull),
        "bounce_bull": bool(bounce_bull),
        "bb_bull_ok": bool(bb_bull_ok),
        "ce_vwap_ok": bool(ce_vwap_ok),
    }
    bear_checks = {
        "trend_bear": bool(trend_bear),
        "dipped_bear": bool(dipped_bear),
        "bounce_bear": bool(bounce_bear),
        "bb_bear_ok": bool(bb_bear_ok),
        "pe_vwap_ok": bool(pe_vwap_ok),
    }

    if all(bull_checks.values()):
        base["raw_signal"] = "CE"
        base["spot_sl"] = float(curr["close"] - curr["atr14"] * CE_SL_MULT)
        base["spot_tp"] = float(curr["close"] + curr["atr14"] * CE_TP_MULT)
        return base

    if all(bear_checks.values()):
        base["raw_signal"] = "PE"
        base["spot_sl"] = float(curr["close"] + curr["atr14"] * PE_SL_MULT)
        base["spot_tp"] = float(curr["close"] - curr["atr14"] * PE_TP_MULT)
        return base

    # Report failures for the dominant EMA bias so single-line logs stay concise
    active_checks = bull_checks if curr["ema5"] >= curr["ema15"] else bear_checks
    base["failed_checks"] = [name for name, passed in active_checks.items() if not passed]
    return base


def evaluate_signal(df: pd.DataFrame) -> tuple[dict | None, dict | None]:
    """
    Runs Clean Core v3.2 (Test B) evaluation on the latest closed bar.
    Returns (executable_signal_or_None, latest_bar_eval_or_None).
    """
    if len(df) < 35:
        return None, None
    ind_df = prepare_indicators(df)
    ev = evaluate_bar(ind_df, len(ind_df) - 1)
    if ev["raw_signal"] in ("CE", "PE") and ev["in_time_slot"]:
        return {
            "side": ev["raw_signal"],
            "bar_dt": ev["bar_dt"],
            "spot_entry": ev["spot_entry"],
            "spot_sl": ev["spot_sl"],
            "spot_tp": ev["spot_tp"],
            "atr": ev["atr"],
        }, ev
    return None, ev


def evaluate_trailing_sl(
    side: str,
    spot_entry: float,
    current_spot_sl: float,
    spot_tp: float,
    atr: float,
    trail_stage: int,
    best_spot: float,
    favorable_spot_price: float,
) -> tuple[float, int, float, bool]:
    """
    Pure 2-stage late Profit-Lock Trailing Stop-Loss helper shared by live loop and signal audit.
    Returns (new_spot_sl, new_stage, new_best_spot, stage_changed) and never loosens SL.
    """
    spot_entry = float(spot_entry)
    new_spot_sl = float(current_spot_sl)
    spot_tp = float(spot_tp)
    atr = float(atr)
    prev_stage = int(trail_stage)
    new_stage = prev_stage
    favorable_px = float(favorable_spot_price)
    best_px = float(best_spot)

    if side == "CE":
        new_best_spot = max(best_px, favorable_px)
        fav_move = new_best_spot - spot_entry
    else:
        new_best_spot = min(best_px, favorable_px)
        fav_move = spot_entry - new_best_spot

    tp_dist = abs(spot_tp - spot_entry)
    if tp_dist <= 0 or atr <= 0:
        return (round(new_spot_sl, 2), prev_stage, round(new_best_spot, 2), False)

    progress = fav_move / tp_dist

    if new_stage < 1 and progress >= TRAIL_STAGE1_TP_PCT:
        target_sl = (
            spot_entry + TRAIL_STAGE1_ATR_BUF * atr
            if side == "CE"
            else spot_entry - TRAIL_STAGE1_ATR_BUF * atr
        )
        new_spot_sl = max(new_spot_sl, target_sl) if side == "CE" else min(new_spot_sl, target_sl)
        new_stage = 1

    if new_stage < 2 and progress >= TRAIL_STAGE2_TP_PCT:
        target_sl = (
            spot_entry + TRAIL_STAGE2_ATR_BUF * atr
            if side == "CE"
            else spot_entry - TRAIL_STAGE2_ATR_BUF * atr
        )
        new_spot_sl = max(new_spot_sl, target_sl) if side == "CE" else min(new_spot_sl, target_sl)
        new_stage = 2

    return (round(new_spot_sl, 2), new_stage, round(new_best_spot, 2), new_stage > prev_stage)


# =====================================================================
# 5. SMART OPTION CHAIN SELECTOR (STRICT BUDGET GUARD + TUE ROLLOVER)
# =====================================================================
def _fetch_option_chain_resp_with_expiry(
    fyers,
    ref_date=None,
    strikecount: int = 10,
    include_greeks: bool = False,
    symbol: str = SPOT_SYMBOL,
) -> tuple[dict, str, str]:
    """Fetches FYERS Option Chain v3 response applying NIFTY Tuesday next-week expiry rollover."""
    if symbol != "NSE:NIFTY50-INDEX":
        raise ValueError(
            f"NIFTY-only option-chain rollover (Tue expiry) cannot run for {symbol!r}."
        )
    check_date = ref_date or datetime.now(IST)
    is_tuesday = (check_date.weekday() == 1)

    req_data = {"symbol": symbol, "strikecount": strikecount, "timestamp": ""}
    if include_greeks:
        req_data["greeks"] = "1"

    base_resp = fyers.optionchain(data=req_data)
    if not isinstance(base_resp, dict) or base_resp.get("s") != "ok":
        raise RuntimeError(f"Option Chain API error: {base_resp}")

    active_resp = base_resp
    expiries = base_resp.get("data", {}).get("expiryData", [])
    expiry_epoch = str(expiries[0]["expiry"]) if expiries and "expiry" in expiries[0] else ""
    expiry_label = str(expiries[0]["date"]) if expiries and "date" in expiries[0] else "N/A"

    if is_tuesday and len(expiries) >= 2:
        next_exp_ts = str(expiries[1]["expiry"])
        next_exp_lbl = str(expiries[1].get("date", "N/A"))
        logging.info(f"Tuesday Expiry Protection: Switching to Next Week Expiry ({next_exp_lbl})")
        time.sleep(0.35)
        nw_req = {"symbol": symbol, "strikecount": strikecount, "timestamp": next_exp_ts}
        if include_greeks:
            nw_req["greeks"] = "1"
        nw_resp = fyers.optionchain(data=nw_req)
        if isinstance(nw_resp, dict) and nw_resp.get("s") == "ok":
            active_resp = nw_resp
            expiry_epoch = next_exp_ts
            expiry_label = next_exp_lbl

    return active_resp, expiry_epoch, expiry_label


def _fetch_full_option_chain_with_expiry(fyers, ref_date=None) -> tuple[list[dict], str]:
    """Fetches FYERS Option Chain v3 contracts applying Tuesday next-week expiry rollover."""
    resp, expiry_epoch, _ = _fetch_option_chain_resp_with_expiry(fyers, ref_date=ref_date, strikecount=10, include_greeks=False)
    return resp.get("data", {}).get("optionsChain", []), expiry_epoch


def _fetch_full_option_chain(fyers, ref_date=None) -> list[dict]:
    chain, _ = _fetch_full_option_chain_with_expiry(fyers, ref_date=ref_date)
    return chain


def _fetch_option_chain_candidates(fyers, option_type: str, ref_date=None, chain_cache: list[dict] | None = None) -> list[dict]:
    """Filters Option Chain v3 contracts for CE or PE with valid LTP."""
    chain = chain_cache if chain_cache is not None else _fetch_full_option_chain(fyers, ref_date=ref_date)
    candidates = [
        item for item in chain
        if item.get("option_type") == option_type and float(item.get("ltp", 0)) > 0
    ]
    if not candidates:
        raise RuntimeError(f"No {option_type} contracts found in Option Chain.")
    return candidates


def _select_option_contract_with_expiry(fyers, option_type: str, spot_price: float) -> tuple[str | None, float | None, str]:
    """Live trade strike selector returning (symbol, ltp, expiry_epoch) with strict budget guard."""
    chain, expiry_epoch = _fetch_full_option_chain_with_expiry(fyers)
    candidates = _fetch_option_chain_candidates(fyers, option_type, chain_cache=chain)

    budget_ok = [
        c for c in candidates
        if MIN_OPTION_PREMIUM <= float(c["ltp"]) <= MAX_OPTION_PREMIUM
    ]
    if not budget_ok:
        avail = [(c.get("strike_price"), float(c.get("ltp", 0))) for c in candidates[:6]]
        msg = (
            f"⚠️ <b>Trade Skipped (Strict Budget Guard)</b>\n"
            f"No {option_type} strike within ₹{MIN_OPTION_PREMIUM:.0f}-₹{MAX_OPTION_PREMIUM:.0f}.\n"
            f"Sample quotes: {avail}"
        )
        logging.warning(f"Strict Budget Guard skipped {option_type}: no strike in {MIN_OPTION_PREMIUM}-{MAX_OPTION_PREMIUM}")
        send_telegram(msg)
        return None, None, expiry_epoch

    chosen = min(budget_ok, key=lambda x: abs(float(x["strike_price"]) - spot_price))
    return chosen["symbol"], float(chosen["ltp"]), expiry_epoch


def select_option_contract(fyers, option_type: str, spot_price: float):
    """
    Live trade strike selector: strictly enforces MIN_OPTION_PREMIUM - MAX_OPTION_PREMIUM cap;
    skips trade and alerts Telegram if none qualify.
    """
    symbol, ltp, _ = _select_option_contract_with_expiry(fyers, option_type, spot_price)
    return symbol, ltp


def _select_option_for_journal_with_expiry(fyers, option_type: str, spot_price: float) -> tuple[str | None, float | None, bool, str]:
    chain, expiry_epoch = _fetch_full_option_chain_with_expiry(fyers)
    candidates = _fetch_option_chain_candidates(fyers, option_type, chain_cache=chain)
    budget_ok = [
        c for c in candidates
        if MIN_OPTION_PREMIUM <= float(c["ltp"]) <= MAX_OPTION_PREMIUM
    ]
    if budget_ok:
        chosen = min(budget_ok, key=lambda x: abs(float(x["strike_price"]) - spot_price))
        return chosen["symbol"], float(chosen["ltp"]), True, expiry_epoch

    chosen = min(candidates, key=lambda x: abs(float(x["strike_price"]) - spot_price))
    return chosen["symbol"], float(chosen["ltp"]), False, expiry_epoch


def select_option_for_journal(fyers, option_type: str, spot_price: float) -> tuple[str | None, float | None, bool]:
    """
    Option selector for All-Signal Journal Mode:
    Prefers strikes in MIN_OPTION_PREMIUM-MAX_OPTION_PREMIUM budget; falls back to nearest ATM strike
    (in_budget=False) for display only without triggering live-trade skip alerts.
    """
    symbol, ltp, in_budget, _ = _select_option_for_journal_with_expiry(fyers, option_type, spot_price)
    return symbol, ltp, in_budget


def _safe_float(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _extract_greek(item: dict, key: str) -> float | None:
    """Reads a Greek/IV field from FYERS nested `greeks` dict or top-level contract dict."""
    greeks = item.get("greeks") if isinstance(item.get("greeks"), dict) else {}
    if key in greeks and greeks[key] is not None:
        return _safe_float(greeks[key])
    return _safe_float(item.get(key))


def _extract_vix_metrics(oc_data: dict) -> tuple[float | None, float | None]:
    """Shared India VIX extractor preferring FYERS v3 `ltpchp` with fallback to `chp`."""
    vix_data = oc_data.get("indiavixData") if isinstance(oc_data.get("indiavixData"), dict) else {}
    vix_ltp = _safe_float(vix_data.get("ltp"))
    vix_chp = _safe_float(vix_data.get("ltpchp"))
    if vix_chp is None:
        vix_chp = _safe_float(vix_data.get("chp"))
    return vix_ltp, vix_chp


def evaluate_buyer_health(
    fyers,
    symbol: str,
    side: str,
    spot_ltp: float,
    atr14: float,
    expiry_epoch: str = "",
    spot_symbol: str = SPOT_SYMBOL,
) -> tuple[str, str, list[str], dict]:
    """
    Evaluates Option Chain Health and Option Greeks Health for a candidate NIFTY buyer entry.
    Intended to run ONLY when a 15m bar emits a raw CE/PE signal (never inside the monitor loop).
    Returns (oc_status, greek_status, reasons, metrics).
    """
    oc_reasons: list[str] = []
    greek_reasons: list[str] = []
    metrics: dict = {
        "pcr": None,
        "oi_wall_strike": None,
        "oi_wall_oichp": None,
        "vix_ltp": None,
        "vix_chp": None,
        "spread": None,
        "max_spread": None,
        "delta": None,
        "theta": None,
        "theta_pct_day": None,
        "theta_delta_ratio": None,
        "atr_theta_cap": round(0.45 * float(atr14), 2) if atr14 and atr14 > 0 else None,
        "iv": None,
        "gamma": None,
        "vega": None,
        "ltp": None,
    }
    if spot_symbol != "NSE:NIFTY50-INDEX":
        msg = f"NIFTY-only OI/spread rules cannot run for {spot_symbol}"
        logging.warning(msg)
        return "UNHEALTHY", "UNHEALTHY", [msg], metrics

    # 1. Option Chain with Greeks=1
    try:
        oc_resp = fyers.optionchain(
            data={
                "symbol": spot_symbol,
                "strikecount": 10,
                "timestamp": str(expiry_epoch or ""),
                "greeks": "1",
            }
        )
    except Exception as exc:
        return "UNHEALTHY", "UNHEALTHY", [f"OptionChain exception: {exc}"], metrics

    if not isinstance(oc_resp, dict) or oc_resp.get("s") != "ok":
        return "UNHEALTHY", "UNHEALTHY", [f"OptionChain error: {oc_resp}"], metrics

    oc_data = oc_resp.get("data", {}) if isinstance(oc_resp.get("data"), dict) else {}
    chain = oc_data.get("optionsChain", []) or []

    # India VIX (prefer inline indiavixData.ltpchp, fallback chp, avoiding extra quotes() call)
    vix_ltp, vix_chp = _extract_vix_metrics(oc_data)
    if vix_chp is None and hasattr(fyers, "quotes"):
        try:
            q_resp = fyers.quotes(data={"symbols": "NSE:INDIAVIX-INDEX"})
            if isinstance(q_resp, dict) and q_resp.get("s") == "ok" and q_resp.get("d"):
                qv = q_resp["d"][0].get("v", {})
                vix_ltp = _safe_float(qv.get("lp"))
                vix_chp = _safe_float(qv.get("chp"))
        except Exception as exc:
            logging.warning(f"India VIX quote lookup failed (non-fatal): {exc}")
    metrics["vix_ltp"] = vix_ltp
    metrics["vix_chp"] = vix_chp

    # Overall PCR (consistent with build_option_chain_weather: None when callOi <= 0)
    total_ce_oi = _safe_float(oc_data.get("callOi"))
    total_pe_oi = _safe_float(oc_data.get("putOi"))
    if total_ce_oi is None or total_pe_oi is None:
        total_ce_oi = sum(_safe_float(x.get("oi")) or 0.0 for x in chain if x.get("option_type") == "CE")
        total_pe_oi = sum(_safe_float(x.get("oi")) or 0.0 for x in chain if x.get("option_type") == "PE")
    if total_ce_oi > 0 and total_pe_oi is not None:
        metrics["pcr"] = round(total_pe_oi / total_ce_oi, 2)
    else:
        metrics["pcr"] = None

    # Locate selected strike contract
    target = next((item for item in chain if item.get("symbol") == symbol), None)
    if target is None:
        side_items = [item for item in chain if item.get("option_type") == side and (_safe_float(item.get("strike_price")) or 0) > 0]
        if side_items:
            target = min(side_items, key=lambda x: abs((_safe_float(x.get("strike_price")) or 0.0) - float(spot_ltp)))

    if target is None:
        oc_reasons.append(f"Strike {symbol} missing from OptionChain")
        greek_reasons.append(f"Greeks missing for {symbol}")
        return "UNHEALTHY", "UNHEALTHY", oc_reasons + greek_reasons, metrics

    opt_ltp = _safe_float(target.get("ltp")) or 0.0
    metrics["ltp"] = opt_ltp
    metrics["delta"] = _extract_greek(target, "delta")
    metrics["theta"] = _extract_greek(target, "theta")
    metrics["gamma"] = _extract_greek(target, "gamma")
    metrics["vega"] = _extract_greek(target, "vega")
    metrics["iv"] = _extract_greek(target, "iv")

    # 2. Immediate opposing OI Wall (50-100 pts ahead; fail if oichp >= 40%)
    if side == "CE":
        ahead = [
            x for x in chain
            if x.get("option_type") == "CE"
            and (_safe_float(x.get("strike_price")) is not None)
            and (float(spot_ltp) + 50.0 <= float(x["strike_price"]) <= float(spot_ltp) + 100.0)
        ]
    else:
        ahead = [
            x for x in chain
            if x.get("option_type") == "PE"
            and (_safe_float(x.get("strike_price")) is not None)
            and (float(spot_ltp) - 100.0 <= float(x["strike_price"]) <= float(spot_ltp) - 50.0)
        ]

    wall_candidates = [
        (_safe_float(x.get("strike_price")), _safe_float(x.get("oichp")))
        for x in ahead
        if _safe_float(x.get("oichp")) is not None
    ]
    if wall_candidates:
        wall_strike, wall_oichp = max(wall_candidates, key=lambda pair: pair[1])
        metrics["oi_wall_strike"] = wall_strike
        metrics["oi_wall_oichp"] = round(wall_oichp, 2)
        if wall_oichp >= 40.0:
            oc_reasons.append(f"OI Wall {wall_strike:.0f} {side} ({wall_oichp:+.1f}% >= 40%)")

    # 3. Depth / Bid-Ask Spread Check (single call)
    max_spread = max(MAX_SPREAD_RS, opt_ltp * 0.008)
    metrics["max_spread"] = round(max_spread, 2)
    spread = None
    try:
        d_resp = fyers.depth(data={"symbol": symbol, "ohlcv_flag": "1"})
        if isinstance(d_resp, dict) and d_resp.get("s") == "ok":
            d_entry = d_resp.get("d", {}).get(symbol, {})
            bids = d_entry.get("bids") or []
            asks = d_entry.get("ask") or d_entry.get("asks") or []
            best_bid = _safe_float(bids[0].get("price")) if bids and isinstance(bids[0], dict) else None
            best_ask = _safe_float(asks[0].get("price")) if asks and isinstance(asks[0], dict) else None
            if best_bid is not None and best_ask is not None and best_bid > 0 and best_ask >= best_bid:
                spread = round(best_ask - best_bid, 2)
    except Exception as exc:
        logging.warning(f"Depth lookup failed for {symbol}: {exc}")

    metrics["spread"] = spread
    if spread is None:
        oc_reasons.append("Spread unavailable")
    elif spread > max_spread:
        oc_reasons.append(f"Wide spread ₹{spread:.2f} > ₹{max_spread:.2f}")

    # 4. India VIX IV Crush Check (reuses WEATHER_IV_CRUSH_VIX_CHP)
    if vix_chp is not None and vix_chp <= WEATHER_IV_CRUSH_VIX_CHP:
        oc_reasons.append(f"IV crush (VIX {vix_chp:+.1f}% <= {WEATHER_IV_CRUSH_VIX_CHP:.1f}%)")

    # 5. Option Greeks Health
    delta = metrics["delta"]
    theta = metrics["theta"]
    if delta is None:
        greek_reasons.append("Delta unavailable")
    elif not (MIN_DELTA <= abs(delta) <= MAX_DELTA):
        greek_reasons.append(f"|Delta| {abs(delta):.2f} outside [{MIN_DELTA:.2f}, {MAX_DELTA:.2f}]")

    if theta is None or opt_ltp <= 0:
        greek_reasons.append("Theta/LTP unavailable")
    else:
        theta_pct_day = abs(theta) / opt_ltp
        metrics["theta_pct_day"] = round(theta_pct_day, 4)
        if theta_pct_day > MAX_THETA_PCT_DAY:
            greek_reasons.append(f"Theta decay {theta_pct_day * 100:.1f}%/d > {MAX_THETA_PCT_DAY * 100:.0f}%")

    if delta is not None and theta is not None and abs(delta) > 0 and atr14 and atr14 > 0:
        theta_delta_ratio = abs(theta) / abs(delta)
        atr_cap = 0.45 * float(atr14)
        metrics["theta_delta_ratio"] = round(theta_delta_ratio, 2)
        metrics["atr_theta_cap"] = round(atr_cap, 2)
        if theta_delta_ratio > atr_cap:
            greek_reasons.append(f"|Theta/Delta| {theta_delta_ratio:.1f} > 0.45*ATR ({atr_cap:.1f})")

    oc_status = "UNHEALTHY" if oc_reasons else "HEALTHY"
    greek_status = "UNHEALTHY" if greek_reasons else "HEALTHY"
    return oc_status, greek_status, oc_reasons + greek_reasons, metrics


def _json_safe_metrics(metrics: dict | None) -> dict:
    if not isinstance(metrics, dict):
        return {}
    out = {}
    for k, v in metrics.items():
        if isinstance(v, float) and not math.isfinite(v):
            out[k] = str(v)
        else:
            out[k] = v
    return out


HEALTH_JOURNAL_HEADERS = [
    "timestamp", "event", "side", "opt_symbol", "opt_entry", "exit_reason", "gross_pnl_rs",
    "oc_health", "greek_health", "health_reasons",
    "pcr", "oi_wall_oichp", "vix_chp", "spread", "delta", "theta", "theta_pct_day", "iv", "gamma", "vega",
    "cpr_status", "cpr_width_label", "cpr_relation", "cpr_obstacle_pts",
]


def _ensure_journal_csv_schema(csv_path: str, headers: list[str]):
    """Safely upgrades an existing ae21cef health_gate_journal.csv header without losing prior rows."""
    if not os.path.exists(csv_path):
        return
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        existing_headers = reader.fieldnames or []
        if existing_headers == headers:
            return
        old_rows = list(reader)

    tmp_path = f"{csv_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        for r in old_rows:
            writer.writerow({col: r.get(col, "") for col in headers})
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, csv_path)


def append_health_journal_csv(
    event: str,
    side: str,
    opt_symbol: str,
    opt_entry: float | None,
    oc_health: str,
    greek_health: str,
    health_reasons: list[str] | None,
    metrics: dict | None,
    exit_reason: str = "",
    gross_pnl_rs: float | None = None,
    cpr_status: str = "",
    cpr_width_label: str = "",
    cpr_relation: str = "",
    cpr_obstacle_pts: float | None = None,
):
    """Appends a Buyer Health Gate + CPR Gate audit row to data/health_gate_journal.csv."""
    try:
        os.makedirs(os.path.dirname(HEALTH_JOURNAL_CSV), exist_ok=True)
        _ensure_journal_csv_schema(HEALTH_JOURNAL_CSV, HEALTH_JOURNAL_HEADERS)
        file_exists = os.path.exists(HEALTH_JOURNAL_CSV)
        m = metrics or {}
        row = {
            "timestamp": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "event": event,
            "side": side,
            "opt_symbol": opt_symbol,
            "opt_entry": "" if opt_entry is None else f"{opt_entry:.2f}",
            "exit_reason": exit_reason,
            "gross_pnl_rs": "" if gross_pnl_rs is None else f"{gross_pnl_rs:.2f}",
            "oc_health": oc_health,
            "greek_health": greek_health,
            "health_reasons": "; ".join(health_reasons or []),
            "pcr": "" if m.get("pcr") is None else m.get("pcr"),
            "oi_wall_oichp": "" if m.get("oi_wall_oichp") is None else m.get("oi_wall_oichp"),
            "vix_chp": "" if m.get("vix_chp") is None else m.get("vix_chp"),
            "spread": "" if m.get("spread") is None else m.get("spread"),
            "delta": "" if m.get("delta") is None else m.get("delta"),
            "theta": "" if m.get("theta") is None else m.get("theta"),
            "theta_pct_day": "" if m.get("theta_pct_day") is None else m.get("theta_pct_day"),
            "iv": "" if m.get("iv") is None else m.get("iv"),
            "gamma": "" if m.get("gamma") is None else m.get("gamma"),
            "vega": "" if m.get("vega") is None else m.get("vega"),
            "cpr_status": cpr_status,
            "cpr_width_label": cpr_width_label,
            "cpr_relation": cpr_relation,
            "cpr_obstacle_pts": "" if cpr_obstacle_pts is None else cpr_obstacle_pts,
        }
        with open(HEALTH_JOURNAL_CSV, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=HEALTH_JOURNAL_HEADERS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as exc:
        logging.warning(f"Failed writing health journal CSV: {exc}")


def _format_health_block(oc_status: str, greek_status: str, reasons: list[str], metrics: dict) -> str:
    mode_lbl = "Blocking" if HEALTH_GATE_BLOCK else "Shadow Mode"
    oc_icon = "🟢" if oc_status == "HEALTHY" else "🔴"
    gr_icon = "🟢" if greek_status == "HEALTHY" else "🔴"

    pcr_val = metrics.get("pcr")
    pcr_str = "N/A" if pcr_val is None else f"{pcr_val:.2f}" if isinstance(pcr_val, (int, float)) else html.escape(str(pcr_val))
    oi_val = metrics.get("oi_wall_oichp")
    oi_str = f"{oi_val:+.1f}%" if oi_val is not None else "N/A"
    vix_ltp = metrics.get("vix_ltp")
    vix_chp = metrics.get("vix_chp")
    vix_str = (
        f"{vix_ltp:.2f} ({vix_chp:+.1f}%)" if vix_ltp is not None and vix_chp is not None
        else (f"{vix_chp:+.1f}%" if vix_chp is not None else "N/A")
    )
    sp_val = metrics.get("spread")
    sp_str = f"₹{sp_val:.2f}" if sp_val is not None else "N/A"

    d_str = f"{metrics['delta']:.2f}" if metrics.get("delta") is not None else "N/A"
    th_str = f"{metrics['theta']:.2f}" if metrics.get("theta") is not None else "N/A"
    thp_str = f"{metrics['theta_pct_day'] * 100:.1f}%" if metrics.get("theta_pct_day") is not None else "N/A"
    iv_str = f"{metrics['iv']:.1f}%" if metrics.get("iv") is not None else "N/A"
    gm_str = f"{metrics['gamma']:.5f}" if metrics.get("gamma") is not None else "N/A"
    vg_str = f"{metrics['vega']:.2f}" if metrics.get("vega") is not None else "N/A"

    lines = [
        f"\n\n🩺 <b>BUYER HEALTH CHECK ({mode_lbl})</b>",
        f"Option Chain: {oc_icon} {oc_status} | Option Greeks: {gr_icon} {greek_status}",
        f"PCR: {pcr_str} | OI Wall: {oi_str} | VIX: {vix_str} | Spread: {sp_str}",
        f"Δ: {d_str} | Θ: {th_str} | Θ%/d: {thp_str} | IV: {iv_str} | Γ: {gm_str} | Vega: {vg_str}",
    ]
    if reasons:
        lines.append(f"Reason(s): {html.escape('; '.join(str(r) for r in reasons))}")
    return "\n".join(lines)


def _extract_atm_leg(item: dict | None) -> dict:
    if not item:
        return {"ltp": None, "delta": None, "gamma": None, "theta": None, "vega": None, "iv": None, "theta_pct_day": None}
    ltp = _safe_float(item.get("ltp"))
    delta = _extract_greek(item, "delta")
    gamma = _extract_greek(item, "gamma")
    theta = _extract_greek(item, "theta")
    vega = _extract_greek(item, "vega")
    iv = _extract_greek(item, "iv")
    theta_pct_day = (abs(theta) / ltp) if (theta is not None and ltp is not None and ltp > 0) else None
    return {
        "ltp": ltp,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
        "iv": iv,
        "theta_pct_day": round(theta_pct_day, 4) if theta_pct_day is not None else None,
    }


def build_option_chain_weather(
    chain_resp: dict,
    spot_fallback: float | None = None,
    min_wall_room_pts: float = 150.0,
    cautious_room_pts: float = 250.0,
    max_theta_pct_day: float = 0.25,
    iv_crush_vix_chp: float = -8.0,
) -> dict:
    """
    Build a read-only Option Chain Weather summary dict from FYERS v3 options-chain-v3 (greeks="1").
    Pure function (zero network calls).
    """
    oc_data = chain_resp.get("data", {}) if isinstance(chain_resp, dict) and isinstance(chain_resp.get("data"), dict) else {}
    chain = oc_data.get("optionsChain", []) or []

    # Spot from underlying row (strike_price == -1) or fallback
    spot = None
    for row in chain:
        if _safe_float(row.get("strike_price")) == -1.0:
            spot = _safe_float(row.get("ltp"))
            break
    if spot is None:
        spot = _safe_float(spot_fallback)

    # India VIX (shared helper: prefers FYERS v3 ltpchp, falls back to chp)
    vix_ltp, vix_chp = _extract_vix_metrics(oc_data)

    # Overall OI & safe PCR (never emit misleading 0.0 when callOi <= 0 or missing)
    call_oi = _safe_float(oc_data.get("callOi"))
    put_oi = _safe_float(oc_data.get("putOi"))
    if call_oi is None:
        ce_ois = [_safe_float(x.get("oi")) for x in chain if x.get("option_type") == "CE" and _safe_float(x.get("oi")) is not None]
        call_oi = sum(ce_ois) if ce_ois else None
    if put_oi is None:
        pe_ois = [_safe_float(x.get("oi")) for x in chain if x.get("option_type") == "PE" and _safe_float(x.get("oi")) is not None]
        put_oi = sum(pe_ois) if pe_ois else None

    pcr = round(put_oi / call_oi, 2) if (call_oi is not None and call_oi > 0 and put_oi is not None) else None

    # Resistance Wall: highest Call OI among CE rows with strike_price >= spot
    # Support Wall: highest Put OI among PE rows with strike_price <= spot
    ce_rows = [
        x for x in chain
        if x.get("option_type") == "CE"
        and _safe_float(x.get("strike_price")) is not None
        and float(x["strike_price"]) > 0
        and _safe_float(x.get("oi")) is not None
    ]
    pe_rows = [
        x for x in chain
        if x.get("option_type") == "PE"
        and _safe_float(x.get("strike_price")) is not None
        and float(x["strike_price"]) > 0
        and _safe_float(x.get("oi")) is not None
    ]

    res_wall = None
    sup_wall = None
    if spot is not None:
        res_candidates = [x for x in ce_rows if float(x["strike_price"]) >= spot]
        if res_candidates:
            rw = max(res_candidates, key=lambda x: float(x["oi"]))
            res_wall = {
                "strike": float(rw["strike_price"]),
                "oi": float(rw["oi"]),
                "oichp": _safe_float(rw.get("oichp")),
            }
        sup_candidates = [x for x in pe_rows if float(x["strike_price"]) <= spot]
        if sup_candidates:
            sw = max(sup_candidates, key=lambda x: float(x["oi"]))
            sup_wall = {
                "strike": float(sw["strike_price"]),
                "oi": float(sw["oi"]),
                "oichp": _safe_float(sw.get("oichp")),
            }

    wall_room_pts = (
        round(res_wall["strike"] - sup_wall["strike"], 2)
        if (res_wall is not None and sup_wall is not None)
        else None
    )

    # ATM strike, Straddle, Implied Range, and ATM CE/PE Greeks
    strike_values = sorted({
        float(x["strike_price"])
        for x in chain
        if x.get("option_type") in ("CE", "PE")
        and _safe_float(x.get("strike_price")) is not None
        and float(x["strike_price"]) > 0
    })
    atm_strike = min(strike_values, key=lambda k: abs(k - spot)) if (spot is not None and strike_values) else None

    atm_ce_row = next((x for x in chain if x.get("option_type") == "CE" and _safe_float(x.get("strike_price")) == atm_strike), None) if atm_strike is not None else None
    atm_pe_row = next((x for x in chain if x.get("option_type") == "PE" and _safe_float(x.get("strike_price")) == atm_strike), None) if atm_strike is not None else None

    atm_ce = _extract_atm_leg(atm_ce_row)
    atm_pe = _extract_atm_leg(atm_pe_row)

    straddle = (
        round(atm_ce["ltp"] + atm_pe["ltp"], 2)
        if (atm_ce["ltp"] is not None and atm_pe["ltp"] is not None and atm_ce["ltp"] > 0 and atm_pe["ltp"] > 0)
        else None
    )
    implied_low = round(atm_strike - straddle, 2) if (atm_strike is not None and straddle is not None) else None
    implied_high = round(atm_strike + straddle, 2) if (atm_strike is not None and straddle is not None) else None

    theta_pcts = [v for v in (atm_ce["theta_pct_day"], atm_pe["theta_pct_day"]) if v is not None]
    max_atm_theta_pct = max(theta_pcts) if theta_pcts else None

    chop_reasons: list[str] = []
    caution_reasons: list[str] = []
    if wall_room_pts is not None and wall_room_pts < min_wall_room_pts:
        chop_reasons.append(f"Tight OI wall room ({wall_room_pts:.0f}pt < {min_wall_room_pts:.0f}pt)")
    if vix_chp is not None and vix_chp <= iv_crush_vix_chp:
        chop_reasons.append(f"VIX crush ({vix_chp:+.1f}% <= {iv_crush_vix_chp:.1f}%)")

    if wall_room_pts is not None and wall_room_pts < cautious_room_pts:
        caution_reasons.append(f"Moderate OI room ({wall_room_pts:.0f}pt < {cautious_room_pts:.0f}pt)")
    if pcr is not None and (pcr < 0.65 or pcr > 1.50):
        caution_reasons.append(f"Extreme PCR ({pcr:.2f})")
    if max_atm_theta_pct is not None and max_atm_theta_pct > max_theta_pct_day:
        caution_reasons.append(f"High ATM Theta/LTP ({max_atm_theta_pct * 100:.1f}%/d > {max_theta_pct_day * 100:.0f}%)")

    if chop_reasons:
        regime = "🔴 CHOP-TRAP"
        reasons = chop_reasons + caution_reasons
    elif caution_reasons:
        regime = "🟡 CAUTIOUS"
        reasons = caution_reasons
    else:
        regime = "🟢 CLEAR"
        reasons = []

    return {
        "regime": regime,
        "reasons": reasons,
        "spot": spot,
        "vix_ltp": vix_ltp,
        "vix_chp": vix_chp,
        "call_oi": call_oi,
        "put_oi": put_oi,
        "pcr": pcr,
        "res_wall": res_wall,
        "sup_wall": sup_wall,
        "wall_room_pts": wall_room_pts,
        "atm_strike": atm_strike,
        "straddle": straddle,
        "implied_low": implied_low,
        "implied_high": implied_high,
        "atm_ce": atm_ce,
        "atm_pe": atm_pe,
        "max_atm_theta_pct": max_atm_theta_pct,
    }


def _fmt_wall(wall: dict | None) -> str:
    if not wall:
        return "N/A"
    oichp_str = f"{wall['oichp']:+.1f}%" if wall.get("oichp") is not None else "N/A"
    return f"{wall['strike']:,.0f} (OI {wall['oi']:,.0f}, {oichp_str})"


def _fmt_atm_greeks(label: str, leg: dict) -> str:
    d_s = f"{leg['delta']:.2f}" if leg.get("delta") is not None else "N/A"
    th_s = f"{leg['theta']:.2f}" if leg.get("theta") is not None else "N/A"
    thp_s = f"{leg['theta_pct_day'] * 100:.1f}%" if leg.get("theta_pct_day") is not None else "N/A"
    iv_s = f"{leg['iv']:.1f}%" if leg.get("iv") is not None else "N/A"
    gm_s = f"{leg['gamma']:.5f}" if leg.get("gamma") is not None else "N/A"
    vg_s = f"{leg['vega']:.2f}" if leg.get("vega") is not None else "N/A"
    return f"{label}: Δ {d_s} | Θ/d {th_s} | Θ%/d {thp_s} | IV {iv_s} | Γ {gm_s} | Vega {vg_s}"


def format_weather_card(
    weather: dict,
    expiry_label: str,
    cpr_blueprint: dict | None = None,
    now_ist: datetime | None = None,
) -> str:
    """Format the clean 10:55 IST Pre-Window Brief for Telegram."""
    spot = weather.get("spot")
    if spot is not None and isinstance(cpr_blueprint, dict) and isinstance(cpr_blueprint.get("daily"), dict):
        d = cpr_blueprint["daily"]
        bc_v = _safe_float(d.get("bc"))
        tc_v = _safe_float(d.get("tc"))
        if bc_v is not None and tc_v is not None:
            if bc_v <= float(spot) <= tc_v:
                cpr_pos = "Inside CPR"
            elif float(spot) > tc_v:
                cpr_pos = "Above CPR"
            else:
                cpr_pos = "Below CPR"
            spot_s = f"{float(spot):,.0f} ({cpr_pos})"
        else:
            spot_s = f"{float(spot):,.0f}"
    elif spot is not None:
        spot_s = f"{float(spot):,.0f}"
    else:
        spot_s = "N/A"

    vix_ltp = weather.get("vix_ltp")
    vix_chp = weather.get("vix_chp")
    if vix_ltp is not None and vix_chp is not None:
        vix_s = f"{vix_ltp:.2f} ({vix_chp:+.1f}%)"
    elif vix_chp is not None:
        vix_s = f"{vix_chp:+.1f}%"
    elif vix_ltp is not None:
        vix_s = f"{vix_ltp:.2f}"
    else:
        vix_s = "N/A"

    sup_w = weather.get("sup_wall")
    res_w = weather.get("res_wall")
    pe_wall_s = f"{sup_w['strike']:,.0f}" if sup_w and sup_w.get("strike") is not None else "N/A"
    ce_wall_s = f"{res_w['strike']:,.0f}" if res_w and res_w.get("strike") is not None else "N/A"
    room_s = f"{weather['wall_room_pts']:.0f} pt room" if weather.get("wall_room_pts") is not None else "N/A room"

    pcr_s = f"{weather['pcr']:.2f}" if weather.get("pcr") is not None else "N/A"
    if weather.get("implied_low") is not None and weather.get("implied_high") is not None:
        range_s = f"{weather['implied_low']:,.0f} – {weather['implied_high']:,.0f}"
    else:
        range_s = "N/A"

    reasons = weather.get("reasons") or []
    reason_s = html.escape("; ".join(str(r) for r in reasons)) if reasons else "Clean OI room and balanced premiums"

    if now_ist is not None and is_market_holiday(now_ist):
        plan_s = "Plan: Market Holiday (No Trading)."
    elif now_ist is not None and now_ist.weekday() == 2:
        plan_s = "Plan: Wednesday No-Trade Day (Observe Only)."
    elif now_ist is not None and now_ist.weekday() not in ALLOWED_WEEKDAYS:
        plan_s = "Plan: Weekend (No Trading)."
    elif isinstance(cpr_blueprint, dict) and isinstance(cpr_blueprint.get("daily"), dict):
        d = cpr_blueprint["daily"]
        bc_v = _safe_float(d.get("bc"))
        tc_v = _safe_float(d.get("tc"))
        if bc_v is not None and tc_v is not None:
            plan_s = f"Plan: Watch 11:00–12:59 window. Skip inside {bc_v:,.0f}–{tc_v:,.0f}."
        else:
            plan_s = "Plan: Watch 11:00–12:59 window. Skip inside CPR."
    else:
        plan_s = "Plan: Watch 11:00–12:59 window. Skip inside CPR."

    lines = [
        "🌤 <b>10:55 PRE-WINDOW BRIEF (NIFTY)</b>",
        f"Verdict: <b>{weather['regime']}</b> — {reason_s}",
        f"Spot: <code>{spot_s}</code> | VIX: {vix_s}",
        f"Walls: Support {pe_wall_s} | Resistance {ce_wall_s} ({room_s})",
        f"PCR: <b>{pcr_s}</b> | Expected Range: {range_s}",
        plan_s,
        "<i>Not covered: Breaking news, RBI/Fed, FII/DII, NSE breadth.</i>",
    ]
    return "\n".join(lines)


def maybe_send_cpr_blueprint(fyers, state: dict, now_ist: datetime) -> bool:
    """
    Once-per-day Mon-Fri scheduler for the 09:10 IST CPR Blueprint.
    Strictly bounded inside [CPR_BLUEPRINT_HOUR:CPR_BLUEPRINT_MINUTE, 15:29 IST],
    skips MARKET_HOLIDAYS, prevents retry spinning on non-quota errors, and
    propagates -360 daily quota errors to the bbaa55b circuit breaker.
    """
    if not CPR_SCANNER_ENABLED or now_ist.weekday() > 4 or is_market_holiday(now_ist):
        return False

    today_str = now_ist.strftime("%Y-%m-%d")
    if state.get("last_cpr_date") == today_str or state.get("last_cpr_attempt_date") == today_str:
        return False

    cur_min = now_ist.hour * 60 + now_ist.minute
    start_min = CPR_BLUEPRINT_HOUR * 60 + CPR_BLUEPRINT_MINUTE
    end_min = 15 * 60 + 29
    if not (start_min <= cur_min <= end_min):
        return False

    blueprints: dict = {}
    cards: list[str] = []
    for idx_sym, cpr_sym in enumerate(CPR_SYMBOLS):
        if idx_sym > 0:
            time.sleep(0.35)
        try:
            ddf = cpr_scanner.fetch_daily_candles(fyers, cpr_sym, days=90)
            bp = cpr_scanner.build_cpr_blueprint(ddf, target_date=now_ist.date())
            blueprints[cpr_sym] = bp
            cards.append(cpr_scanner.format_cpr_blueprint_card(cpr_sym, bp))
        except Exception as cpr_err:
            if is_daily_limit_error(cpr_err):
                raise
            logging.warning(f"CPR blueprint fetch failed for {cpr_sym}: {cpr_err}")

    # Mark attempt date even on non-quota failures so the loop never spins on history()
    state["last_cpr_attempt_date"] = today_str
    if blueprints:
        state["cpr_blueprints"] = blueprints
        state["last_cpr_date"] = today_str
        save_bot_state(state)
        header = f"🌅 <b>{CPR_BLUEPRINT_HOUR:02d}:{CPR_BLUEPRINT_MINUTE:02d} MORNING CPR PLAN ({now_ist.strftime('%d %b %Y')})</b>"
        send_telegram(f"{header}\n\n" + "\n\n".join(cards))
        logging.info(f"CPR Blueprint sent and cached for {sorted(blueprints.keys())}")
        return True

    save_bot_state(state)
    logging.warning(f"CPR Blueprint skipped for {today_str} after non-quota fetch errors (will not retry today).")
    return False


def maybe_send_weather_card(fyers, state: dict, now_ist: datetime) -> bool:
    """
    Once-per-day Mon-Fri scheduler for the 10:55 AM Option Chain Weather Card.
    Strictly runs inside [WEATHER_CARD_HOUR:WEATHER_CARD_MINUTE, 15:29 IST],
    skips MARKET_HOLIDAYS, and propagates -360 daily quota errors to the bbaa55b circuit breaker.
    """
    if not WEATHER_CARD_ENABLED or now_ist.weekday() > 4 or is_market_holiday(now_ist):
        return False

    today_str = now_ist.strftime("%Y-%m-%d")
    if state.get("last_weather_date") == today_str:
        return False

    cur_min = now_ist.hour * 60 + now_ist.minute
    start_min = WEATHER_CARD_HOUR * 60 + WEATHER_CARD_MINUTE
    end_min = 15 * 60 + 29
    if not (start_min <= cur_min <= end_min):
        return False

    try:
        chain_resp, _, expiry_label = _fetch_option_chain_resp_with_expiry(
            fyers, ref_date=now_ist, strikecount=8, include_greeks=True
        )
    except Exception as exc:
        if is_daily_limit_error(exc):
            raise
        logging.warning(f"Option Chain Weather Card fetch failed (skipping today): {exc}")
        state["last_weather_date"] = today_str
        state["last_weather_regime"] = "SKIPPED_ERROR"
        save_bot_state(state)
        return False

    weather = build_option_chain_weather(
        chain_resp,
        min_wall_room_pts=WEATHER_MIN_WALL_ROOM_PTS,
        cautious_room_pts=WEATHER_CAUTIOUS_ROOM_PTS,
        max_theta_pct_day=MAX_THETA_PCT_DAY,
        iv_crush_vix_chp=WEATHER_IV_CRUSH_VIX_CHP,
    )
    nifty_bp = (state.get("cpr_blueprints") or {}).get(SPOT_SYMBOL)
    card_html = format_weather_card(weather, expiry_label, cpr_blueprint=nifty_bp, now_ist=now_ist)
    send_telegram(card_html)
    state["last_weather_date"] = today_str
    state["last_weather_regime"] = weather["regime"]
    save_bot_state(state)
    room_lbl = f"{weather['wall_room_pts']:.0f}" if weather.get("wall_room_pts") is not None else "N/A"
    pcr_lbl = f"{weather['pcr']:.2f}" if weather.get("pcr") is not None else "N/A"
    logging.info(
        f"Option Chain Weather Card sent | Regime={weather['regime']} | Room={room_lbl} | PCR={pcr_lbl}"
    )
    return True


def _format_cpr_context_line(cpr_status: str, cpr_reasons: list[str], cpr_metrics: dict) -> str:
    icon = "🟢" if cpr_status.startswith("GREEN") else ("🔴" if cpr_status.startswith("RED") else "🟡")
    short_lbl = cpr_status.split(" ", 1)[1].strip("()") if " " in cpr_status else cpr_status
    w_lbl = cpr_metrics.get("width_label", "UNKNOWN")
    rel = cpr_metrics.get("relation", "UNKNOWN")
    obs_pts = cpr_metrics.get("nearest_obstacle_pts")
    obs_name = cpr_metrics.get("nearest_obstacle_name")
    obs_str = f"{obs_name} ({obs_pts:.1f}pt)" if obs_name and obs_pts is not None else "None"
    line = f"\nCPR Context: {icon} {short_lbl} | Width: {w_lbl} | Rel: {rel} | Obstacle: {obs_str}"
    if cpr_reasons:
        line += f"\nCPR Note: {html.escape('; '.join(str(r) for r in cpr_reasons))}"
    return line


def compute_effective_option_sl(
    opt_ltp: float,
    spot_entry: float,
    spot_sl: float,
    max_loss_rs: float = MAX_LOSS_RUPEES,
    qty: int = ORDER_QTY,
    delta_approx: float = 0.50,
) -> tuple[float, float, float]:
    """Returns (effective_opt_sl, hardcap_sl, est_spot_opt_sl) using strictest max()."""
    qty_val = max(1, int(qty))
    hard_cap_per_pt = max_loss_rs / qty_val
    hardcap_sl = round(max(0.05, float(opt_ltp) - hard_cap_per_pt), 2)
    est_spot_opt_sl = round(
        max(0.05, float(opt_ltp) - (abs(float(spot_entry) - float(spot_sl)) * delta_approx)), 2
    )
    effective_opt_sl = max(hardcap_sl, est_spot_opt_sl)
    return effective_opt_sl, hardcap_sl, est_spot_opt_sl


def _format_short_strike(opt_symbol: str | None) -> str:
    if not opt_symbol:
        return "N/A"
    m = re.match(r"^(?:NSE:)?NIFTY(?:[0-9]{2}(?:[A-Z]{3}|[A-Z0-9][0-9]{2}))(\d+)(CE|PE)$", str(opt_symbol))
    if m:
        return f"{m.group(1)} {m.group(2)}"
    m2 = re.search(r"(\d{4,6})(CE|PE)$", str(opt_symbol))
    if m2:
        return f"{m2.group(1)} {m2.group(2)}"
    return str(opt_symbol)


def _format_sync_tag(sym: str, side: str, other_index_bias: str | None) -> str:
    other_name = "SENSEX" if sym == SPOT_SYMBOL else "NIFTY"
    bias = (other_index_bias or "MIXED").upper()
    if bias == "INSIDE_CPR":
        return f"{other_name} INSIDE CPR ⚠️"
    if (side == "CE" and bias == "BULL") or (side == "PE" and bias == "BEAR"):
        return f"{other_name} {bias} ✅"
    if (side == "CE" and bias == "BEAR") or (side == "PE" and bias == "BULL"):
        return f"{other_name} {bias} ⚠️"
    return f"{other_name} MIXED"


def _summarize_health_note(
    oc_status: str | None,
    greek_status: str | None,
    h_reasons: list[str] | None,
    extra_notes: list[str] | None = None,
) -> str:
    parts: list[str] = []
    if extra_notes:
        parts.extend(str(n) for n in extra_notes if n)
    if oc_status == "HEALTHY" and greek_status == "HEALTHY":
        parts.append("Option liquidity and Greeks look healthy")
    elif h_reasons:
        seen: set[str] = set()
        for raw_r in h_reasons:
            r = str(raw_r)
            if "OI Wall" in r:
                short = "Heavy opposing OI wall nearby"
            elif "Wide spread" in r:
                short = "Wide bid-ask spread"
            elif "Spread unavailable" in r:
                short = "Bid-ask spread unavailable"
            elif "IV crush" in r:
                short = "India VIX dropping sharply (IV crush risk)"
            elif "Delta unavailable" in r:
                short = "Option delta unavailable"
            elif "Delta" in r and "Theta" not in r:
                short = "Option delta outside 0.45-0.65"
            elif "Theta/LTP unavailable" in r:
                short = "Option theta unavailable"
            elif "Theta" in r:
                short = "High daily time-decay (theta)"
            else:
                short = r if len(r) <= 100 else (r[:97] + "...")
            if short not in seen:
                seen.add(short)
                parts.append(short)
    if not parts:
        return "Check CPR zone and option price before entry."
    return "; ".join(parts)


def _is_fomo_locked(state: dict, sym: str, side: str) -> bool:
    if not FOMO_LOCK_ENABLED:
        return False
    fomo = (state.get("fomo_state") or {}).get(sym) or {}
    return bool(fomo.get("bull_done") if side == "CE" else fomo.get("bear_done"))


def update_fomo_state_from_bars(
    sym: str,
    df_sym: pd.DataFrame | None,
    blueprint: dict | None,
    state: dict,
    today_date,
) -> list[str]:
    """
    Updates fomo_state[sym] from today's completed 15m bars:
      - session high >= R1 (and > TC) -> bull_done = True
      - session low <= S1 (and < BC) -> bear_done = True
    Returns one-time 3-line Telegram alerts when newly flipped and FOMO_LOCK_ENABLED=True.
    """
    if df_sym is None or df_sym.empty or not isinstance(blueprint, dict) or not isinstance(blueprint.get("daily"), dict):
        return []
    if blueprint.get("width_label") == "FLAT_INVALID":
        return []
    target_d = today_date.date() if isinstance(today_date, datetime) else today_date
    today_bars = df_sym[df_sym["dt"].dt.date == target_d]
    if today_bars.empty:
        return []

    daily = blueprint["daily"]
    r1 = _safe_float(daily.get("r1"))
    s1 = _safe_float(daily.get("s1"))
    tc = _safe_float(daily.get("tc"))
    bc = _safe_float(daily.get("bc"))
    if r1 is None or s1 is None or tc is None or bc is None:
        return []

    session_high = float(today_bars["high"].max())
    session_low = float(today_bars["low"].min())

    fomo_map = state.setdefault("fomo_state", {})
    fomo = fomo_map.setdefault(
        sym,
        {"bull_done": False, "bear_done": False, "bull_alerted": False, "bear_alerted": False},
    )

    if session_high >= r1 and session_high > tc:
        fomo["bull_done"] = True
    if session_low <= s1 and session_low < bc:
        fomo["bear_done"] = True

    alerts: list[str] = []
    if FOMO_LOCK_ENABLED:
        idx_name = cpr_scanner.format_index_name(sym)
        if fomo["bull_done"] and not fomo["bull_alerted"]:
            fomo["bull_alerted"] = True
            alerts.append(
                f"🚫 <b>FOMO LOCK ON — {idx_name} BULL MOVE DONE</b>\n"
                f"Spot hit R1 ({r1:,.0f}). Primary move is over.\n"
                f"Action: Do NOT chase new CE in consolidation. Close app / Kill Switch."
            )
        if fomo["bear_done"] and not fomo["bear_alerted"]:
            fomo["bear_alerted"] = True
            alerts.append(
                f"🚫 <b>FOMO LOCK ON — {idx_name} BEAR MOVE DONE</b>\n"
                f"Spot hit S1 ({s1:,.0f}). Primary move is over.\n"
                f"Action: Do NOT chase new PE in consolidation. Close app / Kill Switch."
            )
    return alerts


def format_fomo_ignored_alert(symbol: str, side: str, bar_dt: datetime) -> str:
    idx_name = cpr_scanner.format_index_name(symbol)
    lvl_lbl = "R1" if side == "CE" else "S1"
    return (
        f"🚫 <b>{idx_name} — {side} IGNORED</b> ({bar_dt.strftime('%H:%M')} IST)\n"
        f"FOMO Lock Active: Primary {lvl_lbl} move already done. Avoid chasing consolidation."
    )


def format_trend_continuing_alert(
    symbol: str,
    side: str,
    bar_dt: datetime,
    spot_entry: float,
    blueprint: dict | None,
    sync_tag: str,
    opt_symbol: str | None = None,
    opt_ltp: float | None = None,
) -> str:
    idx_name = cpr_scanner.format_index_name(symbol)
    if isinstance(blueprint, dict) and isinstance(blueprint.get("daily"), dict):
        lvl_lbl = "R1" if side == "CE" else "S1"
        lvl_key = "r1" if side == "CE" else "s1"
        lvl_val = _safe_float(blueprint["daily"].get(lvl_key))
        target_s = f"{lvl_val:,.0f} {lvl_lbl}" if lvl_val is not None else "N/A"
    else:
        target_s = "N/A"

    if symbol == SPOT_SYMBOL:
        opt_s = (
            f"{_format_short_strike(opt_symbol)} @ ₹{opt_ltp:.2f}"
            if (opt_symbol and opt_ltp is not None)
            else "Option N/A"
        )
        line2 = f"Spot: {spot_entry:,.0f} (Target: {target_s}) | {html.escape(opt_s)} | Sync: {html.escape(sync_tag)}"
    else:
        line2 = f"Spot: {spot_entry:,.0f} (Target: {target_s}) | Sync: {html.escape(sync_tag)}"

    return (
        f"🔄 <b>{idx_name} — {side} TREND CONTINUING</b> ({bar_dt.strftime('%H:%M')} IST)\n"
        f"{line2}"
    )


def send_journal_card(
    fyers,
    bar_ev: dict,
    state: dict,
    now_ist: datetime,
    other_index_bias: str = "MIXED",
    fomo_locked: bool | None = None,
) -> tuple[str | None, tuple | None, tuple | None]:
    """Formats and sends an All-Signal Trade Setup alert for NIFTY 50 (read-only) and logs Shadow Mode CSV."""
    side = bar_ev["raw_signal"]
    bar_dt = bar_ev["bar_dt"]
    spot_entry = float(bar_ev["spot_entry"])
    spot_sl = float(bar_ev["spot_sl"])
    spot_tp = float(bar_ev["spot_tp"])
    atr = float(bar_ev["atr"])

    opt_symbol, opt_ltp, in_budget, expiry_epoch = None, None, True, ""
    try:
        opt_symbol, opt_ltp, in_budget, expiry_epoch = _select_option_for_journal_with_expiry(fyers, side, spot_entry)
    except Exception as exc:
        logging.warning(f"Journal option lookup failed for {side}: {exc}")

    cpr_result = None
    cpr_status, cpr_width_label, cpr_relation, cpr_obstacle_pts = "", "", "", None
    nifty_bp = (state.get("cpr_blueprints") or {}).get(SPOT_SYMBOL)
    if CPR_SCANNER_ENABLED and nifty_bp:
        cpr_result = cpr_scanner.evaluate_cpr_context(
            spot_entry, side, atr, nifty_bp, min_obstacle_atr=CPR_MIN_OBSTACLE_ATR
        )
        cpr_status, _, cpr_metrics = cpr_result
        cpr_width_label = str(cpr_metrics.get("width_label", ""))
        cpr_relation = str(cpr_metrics.get("relation", ""))
        cpr_obstacle_pts = cpr_metrics.get("nearest_obstacle_pts")
        logging.info(
            f"[CPRGate] {SPOT_SYMBOL} {side} | Status={cpr_status} | Width={cpr_width_label} | Rel={cpr_relation} | Obs={cpr_obstacle_pts}"
        )

    health_result = None
    oc_status, greek_status, h_reasons = None, None, []
    if HEALTH_GATE_ENABLED and opt_symbol:
        health_result = evaluate_buyer_health(fyers, opt_symbol, side, spot_entry, atr, expiry_epoch)
        oc_status, greek_status, h_reasons, h_metrics = health_result
        logging.info(
            f"[BuyerHealth] {opt_symbol} | OC={oc_status} | Greeks={greek_status} | Reasons={h_reasons}"
        )
        append_health_journal_csv(
            event="JOURNAL",
            side=side,
            opt_symbol=opt_symbol,
            opt_entry=opt_ltp,
            oc_health=oc_status,
            greek_health=greek_status,
            health_reasons=h_reasons,
            metrics=h_metrics,
            cpr_status=cpr_status,
            cpr_width_label=cpr_width_label,
            cpr_relation=cpr_relation,
            cpr_obstacle_pts=cpr_obstacle_pts,
        )

    is_locked = _is_fomo_locked(state, SPOT_SYMBOL, side) if fomo_locked is None else (FOMO_LOCK_ENABLED and bool(fomo_locked))
    sync_tag = _format_sync_tag(SPOT_SYMBOL, side, other_index_bias)
    dirs_map = state.setdefault("alerted_dirs_by_symbol", {})
    sym_dirs = dirs_map.setdefault(SPOT_SYMBOL, {"CE": False, "PE": False})

    if is_locked:
        msg = format_fomo_ignored_alert(SPOT_SYMBOL, side, bar_dt)
        logging.info(f"Journal FOMO Ignored Sent: {SPOT_SYMBOL} {side} @ {bar_dt.strftime('%H:%M')}")
        send_telegram(msg)
        return opt_symbol, health_result, cpr_result

    if sym_dirs.get(side):
        msg = format_trend_continuing_alert(
            SPOT_SYMBOL,
            side,
            bar_dt,
            spot_entry,
            nifty_bp,
            sync_tag,
            opt_symbol=opt_symbol,
            opt_ltp=opt_ltp,
        )
        logging.info(
            f"Journal Trend Continuing Sent: {SPOT_SYMBOL} {side} | {opt_symbol or 'N/A'} @ ₹{opt_ltp if opt_ltp is not None else 0:.2f}"
        )
        send_telegram(msg)
        return opt_symbol, health_result, cpr_result

    sym_dirs[side] = True
    verdict = cpr_scanner.evaluate_combined_verdict(
        spot_ltp=spot_entry,
        side=side,
        atr14=atr,
        blueprint=nifty_bp,
        other_index_bias=other_index_bias,
        fomo_locked=is_locked,
        min_obstacle_atr=CPR_MIN_OBSTACLE_ATR,
        max_chase_atr=CPR_MAX_CHASE_ATR,
        in_test_b_slot=bool(bar_ev.get("in_time_slot", True)),
    )

    extra_notes: list[str] = []
    if state.get("daily_locked"):
        extra_notes.append("Observe only (Daily Kill-Switch active)")
    elif state.get("active_trade") is not None:
        extra_notes.append("Observe only (NIFTY trade already open)")
    if opt_symbol and opt_ltp is not None and not in_budget:
        extra_notes.append(f"Strike outside ₹{MIN_OPTION_PREMIUM:.0f}-₹{MAX_OPTION_PREMIUM:.0f} budget")
    note_text = _summarize_health_note(oc_status, greek_status, h_reasons, extra_notes=extra_notes)

    icon = "🟢" if side == "CE" else "🔴"
    lines = [
        f"{icon} <b>NIFTY 50 — BUY {side} ({bar_dt.strftime('%H:%M')} IST)</b>",
        f"Verdict: {html.escape(verdict)}",
        f"Sync: {html.escape(sync_tag)}",
    ]
    if opt_symbol and opt_ltp is not None:
        effective_opt_sl, _, _ = compute_effective_option_sl(opt_ltp, spot_entry, spot_sl)
        est_opt_tp = opt_ltp + (abs(spot_tp - spot_entry) * 0.50)
        lines.append(f"Strike: <code>{html.escape(str(opt_symbol))}</code> | Qty: {ORDER_QTY} ({LOTS} Lot)")
        lines.append(
            f"Entry: ₹{opt_ltp:.2f} | Hard SL: ₹{effective_opt_sl:.2f} | Target: ₹{est_opt_tp:.2f}"
        )
    else:
        lines.append(f"Strike: Unavailable | Qty: {ORDER_QTY} ({LOTS} Lot)")

    lines.append(f"Spot Entry: {spot_entry:,.0f} | SL: {spot_sl:,.0f} | TP: {spot_tp:,.0f}")
    if isinstance(nifty_bp, dict) and isinstance(nifty_bp.get("daily"), dict):
        d = nifty_bp["daily"]
        t_lbl = "R1" if side == "CE" else "S1"
        t_val = float(d["r1"] if side == "CE" else d["s1"])
        lines.append(f"CPR Zone: {float(d['bc']):,.0f}–{float(d['tc']):,.0f} | Target: {t_val:,.0f} ({t_lbl})")
    lines.append(f"Note: {html.escape(note_text)}")

    msg = "\n".join(lines)
    logging.info(
        f"Journal Fresh Card Sent: BUY {side} | {opt_symbol or 'N/A'} @ ₹{opt_ltp if opt_ltp is not None else 0:.2f} | {verdict}"
    )
    send_telegram(msg)
    return opt_symbol, health_result, cpr_result


def send_spot_alert_card(
    symbol: str,
    bar_ev: dict,
    state: dict,
    other_index_bias: str = "MIXED",
    fomo_locked: bool | None = None,
) -> None:
    """
    Strictly read-only spot decision alert for non-traded index symbols (e.g. BSE:SENSEX-INDEX).
    NEVER places orders or calls optionchain/depth.
    """
    side = bar_ev["raw_signal"]
    bar_dt = bar_ev["bar_dt"]
    spot_entry = float(bar_ev["spot_entry"])
    spot_sl = float(bar_ev["spot_sl"])
    spot_tp = float(bar_ev["spot_tp"])
    atr = float(bar_ev["atr"])
    bp = (state.get("cpr_blueprints") or {}).get(symbol)

    is_locked = _is_fomo_locked(state, symbol, side) if fomo_locked is None else (FOMO_LOCK_ENABLED and bool(fomo_locked))
    sync_tag = _format_sync_tag(symbol, side, other_index_bias)
    dirs_map = state.setdefault("alerted_dirs_by_symbol", {})
    sym_dirs = dirs_map.setdefault(symbol, {"CE": False, "PE": False})

    if is_locked:
        msg = format_fomo_ignored_alert(symbol, side, bar_dt)
        logging.info(f"Spot FOMO Ignored Sent: {symbol} {side} @ {bar_dt.strftime('%H:%M')}")
        send_telegram(msg)
        return

    if sym_dirs.get(side):
        msg = format_trend_continuing_alert(symbol, side, bar_dt, spot_entry, bp, sync_tag)
        logging.info(f"Spot Trend Continuing Sent: {symbol} {side} @ {bar_dt.strftime('%H:%M')}")
        send_telegram(msg)
        return

    sym_dirs[side] = True
    verdict = cpr_scanner.evaluate_combined_verdict(
        spot_ltp=spot_entry,
        side=side,
        atr14=atr,
        blueprint=bp,
        other_index_bias=other_index_bias,
        fomo_locked=is_locked,
        min_obstacle_atr=CPR_MIN_OBSTACLE_ATR,
        max_chase_atr=CPR_MAX_CHASE_ATR,
        in_test_b_slot=bool(bar_ev.get("in_time_slot", True)),
    )

    icon = "🟢" if side == "CE" else "🔴"
    idx_name = cpr_scanner.format_index_name(symbol)
    lines = [
        f"{icon} <b>{idx_name} — {side} SETUP ({bar_dt.strftime('%H:%M')} IST) [READ-ONLY]</b>",
        f"Verdict: {html.escape(verdict)}",
        f"Sync: {html.escape(sync_tag)}",
        f"Spot Entry: {spot_entry:,.0f} | SL: {spot_sl:,.0f} | TP: {spot_tp:,.0f}",
    ]
    if isinstance(bp, dict) and isinstance(bp.get("daily"), dict):
        d = bp["daily"]
        t_lbl = "R1" if side == "CE" else "S1"
        t_val = float(d["r1"] if side == "CE" else d["s1"])
        lines.append(f"CPR Zone: {float(d['bc']):,.0f}–{float(d['tc']):,.0f} | Target: {t_val:,.0f} ({t_lbl})")
    lines.append("Note: Read-only spot alert (no SENSEX orders or option chain).")

    msg = "\n".join(lines)
    logging.info(f"Spot Fresh Card Sent: {symbol} {side} @ {bar_dt.strftime('%H:%M')} | {verdict}")
    send_telegram(msg)


def _get_other_index_bias(sym: str, biases: dict[str, str]) -> str:
    if sym == SPOT_SYMBOL and "BSE:SENSEX-INDEX" in biases:
        return biases["BSE:SENSEX-INDEX"]
    if sym == "BSE:SENSEX-INDEX" and SPOT_SYMBOL in biases:
        return biases[SPOT_SYMBOL]
    for other_sym, other_bias in biases.items():
        if other_sym != sym:
            return other_bias
    return "MIXED"


def process_dual_index_alerts(
    fyers,
    nifty_df: pd.DataFrame,
    state: dict,
    now_ist: datetime,
    prefetched_dfs: dict[str, pd.DataFrame] | None = None,
) -> tuple[str | None, tuple | None, tuple | None]:
    """
    Processes completed 15m bars for ALERT_SCAN_SYMBOLS:
      1. Reuses nifty_df; fetches 15m history once per bar for non-NIFTY read-only symbols (e.g. SENSEX).
      2. Updates fomo_state[sym] from today's completed 15m bars and sends one-time FOMO LOCK alerts.
      3. Computes cross-index biases via cpr_scanner.get_index_bias().
      4. Evaluates evaluate_bar() and dispatches NIFTY 50 + read-only SENSEX Telegram alerts.
    Returns (journal_opt_sym, journal_health, journal_cpr) for NIFTY 50 reuse in need_exec.
    """
    today_date = now_ist.date()
    blueprints = state.get("cpr_blueprints") or {}
    last_bars = state.setdefault("last_alert_bar_by_symbol", {})

    raw_frames: dict[str, pd.DataFrame] = {}
    ind_frames: dict[str, pd.DataFrame] = {}
    biases: dict[str, str] = {}

    if nifty_df is not None and not nifty_df.empty and nifty_df.iloc[-1]["dt"].date() == today_date:
        ind_frames[SPOT_SYMBOL] = prepare_indicators(nifty_df)
        biases[SPOT_SYMBOL] = cpr_scanner.get_index_bias(ind_frames[SPOT_SYMBOL], blueprints.get(SPOT_SYMBOL))
        if SPOT_SYMBOL in ALERT_SCAN_SYMBOLS:
            raw_frames[SPOT_SYMBOL] = nifty_df

    for sym in ALERT_SCAN_SYMBOLS:
        if sym == SPOT_SYMBOL:
            continue
        sym_df = None
        if prefetched_dfs and sym in prefetched_dfs:
            sym_df = prefetched_dfs[sym]
        else:
            time.sleep(0.35)
            try:
                sym_df = fetch_completed_15m_candles(fyers, symbol=sym)
            except Exception as exc:
                if is_daily_limit_error(exc):
                    raise
                logging.warning(f"15m candle fetch failed for {sym}: {exc}")
                continue
        if sym_df is not None and not sym_df.empty and sym_df.iloc[-1]["dt"].date() == today_date:
            raw_frames[sym] = sym_df
            ind_frames[sym] = prepare_indicators(sym_df)
            biases[sym] = cpr_scanner.get_index_bias(ind_frames[sym], blueprints.get(sym))

    # Update FOMO lock state and send one-time FOMO LOCK ON alerts
    fomo_changed = False
    for sym, sym_df in raw_frames.items():
        prev_fomo = dict((state.get("fomo_state") or {}).get(sym) or {})
        fomo_alerts = update_fomo_state_from_bars(sym, sym_df, blueprints.get(sym), state, today_date)
        curr_fomo = (state.get("fomo_state") or {}).get(sym) or {}
        if curr_fomo != prev_fomo:
            fomo_changed = True
        for f_alert in fomo_alerts:
            send_telegram(f_alert)
    if fomo_changed:
        save_bot_state(state)

    journal_opt_sym, journal_health, journal_cpr = None, None, None
    for sym in ALERT_SCAN_SYMBOLS:
        ind_df = ind_frames.get(sym)
        if ind_df is None or ind_df.empty:
            continue
        sym_bar_dt = ind_df.iloc[-1]["dt"]
        sym_bar_iso = sym_bar_dt.isoformat()

        if sym == SPOT_SYMBOL:
            already_done = (last_bars.get(sym) == sym_bar_iso) or (state.get("last_journal_bar") == sym_bar_iso)
            if already_done:
                if last_bars.get(sym) != sym_bar_iso or state.get("last_journal_bar") != sym_bar_iso:
                    last_bars[sym] = sym_bar_iso
                    state["last_journal_bar"] = sym_bar_iso
                    save_bot_state(state)
                continue
            bar_ev = evaluate_bar(ind_df, len(ind_df) - 1)
            raw_lbl = bar_ev["raw_signal"] or "NONE"
            status_note = bar_ev["slot_reason"] if bar_ev["raw_signal"] else f"Failed={bar_ev['failed_checks']}"
            logging.info(
                f"Checked 15m Bar {sym_bar_dt.strftime('%H:%M')} | "
                f"Close={bar_ev['spot_entry']:.1f} | EMA5={bar_ev['ema5']:.1f} | "
                f"EMA15={bar_ev['ema15']:.1f} | RSI5={bar_ev['rsi5']:.1f} | "
                f"VWAP={bar_ev['vwap']:.1f} | RawSignal={raw_lbl} ({status_note})"
            )
            if bar_ev["raw_signal"] in ("CE", "PE"):
                other_bias = _get_other_index_bias(sym, biases)
                fomo_locked = _is_fomo_locked(state, sym, bar_ev["raw_signal"])
                journal_opt_sym, journal_health, journal_cpr = send_journal_card(
                    fyers,
                    bar_ev,
                    state,
                    now_ist,
                    other_index_bias=other_bias,
                    fomo_locked=fomo_locked,
                )
            last_bars[sym] = sym_bar_iso
            state["last_journal_bar"] = sym_bar_iso
            save_bot_state(state)
        else:
            if last_bars.get(sym) == sym_bar_iso:
                continue
            bar_ev = evaluate_bar(ind_df, len(ind_df) - 1)
            raw_lbl = bar_ev["raw_signal"] or "NONE"
            idx_name = cpr_scanner.format_index_name(sym)
            logging.info(
                f"Checked 15m Bar [{idx_name}] {sym_bar_dt.strftime('%H:%M')} | "
                f"Close={bar_ev['spot_entry']:.1f} | EMA5={bar_ev['ema5']:.1f} | "
                f"EMA15={bar_ev['ema15']:.1f} | RSI5={bar_ev['rsi5']:.1f} | RawSignal={raw_lbl}"
            )
            if bar_ev["raw_signal"] in ("CE", "PE"):
                other_bias = _get_other_index_bias(sym, biases)
                fomo_locked = _is_fomo_locked(state, sym, bar_ev["raw_signal"])
                send_spot_alert_card(
                    sym,
                    bar_ev,
                    state,
                    other_index_bias=other_bias,
                    fomo_locked=fomo_locked,
                )
            last_bars[sym] = sym_bar_iso
            save_bot_state(state)

    return journal_opt_sym, journal_health, journal_cpr


# =====================================================================
# 6. ZERO-IMPACT DIAGNOSTIC SIGNAL AUDIT ENGINE (INDEX + OPTION)
# =====================================================================
AUDIT_API_SLEEP_SEC = 0.35


def _track_spot_outcome(
    ind_df: pd.DataFrame, sig_idx: int, ev: dict, today_date, atr: float | None = None
) -> dict:
    """Scans subsequent 15m bars on the same trading date up to 15:15 IST with conservative trailing parity."""
    bar_dt = ev["bar_dt"]
    sig_date = bar_dt.date()
    side = ev["raw_signal"]
    spot_entry = float(ev["spot_entry"])
    sl = float(ev["spot_sl"])
    tp = float(ev["spot_tp"])
    atr_val = float(ev["atr"] if atr is None else atr)
    trail_stage = 0
    best_spot = spot_entry

    same_day_after = ind_df[
        (ind_df.index > sig_idx)
        & (ind_df["dt"].dt.date == sig_date)
        & ((ind_df["dt"].dt.hour < EOD_HOUR) | ((ind_df["dt"].dt.hour == EOD_HOUR) & (ind_df["dt"].dt.minute <= EOD_MINUTE)))
    ]

    if same_day_after.empty:
        return {
            "status": "⏳ PENDING (No subsequent closed bar yet)",
            "high": spot_entry,
            "low": spot_entry,
            "exited": sig_date < today_date,
            "exit_dt": bar_dt if sig_date < today_date else None,
        }

    post_high = float(same_day_after["high"].max())
    post_low = float(same_day_after["low"].min())

    for _, row in same_day_after.iterrows():
        bar_time = row["dt"]
        t_str = bar_time.strftime("%H:%M IST")
        bar_high = float(row["high"])
        bar_low = float(row["low"])

        # Step 1: Test CURRENT sl/tp BEFORE ratcheting on this bar (conservative SL-first ordering)
        if side == "CE":
            if bar_low <= sl:
                lbl = f"🔒 HIT TRAIL SL (S{trail_stage})" if trail_stage > 0 else "🛑 HIT SL"
                return {"status": f"{lbl} at {t_str}", "high": post_high, "low": post_low, "exited": True, "exit_dt": bar_time}
            if bar_high >= tp:
                return {"status": f"🎯 HIT TP at {t_str}", "high": post_high, "low": post_low, "exited": True, "exit_dt": bar_time}
        else:
            if bar_high >= sl:
                lbl = f"🔒 HIT TRAIL SL (S{trail_stage})" if trail_stage > 0 else "🛑 HIT SL"
                return {"status": f"{lbl} at {t_str}", "high": post_high, "low": post_low, "exited": True, "exit_dt": bar_time}
            if bar_low <= tp:
                return {"status": f"🎯 HIT TP at {t_str}", "high": post_high, "low": post_low, "exited": True, "exit_dt": bar_time}

        # Step 2: Trade stayed open; ratchet Profit Locker on favorable bar extreme for subsequent bars
        if TRAIL_SL_ENABLED and atr_val > 0:
            fav_px = bar_high if side == "CE" else bar_low
            sl, trail_stage, best_spot, _ = evaluate_trailing_sl(
                side=side,
                spot_entry=spot_entry,
                current_spot_sl=sl,
                spot_tp=tp,
                atr=atr_val,
                trail_stage=trail_stage,
                best_spot=best_spot,
                favorable_spot_price=fav_px,
            )

    last_bar_dt = same_day_after.iloc[-1]["dt"]
    last_close = float(same_day_after.iloc[-1]["close"])
    if (last_bar_dt.hour == EOD_HOUR and last_bar_dt.minute >= EOD_MINUTE) or (sig_date < today_date):
        return {
            "status": f"🕒 EOD {last_bar_dt.strftime('%H:%M')} Close ({last_close:.1f})",
            "high": post_high,
            "low": post_low,
            "exited": True,
            "exit_dt": last_bar_dt,
        }

    return {
        "status": f"🔵 OPEN @ {last_bar_dt.strftime('%H:%M IST')} ({last_close:.1f})",
        "high": post_high,
        "low": post_low,
        "exited": False,
        "exit_dt": None,
    }


def _select_audit_option_symbol(chain_cache: list[dict] | None, chain_err: str | None, option_type: str, spot_entry: float) -> tuple[str | None, str]:
    """Selects option symbol for audit from cached option chain: prefers Rs 95-185, falls back to [AUDIT-ATM]."""
    if chain_err or chain_cache is None:
        return None, f"Unavailable ({chain_err or 'No option chain'})"

    candidates = [
        item for item in chain_cache
        if item.get("option_type") == option_type and float(item.get("ltp", 0)) > 0
    ]
    if not candidates:
        return None, f"No {option_type} contracts found in Option Chain"

    budget_ok = [
        c for c in candidates
        if MIN_OPTION_PREMIUM <= float(c["ltp"]) <= MAX_OPTION_PREMIUM
    ]
    if budget_ok:
        chosen = min(budget_ok, key=lambda x: abs(float(x["strike_price"]) - spot_entry))
        return chosen["symbol"], "BUDGET-MATCH"

    chosen = min(candidates, key=lambda x: abs(float(x["strike_price"]) - spot_entry))
    return chosen["symbol"], "AUDIT-ATM"


def _fetch_audit_option_history(fyers, opt_symbol: str, date_str: str, hist_cache: dict) -> tuple[pd.DataFrame | None, str | None]:
    """Fetches and caches 15m option bars by (opt_symbol, date_str) with pacing and error logging."""
    cache_key = (opt_symbol, date_str)
    if cache_key in hist_cache:
        return hist_cache[cache_key]

    time.sleep(AUDIT_API_SLEEP_SEC)
    payload = {
        "symbol": opt_symbol,
        "resolution": "15",
        "date_format": "1",
        "range_from": date_str,
        "range_to": date_str,
        "cont_flag": "1",
    }
    try:
        resp = fyers.history(data=payload)
    except Exception as exc:
        logging.warning(f"Option history exception for {opt_symbol} ({date_str}): {exc}")
        result = (None, f"Option history exception for {opt_symbol} on {date_str}: {exc}")
        hist_cache[cache_key] = result
        return result

    if resp.get("s") != "ok" or not resp.get("candles"):
        logging.warning(f"Option history API failed for {opt_symbol} ({date_str}): {resp}")
        result = (None, f"No option history for {opt_symbol} on {date_str} | API={resp}")
        hist_cache[cache_key] = result
        return result

    odf = pd.DataFrame(resp["candles"], columns=["ts", "open", "high", "low", "close", "volume"])
    odf["dt"] = pd.to_datetime(odf["ts"], unit="s", utc=True).dt.tz_convert(IST)
    odf = odf.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    result = (odf, None)
    hist_cache[cache_key] = result
    return result


def _compute_option_outcome(odf: pd.DataFrame, bar_dt, idx_res: dict, live_ltp: float | None) -> dict:
    """Computes option entry, hard SL, bounded peak/low, and exit-bar or live PnL."""
    sig_date = bar_dt.date()
    exact_bar = odf[odf["dt"] == bar_dt]
    if exact_bar.empty:
        return {"error": f"Signal bar {bar_dt.strftime('%Y-%m-%d %H:%M')} missing in option history"}

    opt_entry = float(exact_bar.iloc[0]["close"])
    hard_sl = max(0.05, opt_entry - (MAX_LOSS_RUPEES / ORDER_QTY))

    exit_dt = idx_res.get("exit_dt")
    exited = bool(idx_res.get("exited"))

    if exit_dt is not None:
        bounded_df = odf[(odf["dt"] > bar_dt) & (odf["dt"] <= exit_dt) & (odf["dt"].dt.date == sig_date)]
    else:
        bounded_df = odf[
            (odf["dt"] > bar_dt)
            & (odf["dt"].dt.date == sig_date)
            & ((odf["dt"].dt.hour < EOD_HOUR) | ((odf["dt"].dt.hour == EOD_HOUR) & (odf["dt"].dt.minute <= EOD_MINUTE)))
        ]

    peak = float(bounded_df["high"].max()) if not bounded_df.empty else opt_entry
    low = float(bounded_df["low"].min()) if not bounded_df.empty else opt_entry

    if exited:
        exit_bar = odf[odf["dt"] == exit_dt] if exit_dt is not None else pd.DataFrame()
        if not exit_bar.empty:
            end_px = float(exit_bar.iloc[0]["close"])
            end_label = f"Exit({exit_dt.strftime('%H:%M')})"
        elif not bounded_df.empty:
            end_px = float(bounded_df.iloc[-1]["close"])
            end_label = f"Exit({bounded_df.iloc[-1]['dt'].strftime('%H:%M')})"
        else:
            end_px = opt_entry
            end_label = f"Exit({bar_dt.strftime('%H:%M')})"
    else:
        fallback_px = float(bounded_df.iloc[-1]["close"]) if not bounded_df.empty else opt_entry
        end_px = live_ltp if (live_ltp is not None and live_ltp > 0) else fallback_px
        end_label = "Current LTP"

    return {
        "opt_entry": opt_entry,
        "hard_sl": hard_sl,
        "peak": peak,
        "low": low,
        "peak_pnl": (peak - opt_entry) * ORDER_QTY,
        "end_label": end_label,
        "end_px": end_px,
        "end_pnl": (end_px - opt_entry) * ORDER_QTY,
    }


def audit_recent_signals(fyers, days: int = 1, send_tg: bool = False) -> list[str]:
    """
    Read-only Signal Audit Engine.
    Scans completed 15m NIFTY candles from the last `days` trading day(s), falling back
    to the most recent signal in the last 5 trading days if zero occurred in window.
    Caches optionchain() and option history() calls and batches live quotes() to avoid -360 rate limits.
    """
    days = max(1, int(days))
    lookback_cal_days = max(14, days * 3 + 10)
    raw_df = fetch_completed_15m_candles(fyers, SPOT_SYMBOL, lookback_days=lookback_cal_days)
    if len(raw_df) < 35:
        logging.warning("Audit skipped: fewer than 35 completed 15m candles available.")
        return []

    ind_df = prepare_indicators(raw_df)
    unique_dates = sorted(ind_df["dt"].dt.date.unique())
    target_dates = set(unique_dates[-days:]) if unique_dates else set()
    today_date = datetime.now(IST).date()

    signals_found = []
    for idx in range(34, len(ind_df)):
        bar_date = ind_df.iloc[idx]["dt"].date()
        if bar_date not in target_dates:
            continue
        ev = evaluate_bar(ind_df, idx)
        if ev["raw_signal"] in ("CE", "PE"):
            signals_found.append((idx, ev, False))

    fallback_used = False
    if not signals_found and unique_dates:
        fallback_dates = set(unique_dates[-5:])
        for idx in range(len(ind_df) - 1, 33, -1):
            bar_date = ind_df.iloc[idx]["dt"].date()
            if bar_date not in fallback_dates:
                continue
            ev = evaluate_bar(ind_df, idx)
            if ev["raw_signal"] in ("CE", "PE"):
                signals_found.append((idx, ev, True))
                fallback_used = True
                break

    header_date = today_date.strftime("%Y-%m-%d")
    lines = [f"================ RECENT SIGNAL AUDIT ({header_date} | Last {days}d) ================"]
    if not signals_found:
        lines.append("No CE/PE signals detected in the last 5 trading days.")
        lines.append("=========================================================================")
        for ln in lines:
            logging.info(ln)
        return lines

    if fallback_used:
        lines.append(f"No signals in last {days} trading day(s); showing most recent signal in last 5 trading days:")

    # 1. Fetch option chain ONCE for the entire audit run
    time.sleep(AUDIT_API_SLEEP_SEC)
    chain_cache = None
    chain_err = None
    try:
        chain_cache = _fetch_full_option_chain(fyers)
    except Exception as exc:
        chain_err = str(exc)
        logging.warning(f"Audit optionchain lookup failed: {exc}")

    # 2. First pass: compute Index outcomes, resolve option symbols, fetch cached option histories
    opt_hist_cache: dict = {}
    records = []
    open_today_symbols = set()

    for sig_idx, ev, _ in signals_found:
        side = ev["raw_signal"]
        bar_dt = ev["bar_dt"]
        idx_res = _track_spot_outcome(ind_df, sig_idx, ev, today_date, atr=ev["atr"])
        opt_symbol, tag = _select_audit_option_symbol(chain_cache, chain_err, side, ev["spot_entry"])

        odf = None
        hist_err = None
        if opt_symbol:
            odf, hist_err = _fetch_audit_option_history(fyers, opt_symbol, bar_dt.strftime("%Y-%m-%d"), opt_hist_cache)
            if odf is not None and (not idx_res["exited"]) and (bar_dt.date() == today_date):
                open_today_symbols.add(opt_symbol)

        records.append((ev, idx_res, opt_symbol, tag, odf, hist_err))

    # 3. Single batched quotes() call only for open intraday signals on today's date
    live_quotes: dict = {}
    if open_today_symbols:
        time.sleep(AUDIT_API_SLEEP_SEC)
        try:
            live_quotes = get_live_ltps(fyers, sorted(open_today_symbols))
        except Exception as exc:
            logging.warning(f"Audit batched quotes failed: {exc}")

    # 4. Format report lines
    for num, (ev, idx_res, opt_symbol, tag, odf, hist_err) in enumerate(records, start=1):
        side = ev["raw_signal"]
        bar_dt = ev["bar_dt"]
        status_txt = "✅ IN-SLOT (Test-B)" if ev["in_time_slot"] else f"⏸️ {ev['slot_reason']}"
        sl_diff = ev["spot_sl"] - ev["spot_entry"]
        tp_diff = ev["spot_tp"] - ev["spot_entry"]

        lines.append(f"[{num}] {bar_dt.strftime('%Y-%m-%d %H:%M IST')} | SIDE: {side} | STATUS: {status_txt}")
        lines.append(
            f"INDEX SETUP  : Entry={ev['spot_entry']:.1f} | SL={ev['spot_sl']:.1f} ({sl_diff:+.1f}pt) | "
            f"TP={ev['spot_tp']:.1f} ({tp_diff:+.1f}pt) | ATR={ev['atr']:.1f} | RSI5={ev['rsi5']:.1f}"
        )
        lines.append(
            f"INDEX RESULT : {idx_res['status']} (High: {idx_res['high']:.1f}, Low: {idx_res['low']:.1f})"
        )

        if not opt_symbol:
            lines.append(f"OPTION SETUP : {tag}")
        else:
            tag_lbl = " [AUDIT-ATM]" if tag == "AUDIT-ATM" else ""
            if hist_err or odf is None:
                lines.append(f"OPTION SETUP : {opt_symbol}{tag_lbl} | {hist_err}")
            else:
                opt_res = _compute_option_outcome(odf, bar_dt, idx_res, live_quotes.get(opt_symbol))
                if "error" in opt_res:
                    lines.append(f"OPTION SETUP : {opt_symbol}{tag_lbl} | {opt_res['error']}")
                else:
                    lines.append(
                        f"OPTION SETUP : {opt_symbol}{tag_lbl} | BarClose Entry=₹{opt_res['opt_entry']:.2f} | "
                        f"HardCap SL(-₹2k)=₹{opt_res['hard_sl']:.2f}"
                    )
                    lines.append(
                        f"OPTION RESULT: Peak=₹{opt_res['peak']:.2f} (₹{opt_res['peak_pnl']:+,.0f}) | "
                        f"Low=₹{opt_res['low']:.2f} | {opt_res['end_label']}=₹{opt_res['end_px']:.2f} "
                        f"(₹{opt_res['end_pnl']:+,.0f} on {ORDER_QTY} Qty)"
                    )

    lines.append("=========================================================================")
    for ln in lines:
        logging.info(ln)

    if send_tg:
        tg_body = "\n".join(lines)
        if len(tg_body) > 3800:
            tg_body = tg_body[:3800] + "\n... (truncated)"
        send_telegram(f"🔎 <b>Signal Audit</b>\n<pre>{html.escape(tg_body)}</pre>")

    return lines


# =====================================================================
# 7. ORDER EXECUTION, ORDERBOOK VERIFICATION & SAFE EXIT RETRY
# =====================================================================
_QUOTE_WARN_LAST: dict[str, float] = {}


def _warn_quote_throttled(sym_key: str, message: str, cooldown_sec: float = 60.0):
    now_ts = time.monotonic()
    if now_ts - _QUOTE_WARN_LAST.get(sym_key, 0.0) >= cooldown_sec:
        _QUOTE_WARN_LAST[sym_key] = now_ts
        logging.warning(message)


def get_live_ltps(fyers, symbols: list) -> dict:
    """
    Safe FYERS quotes() LTP extractor:
    Validates top-level s == 'ok' and per-symbol s == 'ok', dict v, and finite lp > 0.
    Does NOT reject valid index quotes based on `tt` (FYERS `tt` can be a midnight date epoch).
    """
    resp = fyers.quotes(data={"symbols": ",".join(symbols)})
    if not isinstance(resp, dict) or resp.get("s") != "ok":
        raise RuntimeError(f"Quotes API error: {resp}")

    out: dict[str, float] = {}
    items = resp.get("d")
    if not isinstance(items, list):
        _warn_quote_throttled("__d_invalid__", f"Quotes response 'd' is not a list: {resp}")
        return out

    for item in items:
        if not isinstance(item, dict):
            _warn_quote_throttled("__item_type__", f"Skipping non-dict quote item: {item!r}")
            continue
        sym_name = item.get("n")
        if not sym_name or item.get("s") != "ok":
            _warn_quote_throttled(str(sym_name or "__item_err__"), f"Skipping errored quote item: {item}")
            continue
        v_obj = item.get("v")
        if not isinstance(v_obj, dict):
            _warn_quote_throttled(str(sym_name), f"Skipping quote with missing 'v' dict for {sym_name}: {item}")
            continue
        lp = _safe_float(v_obj.get("lp"))
        if lp is None or lp <= 0:
            _warn_quote_throttled(str(sym_name), f"Skipping invalid lp ({v_obj.get('lp')!r}) for {sym_name}")
            continue
        out[str(sym_name)] = lp
    return out


def _find_order_in_book(fyers, order_id: str) -> dict | None:
    try:
        ob = fyers.orderbook()
        if ob.get("s") == "ok":
            for ord_item in ob.get("orderBook", []):
                if str(ord_item.get("id")) == str(order_id):
                    return ord_item
    except Exception as exc:
        logging.warning(f"Orderbook query error for {order_id}: {exc}")
    return None


def _poll_order_fill(fyers, order_id: str, timeout_sec: float = ORDER_FILL_TIMEOUT_SEC) -> tuple[str, float | None, str]:
    """
    Polls FYERS orderbook() for order_id fill.
    Returns (state, fill_price, detail):
      state in {"FILLED", "REJECTED", "PENDING"}
    """
    deadline = time.time() + timeout_sec
    last_order = None
    while time.time() <= deadline:
        ord_item = _find_order_in_book(fyers, order_id)
        if ord_item:
            last_order = ord_item
            status = ord_item.get("status")
            if status == 2:  # Traded / Filled
                traded_px = float(ord_item.get("tradedPrice") or ord_item.get("limitPrice") or 0.0)
                return "FILLED", traded_px if traded_px > 0 else None, "Filled"
            if status in (1, 5):  # 1=Cancelled, 5=Rejected
                return "REJECTED", None, str(ord_item.get("message", f"Status {status}"))
        time.sleep(1.0)

    detail = str(last_order.get("message", "Timeout")) if last_order else "Not found in orderbook"
    return "PENDING", None, detail


def _cancel_and_recheck(fyers, order_id: str) -> tuple[bool, float | None]:
    """Cancels an unfilled limit order and re-checks orderbook in case it filled right before cancel."""
    try:
        cancel_resp = fyers.cancel_order(data={"id": order_id})
        logging.info(f"Cancel order {order_id} -> {cancel_resp}")
    except Exception as exc:
        logging.warning(f"Cancel exception for {order_id}: {exc}")

    time.sleep(0.5)
    ord_item = _find_order_in_book(fyers, order_id)
    if ord_item and ord_item.get("status") == 2:
        traded_px = float(ord_item.get("tradedPrice") or ord_item.get("limitPrice") or 0.0)
        return True, traded_px if traded_px > 0 else None
    return False, None


def _sanitize_order_tag(tag: str, fallback: str = "CleanCore") -> str:
    """Enforces FYERS API v3 orderTag constraint: strictly [A-Za-z0-9]{1,30}, never 'Untagged'."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(tag or ""))[:30]
    if not cleaned or cleaned.lower() == "untagged":
        fb_clean = re.sub(r"[^A-Za-z0-9]", "", str(fallback or "CleanCore"))[:30]
        cleaned = fb_clean if (fb_clean and fb_clean.lower() != "untagged") else "CleanCore"
    return cleaned


def execute_verified_entry(fyers, symbol: str, qty: int, ref_ltp: float, tag: str) -> tuple[bool, float | None]:
    """Places Limit BUY (LTP + 2.5) and verifies fill via orderbook up to 6s."""
    safe_tag = _sanitize_order_tag(tag, fallback="CleanCoreEntry")
    limit_price = round(ref_ltp + LIMIT_BUFFER_PTS, 1)
    if not LIVE_MODE:
        logging.info(f"[PAPER ENTRY] BUY {qty} {symbol} @ ₹{ref_ltp:.2f} (LimitRef: ₹{limit_price:.2f}) [{safe_tag}]")
        return True, ref_ltp

    payload = {
        "symbol": symbol,
        "qty": qty,
        "type": 1,
        "side": 1,
        "productType": "INTRADAY",
        "limitPrice": limit_price,
        "stopPrice": 0,
        "validity": "DAY",
        "disclosedQty": 0,
        "offlineOrder": False,
        "orderTag": safe_tag,
    }
    resp = fyers.place_order(data=payload)
    logging.info(f"[LIVE ENTRY ORDER] BUY {symbol} -> {resp}")
    if resp.get("s") != "ok" or not resp.get("id"):
        send_telegram(f"⚠️ <b>ENTRY ORDER REJECTED</b>\n{html.escape(str(symbol))}\n{html.escape(str(resp))}")
        return False, None

    order_id = str(resp["id"])
    state, fill_px, detail = _poll_order_fill(fyers, order_id)
    if state == "FILLED":
        return True, fill_px or ref_ltp

    if state == "PENDING":
        was_filled, late_px = _cancel_and_recheck(fyers, order_id)
        if was_filled:
            return True, late_px or ref_ltp
        msg = f"⚠️ <b>ENTRY UNFILLED (CANCELLED)</b>\n{symbol} @ Limit ₹{limit_price:.2f} ({detail})"
        logging.warning(msg)
        send_telegram(msg)
        return False, None

    msg = f"⚠️ <b>ENTRY REJECTED/CANCELLED</b>\n{symbol}: {detail}"
    logging.warning(msg)
    send_telegram(msg)
    return False, None


def execute_safe_exit(fyers, symbol: str, qty: int, ref_ltp: float, tag: str) -> tuple[bool, float | None]:
    """
    Tries Limit SELL (LTP - 2.5); if rejected or unfilled after 6s, immediately falls back
    to Market SELL (type=2). Never drops position tracking unless exit is confirmed filled.
    """
    safe_tag = _sanitize_order_tag(tag, fallback="CleanCoreExit")
    limit_price = round(max(0.05, ref_ltp - LIMIT_BUFFER_PTS), 1)
    if not LIVE_MODE:
        logging.info(f"[PAPER EXIT] SELL {qty} {symbol} @ ₹{ref_ltp:.2f} (LimitRef: ₹{limit_price:.2f}) [{safe_tag}]")
        return True, ref_ltp

    # 1. Protected Limit Sell
    limit_payload = {
        "symbol": symbol,
        "qty": qty,
        "type": 1,
        "side": -1,
        "productType": "INTRADAY",
        "limitPrice": limit_price,
        "stopPrice": 0,
        "validity": "DAY",
        "disclosedQty": 0,
        "offlineOrder": False,
        "orderTag": safe_tag,
    }
    resp = fyers.place_order(data=limit_payload)
    logging.info(f"[LIVE EXIT LIMIT] SELL {symbol} -> {resp}")

    if resp.get("s") == "ok" and resp.get("id"):
        order_id = str(resp["id"])
        state, fill_px, detail = _poll_order_fill(fyers, order_id)
        if state == "FILLED":
            return True, fill_px or ref_ltp
        if state == "PENDING":
            was_filled, late_px = _cancel_and_recheck(fyers, order_id)
            if was_filled:
                return True, late_px or ref_ltp
        logging.warning(f"Limit exit not filled ({state}: {detail}); escalating to MARKET SELL.")
    else:
        logging.warning(f"Limit exit placement failed ({resp}); escalating to MARKET SELL.")

    # 2. Immediate Market Sell Fallback (type=2; never uses option SL-M)
    mkt_payload = {
        "symbol": symbol,
        "qty": qty,
        "type": 2,
        "side": -1,
        "productType": "INTRADAY",
        "limitPrice": 0,
        "stopPrice": 0,
        "validity": "DAY",
        "disclosedQty": 0,
        "offlineOrder": False,
        "orderTag": _sanitize_order_tag("CleanCoreMktExit", fallback="CleanCoreExit"),
    }
    mkt_resp = fyers.place_order(data=mkt_payload)
    logging.info(f"[LIVE EXIT MARKET] SELL {symbol} -> {mkt_resp}")

    if mkt_resp.get("s") == "ok" and mkt_resp.get("id"):
        mkt_id = str(mkt_resp["id"])
        state, fill_px, detail = _poll_order_fill(fyers, mkt_id)
        if state == "FILLED":
            return True, fill_px or ref_ltp
        logging.critical(f"Market exit order {mkt_id} not confirmed filled ({state}: {detail})!")

    send_telegram(
        f"🚨 <b>CRITICAL: EXIT FAILED FOR {html.escape(str(symbol))}</b>\n"
        f"Limit & Market fallback unconfirmed. Keeping position tracked & retrying in 10s!\n"
        f"Resp: {html.escape(str(mkt_resp))}"
    )
    return False, None


# =====================================================================
# 8. MAIN REAL-TIME EXECUTION & RISK MONITOR LOOP
# =====================================================================
def run_bot():
    token_mgr = TokenManager()
    now = datetime.now(IST)
    current_day_str = now.strftime("%Y-%m-%d")
    state = load_bot_state(current_day_str)
    audited_token = None
    last_polled_bar_slot = None
    holiday_logged_date = None

    logging.info(
        f"Clean Core v3.3 Booted | Mode={'LIVE' if LIVE_MODE else 'PAPER'} | "
        f"ProfitLocker={'ON' if TRAIL_SL_ENABLED else 'OFF'} | "
        f"HealthGate={'OFF' if not HEALTH_GATE_ENABLED else ('BLOCK' if HEALTH_GATE_BLOCK else 'SHADOW')} | "
        f"CPRGate={'OFF' if not CPR_SCANNER_ENABLED else ('BLOCK' if CPR_GATE_BLOCK else 'SHADOW')} | "
        f"Poll={MONITOR_POLL_SEC:.0f}s | "
        f"JournalBroadcast={'ON' if BROADCAST_ALL_SIGNALS else 'OFF'} | "
        f"StateDate={state['date']} | ActiveTrade={bool(state['active_trade'])} | DailyLocked={state['daily_locked']}"
    )

    while True:
        try:
            now = datetime.now(IST)
            today_str = now.strftime("%Y-%m-%d")

            if today_str != state["date"]:
                state = _default_bot_state(today_str)
                last_polled_bar_slot = None
                save_bot_state(state)
                logging.info(f"New trading day detected: {today_str}")

            if is_market_holiday(now):
                if holiday_logged_date != today_str:
                    holiday_logged_date = today_str
                    logging.info(f"Exchange holiday ({today_str}) — skipping CPR, Weather, and live 15m polling.")
                time.sleep(30)
                continue

            fyers = token_mgr.ensure_valid_fyers_client(now)
            if fyers is None:
                time.sleep(15)
                continue

            # Auto-run read-only signal audit once after connecting for the day
            if token_mgr.loaded_token != audited_token:
                audited_token = token_mgr.loaded_token
                try:
                    audit_recent_signals(fyers, days=1, send_tg=False)
                except Exception as audit_err:
                    logging.warning(f"Startup signal audit failed (non-fatal): {audit_err}")

            # Pre-market 09:10 IST CPR Blueprint (once/day Mon-Fri inside [09:10, 15:29 IST])
            maybe_send_cpr_blueprint(fyers, state, now)

            # Read-only 10:55 AM Option Chain Weather Card (once/day Mon-Fri inside [10:55, 15:29 IST])
            maybe_send_weather_card(fyers, state, now)

            # Sleep outside market hours unless an active trade still needs monitoring
            if state["active_trade"] is None and (
                now.weekday() > 4 or now.hour < 9 or (now.hour == 15 and now.minute > 20) or now.hour > 15
            ):
                time.sleep(30)
                continue

            # ---------------------------------------------------------
            # A. Active Trade Risk Monitor (Every MONITOR_POLL_SEC)
            # ---------------------------------------------------------
            active_trade = state["active_trade"]
            if active_trade is not None:
                ltps = get_live_ltps(fyers, [SPOT_SYMBOL, active_trade["opt_symbol"]])
                if SPOT_SYMBOL not in ltps or active_trade["opt_symbol"] not in ltps:
                    _warn_quote_throttled(
                        "__missing_active_ltp__",
                        f"Incomplete quotes for monitor loop; got keys={sorted(ltps.keys())}, retrying after {MONITOR_POLL_SEC:.0f}s",
                    )
                    time.sleep(MONITOR_POLL_SEC)
                    continue
                spot_ltp = ltps[SPOT_SYMBOL]
                opt_ltp = ltps[active_trade["opt_symbol"]]
                unrealized_pnl = (opt_ltp - active_trade["opt_entry"]) * ORDER_QTY

                side = active_trade["side"]
                trail_stage = int(active_trade.get("trail_stage", 0) or 0)
                exit_reason = None
                if side == "CE":
                    if spot_ltp <= active_trade["spot_sl"]:
                        exit_reason = f"CE TRAIL SL (S{trail_stage}) 🔒" if trail_stage > 0 else "CE HARD SL 🛑"
                    elif spot_ltp >= active_trade["spot_tp"]:
                        exit_reason = "CE TARGET 🎯"
                else:
                    if spot_ltp >= active_trade["spot_sl"]:
                        exit_reason = f"PE TRAIL SL (S{trail_stage}) 🔒" if trail_stage > 0 else "PE HARD SL 🛑"
                    elif spot_ltp <= active_trade["spot_tp"]:
                        exit_reason = "PE TARGET 🎯"

                if unrealized_pnl <= -MAX_LOSS_RUPEES:
                    exit_reason = f"HARD CAP -₹{MAX_LOSS_RUPEES:.0f} 🚨"
                elif (now.hour > EOD_HOUR) or (now.hour == EOD_HOUR and now.minute >= EOD_MINUTE):
                    exit_reason = "3:15 PM EOD 🕒"

                if exit_reason is None and TRAIL_SL_ENABLED:
                    spot_entry = active_trade.get("spot_entry")
                    atr_val = active_trade.get("atr")
                    if spot_entry is not None and atr_val is not None and float(atr_val) > 0:
                        old_sl = float(active_trade["spot_sl"])
                        best_spot = active_trade.get("best_spot", spot_entry)
                        new_sl, new_stage, new_best_spot, stage_changed = evaluate_trailing_sl(
                            side=side,
                            spot_entry=float(spot_entry),
                            current_spot_sl=old_sl,
                            spot_tp=float(active_trade["spot_tp"]),
                            atr=float(atr_val),
                            trail_stage=trail_stage,
                            best_spot=float(best_spot),
                            favorable_spot_price=float(spot_ltp),
                        )
                        if stage_changed or (new_sl != old_sl):
                            active_trade["spot_sl"] = new_sl
                            active_trade["trail_stage"] = new_stage
                            active_trade["best_spot"] = new_best_spot
                            save_bot_state(state)
                            if stage_changed:
                                init_sl = float(active_trade.get("initial_spot_sl", old_sl))
                                spot_tp_val = float(active_trade["spot_tp"])
                                trail_plain = (
                                    f"🔒 PROFIT LOCKED (STAGE {new_stage}) | {side} | "
                                    f"Spot: {spot_ltp:.1f} | New Spot SL: {new_sl:.1f} "
                                    f"(Initial: {init_sl:.1f}) | TP: {spot_tp_val:.1f}"
                                )
                                logging.info(trail_plain)
                                send_telegram(
                                    f"🔒 <b>PROFIT LOCKED (STAGE {new_stage})</b> | {side} | "
                                    f"Spot: {spot_ltp:.1f} | New Spot SL: {new_sl:.1f} "
                                    f"(Initial: {init_sl:.1f}) | TP: {spot_tp_val:.1f}"
                                )

                if exit_reason:
                    exited, exit_px = execute_safe_exit(
                        fyers, active_trade["opt_symbol"], ORDER_QTY, opt_ltp, "CleanCoreExit"
                    )
                    if not exited:
                        time.sleep(10)
                        continue

                    final_exit_px = exit_px if exit_px is not None else opt_ltp
                    realized_pnl = (final_exit_px - active_trade["opt_entry"]) * ORDER_QTY
                    net_est = realized_pnl - 70.0
                    msg = (
                        f"🏁 <b>EXIT: {exit_reason}</b>\n"
                        f"Contract: <code>{active_trade['opt_symbol']}</code>\n"
                        f"Opt: ₹{active_trade['opt_entry']:.2f} → ₹{final_exit_px:.2f}\n"
                        f"Gross PnL: ₹{realized_pnl:+.0f} | Est Net: ₹{net_est:+.0f}"
                    )
                    logging.info(msg.replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", ""))
                    send_telegram(msg)

                    append_health_journal_csv(
                        event="TRADE_EXIT",
                        side=active_trade["side"],
                        opt_symbol=active_trade["opt_symbol"],
                        opt_entry=active_trade["opt_entry"],
                        oc_health=active_trade.get("oc_health", "UNKNOWN"),
                        greek_health=active_trade.get("greek_health", "UNKNOWN"),
                        health_reasons=active_trade.get("health_reasons", []),
                        metrics=active_trade.get("health_metrics", {}),
                        exit_reason=exit_reason,
                        gross_pnl_rs=realized_pnl,
                        cpr_status=active_trade.get("cpr_status", ""),
                        cpr_width_label=active_trade.get("cpr_width_label", ""),
                        cpr_relation=active_trade.get("cpr_relation", ""),
                        cpr_obstacle_pts=active_trade.get("cpr_obstacle_pts"),
                    )

                    if "SL" in exit_reason or "CAP" in exit_reason:
                        state["daily_locked"] = True
                        send_telegram("🔒 <b>Daily Kill-Switch Triggered:</b> No more trades today.")

                    state["active_trade"] = None
                    save_bot_state(state)

            # ---------------------------------------------------------
            # B. Decoupled 15m Bar Scanner (Journal Mode + Test-B Execution)
            # ---------------------------------------------------------
            in_journal_window = (
                BROADCAST_ALL_SIGNALS
                and (now.weekday() <= 4)
                and ((now.hour == 9 and now.minute >= 15) or (10 <= now.hour <= 14) or (now.hour == 15 and now.minute <= 5))
            )
            in_exec_window = (
                (state["active_trade"] is None)
                and (not state["daily_locked"])
                and (now.weekday() in ALLOWED_WEEKDAYS)
                and (11 <= now.hour <= 13)
            )

            bar_ready_after_close = (now.minute % 15 != 0) or (now.second >= 3)
            slot_key = f"{today_str}-{(now.hour * 60 + now.minute) // 15}"

            if (in_journal_window or in_exec_window) and bar_ready_after_close and (last_polled_bar_slot != slot_key):
                last_polled_bar_slot = slot_key
                df = fetch_completed_15m_candles(fyers)
                if not df.empty:
                    latest_bar_dt = df.iloc[-1]["dt"]
                    latest_bar_iso = latest_bar_dt.isoformat()

                    if latest_bar_dt.date() == now.date():
                        last_bars = state.setdefault("last_alert_bar_by_symbol", {})
                        need_journal = in_journal_window and (
                            (SPOT_SYMBOL in ALERT_SCAN_SYMBOLS and state.get("last_journal_bar") != latest_bar_iso)
                            or any(last_bars.get(sym) != latest_bar_iso for sym in ALERT_SCAN_SYMBOLS)
                        )
                        need_exec = in_exec_window and (state.get("last_checked_bar") != latest_bar_iso)

                        if need_journal or need_exec:
                            journal_opt_sym, journal_health, journal_cpr = None, None, None
                            if need_journal:
                                journal_opt_sym, journal_health, journal_cpr = process_dual_index_alerts(
                                    fyers, df, state, now
                                )

                            if need_exec:
                                signal, bar_ev = evaluate_signal(df)
                                if not (need_journal and SPOT_SYMBOL in ALERT_SCAN_SYMBOLS):
                                    if bar_ev:
                                        raw_lbl = bar_ev["raw_signal"] or "NONE"
                                        status_note = bar_ev["slot_reason"] if bar_ev["raw_signal"] else f"Failed={bar_ev['failed_checks']}"
                                        logging.info(
                                            f"Checked 15m Bar {latest_bar_dt.strftime('%H:%M')} | "
                                            f"Close={bar_ev['spot_entry']:.1f} | EMA5={bar_ev['ema5']:.1f} | "
                                            f"EMA15={bar_ev['ema15']:.1f} | RSI5={bar_ev['rsi5']:.1f} | "
                                            f"VWAP={bar_ev['vwap']:.1f} | RawSignal={raw_lbl} ({status_note})"
                                        )
                                    else:
                                        logging.info(f"Checked 15m Bar {latest_bar_dt.strftime('%H:%M')} | Signal: NONE (Warmup)")
                                state["last_checked_bar"] = latest_bar_iso
                                save_bot_state(state)

                                if signal:
                                    opt_symbol, opt_ltp, expiry_epoch = _select_option_contract_with_expiry(
                                        fyers, signal["side"], signal["spot_entry"]
                                    )
                                    if opt_symbol and opt_ltp is not None:
                                        oc_health, greek_health, h_reasons, h_metrics = "SKIPPED", "SKIPPED", [], {}
                                        cpr_status, cpr_width_label, cpr_relation, cpr_obstacle_pts = "", "", "", None
                                        blocked_by_gate = False
                                        if HEALTH_GATE_ENABLED:
                                            if journal_health is not None and journal_opt_sym == opt_symbol:
                                                oc_health, greek_health, h_reasons, h_metrics = journal_health
                                            else:
                                                oc_health, greek_health, h_reasons, h_metrics = evaluate_buyer_health(
                                                    fyers, opt_symbol, signal["side"], signal["spot_entry"], signal["atr"], expiry_epoch
                                                )
                                                logging.info(
                                                    f"[BuyerHealth] {opt_symbol} | OC={oc_health} | Greeks={greek_health} | Reasons={h_reasons}"
                                                )
                                            if HEALTH_GATE_BLOCK and (oc_health == "UNHEALTHY" or greek_health == "UNHEALTHY"):
                                                blocked_by_gate = True
                                                logging.warning(
                                                    f"Trade BLOCKED by Buyer Health Gate: {opt_symbol} | {h_reasons}"
                                                )
                                                send_telegram(
                                                    f"⛔ <b>Trade Blocked (Buyer Health Gate)</b>\n"
                                                    f"<code>{html.escape(str(opt_symbol))}</code>\n"
                                                    f"OC: {html.escape(str(oc_health))} | Greeks: {html.escape(str(greek_health))}\n"
                                                    f"Reason(s): {html.escape('; '.join(str(r) for r in h_reasons))}"
                                                )

                                        nifty_bp = (state.get("cpr_blueprints") or {}).get(SPOT_SYMBOL)
                                        if CPR_SCANNER_ENABLED and nifty_bp:
                                            if journal_cpr is not None:
                                                cpr_status, cpr_reasons, cpr_metrics = journal_cpr
                                            else:
                                                cpr_status, cpr_reasons, cpr_metrics = cpr_scanner.evaluate_cpr_context(
                                                    signal["spot_entry"], signal["side"], signal["atr"], nifty_bp, min_obstacle_atr=CPR_MIN_OBSTACLE_ATR
                                                )
                                                logging.info(
                                                    f"[CPRGate] {SPOT_SYMBOL} {signal['side']} | Status={cpr_status} | Reasons={cpr_reasons}"
                                                )
                                            cpr_width_label = str(cpr_metrics.get("width_label", ""))
                                            cpr_relation = str(cpr_metrics.get("relation", ""))
                                            cpr_obstacle_pts = cpr_metrics.get("nearest_obstacle_pts")
                                            if (not blocked_by_gate) and CPR_GATE_BLOCK and cpr_status == "RED (INSIDE_CPR)":
                                                blocked_by_gate = True
                                                logging.warning(
                                                    f"Trade BLOCKED by CPR Gate: {opt_symbol} | {cpr_status} | {cpr_reasons}"
                                                )
                                                send_telegram(
                                                    f"⛔ <b>Trade Blocked (CPR Gate)</b>\n"
                                                    f"<code>{html.escape(str(opt_symbol))}</code>\n"
                                                    f"Status: {html.escape(str(cpr_status))}\n"
                                                    f"Reason(s): {html.escape('; '.join(str(r) for r in cpr_reasons))}"
                                                )

                                        if not blocked_by_gate:
                                            filled, entry_px = execute_verified_entry(
                                                fyers, opt_symbol, ORDER_QTY, opt_ltp, f"CleanCoreEntry{signal['side']}"
                                            )
                                            if filled and entry_px is not None:
                                                state["active_trade"] = {
                                                    "side": signal["side"],
                                                    "opt_symbol": opt_symbol,
                                                    "opt_entry": float(entry_px),
                                                    "spot_entry": float(signal["spot_entry"]),
                                                    "initial_spot_sl": float(signal["spot_sl"]),
                                                    "spot_sl": float(signal["spot_sl"]),
                                                    "spot_tp": float(signal["spot_tp"]),
                                                    "atr": float(signal["atr"]),
                                                    "best_spot": float(signal["spot_entry"]),
                                                    "trail_stage": 0,
                                                    "oc_health": oc_health,
                                                    "greek_health": greek_health,
                                                    "health_reasons": h_reasons,
                                                    "health_metrics": _json_safe_metrics(h_metrics),
                                                    "cpr_status": cpr_status,
                                                    "cpr_width_label": cpr_width_label,
                                                    "cpr_relation": cpr_relation,
                                                    "cpr_obstacle_pts": cpr_obstacle_pts,
                                                }
                                                save_bot_state(state)
                                                msg = (
                                                    f"🚀 <b>BUY {signal['side']} EXECUTED ({'LIVE' if LIVE_MODE else 'PAPER'})</b>\n"
                                                    f"Contract: <code>{opt_symbol}</code> ({ORDER_QTY} Qty)\n"
                                                    f"Option Entry: ₹{entry_px:.2f}\n"
                                                    f"Spot Entry: {signal['spot_entry']:.1f} | ATR: {signal['atr']:.1f}\n"
                                                    f"Spot SL: {signal['spot_sl']:.1f} | Spot TP: {signal['spot_tp']:.1f}\n"
                                                    f"Buyer Health: OC={oc_health} | Greeks={greek_health}"
                                                    + (f"\nCPR: {cpr_status}" if cpr_status else "")
                                                )
                                                send_telegram(msg)

            time.sleep(MONITOR_POLL_SEC if state["active_trade"] is not None else 1)

        except KeyboardInterrupt:
            logging.info("Bot stopped manually by user.")
            break
        except Exception as err:
            if is_daily_limit_error(err):
                today_err_str = datetime.now(IST).strftime("%Y-%m-%d")
                logging.error(f"FYERS daily API quota reached; sleeping {DAILY_QUOTA_BACKOFF_SEC}s: {err}")
                if state.get("daily_quota_alert_date") != today_err_str:
                    state["daily_quota_alert_date"] = today_err_str
                    save_bot_state(state)
                    send_telegram(
                        f"⛔ <b>FYERS Daily API Quota Reached ({today_err_str})</b>\n"
                        f"Pausing polls for {DAILY_QUOTA_BACKOFF_SEC // 60} min to stop alert spam.\n"
                        f"Limit resets next trading day. Monitor poll interval is {MONITOR_POLL_SEC:.0f}s."
                    )
                time.sleep(DAILY_QUOTA_BACKOFF_SEC)
            elif is_rate_limit_error(err):
                logging.warning(f"FYERS per-second rate limit hit; backing off 5s: {err}")
                time.sleep(5)
            else:
                logging.exception(f"Loop error: {err}")
                if is_auth_error(err):
                    token_mgr.invalidate()
                send_telegram(f"⚠️ <b>Bot Error:</b> {html.escape(str(err))}")
                time.sleep(10)


def run_cli_audit(days: int, send_tg: bool) -> int:
    token_mgr = TokenManager()
    now = datetime.now(IST)
    fyers = token_mgr.ensure_valid_fyers_client(now, notify_telegram=False)
    if fyers is None:
        logging.error(f"Cannot run audit: no valid FYERS token for {now.strftime('%Y-%m-%d')} in {TOKEN_PATH}.")
        return 1
    audit_recent_signals(fyers, days=days, send_tg=send_tg)
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Clean Core v3.2 (Test B) FYERS Bot & Signal Audit")
    parser.add_argument("--audit", action="store_true", help="Run read-only Index+Option signal audit and exit")
    parser.add_argument("--days", type=int, default=1, help="Number of recent trading days to scan in --audit mode")
    parser.add_argument("--telegram", action="store_true", help="Also send the --audit report to Telegram")
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = parse_args()
    if args.audit:
        sys.exit(run_cli_audit(days=args.days, send_tg=args.telegram))
    run_bot()
