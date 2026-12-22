"""
Clean Core Historical Data Downloader & Comparative Backtest Lab
Zero-lookahead FYERS 5m / 15m Downloader + Benchmarking Engine for NIFTY 50 & SENSEX.
Strictly reuses indicator, signal, and Profit-Locker logic from clean_core_fyers_v3.py
to guarantee 100% parity with the live BLR1 trading bot without touching live files.
"""

import argparse
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def _load_dotenv_defaults(env_path: str):
    """Populate unset env vars from local .env without printing or overriding Docker env."""
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except Exception:
        pass


_load_dotenv_defaults(os.path.join(REPO_ROOT, ".env"))

import clean_core_fyers_v3 as bot  # noqa: E402
import cpr_scanner  # noqa: E402

try:
    from fyers_apiv3 import fyersModel  # noqa: E402
except ImportError:  # Allows strictly offline tests if module is absent outside Docker
    fyersModel = None


BACKTEST_DIR = os.path.join(REPO_ROOT, "data", "backtest")
DOWNLOAD_SLEEP_SEC = 0.45
CHUNK_MAX_SPAN_DAYS = 89  # 89-day delta => 90 inclusive calendar days (<100-day FYERS cap)
RETRY_BACKOFFS = (1, 2, 4)

SYMBOL_CONFIG = {
    "NIFTY": {
        "fyers_symbol": "NSE:NIFTY50-INDEX",
        "lot_size": 65,
        "delta": 0.50,
        "single_cost_rs": 85.0,    # 85 / (65 * 0.50) = 2.62 spot pts/trade
        "basket_qty": 260,         # 4 strikes x 65 qty
        "basket_cost_rs": 280.0,   # 280 / (260 * 0.50) = 2.15 spot pts/trade
    },
    "SENSEX": {
        "fyers_symbol": "BSE:SENSEX-INDEX",
        "lot_size": 20,
        "delta": 0.50,
        "single_cost_rs": 75.0,    # 75 / (20 * 0.50) = 7.50 spot pts/trade
        "basket_qty": 80,          # 4 strikes x 20 qty
        "basket_cost_rs": 260.0,   # 260 / (80 * 0.50) = 6.50 spot pts/trade
    },
}

MODES = ("15m_Pure", "5m_Pure", "Hybrid_MTF")
EXIT_ENGINES = (
    ("v3.2 (Fixed)", False),
    ("v3.3 (ProfitLock)", True),
)
TRADE_CAPS = (
    ("Unlimited", False),
    ("Max 1/Day", True),
)
DAY_FILTERS = (
    ("Test-B (Mon/Tue/Thu/Fri)", {0, 1, 3, 4}),
    ("Expiry (Tue+Thu)", {1, 3}),
)


def setup_backtest_logging():
    """Configure console logging for the standalone backtest runner."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.StreamHandler()],
        )


def resolve_fyers_client():
    """
    Authenticate with FYERS API v3 using existing token sources in strict priority order:
      1. /app/data/token.json (BLR1 Docker) or <repo>/data/token.json
      2. FYERS_ACCESS_TOKEN environment variable fallback
    Paired with FYERS_CLIENT_ID from environment / .env.
    """
    if fyersModel is None:
        raise RuntimeError("fyers_apiv3 is not installed in this Python environment.")

    client_id = os.getenv("FYERS_CLIENT_ID", "").strip() or bot.CLIENT_ID
    if bot.is_placeholder(client_id):
        raise RuntimeError("FYERS_CLIENT_ID is missing or placeholder in environment/.env.")

    today_str = datetime.now(bot.IST).strftime("%Y-%m-%d")
    candidate_paths = []
    for path in ("/app/data/token.json", os.path.join(REPO_ROOT, "data", "token.json"), bot.TOKEN_PATH):
        if path and path not in candidate_paths:
            candidate_paths.append(path)

    tokens_to_try: list[tuple[str, str]] = []
    for path in candidate_paths:
        tdata = bot.read_json_safe(path)
        tok = str(tdata.get("access_token", "")).strip()
        if tok and tdata.get("date") == today_str:
            tokens_to_try.append((f"{path} (today)", tok))

    for path in candidate_paths:
        tdata = bot.read_json_safe(path)
        tok = str(tdata.get("access_token", "")).strip()
        if tok and tdata.get("date") != today_str:
            tokens_to_try.append((f"{path} (date={tdata.get('date')})", tok))

    env_tok = os.getenv("FYERS_ACCESS_TOKEN", "").strip() or bot.ENV_ACCESS_TOKEN
    if not bot.is_placeholder(env_tok):
        tokens_to_try.append(("env FYERS_ACCESS_TOKEN", env_tok))

    seen = set()
    for source_label, token in tokens_to_try:
        if token in seen:
            continue
        seen.add(token)
        client = fyersModel.FyersModel(
            client_id=client_id,
            is_async=False,
            token=token,
            log_path="",
        )
        try:
            resp = client.get_profile()
        except Exception as exc:
            logging.warning(f"Profile check failed for {source_label}: {exc}")
            continue
        if isinstance(resp, dict) and resp.get("s") == "ok":
            trader_name = resp.get("data", {}).get("name", "Trader")
            logging.info(f"Authenticated FYERS API v3 as {trader_name} via {source_label}")
            return client
        logging.warning(f"Rejected FYERS token from {source_label}: {resp}")

    raise RuntimeError(
        "No valid FYERS access token found in /app/data/token.json, data/token.json, or FYERS_ACCESS_TOKEN."
    )


def _is_no_data_response(resp: dict) -> bool:
    s_val = str(resp.get("s", "")).lower()
    msg = str(resp.get("message", "")).lower()
    code = resp.get("code")
    if s_val == "no_data" or code in (-351,):
        return True
    if "no data" in msg or "no_data" in msg or "record not found" in msg:
        return True
    return s_val == "ok" and not resp.get("candles")


def _is_rate_limit_response(resp: dict) -> bool:
    code = resp.get("code")
    msg = str(resp.get("message", "")).lower()
    return code in (-360, 429) or "requests/second" in msg or "rate" in msg or "limit" in msg


def _fetch_history_chunk(fyers, symbol: str, resolution: str, range_from: str, range_to: str) -> list[list]:
    """Fetch one FYERS history chunk with rate-limit sleep and exponential backoff retry."""
    payload = {
        "symbol": symbol,
        "resolution": resolution,
        "date_format": "1",
        "range_from": range_from,
        "range_to": range_to,
        "cont_flag": "1",
    }
    last_err = None
    for attempt in range(len(RETRY_BACKOFFS) + 1):
        time.sleep(DOWNLOAD_SLEEP_SEC)
        try:
            resp = fyers.history(data=payload)
        except Exception as exc:
            last_err = exc
            if attempt < len(RETRY_BACKOFFS):
                wait_s = RETRY_BACKOFFS[attempt]
                logging.warning(
                    f"History exception for {symbol} {resolution}m ({range_from}..{range_to}), "
                    f"retrying in {wait_s}s: {exc}"
                )
                time.sleep(wait_s)
                continue
            logging.warning(f"Skipping chunk {symbol} {resolution}m ({range_from}..{range_to}) after error: {exc}")
            return []

        if not isinstance(resp, dict):
            last_err = RuntimeError(f"Unexpected response type: {resp}")
            if attempt < len(RETRY_BACKOFFS):
                time.sleep(RETRY_BACKOFFS[attempt])
                continue
            return []

        if resp.get("s") == "ok" and resp.get("candles"):
            return resp["candles"]

        if bot.is_auth_error(resp):
            raise RuntimeError(f"FYERS auth error for {symbol} {resolution}m ({range_from}..{range_to}): {resp}")

        if _is_no_data_response(resp):
            logging.warning(
                f"FYERS no_data/cutoff for {symbol} {resolution}m chunk {range_from}..{range_to}: {resp}"
            )
            return []

        if _is_rate_limit_response(resp) and attempt < len(RETRY_BACKOFFS):
            wait_s = RETRY_BACKOFFS[attempt]
            logging.warning(
                f"FYERS rate-limit for {symbol} {resolution}m ({range_from}..{range_to}), "
                f"retrying in {wait_s}s: {resp}"
            )
            time.sleep(wait_s)
            continue

        if attempt < len(RETRY_BACKOFFS):
            wait_s = RETRY_BACKOFFS[attempt]
            logging.warning(
                f"FYERS transient error for {symbol} {resolution}m ({range_from}..{range_to}), "
                f"retrying in {wait_s}s: {resp}"
            )
            time.sleep(wait_s)
            continue

        logging.warning(f"Skipping chunk {symbol} {resolution}m ({range_from}..{range_to}): {resp}")
        return []

    if last_err:
        logging.warning(f"Chunk {range_from}..{range_to} exhausted retries: {last_err}")
    return []


def clean_session_candles(df: pd.DataFrame, tf_minutes: int | None = None, strip_live_bar: bool = False) -> pd.DataFrame:
    """
    Convert epoch timestamps to IST, deduplicate, sort ascending, and restrict to regular
    Indian cash/index session hours (09:15 to 15:29 IST, Mon-Fri).
    """
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "datetime_ist", "open", "high", "low", "close", "volume", "dt"])

    out = df.copy()
    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["timestamp", "open", "high", "low", "close"]).copy()
    out["volume"] = out["volume"].fillna(0.0)
    out["timestamp"] = out["timestamp"].astype("int64")

    out = out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    out["dt"] = pd.to_datetime(out["timestamp"], unit="s", utc=True).dt.tz_convert(bot.IST)

    minutes_of_day = out["dt"].dt.hour * 60 + out["dt"].dt.minute
    in_session = (out["dt"].dt.weekday <= 4) & (minutes_of_day >= 9 * 60 + 15) & (minutes_of_day <= 15 * 60 + 29)
    out = out[in_session].copy().reset_index(drop=True)

    if strip_live_bar and tf_minutes is not None and not out.empty:
        cutoff = datetime.now(bot.IST) - timedelta(minutes=tf_minutes)
        out = out[out["dt"] <= cutoff].copy().reset_index(drop=True)

    out["datetime_ist"] = out["dt"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
    return out


def get_csv_path(symbol_key: str, tf_minutes: int) -> str:
    return os.path.join(BACKTEST_DIR, f"{symbol_key}_{tf_minutes}m.csv")


def download_symbol_candles(
    fyers,
    symbol_key: str,
    tf_minutes: int,
    days: int,
) -> pd.DataFrame:
    """Download `days` of intraday candles in 90-day chunks and write CSV to data/backtest/."""
    os.makedirs(BACKTEST_DIR, exist_ok=True)
    fyers_symbol = SYMBOL_CONFIG[symbol_key]["fyers_symbol"]
    now_ist = datetime.now(bot.IST)
    end_date = now_ist.date()
    start_date = end_date - timedelta(days=max(1, days))

    chunks: list[tuple[date, date]] = []
    cur = start_date
    while cur <= end_date:
        chunk_end = min(cur + timedelta(days=CHUNK_MAX_SPAN_DAYS), end_date)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)

    logging.info(
        f"Downloading {symbol_key} ({fyers_symbol}) {tf_minutes}m over {len(chunks)} chunks "
        f"[{start_date} .. {end_date}]..."
    )
    all_rows: list[list] = []
    for c_start, c_end in chunks:
        rows = _fetch_history_chunk(
            fyers,
            fyers_symbol,
            str(tf_minutes),
            c_start.strftime("%Y-%m-%d"),
            c_end.strftime("%Y-%m-%d"),
        )
        if rows:
            all_rows.extend(rows)

    raw_df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    cleaned = clean_session_candles(raw_df, tf_minutes=tf_minutes, strip_live_bar=True)
    if cleaned.empty:
        raise RuntimeError(f"Downloaded 0 regular-session candles for {symbol_key} {tf_minutes}m.")

    csv_path = get_csv_path(symbol_key, tf_minutes)
    export_cols = ["timestamp", "datetime_ist", "open", "high", "low", "close", "volume"]
    cleaned[export_cols].to_csv(csv_path, index=False)

    min_dt = cleaned["dt"].iloc[0].strftime("%Y-%m-%d %H:%M")
    max_dt = cleaned["dt"].iloc[-1].strftime("%Y-%m-%d %H:%M")
    logging.info(f"Saved {len(cleaned)} bars to {csv_path} ({min_dt} .. {max_dt} IST)")
    return cleaned


def load_cached_candles(symbol_key: str, tf_minutes: int) -> pd.DataFrame:
    csv_path = get_csv_path(symbol_key, tf_minutes)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cached CSV not found: {csv_path}")
    raw_df = pd.read_csv(csv_path)
    cleaned = clean_session_candles(raw_df)
    if cleaned.empty:
        raise ValueError(f"Cached CSV has 0 valid session bars: {csv_path}")
    min_dt = cleaned["dt"].iloc[0].strftime("%Y-%m-%d %H:%M")
    max_dt = cleaned["dt"].iloc[-1].strftime("%Y-%m-%d %H:%M")
    logging.info(f"Loaded {len(cleaned)} bars from cache {csv_path} ({min_dt} .. {max_dt} IST)")
    return cleaned


def prepare_hybrid_mtf_frame(df_15m: pd.DataFrame, df_5m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align 15m trend/VWAP/ATR bias onto 5m bars strictly by completed bar timestamp
    (`bar_close_ts`) within the same trading date so a 5m bar only sees already-closed 15m bars.
    """
    ind_15m = bot.prepare_indicators(df_15m.reset_index(drop=True))
    ind_15m["ema15_prev"] = ind_15m["ema15"].shift(1)
    ind_15m["ema15_up_15m"] = ind_15m["ema15"] > ind_15m["ema15_prev"]
    ind_15m["ema15_dn_15m"] = ind_15m["ema15"] < ind_15m["ema15_prev"]
    ind_15m["htf_valid"] = (
        (ind_15m.index >= 34)
        & ind_15m["bb_basis"].notna()
        & ind_15m["atr14"].notna()
        & ind_15m["ema15_prev"].notna()
        & ind_15m["eff_vwap"].notna()
    )
    ind_15m["bar_close_ts"] = ind_15m["timestamp"].astype("int64") + 15 * 60
    ind_15m["trade_date"] = ind_15m["dt"].dt.date

    htf_slice = ind_15m[
        [
            "bar_close_ts",
            "trade_date",
            "close",
            "ema5",
            "ema15",
            "ema15_up_15m",
            "ema15_dn_15m",
            "eff_vwap",
            "atr14",
            "htf_valid",
        ]
    ].rename(
        columns={
            "close": "close_15m",
            "ema5": "ema5_15m",
            "ema15": "ema15_15m",
            "eff_vwap": "vwap_15m",
            "atr14": "atr14_15m",
        }
    ).sort_values("bar_close_ts").reset_index(drop=True)

    ind_5m = bot.prepare_indicators(df_5m.reset_index(drop=True))
    ind_5m["bar_close_ts"] = ind_5m["timestamp"].astype("int64") + 5 * 60
    ind_5m["trade_date"] = ind_5m["dt"].dt.date
    ind_5m["_orig_idx"] = np.arange(len(ind_5m))

    merged = pd.merge_asof(
        ind_5m.sort_values("bar_close_ts"),
        htf_slice,
        on="bar_close_ts",
        by="trade_date",
        direction="backward",
        allow_exact_matches=True,
    )
    merged = merged.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    return ind_15m, merged


def precompute_mode_signals(mode: str, ind_df: pd.DataFrame) -> list[dict | None]:
    """
    Evaluate Clean Core signal triggers once per bar via clean_core_fyers_v3.evaluate_bar().
    For Hybrid_MTF, enforces closed-bar 15m bullish/bearish bias and applies 15m ATR multipliers.
    """
    n = len(ind_df)
    signals: list[dict | None] = [None] * n

    for idx in range(34, n):
        ev = bot.evaluate_bar(ind_df, idx)
        side = ev["raw_signal"]
        if side not in ("CE", "PE"):
            continue

        if mode != "Hybrid_MTF":
            signals[idx] = {
                "side": side,
                "spot_entry": float(ev["spot_entry"]),
                "spot_sl": float(ev["spot_sl"]),
                "spot_tp": float(ev["spot_tp"]),
                "atr": float(ev["atr"]),
            }
            continue

        row = ind_df.iloc[idx]
        if not bool(row.get("htf_valid", False)):
            continue
        atr_15m = row.get("atr14_15m")
        if pd.isna(atr_15m) or float(atr_15m) <= 0:
            continue

        atr_val = float(atr_15m)
        if side == "CE":
            bias_ok = (
                float(row["close_15m"]) > float(row["vwap_15m"])
                and float(row["ema5_15m"]) >= float(row["ema15_15m"])
                and bool(row["ema15_up_15m"])
            )
            if not bias_ok:
                continue
            spot_entry = float(ev["spot_entry"])
            signals[idx] = {
                "side": "CE",
                "spot_entry": spot_entry,
                "spot_sl": spot_entry - atr_val * bot.CE_SL_MULT,
                "spot_tp": spot_entry + atr_val * bot.CE_TP_MULT,
                "atr": atr_val,
            }
        else:
            bias_ok = (
                float(row["ema5_15m"]) <= float(row["ema15_15m"])
                and bool(row["ema15_dn_15m"])
            )
            if not bias_ok:
                continue
            spot_entry = float(ev["spot_entry"])
            signals[idx] = {
                "side": "PE",
                "spot_entry": spot_entry,
                "spot_sl": spot_entry + atr_val * bot.PE_SL_MULT,
                "spot_tp": spot_entry - atr_val * bot.PE_TP_MULT,
                "atr": atr_val,
            }

    return signals


def simulate_trades(
    ind_df: pd.DataFrame,
    signals: list[dict | None],
    tf_minutes: int,
    use_profit_locker: bool,
    max_one_per_day: bool,
    allowed_weekdays: set[int],
) -> list[dict]:
    """
    Zero-lookahead intraday trade simulator:
      - Entry occurs at closed signal bar's `close`; exit checks start at next bar (`idx + 1`).
      - Strict 1-position-at-a-time; no same-bar exit-and-reentry.
      - Conservative SL-before-TP intrabar check BEFORE v3.3 trailing ratchet.
      - 15:15 IST EOD square-off on the bar ending at 15:15 (15:00 for 15m, 15:10 for 5m)
        or last session bar if earlier.
    """
    if ind_df.empty:
        return []

    dts = list(ind_df["dt"])
    trade_dates = [dt.date() for dt in dts]
    weekdays = [dt.weekday() for dt in dts]
    hours = [dt.hour for dt in dts]
    minutes_of_day = [dt.hour * 60 + dt.minute for dt in dts]
    highs = ind_df["high"].to_numpy(dtype=float)
    lows = ind_df["low"].to_numpy(dtype=float)
    closes = ind_df["close"].to_numpy(dtype=float)

    n = len(ind_df)
    is_session_end = [i == (n - 1) or trade_dates[i] != trade_dates[i + 1] for i in range(n)]
    eod_bar_start_min = bot.EOD_HOUR * 60 + bot.EOD_MINUTE - tf_minutes

    trades: list[dict] = []
    trades_today: dict[date, int] = {}
    active: dict | None = None

    for i in range(n):
        t_date = trade_dates[i]

        if active is not None:
            side = active["side"]
            bar_high = highs[i]
            bar_low = lows[i]
            bar_close = closes[i]

            exit_px = None
            exit_reason = None

            # 1. Conservative check against CURRENT spot_sl / spot_tp (SL checked first)
            if side == "CE":
                if bar_low <= active["spot_sl"]:
                    exit_px = active["spot_sl"]
                    exit_reason = f"TRAIL_SL_S{active['trail_stage']}" if active["trail_stage"] > 0 else "HARD_SL"
                elif bar_high >= active["spot_tp"]:
                    exit_px = active["spot_tp"]
                    exit_reason = "TARGET"
            else:
                if bar_high >= active["spot_sl"]:
                    exit_px = active["spot_sl"]
                    exit_reason = f"TRAIL_SL_S{active['trail_stage']}" if active["trail_stage"] > 0 else "HARD_SL"
                elif bar_low <= active["spot_tp"]:
                    exit_px = active["spot_tp"]
                    exit_reason = "TARGET"

            # 2. 15:15 IST EOD Square-Off (or session's final bar if earlier)
            if exit_reason is None and (minutes_of_day[i] >= eod_bar_start_min or is_session_end[i]):
                exit_px = bar_close
                exit_reason = "EOD"

            if exit_reason is not None:
                gross_pts = (exit_px - active["spot_entry"]) if side == "CE" else (active["spot_entry"] - exit_px)
                trades.append(
                    {
                        "entry_dt": active["entry_dt"],
                        "exit_dt": dts[i],
                        "trade_date": active["entry_date"],
                        "side": side,
                        "entry_px": active["spot_entry"],
                        "exit_px": float(exit_px),
                        "exit_reason": exit_reason,
                        "trail_stage": active["trail_stage"],
                        "gross_pts": float(gross_pts),
                    }
                )
                active = None
                continue  # Strict 1-position-at-a-time: do not exit and re-enter on the same bar

            # 3. Still open: ratchet Profit Locker on favorable extreme for subsequent bars
            if use_profit_locker:
                fav_px = bar_high if side == "CE" else bar_low
                new_sl, new_stage, new_best, _ = bot.evaluate_trailing_sl(
                    side=side,
                    spot_entry=active["spot_entry"],
                    current_spot_sl=active["spot_sl"],
                    spot_tp=active["spot_tp"],
                    atr=active["atr"],
                    trail_stage=active["trail_stage"],
                    best_spot=active["best_spot"],
                    favorable_spot_price=fav_px,
                )
                active["spot_sl"] = new_sl
                active["trail_stage"] = new_stage
                active["best_spot"] = new_best
            continue

        # No active position entering bar `i`: check entry eligibility on closed bar `i`
        sig = signals[i]
        if sig is None:
            continue
        if weekdays[i] not in allowed_weekdays or hours[i] not in bot.ALLOWED_HOURS:
            continue
        if max_one_per_day and trades_today.get(t_date, 0) >= 1:
            continue
        if minutes_of_day[i] >= eod_bar_start_min or is_session_end[i]:
            continue

        active = {
            "side": sig["side"],
            "entry_dt": dts[i],
            "entry_date": t_date,
            "spot_entry": sig["spot_entry"],
            "spot_sl": sig["spot_sl"],
            "spot_tp": sig["spot_tp"],
            "atr": sig["atr"],
            "best_spot": sig["spot_entry"],
            "trail_stage": 0,
        }
        trades_today[t_date] = trades_today.get(t_date, 0) + 1

    return trades


def _calc_pf(pnls: list[float]) -> float:
    gross_win = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    if gross_loss == 0:
        return 99.99 if gross_win > 0 else 0.0
    return gross_win / gross_loss


def compute_trade_metrics(trades: list[dict], symbol_key: str) -> dict:
    """Compute Spot, Single-Strike 1-Lot Net, and 4-Strike Basket Net performance statistics."""
    cfg = SYMBOL_CONFIG[symbol_key]
    point_rupee_1lot = cfg["lot_size"] * cfg["delta"]
    single_cost_pts = cfg["single_cost_rs"] / point_rupee_1lot
    basket_cost_pts = cfg["basket_cost_rs"] / (cfg["basket_qty"] * cfg["delta"])

    n = len(trades)
    if n == 0:
        return {
            "Trades": 0,
            "Win%": 0.0,
            "Gross Spot PF": 0.0,
            "Net PF (1-Strike)": 0.0,
            "Net PF (4-Basket)": 0.0,
            "Gross Net Pts": 0.0,
            "Net Pts (After Cost)": 0.0,
            "Net Pts (4-Basket)": 0.0,
            "Est Net ₹ (1-Lot)": 0.0,
            "Max DD (Pts)": 0.0,
            "Return/DD": 0.0,
            "Expectancy (Pts)": 0.0,
            "CE Net Pts": 0.0,
            "PE Net Pts": 0.0,
        }

    gross_list = [t["gross_pts"] for t in trades]
    net_single = [g - single_cost_pts for g in gross_list]
    net_basket = [g - basket_cost_pts for g in gross_list]

    wins = sum(1 for g in gross_list if g > 0)
    win_pct = (wins * 100.0) / n

    gross_pf = _calc_pf(gross_list)
    net_pf_single = _calc_pf(net_single)
    net_pf_basket = _calc_pf(net_basket)

    gross_total = sum(gross_list)
    net_single_total = sum(net_single)
    net_basket_total = sum(net_basket)
    est_net_rs = net_single_total * point_rupee_1lot

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for pnl in net_single:
        equity += pnl
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd

    ret_dd = (net_single_total / max_dd) if max_dd > 0 else (99.99 if net_single_total > 0 else 0.0)
    expectancy = net_single_total / n

    ce_net = sum((t["gross_pts"] - single_cost_pts) for t in trades if t["side"] == "CE")
    pe_net = sum((t["gross_pts"] - single_cost_pts) for t in trades if t["side"] == "PE")

    return {
        "Trades": n,
        "Win%": round(win_pct, 1),
        "Gross Spot PF": round(gross_pf, 2),
        "Net PF (1-Strike)": round(net_pf_single, 2),
        "Net PF (4-Basket)": round(net_pf_basket, 2),
        "Gross Net Pts": round(gross_total, 1),
        "Net Pts (After Cost)": round(net_single_total, 1),
        "Net Pts (4-Basket)": round(net_basket_total, 1),
        "Est Net ₹ (1-Lot)": round(est_net_rs, 0),
        "Max DD (Pts)": round(max_dd, 1),
        "Return/DD": round(ret_dd, 2),
        "Expectancy (Pts)": round(expectancy, 2),
        "CE Net Pts": round(ce_net, 1),
        "PE Net Pts": round(pe_net, 1),
    }


def compute_walk_forward_stats(
    trades: list[dict], symbol_key: str, split_date: date | None, cost_mode: str = "both"
) -> dict:
    """Evaluate In-Sample (<= split_date) vs Out-of-Sample (> split_date) metrics without indicator reset."""
    if split_date is None or not trades:
        return {
            "IS Trades": 0,
            "IS Win%": 0.0,
            "IS Net PF": 0.0,
            "OOS Trades": 0,
            "OOS Win%": 0.0,
            "OOS Net PF": 0.0,
            "Stability": "⚠️ OVERFIT RISK",
        }

    is_trades = [t for t in trades if t["trade_date"] <= split_date]
    oos_trades = [t for t in trades if t["trade_date"] > split_date]
    is_m = compute_trade_metrics(is_trades, symbol_key)
    oos_m = compute_trade_metrics(oos_trades, symbol_key)

    pf_key = "Net PF (4-Basket)" if cost_mode == "basket" else "Net PF (1-Strike)"
    oos_pf = oos_m[pf_key]
    stability = "✅ ROBUST" if (oos_m["Trades"] > 0 and oos_pf >= 1.25) else "⚠️ OVERFIT RISK"

    return {
        "IS Trades": is_m["Trades"],
        "IS Win%": is_m["Win%"],
        "IS Net PF": is_m[pf_key],
        "OOS Trades": oos_m["Trades"],
        "OOS Win%": oos_m["Win%"],
        "OOS Net PF": oos_pf,
        "Stability": stability,
    }


def _select_report_columns(cost_mode: str) -> list[str]:
    base_left = ["Symbol", "Mode", "Exit", "Cap", "Days", "Trades", "Win%", "Gross Spot PF"]
    if cost_mode == "single":
        cost_cols = ["Net PF (1-Strike)", "Gross Net Pts", "Net Pts (After Cost)", "Est Net ₹ (1-Lot)"]
    elif cost_mode == "basket":
        cost_cols = ["Net PF (4-Basket)", "Gross Net Pts", "Net Pts (4-Basket)"]
    else:
        cost_cols = [
            "Net PF (1-Strike)",
            "Net PF (4-Basket)",
            "Gross Net Pts",
            "Net Pts (After Cost)",
            "Est Net ₹ (1-Lot)",
        ]
    tail_cols = ["Max DD (Pts)", "Return/DD", "Expectancy (Pts)", "CE Net Pts", "PE Net Pts"]
    return base_left + cost_cols + tail_cols


def run_benchmark_matrix(
    datasets: dict[str, dict[int, pd.DataFrame]],
    cost_mode: str = "both",
    out_dir: str = BACKTEST_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[date, date, date]]]:
    """Run all 24 experiments per symbol, build Walk-Forward table, and persist CSV/MD reports."""
    os.makedirs(out_dir, exist_ok=True)
    all_rows: list[dict] = []
    wf_candidates: list[dict] = []
    split_info: dict[str, tuple[date, date, date]] = {}

    for symbol_key, frames in datasets.items():
        df_15m = frames[15]
        df_5m = frames[5]

        ind_15m_pure = bot.prepare_indicators(df_15m.reset_index(drop=True))
        ind_5m_pure = bot.prepare_indicators(df_5m.reset_index(drop=True))
        _, ind_hybrid = prepare_hybrid_mtf_frame(df_15m, df_5m)

        mode_inputs = {
            "15m_Pure": (ind_15m_pure, 15, precompute_mode_signals("15m_Pure", ind_15m_pure)),
            "5m_Pure": (ind_5m_pure, 5, precompute_mode_signals("5m_Pure", ind_5m_pure)),
            "Hybrid_MTF": (ind_hybrid, 5, precompute_mode_signals("Hybrid_MTF", ind_hybrid)),
        }

        all_dates = sorted(set(ind_15m_pure["dt"].dt.date) | set(ind_5m_pure["dt"].dt.date))
        split_date = None
        if len(all_dates) >= 2:
            split_idx = max(1, min(len(all_dates) - 1, int(round(len(all_dates) * 0.67))))
            split_date = all_dates[split_idx - 1]
            split_info[symbol_key] = (all_dates[0], split_date, all_dates[-1])

        for mode in MODES:
            ind_df, tf_min, pre_sigs = mode_inputs[mode]
            for exit_label, use_trail in EXIT_ENGINES:
                for cap_label, max_one in TRADE_CAPS:
                    for day_label, allowed_wd in DAY_FILTERS:
                        trades = simulate_trades(
                            ind_df=ind_df,
                            signals=pre_sigs,
                            tf_minutes=tf_min,
                            use_profit_locker=use_trail,
                            max_one_per_day=max_one,
                            allowed_weekdays=allowed_wd,
                        )
                        metrics = compute_trade_metrics(trades, symbol_key)
                        wf = compute_walk_forward_stats(trades, symbol_key, split_date, cost_mode=cost_mode)
                        row = {
                            "Symbol": symbol_key,
                            "Mode": mode,
                            "Exit": exit_label,
                            "Cap": cap_label,
                            "Days": day_label,
                            **metrics,
                        }
                        all_rows.append(row)
                        wf_candidates.append(
                            {
                                "Symbol": symbol_key,
                                "Mode": mode,
                                "Exit": exit_label,
                                "Cap": cap_label,
                                "Days": day_label,
                                "Trades": metrics["Trades"],
                                "Net PF": metrics["Net PF (4-Basket)" if cost_mode == "basket" else "Net PF (1-Strike)"],
                                **wf,
                            }
                        )

    results_df = pd.DataFrame(all_rows)
    rank_col = "Net PF (4-Basket)" if cost_mode == "basket" else "Net PF (1-Strike)"
    if not results_df.empty:
        results_df = results_df.sort_values(
            by=["Symbol", rank_col, "Net Pts (After Cost)"],
            ascending=[True, False, False],
        ).reset_index(drop=True)

    wf_df = pd.DataFrame(wf_candidates)
    if not wf_df.empty:
        eligible = wf_df[wf_df["Trades"] >= 30]
        if eligible.empty:
            eligible = wf_df[wf_df["Trades"] > 0]
        wf_df = (
            eligible.sort_values(by=["Net PF", "OOS Net PF", "Trades"], ascending=[False, False, False])
            .head(8)
            .reset_index(drop=True)
        )

    csv_path = os.path.join(out_dir, "comparison_report.csv")
    md_path = os.path.join(out_dir, "comparison_report.md")
    results_df.to_csv(csv_path, index=False)

    cols = _select_report_columns(cost_mode)
    disp_df = results_df[cols] if not results_df.empty else results_df
    _write_markdown_report(md_path, disp_df, wf_df, split_info, cost_mode)
    return results_df, wf_df, split_info


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows available._"
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def _write_markdown_report(
    md_path: str,
    disp_df: pd.DataFrame,
    wf_df: pd.DataFrame,
    split_info: dict[str, tuple[date, date, date]],
    cost_mode: str,
):
    sections = [
        "# Clean Core Multi-Timeframe Backtest Report",
        "",
        f"Generated: `{datetime.now(bot.IST).strftime('%Y-%m-%d %H:%M:%S IST')}` | Cost Mode: `{cost_mode}`",
        "",
        "## Cost Assumptions (Option-Equivalent, delta = 0.50)",
        "- **NIFTY (65 Qty/Lot)**: Single-strike ₹85/trade (`2.62` spot pts); 4-strike basket ₹280/trade (`2.15` spot pts).",
        "- **SENSEX (20 Qty/Lot)**: Single-strike ₹75/trade (`7.50` spot pts); 4-strike basket ₹260/trade (`6.50` spot pts).",
        "",
        "## Walk-Forward Split Windows (67% IS / 33% OOS)",
    ]
    if split_info:
        for sym, (d0, d_split, d1) in split_info.items():
            sections.append(f"- **{sym}**: IS `{d0} .. {d_split}` | OOS `> {d_split} .. {d1}`")
    else:
        sections.append("- _Insufficient dates for walk-forward split._")

    sections.extend([
        "",
        "## Full Experiment Matrix (Entry Window: 11:00-12:59 IST)",
        _df_to_markdown_table(disp_df),
        "",
        "## Walk-Forward Stability Table (Top 8 by Net PF, Trades >= 30)",
        _df_to_markdown_table(wf_df),
        "",
    ])
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sections))


def print_summary_tables(
    results_df: pd.DataFrame,
    wf_df: pd.DataFrame,
    split_info: dict[str, tuple[date, date, date]],
    cost_mode: str,
):
    cols = _select_report_columns(cost_mode)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 100)

    print("\n" + "=" * 110)
    print("CLEAN CORE BACKTEST LAB - EXPERIMENT MATRIX (Entry Window: 11:00-12:59 IST)")
    print("=" * 110)
    if results_df.empty:
        print("No backtest results produced.")
    else:
        print(results_df[cols].to_string(index=False))

    print("\n" + "=" * 110)
    print("WALK-FORWARD STABILITY TABLE (Top 8 by Net PF with Trades >= 30 | 67% IS / 33% OOS)")
    if split_info:
        for sym, (d0, d_split, d1) in split_info.items():
            print(f"  {sym}: IS [{d0} .. {d_split}] | OOS [> {d_split} .. {d1}]")
    print("=" * 110)
    if wf_df.empty:
        print("No configurations available for Walk-Forward table.")
    else:
        print(wf_df.to_string(index=False))
    print("=" * 110 + "\n")


def _build_daily_cpr_map_from_intraday(df_15m: pd.DataFrame) -> dict[date, dict]:
    """
    Aggregate daily H/L/C per trade_date from 15m candles and build strictly prior-day
    CPR blueprints (zero lookahead: date D only sees completed sessions < D).
    """
    tmp = df_15m.copy()
    tmp["trade_date"] = tmp["dt"].dt.date
    daily_df = (
        tmp.groupby("trade_date", as_index=False)
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    cpr_map: dict[date, dict] = {}
    dates = list(daily_df["trade_date"])
    for idx in range(1, len(dates)):
        target_d = dates[idx]
        # Pass strictly completed prior rows (iloc[:idx]) so target_d can never see its own H/L/C
        cpr_map[target_d] = cpr_scanner.build_cpr_blueprint(daily_df.iloc[:idx], target_date=target_d)
    return cpr_map


def _nearest_basic_obstacle_pts(spot_entry: float, side: str, daily_cpr: dict) -> float | None:
    """Nearest opposing basic pivot obstacle among PDH/R1 (CE) or PDL/S1 (PE)."""
    spot = float(spot_entry)
    if side == "CE":
        candidates = [float(daily_cpr[k]) - spot for k in ("pdh", "r1") if float(daily_cpr[k]) > spot]
    else:
        candidates = [spot - float(daily_cpr[k]) for k in ("pdl", "s1") if float(daily_cpr[k]) < spot]
    return min(candidates) if candidates else None


def run_cpr_comparison(
    datasets: dict[str, dict[int, pd.DataFrame]],
    out_dir: str = BACKTEST_DIR,
) -> pd.DataFrame:
    """
    Compare NIFTY & SENSEX 15m_Pure v3.2 (Max 1/Day, Test-B) across CPR filters and perform
    the 0.50 / 0.75 / 1.00 * ATR obstacle plateau robustness check (0 API calls).
    """
    os.makedirs(out_dir, exist_ok=True)
    rows: list[dict] = []

    for sym, frames in datasets.items():
        df_15m = frames[15]
        ind_15m = bot.prepare_indicators(df_15m.reset_index(drop=True))
        base_sigs = precompute_mode_signals("15m_Pure", ind_15m)
        cpr_map = _build_daily_cpr_map_from_intraday(df_15m)

        dates = sorted(set(ind_15m["dt"].dt.date))
        split_date = None
        if len(dates) >= 2:
            split_idx = max(1, min(len(dates) - 1, int(round(len(dates) * 0.67))))
            split_date = dates[split_idx - 1]

        def filter_signals(predicate) -> list[dict | None]:
            out = [None] * len(base_sigs)
            for idx, sig in enumerate(base_sigs):
                if sig is None:
                    continue
                t_date = ind_15m.iloc[idx]["dt"].date()
                bp = cpr_map.get(t_date)
                if predicate(sig, bp):
                    out[idx] = sig
            return out

        def make_obstacle_pred(mult: float):
            def _pred(sig, bp):
                if bp is None:
                    return True
                dist = _nearest_basic_obstacle_pts(sig["spot_entry"], sig["side"], bp["daily"])
                if dist is None or sig["atr"] <= 0:
                    return True
                return dist >= mult * sig["atr"]
            return _pred

        variants = [
            ("Baseline (No CPR)", lambda s, bp: True),
            ("Skip INSIDE_CPR", lambda s, bp: (bp is None) or not (bp["daily"]["bc"] <= s["spot_entry"] <= bp["daily"]["tc"])),
            ("Skip WIDE CPR", lambda s, bp: (bp is None) or (bp["width_label"] != "WIDE")),
            ("Skip Obstacle < 0.50*ATR", make_obstacle_pred(0.50)),
            ("Skip Obstacle < 0.75*ATR", make_obstacle_pred(0.75)),
            ("Skip Obstacle < 1.00*ATR", make_obstacle_pred(1.00)),
            (
                "NARROW/NORMAL + Outside CPR",
                lambda s, bp: (bp is not None)
                and (bp["width_label"] in ("NARROW", "NORMAL"))
                and not (bp["daily"]["bc"] <= s["spot_entry"] <= bp["daily"]["tc"]),
            ),
        ]

        sym_results: list[dict] = []
        for label, pred in variants:
            sigs = base_sigs if label.startswith("Baseline") else filter_signals(pred)
            trades = simulate_trades(
                ind_df=ind_15m,
                signals=sigs,
                tf_minutes=15,
                use_profit_locker=False,
                max_one_per_day=True,
                allowed_weekdays={0, 1, 3, 4},
            )
            m = compute_trade_metrics(trades, sym)
            wf = compute_walk_forward_stats(trades, sym, split_date, cost_mode="single")
            sym_results.append(
                {
                    "Symbol": sym,
                    "Filter": label,
                    "Trades": m["Trades"],
                    "Win%": m["Win%"],
                    "Net PF": m["Net PF (1-Strike)"],
                    "Est Net ₹ (1-Lot)": m["Est Net ₹ (1-Lot)"],
                    "Max DD (Pts)": m["Max DD (Pts)"],
                    "Return/DD": m["Return/DD"],
                    "IS Net PF": wf["IS Net PF"],
                    "OOS Net PF": wf["OOS Net PF"],
                    "Plateau Verdict": "-",
                }
            )

        base_row = sym_results[0]
        obs_rows = [r for r in sym_results if r["Filter"].startswith("Skip Obstacle")]
        plateau_ok = all(
            (r["Net PF"] > base_row["Net PF"]) and (r["OOS Net PF"] > base_row["OOS Net PF"])
            for r in obs_rows
        )
        verdict = "✅ ROBUST" if plateau_ok else "⚠️ OVERFIT RISK"
        for r in obs_rows:
            r["Plateau Verdict"] = verdict
        rows.extend(sym_results)

    cpr_df = pd.DataFrame(rows)
    md_path = os.path.join(out_dir, "cpr_comparison.md")
    sections = [
        "# CPR Filter & Obstacle Plateau Comparison (`15m_Pure v3.2, Max 1/Day, Test-B`)",
        "",
        f"Generated: `{datetime.now(bot.IST).strftime('%Y-%m-%d %H:%M:%S IST')}`",
        "",
        "## Rules",
        "- Daily `H/L/C` aggregated from cached `15m` CSVs and strictly shifted by 1 completed day (zero lookahead).",
        "- Obstacle Plateau Verdict is `✅ ROBUST` **only** if `0.50*ATR`, `0.75*ATR`, and `1.00*ATR` all beat Baseline on both `Net PF` and `OOS Net PF` (67%/33% split).",
        "",
        _df_to_markdown_table(cpr_df),
        "",
    ]
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sections))
    return cpr_df


def parse_args():
    parser = argparse.ArgumentParser(
        description="Clean Core Historical Data Downloader & Comparative Backtest Lab"
    )
    parser.add_argument("--days", type=int, default=365, help="Calendar days of history to fetch (default: 365)")
    parser.add_argument("--refresh", action="store_true", help="Force re-download from FYERS API even if CSV exists")
    parser.add_argument("--skip-download", action="store_true", help="Run strictly offline using cached CSVs")
    parser.add_argument("--symbols", default="NIFTY,SENSEX", help="Comma-separated symbols (default: NIFTY,SENSEX)")
    parser.add_argument(
        "--cost-mode",
        choices=["single", "basket", "both"],
        default="both",
        help="Cost drag mode to display (single, basket, both)",
    )
    parser.add_argument(
        "--compare-cpr",
        action="store_true",
        help="Run offline CPR filter & obstacle plateau comparison from cached 15m CSVs",
    )
    return parser.parse_args()


def main() -> int:
    setup_backtest_logging()
    args = parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    invalid = [s for s in symbols if s not in SYMBOL_CONFIG]
    if invalid:
        logging.error(f"Unsupported symbol(s): {invalid}. Supported: {list(SYMBOL_CONFIG.keys())}")
        return 1

    os.makedirs(BACKTEST_DIR, exist_ok=True)

    if args.compare_cpr:
        cpr_datasets: dict[str, dict[int, pd.DataFrame]] = {}
        for sym in symbols:
            try:
                cpr_datasets[sym] = {15: load_cached_candles(sym, 15)}
            except FileNotFoundError as exc:
                logging.error(f"{exc} (download 15m CSVs first)")
        if not cpr_datasets:
            logging.error("No cached 15m datasets loaded for --compare-cpr. Exiting.")
            return 1
        cpr_df = run_cpr_comparison(cpr_datasets, out_dir=BACKTEST_DIR)
        print("\n" + "=" * 110)
        print("CPR FILTER & OBSTACLE PLATEAU COMPARISON (15m_Pure v3.2, Max 1/Day, Test-B)")
        print("=" * 110)
        print(cpr_df.to_string(index=False))
        print("=" * 110 + "\n")
        logging.info(f"CPR comparison written to {os.path.join(BACKTEST_DIR, 'cpr_comparison.md')}")
        return 0

    need_download = False
    if not args.skip_download:
        for sym in symbols:
            for tf in (15, 5):
                if args.refresh or not os.path.exists(get_csv_path(sym, tf)):
                    need_download = True
                    break

    fyers = None
    if need_download:
        fyers = resolve_fyers_client()

    datasets: dict[str, dict[int, pd.DataFrame]] = {}
    for sym in symbols:
        sym_frames: dict[int, pd.DataFrame] = {}
        missing = False
        for tf in (15, 5):
            csv_path = get_csv_path(sym, tf)
            if args.skip_download or (not args.refresh and os.path.exists(csv_path)):
                try:
                    sym_frames[tf] = load_cached_candles(sym, tf)
                except FileNotFoundError as exc:
                    logging.error(f"{exc} (omit --skip-download or fetch first)")
                    missing = True
                    break
            else:
                sym_frames[tf] = download_symbol_candles(fyers, sym, tf, args.days)
        if not missing:
            datasets[sym] = sym_frames

    if not datasets:
        logging.error("No symbol datasets loaded. Exiting.")
        return 1

    results_df, wf_df, split_info = run_benchmark_matrix(datasets, cost_mode=args.cost_mode, out_dir=BACKTEST_DIR)
    print_summary_tables(results_df, wf_df, split_info, args.cost_mode)
    logging.info(f"Reports written to {os.path.join(BACKTEST_DIR, 'comparison_report.csv')} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
