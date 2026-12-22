"""
CPR Scanner & Pre-Market Blueprint Engine (Read-Only, Zero Order-Placement Code)
Computes Daily/Weekly/Monthly CPR, 20-day rolling width percentile, CPR relationship,
Virgin CPR zones, and trade-time CPR context gating for NIFTY 50 & SENSEX.
"""

import logging
from datetime import date, datetime, timedelta

import pandas as pd
import pytz

IST = pytz.timezone("Asia/Kolkata")


def _round2(val: float) -> float:
    return round(float(val), 2)


def fetch_daily_candles(fyers, symbol: str, days: int = 90) -> pd.DataFrame:
    """
    Single FYERS history() call for daily candles (resolution="D", date_format="1", days <= 366).
    Converts timestamps to Asia/Kolkata and keeps strictly completed prior trading days
    (excludes today's forming daily candle).
    """
    lookback = max(10, min(366, int(days)))
    now_ist = datetime.now(IST)
    today_date = now_ist.date()
    range_from = (today_date - timedelta(days=lookback)).strftime("%Y-%m-%d")
    range_to = today_date.strftime("%Y-%m-%d")

    payload = {
        "symbol": symbol,
        "resolution": "D",
        "date_format": "1",
        "range_from": range_from,
        "range_to": range_to,
        "cont_flag": "1",
    }
    resp = fyers.history(data=payload)
    if not isinstance(resp, dict) or resp.get("s") != "ok" or not resp.get("candles"):
        raise RuntimeError(f"Daily history API error for {symbol}: {resp}")

    df = pd.DataFrame(resp["candles"], columns=["ts", "open", "high", "low", "close", "volume"])
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(IST)
    df["trade_date"] = df["dt"].dt.date
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["high", "low", "close"]).copy()

    # Keep strictly completed prior trading days (exclude today's forming candle)
    df = df[df["trade_date"] < today_date].copy()
    df = df.drop_duplicates(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)
    return df


def compute_cpr_levels(high: float, low: float, close: float) -> dict:
    """Compute Central Pivot Range (TC/BC properly ordered for bearish closes) and classic pivots."""
    h = float(high)
    l = float(low)
    c = float(close)

    pivot = (h + l + c) / 3.0
    raw_bc = (h + l) / 2.0
    raw_tc = 2.0 * pivot - raw_bc

    tc = max(raw_bc, raw_tc)
    bc = min(raw_bc, raw_tc)
    width = tc - bc
    width_pct = (width / pivot) * 100.0 if pivot > 0 else 0.0

    r1 = 2.0 * pivot - l
    s1 = 2.0 * pivot - h
    r2 = pivot + (h - l)
    s2 = pivot - (h - l)
    r3 = h + 2.0 * (pivot - l)
    s3 = l - 2.0 * (h - pivot)

    return {
        "pdh": _round2(h),
        "pdl": _round2(l),
        "pdc": _round2(c),
        "pivot": _round2(pivot),
        "bc": _round2(bc),
        "tc": _round2(tc),
        "width": _round2(width),
        "width_pct": round(float(width_pct), 4),
        "r1": _round2(r1),
        "s1": _round2(s1),
        "r2": _round2(r2),
        "s2": _round2(s2),
        "r3": _round2(r3),
        "s3": _round2(s3),
    }


def _classify_cpr_relation(curr_cpr: dict, prev_cpr: dict | None) -> str:
    if prev_cpr is None:
        return "UNKNOWN"
    t_bc, t_tc, t_p = curr_cpr["bc"], curr_cpr["tc"], curr_cpr["pivot"]
    p_bc, p_tc, p_p = prev_cpr["bc"], prev_cpr["tc"], prev_cpr["pivot"]

    if t_bc > p_tc:
        return "ASCENDING"
    if t_tc < p_bc:
        return "DESCENDING"
    if t_bc >= p_bc and t_tc <= p_tc:
        return "INSIDE_VALUE"
    if t_bc <= p_bc and t_tc >= p_tc:
        return "OUTSIDE_VALUE"
    if t_tc > p_tc and t_bc >= p_bc:
        return "OVERLAPPING_UP"
    if t_bc < p_bc and t_tc <= p_tc:
        return "OVERLAPPING_DOWN"
    return "OVERLAPPING_UP" if t_p >= p_p else "OVERLAPPING_DOWN"


def _normalize_daily_df(daily_df: pd.DataFrame) -> pd.DataFrame:
    df = daily_df.copy()
    if "trade_date" not in df.columns:
        if "dt" in df.columns:
            df["trade_date"] = pd.to_datetime(df["dt"]).dt.date
        else:
            raise ValueError("daily_df must contain 'trade_date' or 'dt' column.")
    else:
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    for col in ("high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["trade_date", "high", "low", "close"]).copy()
    return df.drop_duplicates(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)


def _compute_weekly_cpr(df: pd.DataFrame, target_date: date | None) -> dict | None:
    tmp = df.copy()
    iso = tmp["trade_date"].apply(lambda d: d.isocalendar())
    tmp["iso_key"] = [(y, w) for y, w, _ in iso]
    if target_date is not None:
        t_iso = target_date.isocalendar()
        cur_key = (t_iso[0], t_iso[1])
        tmp = tmp[tmp["iso_key"] < cur_key]
    else:
        last_d = tmp["trade_date"].iloc[-1]
        if last_d.weekday() < 4:
            l_iso = last_d.isocalendar()
            tmp = tmp[tmp["iso_key"] < (l_iso[0], l_iso[1])]

    if tmp.empty:
        return None
    prev_wk = tmp["iso_key"].max()
    wk_df = tmp[tmp["iso_key"] == prev_wk]
    levels = compute_cpr_levels(float(wk_df["high"].max()), float(wk_df["low"].min()), float(wk_df["close"].iloc[-1]))
    return {
        "week": f"{prev_wk[0]}-W{prev_wk[1]:02d}",
        "pwh": levels["pdh"],
        "pwl": levels["pdl"],
        "pwc": levels["pdc"],
        "wtc": levels["tc"],
        "wp": levels["pivot"],
        "wbc": levels["bc"],
    }


def _compute_monthly_cpr(df: pd.DataFrame, target_date: date | None) -> dict | None:
    tmp = df.copy()
    tmp["ym_key"] = [(d.year, d.month) for d in tmp["trade_date"]]
    if target_date is not None:
        cur_ym = (target_date.year, target_date.month)
        tmp = tmp[tmp["ym_key"] < cur_ym]
    else:
        last_d = tmp["trade_date"].iloc[-1]
        tmp = tmp[tmp["ym_key"] < (last_d.year, last_d.month)]

    if tmp.empty:
        return None
    prev_ym = tmp["ym_key"].max()
    mo_df = tmp[tmp["ym_key"] == prev_ym]
    levels = compute_cpr_levels(float(mo_df["high"].max()), float(mo_df["low"].min()), float(mo_df["close"].iloc[-1]))
    return {
        "month": f"{prev_ym[0]}-{prev_ym[1]:02d}",
        "pmh": levels["pdh"],
        "pml": levels["pdl"],
        "pmc": levels["pdc"],
        "mtc": levels["tc"],
        "mp": levels["pivot"],
        "mbc": levels["bc"],
    }


def build_cpr_blueprint(daily_df: pd.DataFrame, target_date: date | None = None) -> dict:
    """
    Build a JSON-serializable CPR blueprint from strictly completed prior daily sessions:
      - Daily CPR (TC/P/BC + R1-R3/S1-S3 + PDH/PDL/PDC)
      - 20-day rolling CPR width percentile (NARROW <=30, WIDE >=70, else NORMAL)
      - Relation vs previous day's CPR
      - Virgin CPR zones from prior 20 completed sessions
      - Weekly & Monthly CPR aggregated locally (0 extra API calls)
    """
    df = _normalize_daily_df(daily_df)
    if target_date is not None:
        df = df[df["trade_date"] < target_date].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError("No completed daily candles available to build CPR blueprint.")

    cpr_series = [
        compute_cpr_levels(float(row["high"]), float(row["low"]), float(row["close"]))
        for _, row in df.iterrows()
    ]
    daily_cpr = cpr_series[-1]
    prev_cpr = cpr_series[-2] if len(cpr_series) >= 2 else None

    # 20-day rolling width percentile across prior 20 completed sessions
    flat_bar = daily_cpr["pdh"] <= daily_cpr["pdl"]
    width_window = [c["width_pct"] for c in cpr_series[-20:]]
    cur_width_pct = daily_cpr["width_pct"]
    width_percentile = (sum(1 for w in width_window if w <= cur_width_pct) / len(width_window)) * 100.0
    width_percentile = round(float(width_percentile), 1)
    if flat_bar:
        width_label = "FLAT_INVALID"
    elif width_percentile <= 30.0:
        width_label = "NARROW"
    elif width_percentile >= 70.0:
        width_label = "WIDE"
    else:
        width_label = "NORMAL"

    relation = _classify_cpr_relation(daily_cpr, prev_cpr)
    dates = list(df["trade_date"])
    ref_date = target_date or datetime.now(IST).date()
    source_age_days = (ref_date - dates[-1]).days
    stale_data = source_age_days > 5

    # Virgin CPRs from past 20 completed sessions (excluding today's newly formed CPR at index -1)
    virgin_cprs = []
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    start_k = max(0, len(df) - 21)
    for k in range(len(df) - 2, start_k - 1, -1):
        c_k = cpr_series[k]
        bc_k, tc_k = c_k["bc"], c_k["tc"]
        touched = False
        for j in range(k + 1, len(df)):
            if lows[j] <= tc_k and highs[j] >= bc_k:
                touched = True
                break
        if not touched:
            virgin_cprs.append(
                {
                    "source_date": dates[k].isoformat(),
                    "active_date": dates[k + 1].isoformat(),
                    "bc": bc_k,
                    "pivot": c_k["pivot"],
                    "tc": tc_k,
                }
            )

    weekly_cpr = _compute_weekly_cpr(df, target_date=target_date)
    monthly_cpr = _compute_monthly_cpr(df, target_date=target_date)

    return {
        "target_date": target_date.isoformat() if target_date is not None else "",
        "source_date": dates[-1].isoformat(),
        "source_age_days": source_age_days,
        "stale_data": stale_data,
        "flat_bar": flat_bar,
        "daily": daily_cpr,
        "width_label": width_label,
        "width_percentile": width_percentile,
        "relation": relation,
        "virgin_cprs": virgin_cprs,
        "weekly": weekly_cpr,
        "monthly": monthly_cpr,
    }


def evaluate_cpr_context(
    spot_ltp: float,
    side: str,
    atr14: float,
    blueprint: dict | None,
    min_obstacle_atr: float = 0.75,
) -> tuple[str, list[str], dict]:
    """
    Evaluate CPR context for a buyer entry signal.
    Returns (cpr_status, reasons, metrics):
      - 'RED (INSIDE_CPR)' if bc <= spot_ltp <= tc
      - 'YELLOW (CAUTION)' if width_label == 'WIDE' or nearest opposing obstacle < min_obstacle_atr * atr14
      - 'GREEN (CLEAR)' otherwise
    """
    if not blueprint or "daily" not in blueprint:
        return "YELLOW (CAUTION)", ["CPR blueprint unavailable"], {
            "width_label": "UNKNOWN",
            "width_percentile": None,
            "relation": "UNKNOWN",
            "bc": None,
            "pivot": None,
            "tc": None,
            "nearest_obstacle_name": None,
            "nearest_obstacle_level": None,
            "nearest_obstacle_pts": None,
        }

    spot = float(spot_ltp)
    atr_val = float(atr14) if atr14 is not None else 0.0
    daily = blueprint["daily"]
    bc = float(daily["bc"])
    tc = float(daily["tc"])
    pivot = float(daily["pivot"])
    width_label = blueprint.get("width_label", "NORMAL")
    width_pct = blueprint.get("width_percentile")
    relation = blueprint.get("relation", "UNKNOWN")

    obstacles: list[tuple[str, float]] = []
    weekly = blueprint.get("weekly") or {}
    virgins = blueprint.get("virgin_cprs") or []

    if side == "CE":
        raw_levels = [
            ("PDH", daily.get("pdh")),
            ("R1", daily.get("r1")),
            ("R2", daily.get("r2")),
            ("WTC", weekly.get("wtc")),
        ]
        for idx, v in enumerate(virgins, start=1):
            raw_levels.append((f"VirginCPR({v.get('active_date', idx)})", v.get("bc")))
        obstacles = [(name, float(lvl)) for name, lvl in raw_levels if lvl is not None and float(lvl) > spot]
        nearest = min(obstacles, key=lambda x: x[1] - spot) if obstacles else None
        nearest_dist = round(nearest[1] - spot, 2) if nearest else None
    else:
        raw_levels = [
            ("PDL", daily.get("pdl")),
            ("S1", daily.get("s1")),
            ("S2", daily.get("s2")),
            ("WBC", weekly.get("wbc")),
        ]
        for idx, v in enumerate(virgins, start=1):
            raw_levels.append((f"VirginCPR({v.get('active_date', idx)})", v.get("tc")))
        obstacles = [(name, float(lvl)) for name, lvl in raw_levels if lvl is not None and float(lvl) < spot]
        nearest = min(obstacles, key=lambda x: spot - x[1]) if obstacles else None
        nearest_dist = round(spot - nearest[1], 2) if nearest else None

    metrics = {
        "width_label": width_label,
        "width_percentile": width_pct,
        "relation": relation,
        "bc": bc,
        "pivot": pivot,
        "tc": tc,
        "nearest_obstacle_name": nearest[0] if nearest else None,
        "nearest_obstacle_level": round(nearest[1], 2) if nearest else None,
        "nearest_obstacle_pts": nearest_dist,
    }

    reasons: list[str] = []
    if blueprint.get("stale_data"):
        reasons.append(f"Stale CPR source_date ({blueprint.get('source_date', 'N/A')})")
    if width_label == "FLAT_INVALID":
        reasons.append("Flat/invalid prior daily bar (PDH <= PDL)")

    if bc <= spot <= tc:
        reasons.append(f"Inside CPR chop zone [{bc:.1f}-{tc:.1f}]")
        return "RED (INSIDE_CPR)", reasons, metrics

    if width_label == "WIDE":
        reasons.append(f"Wide CPR (p{width_pct:.0f})" if width_pct is not None else "Wide CPR")

    if nearest is not None and atr_val > 0 and nearest_dist is not None:
        min_clear = float(min_obstacle_atr) * atr_val
        if nearest_dist < min_clear:
            reasons.append(f"Tight obstacle {nearest[0]} {nearest[1]:.1f} ({nearest_dist:.1f}pt < {min_clear:.1f}pt)")

    if reasons:
        return "YELLOW (CAUTION)", reasons, metrics
    return "GREEN (CLEAR)", [], metrics


def format_cpr_blueprint_card(symbol: str, blueprint: dict) -> str:
    """Format a concise HTML Telegram CPR Blueprint section for a single symbol."""
    d = blueprint["daily"]
    w = blueprint.get("weekly")
    m = blueprint.get("monthly")
    virgins = blueprint.get("virgin_cprs") or []

    width_lbl = blueprint.get("width_label", "NORMAL")
    width_pct_rank = blueprint.get("width_percentile", 0.0)
    relation = blueprint.get("relation", "UNKNOWN")

    lines = [
        f"<b>{symbol}</b> (from {blueprint.get('source_date', 'N/A')})",
        f"No-Trade Chop Zone (BC–TC): <code>{d['bc']:,.2f} – {d['tc']:,.2f}</code> | P: <code>{d['pivot']:,.2f}</code>",
        f"Width: <b>{width_lbl}</b> ({d['width']:.2f}pt, {d['width_pct']:.2f}%, p{width_pct_rank:.0f}) | Rel: <b>{relation}</b>",
        f"PDH/PDL: {d['pdh']:,.2f} / {d['pdl']:,.2f} | PDC: {d['pdc']:,.2f}",
        f"R1/R2: {d['r1']:,.2f} / {d['r2']:,.2f} | S1/S2: {d['s1']:,.2f} / {d['s2']:,.2f}",
    ]
    if blueprint.get("stale_data"):
        lines.insert(1, f"⚠️ <b>STALE DATA:</b> source_date {blueprint.get('source_date', 'N/A')} is {blueprint.get('source_age_days', '?')}d old")
    if width_lbl == "FLAT_INVALID":
        lines.insert(1, "⚠️ <b>FLAT/INVALID BAR:</b> PDH &lt;= PDL — do not treat as narrow breakout")
    if w:
        lines.append(f"Weekly ({w['week']}): WBC {w['wbc']:,.2f} | WP {w['wp']:,.2f} | WTC {w['wtc']:,.2f} (H {w['pwh']:,.2f} / L {w['pwl']:,.2f})")
    if m:
        lines.append(f"Monthly ({m['month']}): MBC {m['mbc']:,.2f} | MP {m['mp']:,.2f} | MTC {m['mtc']:,.2f}")
    if virgins:
        v_txt = ", ".join(f"{v['active_date']}: [{v['bc']:,.0f}-{v['tc']:,.0f}]" for v in virgins[:3])
        lines.append(f"Virgin CPRs: {v_txt}")
    else:
        lines.append("Virgin CPRs: None in prior 20 sessions")
    return "\n".join(lines)
