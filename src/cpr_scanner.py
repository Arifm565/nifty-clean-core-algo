"""
CPR Scanner & Pre-Market Blueprint Engine (Read-Only, Zero Order-Placement Code)
Computes Daily/Weekly/Monthly CPR, 20-day rolling width percentile, CPR relationship,
Virgin CPR zones, deterministic cross-index bias, and trade-time CPR verdicts for NIFTY 50 & SENSEX.
"""

import html
import logging
import math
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


def format_index_name(symbol: str) -> str:
    """Human-readable index display name for Telegram cards."""
    if symbol == "NSE:NIFTY50-INDEX":
        return "NIFTY 50"
    if symbol == "BSE:SENSEX-INDEX":
        return "SENSEX"
    return html.escape(str(symbol))


def get_index_bias(df_ind: pd.DataFrame | None, blueprint: dict | None) -> str:
    """
    Deterministic cross-index directional bias from the latest completed 15m bar:
      - 'INSIDE_CPR' if bc <= close <= tc
      - 'BULL' if close > tc and ema5 > ema15 and close > eff_vwap
      - 'BEAR' if close < bc and ema5 < ema15
      - else 'MIXED'
    """
    if df_ind is None or df_ind.empty or not isinstance(blueprint, dict) or not isinstance(blueprint.get("daily"), dict):
        return "MIXED"
    daily = blueprint["daily"]
    bc = daily.get("bc")
    tc = daily.get("tc")
    if bc is None or tc is None:
        return "MIXED"
    bc_f, tc_f = float(bc), float(tc)
    if not (math.isfinite(bc_f) and math.isfinite(tc_f)):
        return "MIXED"

    row = df_ind.iloc[-1]
    close_val = row.get("close")
    if pd.isna(close_val):
        return "MIXED"
    close_f = float(close_val)
    if not math.isfinite(close_f):
        return "MIXED"

    if bc_f <= close_f <= tc_f:
        return "INSIDE_CPR"

    ema5_val = row.get("ema5")
    ema15_val = row.get("ema15")
    vwap_val = row.get("eff_vwap")
    if pd.isna(ema5_val) or pd.isna(ema15_val):
        return "MIXED"

    ema5_f = float(ema5_val)
    ema15_f = float(ema15_val)
    if not (math.isfinite(ema5_f) and math.isfinite(ema15_f)):
        return "MIXED"

    if close_f > tc_f and ema5_f > ema15_f and (not pd.isna(vwap_val)) and math.isfinite(float(vwap_val)) and close_f > float(vwap_val):
        return "BULL"
    if close_f < bc_f and ema5_f < ema15_f:
        return "BEAR"
    return "MIXED"


def evaluate_combined_verdict(
    spot_ltp: float,
    side: str,
    atr14: float,
    blueprint: dict | None,
    other_index_bias: str | None,
    fomo_locked: bool,
    min_obstacle_atr: float = 0.75,
    max_chase_atr: float = 1.20,
    in_test_b_slot: bool = True,
) -> str:
    """
    Deterministic single combined verdict with strict If-Then precedence:
      1. bc <= spot_ltp <= tc -> "⛔ SKIP — INSIDE CPR (CHOP)"
      2. fomo_locked -> "🚫 FOMO LOCK — MOVE DONE (DO NOT CHASE)"
      3. Chased (> max_chase_atr * atr14 beyond TC/BC) -> "🟡 CAUTION — CHASED"
      4. WIDE CPR or nearest R1/PDH (CE) / S1/PDL (PE) < min_obstacle_atr * atr14 -> "🟡 CAUTION — TIGHT OBSTACLE / WIDE CPR"
      5. Cross-index conflict -> "🟡 CAUTION — INDEX DIVERGENCE"
      6. Else -> "🟢 ACTIONABLE CE" / "🔴 ACTIONABLE PE" (or "📝 OBSERVE ONLY (Wednesday / Out-of-Slot)")
    """
    side_norm = str(side or "").strip().upper()
    other_bias = str(other_index_bias or "").strip().upper()

    if (
        not isinstance(blueprint, dict)
        or not isinstance(blueprint.get("daily"), dict)
        or blueprint["daily"].get("bc") is None
        or blueprint["daily"].get("tc") is None
    ):
        if fomo_locked:
            return "🚫 FOMO LOCK — MOVE DONE (DO NOT CHASE)"
        if (side_norm == "CE" and other_bias in ("BEAR", "INSIDE_CPR")) or (
            side_norm == "PE" and other_bias in ("BULL", "INSIDE_CPR")
        ):
            return "🟡 CAUTION — INDEX DIVERGENCE"
        if not in_test_b_slot:
            return "📝 OBSERVE ONLY (Wednesday / Out-of-Slot)"
        return "🟡 CAUTION — CPR UNAVAILABLE"

    spot = float(spot_ltp)
    atr_val = (
        float(atr14)
        if (atr14 is not None and pd.notna(atr14) and math.isfinite(float(atr14)))
        else 0.0
    )
    daily = blueprint["daily"]
    bc = float(daily["bc"])
    tc = float(daily["tc"])
    width_label = blueprint.get("width_label", "NORMAL")

    if bc <= spot <= tc:
        return "⛔ SKIP — INSIDE CPR (CHOP)"

    if fomo_locked:
        return "🚫 FOMO LOCK — MOVE DONE (DO NOT CHASE)"

    if atr_val > 0:
        chase_limit = float(max_chase_atr) * atr_val
        if (side_norm == "CE" and (spot - tc) > chase_limit) or (side_norm == "PE" and (bc - spot) > chase_limit):
            return "🟡 CAUTION — CHASED"

    if side_norm == "CE":
        obs_vals = [float(daily[k]) for k in ("r1", "pdh") if daily.get(k) is not None and float(daily[k]) > spot]
        nearest_dist = min(val - spot for val in obs_vals) if obs_vals else None
    else:
        obs_vals = [float(daily[k]) for k in ("s1", "pdl") if daily.get(k) is not None and float(daily[k]) < spot]
        nearest_dist = min(spot - val for val in obs_vals) if obs_vals else None

    tight_obstacle = (
        nearest_dist is not None and atr_val > 0 and nearest_dist < (float(min_obstacle_atr) * atr_val)
    )
    if width_label in ("WIDE", "FLAT_INVALID") or tight_obstacle:
        return "🟡 CAUTION — TIGHT OBSTACLE / WIDE CPR"

    if (side_norm == "CE" and other_bias in ("BEAR", "INSIDE_CPR")) or (
        side_norm == "PE" and other_bias in ("BULL", "INSIDE_CPR")
    ):
        return "🟡 CAUTION — INDEX DIVERGENCE"

    if not in_test_b_slot:
        return "📝 OBSERVE ONLY (Wednesday / Out-of-Slot)"
    return "🟢 ACTIONABLE CE" if side_norm == "CE" else "🔴 ACTIONABLE PE"


def format_cpr_blueprint_card(symbol: str, blueprint: dict) -> str:
    """Format a clean, uncluttered 4-line HTML Telegram Morning CPR Plan for a single index."""
    d = blueprint["daily"]
    virgins = blueprint.get("virgin_cprs") or []

    idx_name = format_index_name(symbol)
    width_lbl = blueprint.get("width_label", "NORMAL")
    if width_lbl == "NARROW":
        w_tag = "⚡ NARROW"
    elif width_lbl == "WIDE":
        w_tag = "WIDE"
    elif width_lbl == "NORMAL":
        w_tag = "NORMAL"
    elif width_lbl == "FLAT_INVALID":
        w_tag = "INVALID"
    else:
        w_tag = html.escape(str(width_lbl))

    lines = [
        f"📌 <b>{idx_name}</b> — {w_tag} CPR ({d['width']:.0f} pt)",
        f"No-Trade Zone: <code>{d['bc']:,.0f} – {d['tc']:,.0f}</code>",
        f"Bull Above: {d['tc']:,.0f} -&gt; Target: {d['r1']:,.0f} (R1)",
        f"Bear Below: {d['bc']:,.0f} -&gt; Target: {d['s1']:,.0f} (S1)",
    ]
    if blueprint.get("stale_data"):
        lines.insert(
            1,
            f"⚠️ <b>STALE DATA:</b> {html.escape(str(blueprint.get('source_date', 'N/A')))} "
            f"({blueprint.get('source_age_days', '?')}d old)",
        )
    if width_lbl == "FLAT_INVALID":
        lines.insert(1, "⚠️ <b>FLAT/INVALID BAR:</b> PDH &lt;= PDL — skip narrow breakout")

    pivot_val = float(d.get("pivot") or 0.0)
    if pivot_val > 0 and virgins:
        near_virgins = []
        for v in virgins:
            v_bc = v.get("bc")
            v_tc = v.get("tc")
            if v_bc is None or v_tc is None:
                continue
            v_bc_f, v_tc_f = float(v_bc), float(v_tc)
            lo_v, hi_v = min(v_bc_f, v_tc_f), max(v_bc_f, v_tc_f)
            band_dist = 0.0 if (lo_v <= pivot_val <= hi_v) else min(abs(pivot_val - lo_v), abs(pivot_val - hi_v))
            if (band_dist / pivot_val) <= 0.01:
                near_virgins.append((band_dist, v))
        if near_virgins:
            near_virgins.sort(key=lambda item: item[0])
            nv = near_virgins[0][1]
            lines.append(
                f"Virgin CPR: <code>{float(nv['bc']):,.0f} – {float(nv['tc']):,.0f}</code> "
                f"({html.escape(str(nv.get('active_date', '')))})"
            )
    return "\n".join(lines)
