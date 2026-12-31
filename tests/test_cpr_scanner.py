"""
Offline unit tests for CPR Scanner, --compare-cpr zero-lookahead, and Gate #2 Shadow Mode.
Uses synthetic data only (zero live FYERS API calls).
"""

import csv
import datetime
import os
import sys
import tempfile
import types
import unittest
from zoneinfo import ZoneInfo

for _mod_name in ("pytz", "requests", "fyers_apiv3"):
    if _mod_name not in sys.modules:
        try:
            __import__(_mod_name)
        except ImportError:
            _m = types.ModuleType(_mod_name)
            if _mod_name == "pytz":
                _m.__version__ = "2024.1"
                _m.UTC = datetime.timezone.utc
                _m.tzinfo = types.SimpleNamespace(BaseTzInfo=type("_BaseTzInfo", (), {}))
                _m.timezone = lambda name: ZoneInfo(name)
            elif _mod_name == "fyers_apiv3":
                _m.fyersModel = types.SimpleNamespace(FyersModel=object)
            elif _mod_name == "requests":
                _m.post = None
            sys.modules[_mod_name] = _m

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pandas as pd  # noqa: E402
import backtest_lab as lab  # noqa: E402
import clean_core_fyers_v3 as bot  # noqa: E402
import cpr_scanner  # noqa: E402


class TestCPRScannerAndGate2(unittest.TestCase):
    def test_bearish_close_swaps_tc_bc_dec21_2026(self):
        cpr = cpr_scanner.compute_cpr_levels(25761.15, 25532.85, 25562.55)
        self.assertEqual(cpr["pivot"], 25618.85)
        self.assertEqual(cpr["bc"], 25590.70)
        self.assertEqual(cpr["tc"], 25647.00)
        self.assertEqual(cpr["width"], 56.30)
        self.assertLessEqual(cpr["bc"], cpr["tc"])
        self.assertEqual(cpr["pdh"], 25761.15)
        self.assertEqual(cpr["pdl"], 25532.85)
        self.assertEqual(cpr["pdc"], 25562.55)

    def test_virgin_cpr_detection_and_relation(self):
        # Day 1 produces CPR around [25000, 25020]; Day 2 gaps UP cleanly (untouched -> Virgin!)
        # Day 2 produces CPR around [25400, 25420]; Day 3 trades straight through [25400, 25420] (NOT Virgin)
        rows = [
            {"trade_date": datetime.date(2026, 11, 2), "high": 25050.0, "low": 24950.0, "close": 25030.0},
            {"trade_date": datetime.date(2026, 11, 3), "high": 25500.0, "low": 25300.0, "close": 25420.0},
            {"trade_date": datetime.date(2026, 11, 4), "high": 25480.0, "low": 25350.0, "close": 25450.0},
        ]
        bp = cpr_scanner.build_cpr_blueprint(pd.DataFrame(rows), target_date=datetime.date(2026, 11, 5))
        virgin_sources = [v["source_date"] for v in bp["virgin_cprs"]]
        self.assertIn("2026-11-02", virgin_sources)
        self.assertNotIn("2026-11-03", virgin_sources)
        self.assertEqual(bp["source_date"], "2026-11-04")
        self.assertIn(bp["relation"], ("ASCENDING", "OVERLAPPING_UP", "INSIDE_VALUE", "OUTSIDE_VALUE", "OVERLAPPING_DOWN", "DESCENDING"))

        card = cpr_scanner.format_cpr_blueprint_card("NSE:NIFTY50-INDEX", bp)
        self.assertIn("📌 <b>NIFTY 50</b>", card)
        self.assertIn("No-Trade Zone:", card)
        self.assertIn("Bull Above:", card)
        self.assertIn("Bear Below:", card)
        self.assertNotIn("Weekly", card)
        self.assertNotIn("Monthly", card)
        self.assertNotIn("p", card.split("No-Trade Zone")[0].lower().replace("cpr", "").replace("pt", ""))
        # 2026-11-02 Virgin CPR [25000, 25020] is 1.60% away from Pivot 25426.67 (> 1.0%) -> omitted
        self.assertNotIn("Virgin CPR", card)
        self.assertLess(len(card), 3500)

        # Virgin CPR within 1.0% of daily Pivot MUST appear in 1 short line
        bp_near = dict(bp, virgin_cprs=[{"source_date": "2026-11-02", "active_date": "2026-11-03", "bc": 25360.0, "pivot": 25370.0, "tc": 25380.0}])
        card_near = cpr_scanner.format_cpr_blueprint_card("NSE:NIFTY50-INDEX", bp_near)
        self.assertIn("Virgin CPR:", card_near)
        self.assertIn("25,360 – 25,380", card_near)
        self.assertLess(len(card_near), 3500)

    def test_get_index_bias_all_branches(self):
        cpr = cpr_scanner.compute_cpr_levels(25761.15, 25532.85, 25562.55)  # bc=25590.70, tc=25647.00
        bp = {"daily": cpr}
        # 1. INSIDE_CPR
        df_in = pd.DataFrame([{"close": 25620.0, "ema5": 25630.0, "ema15": 25610.0, "eff_vwap": 25600.0}])
        self.assertEqual(cpr_scanner.get_index_bias(df_in, bp), "INSIDE_CPR")
        # 2. BULL (close > tc, ema5 > ema15, close > eff_vwap)
        df_bull = pd.DataFrame([{"close": 25660.0, "ema5": 25655.0, "ema15": 25640.0, "eff_vwap": 25650.0}])
        self.assertEqual(cpr_scanner.get_index_bias(df_bull, bp), "BULL")
        # 3. Close > tc, ema5 > ema15, but close <= eff_vwap -> MIXED
        df_vwap_fail = pd.DataFrame([{"close": 25660.0, "ema5": 25655.0, "ema15": 25640.0, "eff_vwap": 25670.0}])
        self.assertEqual(cpr_scanner.get_index_bias(df_vwap_fail, bp), "MIXED")
        # 4. BEAR (close < bc, ema5 < ema15; no VWAP condition)
        df_bear = pd.DataFrame([{"close": 25550.0, "ema5": 25560.0, "ema15": 25580.0, "eff_vwap": 25540.0}])
        self.assertEqual(cpr_scanner.get_index_bias(df_bear, bp), "BEAR")

    def test_combined_verdict_strict_precedence(self):
        cpr = cpr_scanner.compute_cpr_levels(25761.15, 25532.85, 25562.55)  # bc=25590.70, tc=25647.00, r1=25704.85, s1=25476.55
        bp_norm = {"daily": cpr, "width_label": "NORMAL"}
        bp_wide = {"daily": cpr, "width_label": "WIDE"}

        # 1. INSIDE_CPR beats FOMO_LOCK, WIDE, DIVERGENCE
        v1 = cpr_scanner.evaluate_combined_verdict(25620.0, "CE", 40.0, bp_wide, "BEAR", fomo_locked=True)
        self.assertEqual(v1, "⛔ SKIP — INSIDE CPR (CHOP)")

        # 2. FOMO_LOCK beats CHASED, WIDE, DIVERGENCE
        v2 = cpr_scanner.evaluate_combined_verdict(25720.0, "CE", 40.0, bp_wide, "BEAR", fomo_locked=True, max_chase_atr=1.20)
        self.assertEqual(v2, "🚫 FOMO LOCK — MOVE DONE (DO NOT CHASE)")

        # 3. CHASED beats WIDE/OBSTACLE and DIVERGENCE (25700 - 25647 = 53 > 1.20 * 40 = 48)
        v3 = cpr_scanner.evaluate_combined_verdict(25700.0, "CE", 40.0, bp_wide, "BEAR", fomo_locked=False, max_chase_atr=1.20)
        self.assertEqual(v3, "🟡 CAUTION — CHASED")

        # 4. WIDE / TIGHT OBSTACLE beats DIVERGENCE
        v4_wide = cpr_scanner.evaluate_combined_verdict(25660.0, "CE", 40.0, bp_wide, "BEAR", fomo_locked=False)
        self.assertEqual(v4_wide, "🟡 CAUTION — TIGHT OBSTACLE / WIDE CPR")
        # Tight obstacle: 25680 is 24.85pt from R1=25704.85 (< 0.75 * 40 = 30pt)
        v4_tight = cpr_scanner.evaluate_combined_verdict(25680.0, "CE", 40.0, bp_norm, "BEAR", fomo_locked=False, min_obstacle_atr=0.75)
        self.assertEqual(v4_tight, "🟡 CAUTION — TIGHT OBSTACLE / WIDE CPR")

        # 5. INDEX DIVERGENCE beats ACTIONABLE (spot=25565 is 32.15pt above PDL=25532.85 >= 0.75*40=30pt)
        v5_ce = cpr_scanner.evaluate_combined_verdict(25660.0, "CE", 40.0, bp_norm, "BEAR", fomo_locked=False)
        self.assertEqual(v5_ce, "🟡 CAUTION — INDEX DIVERGENCE")
        v5_pe = cpr_scanner.evaluate_combined_verdict(25565.0, "PE", 40.0, bp_norm, "BULL", fomo_locked=False)
        self.assertEqual(v5_pe, "🟡 CAUTION — INDEX DIVERGENCE")
        v5_in = cpr_scanner.evaluate_combined_verdict(25565.0, "PE", 40.0, bp_norm, "INSIDE_CPR", fomo_locked=False)
        self.assertEqual(v5_in, "🟡 CAUTION — INDEX DIVERGENCE")

        # 6. ACTIONABLE CE / PE and OBSERVE ONLY when out-of-slot
        v6_ce = cpr_scanner.evaluate_combined_verdict(25660.0, "CE", 40.0, bp_norm, "BULL", fomo_locked=False)
        self.assertEqual(v6_ce, "🟢 ACTIONABLE CE")
        v6_pe = cpr_scanner.evaluate_combined_verdict(25565.0, "PE", 40.0, bp_norm, "BEAR", fomo_locked=False)
        self.assertEqual(v6_pe, "🔴 ACTIONABLE PE")
        v6_obs = cpr_scanner.evaluate_combined_verdict(25660.0, "CE", 40.0, bp_norm, "MIXED", fomo_locked=False, in_test_b_slot=False)
        self.assertEqual(v6_obs, "📝 OBSERVE ONLY (Wednesday / Out-of-Slot)")

    def test_cpr_context_inside_tight_and_clear(self):
        cpr = cpr_scanner.compute_cpr_levels(25761.15, 25532.85, 25562.55)
        bp = {
            "source_date": "2026-12-21",
            "daily": cpr,
            "width_label": "NORMAL",
            "width_percentile": 50.0,
            "relation": "DESCENDING",
            "virgin_cprs": [],
            "weekly": None,
            "monthly": None,
        }
        # 1. Inside CPR [25590.70, 25647.00] -> RED
        st_in, reasons_in, _ = cpr_scanner.evaluate_cpr_context(25620.0, "CE", 50.0, bp, min_obstacle_atr=0.75)
        self.assertEqual(st_in, "RED (INSIDE_CPR)")
        self.assertTrue(reasons_in)

        # 2. Tight obstacle: CE at 25740 is 21.15pt below PDH 25761.15 (< 0.75*50 = 37.5pt) -> YELLOW
        st_tight, reasons_tight, m_tight = cpr_scanner.evaluate_cpr_context(25740.0, "CE", 50.0, bp, min_obstacle_atr=0.75)
        self.assertEqual(st_tight, "YELLOW (CAUTION)")
        self.assertEqual(m_tight["nearest_obstacle_name"], "PDH")
        self.assertAlmostEqual(m_tight["nearest_obstacle_pts"], 21.15, places=2)
        self.assertTrue(reasons_tight)

        # 3. Clear: CE at 25655 is above TC (25647.00) and 49.85pt below R1 (25704.85 >= 37.5pt), NORMAL width -> GREEN
        st_ok, reasons_ok, m_ok = cpr_scanner.evaluate_cpr_context(25655.0, "CE", 50.0, bp, min_obstacle_atr=0.75)
        self.assertEqual(st_ok, "GREEN (CLEAR)")
        self.assertEqual(m_ok["nearest_obstacle_name"], "R1")
        self.assertAlmostEqual(m_ok["nearest_obstacle_pts"], 49.85, places=2)
        self.assertEqual(reasons_ok, [])

        # 4. WIDE CPR -> YELLOW even with clear distance
        bp_wide = dict(bp, width_label="WIDE", width_percentile=85.0)
        st_wide, _, _ = cpr_scanner.evaluate_cpr_context(25655.0, "CE", 50.0, bp_wide, min_obstacle_atr=0.75)
        self.assertEqual(st_wide, "YELLOW (CAUTION)")

    def test_compare_cpr_zero_lookahead_and_markdown_output(self):
        ist = bot.IST
        rows_15 = []
        # 3 trading days with radically different prices so leakage would be unmistakable
        day_specs = [
            (datetime.date(2026, 12, 7), 25000.0, 25100.0, 24950.0, 25080.0),
            (datetime.date(2026, 12, 8), 25500.0, 25600.0, 25450.0, 25550.0),
            (datetime.date(2026, 12, 10), 26000.0, 26100.0, 25950.0, 26020.0),
        ]
        for d, o, h, l, c in day_specs:
            t_cur = datetime.datetime(d.year, d.month, d.day, 9, 15, tzinfo=ist)
            idx = 0
            while t_cur <= datetime.datetime(d.year, d.month, d.day, 15, 15, tzinfo=ist):
                hi = h if idx == 5 else o + 5.0
                lo = l if idx == 6 else o - 5.0
                cl = c if t_cur.hour == 15 and t_cur.minute == 15 else o + 2.0
                rows_15.append({
                    "timestamp": int(t_cur.timestamp()),
                    "datetime_ist": t_cur.isoformat(),
                    "open": o, "high": hi, "low": lo, "close": cl, "volume": 0.0,
                })
                t_cur += datetime.timedelta(minutes=15)
                idx += 1

        df_15 = lab.clean_session_candles(pd.DataFrame(rows_15))
        cpr_map = lab._build_daily_cpr_map_from_intraday(df_15)
        self.assertNotIn(datetime.date(2026, 12, 7), cpr_map)
        # Dec 8 MUST see Dec 7 OHLC (PDH=25100, NOT Dec 8's 25600!)
        self.assertEqual(cpr_map[datetime.date(2026, 12, 8)]["daily"]["pdh"], 25100.0)
        self.assertEqual(cpr_map[datetime.date(2026, 12, 10)]["daily"]["pdh"], 25600.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_df = lab.run_cpr_comparison({"NIFTY": {15: df_15}}, out_dir=tmpdir)
            self.assertEqual(len(out_df), 7)
            md_path = os.path.join(tmpdir, "cpr_comparison.md")
            self.assertTrue(os.path.exists(md_path))
            with open(md_path, encoding="utf-8") as fh:
                md_txt = fh.read()
            self.assertIn("Plateau Verdict", md_txt)
            self.assertIn("Skip Obstacle < 0.75*ATR", md_txt)

    def test_backward_compat_state_and_csv_schema_upgrade(self):
        orig_state = bot.STATE_PATH
        orig_csv = bot.HEALTH_JOURNAL_CSV
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # 1. Legacy bot_state.json missing last_cpr_date & cpr_blueprints
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.atomic_write_json(bot.STATE_PATH, {
                    "date": "2026-12-22",
                    "active_trade": None,
                    "daily_locked": True,
                    "last_checked_bar": "2026-12-22T11:15:00+05:30",
                    "last_journal_bar": "2026-12-22T11:15:00+05:30",
                })
                loaded = bot.load_bot_state("2026-12-22")
                self.assertTrue(loaded["daily_locked"])
                self.assertIsNone(loaded["last_cpr_date"])
                self.assertEqual(loaded["cpr_blueprints"], {})

                # 2. Existing ae21cef 20-column CSV upgraded atomically without losing old row
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")
                old_headers = [
                    "timestamp", "event", "side", "opt_symbol", "opt_entry", "exit_reason", "gross_pnl_rs",
                    "oc_health", "greek_health", "health_reasons",
                    "pcr", "oi_wall_oichp", "vix_chp", "spread", "delta", "theta", "theta_pct_day", "iv", "gamma", "vega",
                ]
                with open(bot.HEALTH_JOURNAL_CSV, "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=old_headers)
                    w.writeheader()
                    w.writerow({"timestamp": "2026-12-21 11:30:00 IST", "event": "JOURNAL", "side": "PE", "opt_symbol": "OLD_ROW", "oc_health": "HEALTHY", "greek_health": "HEALTHY"})

                bot.append_health_journal_csv(
                    event="JOURNAL",
                    side="CE",
                    opt_symbol="NEW_ROW",
                    opt_entry=155.0,
                    oc_health="HEALTHY",
                    greek_health="HEALTHY",
                    health_reasons=[],
                    metrics={"pcr": 1.1},
                    cpr_status="GREEN (CLEAR)",
                    cpr_width_label="NARROW",
                    cpr_relation="ASCENDING",
                    cpr_obstacle_pts=88.5,
                )
                with open(bot.HEALTH_JOURNAL_CSV, "r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["opt_symbol"], "OLD_ROW")
                self.assertEqual(rows[0]["cpr_status"], "")
                self.assertEqual(rows[1]["opt_symbol"], "NEW_ROW")
                self.assertEqual(rows[1]["cpr_status"], "GREEN (CLEAR)")
                self.assertEqual(rows[1]["cpr_width_label"], "NARROW")
                self.assertEqual(rows[1]["cpr_relation"], "ASCENDING")
                self.assertEqual(rows[1]["cpr_obstacle_pts"], "88.5")
        finally:
            bot.STATE_PATH = orig_state
            bot.HEALTH_JOURNAL_CSV = orig_csv

    def test_bias_and_verdict_edge_cases(self):
        cpr = cpr_scanner.compute_cpr_levels(25761.15, 25532.85, 25562.55)
        bp = {"daily": cpr, "width_label": "NORMAL"}
        # None / empty / malformed blueprint -> MIXED without crashing
        self.assertEqual(cpr_scanner.get_index_bias(pd.DataFrame(), bp), "MIXED")
        self.assertEqual(cpr_scanner.get_index_bias(pd.DataFrame([{"close": 25620.0}]), None), "MIXED")
        self.assertEqual(cpr_scanner.get_index_bias(pd.DataFrame([{"close": 25620.0}]), {"daily": None}), "MIXED")
        # Inside CPR even if EMA5/EMA15 are NaN
        df_nan_ema = pd.DataFrame([{"close": 25620.0, "ema5": float("nan"), "ema15": float("nan"), "eff_vwap": float("nan")}])
        self.assertEqual(cpr_scanner.get_index_bias(df_nan_ema, bp), "INSIDE_CPR")

        # Verdict handles malformed blueprint, NaN/None ATR, and lowercase inputs cleanly
        self.assertEqual(
            cpr_scanner.evaluate_combined_verdict(25660.0, "ce", None, {"daily": None}, "bull", False),
            "🟡 CAUTION — CPR UNAVAILABLE",
        )
        self.assertEqual(
            cpr_scanner.evaluate_combined_verdict(25660.0, "ce", float("nan"), bp, "bull", False),
            "🟢 ACTIONABLE CE",
        )
        self.assertEqual(
            cpr_scanner.evaluate_combined_verdict(25565.0, "pe", 40.0, bp, "bull", False),
            "🟡 CAUTION — INDEX DIVERGENCE",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
