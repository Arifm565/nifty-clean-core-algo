"""
Offline unit tests for Dual-Index (NIFTY 50 + SENSEX) Clean Core 3.2 + CPR Telegram Alerts,
Startup/Morning/Pre-Window cards, single strictest Option SL, Trend Continuing, and Anti-FOMO Lock.
Uses synthetic candles and mocked FYERS/Telegram responses (zero live API calls).
"""

import csv
import datetime
import html as html_lib
import os
import re
import sys
import tempfile
import types
import unittest
from html.parser import HTMLParser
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
import clean_core_fyers_v3 as bot  # noqa: E402
import cpr_scanner  # noqa: E402


class _TagValidator(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []

    def handle_starttag(self, tag, attrs):
        self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            raise AssertionError(f"Mismatched HTML closing tag </{tag}>; stack={self.stack}")
        self.stack.pop()


def _assert_valid_telegram_html(test_case: unittest.TestCase, msg: str):
    test_case.assertLess(len(msg), 3500)
    parser = _TagValidator()
    parser.feed(msg)
    parser.close()
    test_case.assertEqual(parser.stack, [], f"Unclosed HTML tags: {parser.stack}")
    # Ensure no raw unescaped '<' or '&' outside allowed tags/entities
    stripped_tags = re.sub(r"</?(?:b|i|code|pre)>", "", msg)
    test_case.assertNotIn("<", stripped_tags, f"Unescaped '<' in message: {msg}")
    bad_amp = re.search(r"&(?!amp;|lt;|gt;|quot;|#39;)", stripped_tags)
    test_case.assertIsNone(bad_amp, f"Unescaped '&' in message: {msg}")


def _build_15m_df(bars: list[tuple[datetime.datetime, float, float, float, float]]) -> pd.DataFrame:
    rows = []
    for dt, o, h, l, c in bars:
        rows.append(
            {
                "ts": int(dt.timestamp()),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": 0.0,
                "dt": dt,
            }
        )
    return pd.DataFrame(rows)


def _generate_warmup_bars(
    start_dt: datetime.datetime,
    count: int,
    base_price: float,
    step: float,
    spread: float = 12.0,
) -> list[tuple[datetime.datetime, float, float, float, float]]:
    bars = []
    dt = start_dt
    px = base_price
    amp = max(abs(step) * 4.0, 6.0)
    for i in range(count):
        # Alternating up/down swings around trend so RSI5 stays ~42-58 and BB bands stay wide
        delta = (step + amp) if (i % 2 == 0) else (step - amp)
        o = px
        c = px + delta
        h = max(o, c) + spread
        l = min(o, c) - spread
        bars.append((dt, o, h, l, c))
        px = c
        dt += datetime.timedelta(minutes=15)
    return bars


def _make_pe_signal_pair(prev_close: float, dt_pullback: datetime.datetime, dt_signal: datetime.datetime, scale: float = 1.0):
    """Creates a pullback bar + bearish bounce bar calibrated to trigger evaluate_bar() == 'PE'."""
    p_o = prev_close - 2.0 * scale
    p_c = prev_close + 14.0 * scale
    p_h = p_c + 6.0 * scale
    p_l = p_o - 3.0 * scale
    s_o = p_c - 1.0 * scale
    s_c = p_c - 18.0 * scale
    s_h = s_o + 8.0 * scale
    s_l = s_c - 4.0 * scale
    return (dt_pullback, p_o, p_h, p_l, p_c), (dt_signal, s_o, s_h, s_l, s_c)


def _make_ce_signal_pair(prev_close: float, dt_pullback: datetime.datetime, dt_signal: datetime.datetime, scale: float = 1.0):
    """Creates a pullback bar + bullish bounce bar calibrated to trigger evaluate_bar() == 'CE'."""
    p_o = prev_close + 4.0 * scale
    p_c = prev_close - 14.0 * scale
    p_h = p_o + 4.0 * scale
    p_l = p_c - 6.0 * scale
    s_o = p_c + 1.0 * scale
    s_c = p_c + 18.0 * scale
    s_h = s_c + 4.0 * scale
    s_l = s_o - 10.0 * scale
    return (dt_pullback, p_o, p_h, p_l, p_c), (dt_signal, s_o, s_h, s_l, s_c)


class MockDualIndexFyers:
    def __init__(self, nifty_opt_ltp: float = 160.0):
        self.nifty_opt_ltp = nifty_opt_ltp
        self.place_order_calls = []
        self.optionchain_calls = []
        self.depth_calls = []
        self.history_calls = []

    def optionchain(self, data):
        self.optionchain_calls.append(data)
        sym = data.get("symbol", "")
        if "SENSEX" in str(sym):
            raise AssertionError(f"ZERO optionchain calls allowed on SENSEX! Got: {data}")
        return {
            "s": "ok",
            "data": {
                "callOi": 100000,
                "putOi": 120000,
                "expiryData": [{"date": "31-12-2026", "expiry": "1767180000"}],
                "indiavixData": {"ltp": 13.4, "ltpchp": -1.5},
                "optionsChain": [
                    {
                        "symbol": "NSE:NIFTY26D3125500PE",
                        "option_type": "PE",
                        "strike_price": 25500,
                        "ltp": self.nifty_opt_ltp,
                        "oi": 45000,
                        "oichp": 12.0,
                        "greeks": {"delta": -0.52, "theta": -12.0, "gamma": 0.0008, "vega": 11.4, "iv": 14.2},
                    },
                    {
                        "symbol": "NSE:NIFTY26D3125500CE",
                        "option_type": "CE",
                        "strike_price": 25500,
                        "ltp": self.nifty_opt_ltp,
                        "oi": 45000,
                        "oichp": 10.0,
                        "greeks": {"delta": 0.53, "theta": -12.0, "gamma": 0.0008, "vega": 11.4, "iv": 14.0},
                    },
                ],
            },
        }

    def depth(self, data):
        self.depth_calls.append(data)
        sym = data.get("symbol", "")
        if "SENSEX" in str(sym):
            raise AssertionError(f"ZERO depth calls allowed on SENSEX! Got: {data}")
        return {"s": "ok", "d": {sym: {"bids": [{"price": self.nifty_opt_ltp - 0.5}], "ask": [{"price": self.nifty_opt_ltp}]}}}

    def place_order(self, data):
        self.place_order_calls.append(data)
        if "SENSEX" in str(data.get("symbol", "")):
            raise AssertionError(f"ZERO place_order calls allowed on SENSEX! Got: {data}")
        return {"s": "ok", "id": "MOCK1"}


class TestDualIndexAlertsAndFomo(unittest.TestCase):
    def test_startup_ready_banner_variants(self):
        orig_holidays = bot.MARKET_HOLIDAYS
        try:
            bot.MARKET_HOLIDAYS = {"2026-12-25"}
            thu_paper = bot.format_ready_banner(datetime.datetime(2026, 12, 31, 9, 5, tzinfo=bot.IST), live_mode=False)
            self.assertEqual(len(thu_paper.splitlines()), 3)
            self.assertIn("✅ BOT READY (🟡 PAPER)", thu_paper)
            self.assertIn("31 Dec 2026", thu_paper)
            self.assertIn("Trade Today: ✅ YES (11:00–12:59 IST)", thu_paper)
            self.assertIn("Max Risk Rule: 1 Lot (65 Qty) | Hard SL: -₹2,000 | ProfitLocker: ON", thu_paper)
            _assert_valid_telegram_html(self, thu_paper)

            wed_live = bot.format_ready_banner(datetime.datetime(2026, 12, 30, 9, 5, tzinfo=bot.IST), live_mode=True)
            self.assertIn("✅ BOT READY (🔴 LIVE)", wed_live)
            self.assertIn("🚫 NO (Wednesday — Test-B Off)", wed_live)
            _assert_valid_telegram_html(self, wed_live)

            hol = bot.format_ready_banner(datetime.datetime(2026, 12, 25, 9, 5, tzinfo=bot.IST), live_mode=False)
            self.assertIn("🚫 NO (Market Holiday)", hol)
            _assert_valid_telegram_html(self, hol)
        finally:
            bot.MARKET_HOLIDAYS = orig_holidays

    def test_single_strictest_option_sl(self):
        # Case 1: HardCap governs (160 - 2000/65 = 129.23 > Spot-SL-derived 160 - 70*0.5 = 125.00)
        eff1, hc1, est1 = bot.compute_effective_option_sl(160.0, 25500.0, 25570.0, max_loss_rs=2000.0, qty=65)
        self.assertAlmostEqual(hc1, 129.23, places=2)
        self.assertAlmostEqual(est1, 125.00, places=2)
        self.assertEqual(eff1, hc1)

        # Case 2: Spot-SL-derived governs (160 - 30*0.5 = 145.00 > HardCap 129.23)
        eff2, hc2, est2 = bot.compute_effective_option_sl(160.0, 25500.0, 25530.0, max_loss_rs=2000.0, qty=65)
        self.assertAlmostEqual(hc2, 129.23, places=2)
        self.assertAlmostEqual(est2, 145.00, places=2)
        self.assertEqual(eff2, est2)

    def test_dec30_replay_fresh_continuing_fomo_lock_and_ignored_with_state_persistence(self):
        orig_state = bot.STATE_PATH
        orig_csv = bot.HEALTH_JOURNAL_CSV
        orig_tg = bot.send_telegram
        orig_fomo = bot.FOMO_LOCK_ENABLED
        sent_msgs = []
        bot.send_telegram = lambda m: (sent_msgs.append(m), True)[1]
        bot.FOMO_LOCK_ENABLED = True
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")

                # 1. Verify legacy bot_state.json loads backward-compatibly
                bot.atomic_write_json(bot.STATE_PATH, {"date": "2026-12-30", "active_trade": None, "daily_locked": False})
                state = bot.load_bot_state("2026-12-30")
                self.assertEqual(state["last_alert_bar_by_symbol"], {})
                self.assertEqual(state["alerted_dirs_by_symbol"], {})
                self.assertEqual(state["fomo_state"], {})

                # Daily CPR Blueprints for NIFTY and SENSEX
                nifty_cpr = {
                    "pdh": 25800.0, "pdl": 25550.0, "pdc": 25600.0,
                    "pivot": 25650.0, "bc": 25620.0, "tc": 25680.0,
                    "width": 60.0, "r1": 25750.0, "s1": 25500.0,
                }
                sensex_cpr = {
                    "pdh": 84500.0, "pdl": 83800.0, "pdc": 83950.0,
                    "pivot": 84083.3, "bc": 84016.7, "tc": 84150.0,
                    "width": 133.3, "r1": 84366.7, "s1": 83666.7,
                }
                state["cpr_blueprints"] = {
                    "NSE:NIFTY50-INDEX": {"daily": nifty_cpr, "width_label": "NORMAL", "relation": "DESCENDING"},
                    "BSE:SENSEX-INDEX": {"daily": sensex_cpr, "width_label": "NORMAL", "relation": "DESCENDING"},
                }

                # Build warmup bars ending cleanly below BC (NIFTY ~25600, SENSEX ~83940)
                t0 = datetime.datetime(2026, 12, 29, 9, 15, tzinfo=bot.IST)
                nifty_bars = _generate_warmup_bars(t0, 34, base_price=25670.0, step=-2.0, spread=8.0)
                sensex_bars = _generate_warmup_bars(t0, 34, base_price=84150.0, step=-6.0, spread=20.0)

                # Align next bars onto Dec 30 10:45 -> 11:00 -> 11:15 -> ...
                d30 = datetime.datetime(2026, 12, 30, 10, 45, tzinfo=bot.IST)
                n_last = nifty_bars[-1][4]
                s_last = sensex_bars[-1][4]
                nifty_bars.append((d30, n_last, n_last + 4.0, n_last - 8.0, n_last - 4.0))
                sensex_bars.append((d30, s_last, s_last + 10.0, s_last - 20.0, s_last - 10.0))

                # --- Bar 1: 11:15 PE Fresh Signal on BOTH NIFTY & SENSEX (before S1 hit!) ---
                n_pb1, n_sig1 = _make_pe_signal_pair(
                    nifty_bars[-1][4],
                    datetime.datetime(2026, 12, 30, 11, 0, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 30, 11, 15, tzinfo=bot.IST),
                    scale=0.6,
                )
                s_pb1, s_sig1 = _make_pe_signal_pair(
                    sensex_bars[-1][4],
                    datetime.datetime(2026, 12, 30, 11, 0, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 30, 11, 15, tzinfo=bot.IST),
                    scale=1.5,
                )
                nifty_bars.extend([n_pb1, n_sig1])
                sensex_bars.extend([s_pb1, s_sig1])

                df_n1 = _build_15m_df(nifty_bars)
                df_s1 = _build_15m_df(sensex_bars)
                self.assertEqual(bot.evaluate_bar(bot.prepare_indicators(df_n1), len(df_n1) - 1)["raw_signal"], "PE")
                self.assertEqual(bot.evaluate_bar(bot.prepare_indicators(df_s1), len(df_s1) - 1)["raw_signal"], "PE")

                fyers = MockDualIndexFyers(nifty_opt_ltp=160.0)
                bot.process_dual_index_alerts(
                    fyers, df_n1, state, datetime.datetime(2026, 12, 30, 11, 30, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s1},
                )
                self.assertEqual(len(sent_msgs), 2)
                nifty_fresh, sensex_fresh = sent_msgs[0], sent_msgs[1]
                self.assertIn("NIFTY 50 — BUY PE (11:15 IST)", nifty_fresh)
                self.assertIn("Verdict: 📝 OBSERVE ONLY (Wednesday / Out-of-Slot)", nifty_fresh)
                self.assertIn("Sync: SENSEX BEAR ✅", nifty_fresh)
                self.assertIn("Hard SL: ₹", nifty_fresh)
                self.assertNotIn("Gamma", nifty_fresh)
                self.assertNotIn("Vega", nifty_fresh)
                self.assertIn("SENSEX — PE SETUP (11:15 IST) [READ-ONLY]", sensex_fresh)
                self.assertIn("Sync: NIFTY BEAR ✅", sensex_fresh)
                self.assertEqual(fyers.place_order_calls, [])
                self.assertEqual(len(fyers.optionchain_calls), 2)  # Only NIFTY journal selection + health gate
                _assert_valid_telegram_html(self, nifty_fresh)
                _assert_valid_telegram_html(self, sensex_fresh)

                # --- Bar 2: 11:45 Same-Direction PE Signal -> Compact 2-line TREND CONTINUING ---
                sent_msgs.clear()
                n_pb2, n_sig2 = _make_pe_signal_pair(
                    n_sig1[4],
                    datetime.datetime(2026, 12, 30, 11, 30, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 30, 11, 45, tzinfo=bot.IST),
                    scale=0.5,
                )
                s_pb2, s_sig2 = _make_pe_signal_pair(
                    s_sig1[4],
                    datetime.datetime(2026, 12, 30, 11, 30, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 30, 11, 45, tzinfo=bot.IST),
                    scale=1.2,
                )
                nifty_bars.extend([n_pb2, n_sig2])
                sensex_bars.extend([s_pb2, s_sig2])

                df_n2 = _build_15m_df(nifty_bars)
                df_s2 = _build_15m_df(sensex_bars)
                self.assertEqual(bot.evaluate_bar(bot.prepare_indicators(df_n2), len(df_n2) - 1)["raw_signal"], "PE")

                bot.process_dual_index_alerts(
                    fyers, df_n2, state, datetime.datetime(2026, 12, 30, 12, 0, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s2},
                )
                self.assertEqual(len(sent_msgs), 2)
                n_cont, s_cont = sent_msgs[0], sent_msgs[1]
                self.assertEqual(len(n_cont.splitlines()), 2)
                self.assertIn("NIFTY 50 — PE TREND CONTINUING", n_cont)
                self.assertIn("25500 PE @ ₹160.00", n_cont)
                self.assertIn("Target: 25,500 S1", n_cont)
                self.assertEqual(len(s_cont.splitlines()), 2)
                self.assertIn("SENSEX — PE TREND CONTINUING", s_cont)
                _assert_valid_telegram_html(self, n_cont)
                _assert_valid_telegram_html(self, s_cont)

                # Re-running the exact same 11:45 bar must dedupe cleanly (0 new messages)
                sent_msgs.clear()
                bot.process_dual_index_alerts(
                    fyers, df_n2, state, datetime.datetime(2026, 12, 30, 12, 1, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s2},
                )
                self.assertEqual(sent_msgs, [])

                # --- Bar 3: 13:00 Bar hits S1 (25,500) on NIFTY -> One-time 3-line FOMO LOCK ON ---
                sent_msgs.clear()
                nifty_bars.append((datetime.datetime(2026, 12, 30, 13, 0, tzinfo=bot.IST), 25575.0, 25578.0, 25495.0, 25525.0))
                sensex_bars.append((datetime.datetime(2026, 12, 30, 13, 0, tzinfo=bot.IST), 83900.0, 83910.0, 83850.0, 83870.0))
                df_n3 = _build_15m_df(nifty_bars)
                df_s3 = _build_15m_df(sensex_bars)

                bot.process_dual_index_alerts(
                    fyers, df_n3, state, datetime.datetime(2026, 12, 30, 13, 15, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s3},
                )
                self.assertEqual(len(sent_msgs), 1)
                fomo_msg = sent_msgs[0]
                self.assertEqual(len(fomo_msg.splitlines()), 3)
                self.assertIn("FOMO LOCK ON — NIFTY 50 BEAR MOVE DONE", fomo_msg)
                self.assertIn("Spot hit S1 (25,500)", fomo_msg)
                self.assertIn("Close app / Kill Switch", fomo_msg)
                self.assertTrue(state["fomo_state"]["NSE:NIFTY50-INDEX"]["bear_done"])
                self.assertTrue(state["fomo_state"]["NSE:NIFTY50-INDEX"]["bear_alerted"])
                _assert_valid_telegram_html(self, fomo_msg)

                # --- Bar 4: 14:30 Late PE Signal after S1 hit -> 2-line IGNORED ---
                sent_msgs.clear()
                # Add a gentle consolidation candle, then trigger 14:30 PE signal
                nifty_bars.append((datetime.datetime(2026, 12, 30, 14, 0, tzinfo=bot.IST), 25525.0, 25548.0, 25522.0, 25544.0))
                n_pb4, n_sig4 = _make_pe_signal_pair(
                    25544.0,
                    datetime.datetime(2026, 12, 30, 14, 15, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 30, 14, 30, tzinfo=bot.IST),
                    scale=0.6,
                )
                nifty_bars.extend([n_pb4, n_sig4])
                df_n4 = _build_15m_df(nifty_bars)
                self.assertEqual(bot.evaluate_bar(bot.prepare_indicators(df_n4), len(df_n4) - 1)["raw_signal"], "PE")

                bot.process_dual_index_alerts(
                    fyers, df_n4, state, datetime.datetime(2026, 12, 30, 14, 45, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s3},
                )
                self.assertEqual(len(sent_msgs), 1)
                ign_msg = sent_msgs[0]
                self.assertEqual(len(ign_msg.splitlines()), 2)
                self.assertIn("NIFTY 50 — PE IGNORED", ign_msg)
                self.assertIn("14:30 IST", ign_msg)
                self.assertIn("FOMO Lock Active: Primary S1 move already done", ign_msg)
                _assert_valid_telegram_html(self, ign_msg)

                # Shadow Mode CSV row was still recorded for every NIFTY signal (Fresh + Continuing + Ignored = 3 rows)
                with open(bot.HEALTH_JOURNAL_CSV, encoding="utf-8", newline="") as fh:
                    csv_rows = list(csv.DictReader(fh))
                self.assertEqual(len(csv_rows), 3)
                self.assertEqual(list(csv_rows[0].keys()), bot.HEALTH_JOURNAL_HEADERS)

                # Reload state on same day preserves FOMO + alerted dirs; next IST day resets cleanly
                reloaded = bot.load_bot_state("2026-12-30")
                self.assertTrue(reloaded["fomo_state"]["NSE:NIFTY50-INDEX"]["bear_done"])
                self.assertTrue(reloaded["alerted_dirs_by_symbol"]["NSE:NIFTY50-INDEX"]["PE"])

                next_day = bot.load_bot_state("2026-12-31")
                self.assertEqual(next_day["fomo_state"], {})
                self.assertEqual(next_day["alerted_dirs_by_symbol"], {})
                self.assertEqual(next_day["last_alert_bar_by_symbol"], {})
        finally:
            bot.STATE_PATH = orig_state
            bot.HEALTH_JOURNAL_CSV = orig_csv
            bot.send_telegram = orig_tg
            bot.FOMO_LOCK_ENABLED = orig_fomo

    def test_cross_index_divergence_and_zero_sensex_orders_in_test_b_slot(self):
        orig_state = bot.STATE_PATH
        orig_csv = bot.HEALTH_JOURNAL_CSV
        orig_tg = bot.send_telegram
        sent_msgs = []
        bot.send_telegram = lambda m: (sent_msgs.append(m), True)[1]
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")
                state = bot.load_bot_state("2026-12-31")  # Thursday (Test-B active!)
                state["cpr_blueprints"] = {
                    "NSE:NIFTY50-INDEX": {
                        "daily": {
                            "pdh": 25800.0, "pdl": 25400.0, "pdc": 25550.0,
                            "pivot": 25583.3, "bc": 25540.0, "tc": 25570.0,
                            "width": 30.0, "r1": 25900.0, "s1": 25300.0,
                        },
                        "width_label": "NARROW",
                    },
                    "BSE:SENSEX-INDEX": {
                        "daily": {
                            "pdh": 84500.0, "pdl": 83800.0, "pdc": 84100.0,
                            "pivot": 84133.3, "bc": 84100.0, "tc": 84166.7,
                            "width": 66.7, "r1": 84466.7, "s1": 83766.7,
                        },
                        "width_label": "NORMAL",
                    },
                }

                # NIFTY bullish trend above TC=25570, SENSEX bearish below BC=84100 -> Divergence!
                t0 = datetime.datetime(2026, 12, 30, 9, 15, tzinfo=bot.IST)
                n_bars = _generate_warmup_bars(t0, 34, base_price=25440.0, step=4.0, spread=6.0)
                s_bars = _generate_warmup_bars(t0, 34, base_price=84450.0, step=-12.0, spread=15.0)
                d31 = datetime.datetime(2026, 12, 31, 10, 45, tzinfo=bot.IST)
                n_bars.append((d31, 25580.0, 25588.0, 25575.0, 25585.0))
                s_bars.append((d31, 84030.0, 84035.0, 83990.0, 84000.0))

                n_pb, n_sig = _make_ce_signal_pair(
                    25585.0,
                    datetime.datetime(2026, 12, 31, 11, 0, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 31, 11, 15, tzinfo=bot.IST),
                    scale=0.5,
                )
                n_bars.extend([n_pb, n_sig])
                # SENSEX stays BEAR below BC=84100 without emitting a signal
                s_bars.append((datetime.datetime(2026, 12, 31, 11, 0, tzinfo=bot.IST), 84000.0, 84005.0, 83975.0, 83985.0))
                s_bars.append((datetime.datetime(2026, 12, 31, 11, 15, tzinfo=bot.IST), 83985.0, 83990.0, 83960.0, 83970.0))

                df_n = _build_15m_df(n_bars)
                df_s = _build_15m_df(s_bars)
                self.assertEqual(bot.evaluate_bar(bot.prepare_indicators(df_n), len(df_n) - 1)["raw_signal"], "CE")

                fyers = MockDualIndexFyers(nifty_opt_ltp=150.0)
                bot.process_dual_index_alerts(
                    fyers, df_n, state, datetime.datetime(2026, 12, 31, 11, 30, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s},
                )
                self.assertEqual(len(sent_msgs), 1)
                msg = sent_msgs[0]
                self.assertIn("Verdict: 🟡 CAUTION — INDEX DIVERGENCE", msg)
                self.assertIn("Sync: SENSEX BEAR ⚠️", msg)
                self.assertEqual(fyers.place_order_calls, [])
                _assert_valid_telegram_html(self, msg)
        finally:
            bot.STATE_PATH = orig_state
            bot.HEALTH_JOURNAL_CSV = orig_csv
            bot.send_telegram = orig_tg

    def test_morning_cpr_plan_and_weather_card_dual_index_and_html_safety(self):
        orig_state = bot.STATE_PATH
        orig_tg = bot.send_telegram
        orig_fetch = bot.cpr_scanner.fetch_daily_candles
        sent_msgs = []
        bot.send_telegram = lambda m: (sent_msgs.append(m), True)[1]
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                state = bot.load_bot_state("2026-12-31")

                def fake_daily(fyers, sym, days=90):
                    base = 25600.0 if "NIFTY" in sym else 84000.0
                    rows = []
                    for i in range(22):
                        d = datetime.date(2026, 12, 1) + datetime.timedelta(days=i)
                        if d.weekday() > 4:
                            continue
                        rows.append({
                            "trade_date": d,
                            "high": base + 120.0,
                            "low": base - 100.0,
                            "close": base + 40.0,
                        })
                    return pd.DataFrame(rows)

                bot.cpr_scanner.fetch_daily_candles = fake_daily
                now_cpr = datetime.datetime(2026, 12, 31, 9, 10, tzinfo=bot.IST)
                self.assertTrue(bot.maybe_send_cpr_blueprint(object(), state, now_cpr))
                self.assertEqual(len(sent_msgs), 1)
                cpr_msg = sent_msgs[0]
                self.assertIn("09:10 MORNING CPR PLAN (31 Dec 2026)", cpr_msg)
                self.assertIn("📌 <b>NIFTY 50</b>", cpr_msg)
                self.assertIn("📌 <b>SENSEX</b>", cpr_msg)
                self.assertIn("No-Trade Zone:", cpr_msg)
                self.assertIn("Bull Above:", cpr_msg)
                self.assertIn("Bear Below:", cpr_msg)
                self.assertNotIn("Weekly", cpr_msg)
                self.assertNotIn("Monthly", cpr_msg)
                _assert_valid_telegram_html(self, cpr_msg)
                self.assertIn("-> Target:", html_lib.unescape(cpr_msg))

                # 10:55 Pre-Window Brief uses cached NIFTY CPR to display Inside/Above/Below CPR
                sent_msgs.clear()

                class MockWeatherFyers:
                    def optionchain(self, data):
                        return {
                            "s": "ok",
                            "data": {
                                "callOi": 12000000,
                                "putOi": 15000000,
                                "expiryData": [{"date": "31-12-2026", "expiry": "1767180000"}],
                                "indiavixData": {"ltp": 13.8, "ltpchp": -2.1},
                                "optionsChain": [
                                    {"symbol": "NSE:NIFTY50-INDEX", "strike_price": -1, "ltp": 25610.0},
                                    {"symbol": "NSE:NIFTY26D3125500PE", "option_type": "PE", "strike_price": 25500, "ltp": 70.0, "oi": 14500000, "oichp": 4.0},
                                    {"symbol": "NSE:NIFTY26D3125800CE", "option_type": "CE", "strike_price": 25800, "ltp": 65.0, "oi": 16200000, "oichp": 5.0},
                                    {"symbol": "NSE:NIFTY26D3125600CE", "option_type": "CE", "strike_price": 25600, "ltp": 140.0, "oi": 8000000, "greeks": {"delta": 0.52, "theta": -11.0, "gamma": 0.0008, "vega": 11.0, "iv": 13.5}},
                                    {"symbol": "NSE:NIFTY26D3125600PE", "option_type": "PE", "strike_price": 25600, "ltp": 135.0, "oi": 8200000, "greeks": {"delta": -0.48, "theta": -10.5, "gamma": 0.0008, "vega": 11.0, "iv": 13.8}},
                                ],
                            },
                        }

                now_w = datetime.datetime(2026, 12, 31, 10, 55, tzinfo=bot.IST)
                self.assertTrue(bot.maybe_send_weather_card(MockWeatherFyers(), state, now_w))
                self.assertEqual(len(sent_msgs), 1)
                w_msg = sent_msgs[0]
                self.assertIn("10:55 PRE-WINDOW BRIEF (NIFTY)", w_msg)
                self.assertIn("(Inside CPR)", w_msg)
                self.assertIn("Walls: Support 25,500 | Resistance 25,800 (300 pt room)", w_msg)
                self.assertNotIn("16,200,000", w_msg)
                self.assertNotIn("Gamma", w_msg)
                self.assertNotIn("Vega", w_msg)
                self.assertNotIn("Θ%/d", w_msg)
                _assert_valid_telegram_html(self, w_msg)

                # Dynamic reason strings with <&> are properly escaped
                w_tricky = {
                    "regime": "🔴 CHOP-TRAP",
                    "reasons": ["VIX < -8% & Spread > 2.0"],
                    "spot": 25750.0,
                    "vix_ltp": 12.0,
                    "vix_chp": -9.0,
                    "sup_wall": None,
                    "res_wall": None,
                    "wall_room_pts": None,
                    "pcr": None,
                    "implied_low": None,
                    "implied_high": None,
                }
                tricky_card = bot.format_weather_card(w_tricky, "31-12-2026", cpr_blueprint=state["cpr_blueprints"]["NSE:NIFTY50-INDEX"], now_ist=now_w)
                self.assertIn("VIX &lt; -8% &amp; Spread &gt; 2.0", tricky_card)
                _assert_valid_telegram_html(self, tricky_card)
        finally:
            bot.STATE_PATH = orig_state
            bot.send_telegram = orig_tg
            bot.cpr_scanner.fetch_daily_candles = orig_fetch

    def test_fomo_lock_disabled_allows_trend_continuing(self):
        orig_state = bot.STATE_PATH
        orig_csv = bot.HEALTH_JOURNAL_CSV
        orig_tg = bot.send_telegram
        orig_fomo = bot.FOMO_LOCK_ENABLED
        sent_msgs = []
        bot.send_telegram = lambda m: (sent_msgs.append(m), True)[1]
        bot.FOMO_LOCK_ENABLED = False
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")
                state = bot.load_bot_state("2026-12-31")
                state["cpr_blueprints"] = {
                    "NSE:NIFTY50-INDEX": {
                        "daily": {
                            "pdh": 25800.0, "pdl": 25550.0, "pdc": 25600.0,
                            "pivot": 25650.0, "bc": 25620.0, "tc": 25680.0,
                            "width": 60.0, "r1": 25750.0, "s1": 25500.0,
                        },
                        "width_label": "NORMAL",
                    },
                }
                state["alerted_dirs_by_symbol"] = {"NSE:NIFTY50-INDEX": {"CE": False, "PE": True}}

                t0 = datetime.datetime(2026, 12, 30, 9, 15, tzinfo=bot.IST)
                bars = _generate_warmup_bars(t0, 34, base_price=25670.0, step=-2.0, spread=8.0)
                # Bar touches S1=25500, then emits PE signal while FOMO_LOCK_ENABLED=False
                bars.append((datetime.datetime(2026, 12, 31, 10, 45, tzinfo=bot.IST), bars[-1][4], bars[-1][4] + 4.0, 25490.0, bars[-1][4] - 2.0))
                pb, sig = _make_pe_signal_pair(
                    bars[-1][4],
                    datetime.datetime(2026, 12, 31, 11, 0, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 31, 11, 15, tzinfo=bot.IST),
                    scale=0.6,
                )
                bars.extend([pb, sig])
                df_n = _build_15m_df(bars)
                self.assertEqual(bot.evaluate_bar(bot.prepare_indicators(df_n), len(df_n) - 1)["raw_signal"], "PE")

                orig_syms = bot.ALERT_SCAN_SYMBOLS
                bot.ALERT_SCAN_SYMBOLS = ["NSE:NIFTY50-INDEX"]
                try:
                    fyers = MockDualIndexFyers(nifty_opt_ltp=155.0)
                    bot.process_dual_index_alerts(
                        fyers, df_n, state, datetime.datetime(2026, 12, 31, 11, 30, 5, tzinfo=bot.IST)
                    )
                finally:
                    bot.ALERT_SCAN_SYMBOLS = orig_syms

                self.assertEqual(len(sent_msgs), 1)
                self.assertIn("TREND CONTINUING", sent_msgs[0])
                self.assertNotIn("FOMO LOCK", sent_msgs[0])
                self.assertNotIn("IGNORED", sent_msgs[0])
        finally:
            bot.STATE_PATH = orig_state
            bot.HEALTH_JOURNAL_CSV = orig_csv
            bot.send_telegram = orig_tg
            bot.FOMO_LOCK_ENABLED = orig_fomo

    def test_sensex_single_fetch_quota_propagation_and_fomo_sequence(self):
        orig_state = bot.STATE_PATH
        orig_csv = bot.HEALTH_JOURNAL_CSV
        orig_tg = bot.send_telegram
        orig_fetch = bot.fetch_completed_15m_candles
        orig_sleep = bot.time.sleep
        sent_msgs = []
        fetch_calls = []
        bot.send_telegram = lambda m: (sent_msgs.append(m), True)[1]
        bot.time.sleep = lambda s: None
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")
                state = bot.load_bot_state("2026-12-31")
                state["cpr_blueprints"] = {
                    "NSE:NIFTY50-INDEX": {
                        "daily": {"pdh": 25800.0, "pdl": 25400.0, "pivot": 25580.0, "bc": 25550.0, "tc": 25610.0, "r1": 25900.0, "s1": 25300.0},
                        "width_label": "NORMAL",
                    },
                    "BSE:SENSEX-INDEX": {
                        "daily": {"pdh": 84600.0, "pdl": 83800.0, "pivot": 84050.0, "bc": 84000.0, "tc": 84100.0, "r1": 84500.0, "s1": 83600.0},
                        "width_label": "NORMAL",
                    },
                }

                # NIFTY stays neutral inside CPR (no signal)
                t0 = datetime.datetime(2026, 12, 30, 9, 15, tzinfo=bot.IST)
                n_bars = _generate_warmup_bars(t0, 35, base_price=25575.0, step=0.0, spread=5.0)
                df_n = _build_15m_df(n_bars + [(datetime.datetime(2026, 12, 31, 11, 15, tzinfo=bot.IST), 25575.0, 25582.0, 25570.0, 25576.0)])

                # SENSEX triggers CE above TC=84100, then hits R1=84500, then ignores next CE
                s_bars = _generate_warmup_bars(t0, 34, base_price=84020.0, step=5.0, spread=15.0)
                s_bars.append((datetime.datetime(2026, 12, 31, 10, 45, tzinfo=bot.IST), s_bars[-1][4], s_bars[-1][4] + 15.0, s_bars[-1][4] - 10.0, s_bars[-1][4] + 5.0))
                s_pb1, s_sig1 = _make_ce_signal_pair(
                    s_bars[-1][4],
                    datetime.datetime(2026, 12, 31, 11, 0, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 31, 11, 15, tzinfo=bot.IST),
                    scale=1.5,
                )
                s_bars.extend([s_pb1, s_sig1])
                df_s_current = _build_15m_df(s_bars)

                def fake_fetch(fyers, symbol=bot.SPOT_SYMBOL, lookback_days=10):
                    fetch_calls.append(symbol)
                    return df_s_current

                bot.fetch_completed_15m_candles = fake_fetch
                fyers = MockDualIndexFyers()

                # 1. Single fetch for SENSEX (0 fetches for NIFTY since nifty_df is reused)
                bot.process_dual_index_alerts(fyers, df_n, state, datetime.datetime(2026, 12, 31, 11, 30, 5, tzinfo=bot.IST))
                self.assertEqual(fetch_calls, ["BSE:SENSEX-INDEX"])
                self.assertEqual(fyers.place_order_calls, [])
                self.assertEqual(fyers.optionchain_calls, [])
                self.assertEqual(fyers.depth_calls, [])
                self.assertEqual(len(sent_msgs), 1)
                self.assertIn("SENSEX — CE SETUP (11:15 IST) [READ-ONLY]", sent_msgs[0])
                _assert_valid_telegram_html(self, sent_msgs[0])

                # 2. SENSEX wick touches R1=84500 -> FOMO LOCK ON; later CE signal -> 2-line IGNORED
                sent_msgs.clear()
                s_bars.append((datetime.datetime(2026, 12, 31, 12, 0, tzinfo=bot.IST), s_sig1[4], 84510.0, s_sig1[4] - 5.0, s_sig1[4] + 35.0))
                s_pb2, s_sig2 = _make_ce_signal_pair(
                    s_sig1[4] + 35.0,
                    datetime.datetime(2026, 12, 31, 12, 15, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 31, 12, 30, tzinfo=bot.IST),
                    scale=1.5,
                )
                s_bars.extend([s_pb2, s_sig2])
                df_s_current = _build_15m_df(s_bars)
                self.assertEqual(bot.evaluate_bar(bot.prepare_indicators(df_s_current), len(df_s_current) - 1)["raw_signal"], "CE")
                bot.process_dual_index_alerts(fyers, df_n, state, datetime.datetime(2026, 12, 31, 12, 45, 5, tzinfo=bot.IST))
                self.assertEqual(len(sent_msgs), 2)
                self.assertIn("FOMO LOCK ON — SENSEX BULL MOVE DONE", sent_msgs[0])
                self.assertIn("Spot hit R1 (84,500)", sent_msgs[0])
                self.assertEqual(len(sent_msgs[1].splitlines()), 2)
                self.assertIn("SENSEX — CE IGNORED", sent_msgs[1])
                _assert_valid_telegram_html(self, sent_msgs[0])
                _assert_valid_telegram_html(self, sent_msgs[1])

                # 3. -360 daily quota error from SENSEX fetch propagates up to circuit breaker
                def quota_fetch(fyers, symbol=bot.SPOT_SYMBOL, lookback_days=10):
                    raise RuntimeError("History API error: {'code': -360, 'message': '5,000 requests/day limit reached'}")

                bot.fetch_completed_15m_candles = quota_fetch
                with self.assertRaises(RuntimeError):
                    bot.process_dual_index_alerts(fyers, df_n, state, datetime.datetime(2026, 12, 31, 13, 0, 5, tzinfo=bot.IST))
        finally:
            bot.STATE_PATH = orig_state
            bot.HEALTH_JOURNAL_CSV = orig_csv
            bot.send_telegram = orig_tg
            bot.fetch_completed_15m_candles = orig_fetch
            bot.time.sleep = orig_sleep

    def test_run_bot_loop_reuses_health_and_fomo_lock_never_blocks_test_b(self):
        orig_state = bot.STATE_PATH
        orig_csv = bot.HEALTH_JOURNAL_CSV
        orig_tg = bot.send_telegram
        orig_fetch = bot.fetch_completed_15m_candles
        orig_sleep = bot.time.sleep
        orig_dt = bot.datetime
        orig_audit = bot.audit_recent_signals
        orig_tm = bot.TokenManager
        orig_live = bot.LIVE_MODE
        orig_fomo = bot.FOMO_LOCK_ENABLED

        sent_msgs = []
        bot.send_telegram = lambda m: (sent_msgs.append(m), True)[1]
        bot.LIVE_MODE = False
        bot.FOMO_LOCK_ENABLED = True
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")

                # Thursday 11:30:05 IST -> Test-B window active, NIFTY S1 already hit (FOMO Lock active!)
                fixed_now = orig_dt(2026, 12, 31, 11, 30, 5, tzinfo=bot.IST)

                class FakeDatetime(orig_dt):
                    @classmethod
                    def now(cls, tz=None):
                        return fixed_now

                state_seed = bot._default_bot_state("2026-12-31")
                state_seed["last_cpr_date"] = "2026-12-31"
                state_seed["last_cpr_attempt_date"] = "2026-12-31"
                state_seed["last_weather_date"] = "2026-12-31"
                state_seed["cpr_blueprints"] = {
                    "NSE:NIFTY50-INDEX": {
                        "daily": {
                            "pdh": 25800.0, "pdl": 25550.0, "pdc": 25600.0,
                            "pivot": 25650.0, "bc": 25620.0, "tc": 25680.0,
                            "width": 60.0, "r1": 25750.0, "s1": 25500.0,
                        },
                        "width_label": "NORMAL",
                    },
                    "BSE:SENSEX-INDEX": {
                        "daily": {
                            "pdh": 84500.0, "pdl": 83800.0, "pdc": 83950.0,
                            "pivot": 84083.3, "bc": 84016.7, "tc": 84150.0,
                            "width": 133.3, "r1": 84366.7, "s1": 83666.7,
                        },
                        "width_label": "NORMAL",
                    },
                }
                bot.save_bot_state(state_seed)

                # Build NIFTY with an earlier S1 touch (25495 <= 25500) AND an 11:15 PE signal,
                # and SENSEX with a clean 11:15 PE signal (no S1 touch yet).
                t0 = orig_dt(2026, 12, 30, 9, 15, tzinfo=bot.IST)
                n_bars = _generate_warmup_bars(t0, 34, base_price=25670.0, step=-2.0, spread=8.0)
                s_bars = _generate_warmup_bars(t0, 34, base_price=84150.0, step=-6.0, spread=20.0)
                n_bars.append((orig_dt(2026, 12, 31, 10, 45, tzinfo=bot.IST), n_bars[-1][4], n_bars[-1][4] + 4.0, 25495.0, n_bars[-1][4] - 2.0))
                s_bars.append((orig_dt(2026, 12, 31, 10, 45, tzinfo=bot.IST), s_bars[-1][4], s_bars[-1][4] + 10.0, s_bars[-1][4] - 20.0, s_bars[-1][4] - 10.0))
                n_pb, n_sig = _make_pe_signal_pair(
                    n_bars[-1][4],
                    orig_dt(2026, 12, 31, 11, 0, tzinfo=bot.IST),
                    orig_dt(2026, 12, 31, 11, 15, tzinfo=bot.IST),
                    scale=0.6,
                )
                s_pb, s_sig = _make_pe_signal_pair(
                    s_bars[-1][4],
                    orig_dt(2026, 12, 31, 11, 0, tzinfo=bot.IST),
                    orig_dt(2026, 12, 31, 11, 15, tzinfo=bot.IST),
                    scale=1.5,
                )
                n_bars.extend([n_pb, n_sig])
                s_bars.extend([s_pb, s_sig])
                df_n = _build_15m_df(n_bars)
                df_s = _build_15m_df(s_bars)

                fyers = MockDualIndexFyers(nifty_opt_ltp=160.0)

                class FakeTokenManager:
                    loaded_token = "tok123"
                    def ensure_valid_fyers_client(self, now_ist, notify_telegram=True):
                        return fyers

                def fake_fetch(fy, symbol=bot.SPOT_SYMBOL, lookback_days=10):
                    return df_s if symbol == "BSE:SENSEX-INDEX" else df_n

                sleep_calls = {"n": 0}
                def fake_sleep(sec):
                    sleep_calls["n"] += 1
                    # Break cleanly on the end-of-iteration sleep after 1 full bar + exec pass
                    if sec >= 1.0:
                        raise KeyboardInterrupt()

                bot.datetime = FakeDatetime
                bot.TokenManager = FakeTokenManager
                bot.audit_recent_signals = lambda fy, days=1, send_tg=False: []
                bot.fetch_completed_15m_candles = fake_fetch
                bot.time.sleep = fake_sleep

                bot.run_bot()

                # 1. Exactly 3 optionchain calls:
                #    - 1 in _select_option_for_journal_with_expiry
                #    - 1 in evaluate_buyer_health (from journal; REUSED by need_exec!)
                #    - 1 in _select_option_contract_with_expiry
                #    ZERO duplicate evaluate_buyer_health optionchain/depth calls!
                self.assertEqual(len(fyers.optionchain_calls), 3)
                self.assertEqual(len(fyers.depth_calls), 1)
                self.assertEqual(fyers.place_order_calls, [])

                # 2. FOMO Lock alerted + IGNORED NIFTY alert sent + SENSEX fresh card sent,
                #    AND Test-B paper trade STILL executed!
                joined = "\n---\n".join(sent_msgs)
                self.assertIn("FOMO LOCK ON — NIFTY 50 BEAR MOVE DONE", joined)
                self.assertIn("NIFTY 50 — PE IGNORED", joined)
                self.assertIn("SENSEX — PE SETUP (11:15 IST) [READ-ONLY]", joined)
                self.assertIn("BUY PE EXECUTED (PAPER)", joined)

                final_state = bot.load_bot_state("2026-12-31")
                self.assertIsNotNone(final_state["active_trade"])
                self.assertEqual(final_state["active_trade"]["side"], "PE")
                self.assertEqual(final_state["last_checked_bar"], n_sig[0].isoformat())
        finally:
            bot.STATE_PATH = orig_state
            bot.HEALTH_JOURNAL_CSV = orig_csv
            bot.send_telegram = orig_tg
            bot.fetch_completed_15m_candles = orig_fetch
            bot.time.sleep = orig_sleep
            bot.datetime = orig_dt
            bot.audit_recent_signals = orig_audit
            bot.TokenManager = orig_tm
            bot.LIVE_MODE = orig_live
            bot.FOMO_LOCK_ENABLED = orig_fomo

    def test_upgrade_restart_dedupes_nifty_while_scanning_sensex_and_custom_symbols(self):
        orig_state = bot.STATE_PATH
        orig_csv = bot.HEALTH_JOURNAL_CSV
        orig_tg = bot.send_telegram
        orig_syms = bot.ALERT_SCAN_SYMBOLS
        sent_msgs = []
        bot.send_telegram = lambda m: (sent_msgs.append(m), True)[1]
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")

                t0 = datetime.datetime(2026, 12, 30, 9, 15, tzinfo=bot.IST)
                n_bars = _generate_warmup_bars(t0, 34, base_price=25670.0, step=-2.0, spread=8.0)
                s_bars = _generate_warmup_bars(t0, 34, base_price=84150.0, step=-6.0, spread=20.0)
                n_bars.append((datetime.datetime(2026, 12, 31, 10, 45, tzinfo=bot.IST), n_bars[-1][4], n_bars[-1][4] + 4.0, n_bars[-1][4] - 8.0, n_bars[-1][4] - 4.0))
                s_bars.append((datetime.datetime(2026, 12, 31, 10, 45, tzinfo=bot.IST), s_bars[-1][4], s_bars[-1][4] + 10.0, s_bars[-1][4] - 20.0, s_bars[-1][4] - 10.0))
                n_pb, n_sig = _make_pe_signal_pair(
                    n_bars[-1][4],
                    datetime.datetime(2026, 12, 31, 11, 0, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 31, 11, 15, tzinfo=bot.IST),
                    scale=0.6,
                )
                s_pb, s_sig = _make_pe_signal_pair(
                    s_bars[-1][4],
                    datetime.datetime(2026, 12, 31, 11, 0, tzinfo=bot.IST),
                    datetime.datetime(2026, 12, 31, 11, 15, tzinfo=bot.IST),
                    scale=1.5,
                )
                n_bars.extend([n_pb, n_sig])
                s_bars.extend([s_pb, s_sig])
                df_n = _build_15m_df(n_bars)
                df_s = _build_15m_df(s_bars)
                bar_iso = n_sig[0].isoformat()

                # 1. Legacy mid-day upgrade: last_journal_bar already set, last_alert_bar_by_symbol empty
                bot.atomic_write_json(bot.STATE_PATH, {
                    "date": "2026-12-31",
                    "active_trade": None,
                    "daily_locked": False,
                    "last_journal_bar": bar_iso,
                    "cpr_blueprints": {
                        "NSE:NIFTY50-INDEX": {"daily": {"bc": 25620.0, "tc": 25680.0, "r1": 25750.0, "s1": 25500.0}, "width_label": "NORMAL"},
                        "BSE:SENSEX-INDEX": {"daily": {"bc": 84016.7, "tc": 84150.0, "r1": 84366.7, "s1": 83666.7}, "width_label": "NORMAL"},
                    },
                })
                state = bot.load_bot_state("2026-12-31")
                fyers = MockDualIndexFyers()
                bot.process_dual_index_alerts(
                    fyers, df_n, state, datetime.datetime(2026, 12, 31, 11, 30, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s},
                )
                # Only SENSEX fires; NIFTY is NOT duplicated on upgrade restart!
                self.assertEqual(len(sent_msgs), 1)
                self.assertIn("SENSEX — PE SETUP", sent_msgs[0])
                self.assertIn("Sync: NIFTY BEAR ✅", sent_msgs[0])
                self.assertEqual(state["last_alert_bar_by_symbol"]["NSE:NIFTY50-INDEX"], bar_iso)

                # 2. Custom ALERT_SCAN_SYMBOLS omitting NIFTY still computes NIFTY sync bias for SENSEX
                sent_msgs.clear()
                bot.ALERT_SCAN_SYMBOLS = ["BSE:SENSEX-INDEX"]
                state2 = bot.load_bot_state("2026-12-31")
                state2["last_alert_bar_by_symbol"] = {}
                state2["alerted_dirs_by_symbol"] = {}
                bot.process_dual_index_alerts(
                    fyers, df_n, state2, datetime.datetime(2026, 12, 31, 11, 30, 5, tzinfo=bot.IST),
                    prefetched_dfs={"BSE:SENSEX-INDEX": df_s},
                )
                self.assertEqual(len(sent_msgs), 1)
                self.assertIn("Sync: NIFTY BEAR ✅", sent_msgs[0])

                # 3. FLAT_INVALID blueprint must not falsely trip FOMO Lock
                flat_bp = {"daily": {"bc": 25500.0, "tc": 25500.0, "r1": 25500.0, "s1": 25500.0}, "width_label": "FLAT_INVALID"}
                self.assertEqual(bot.update_fomo_state_from_bars("NSE:NIFTY50-INDEX", df_n, flat_bp, state2, datetime.date(2026, 12, 31)), [])

                # 4. Health note summarizes missing Delta/Theta accurately
                note = bot._summarize_health_note("UNHEALTHY", "UNHEALTHY", ["Delta unavailable", "Theta/LTP unavailable"])
                self.assertIn("Option delta unavailable", note)
                self.assertIn("Option theta unavailable", note)
                self.assertNotIn("outside 0.45-0.65", note)
        finally:
            bot.STATE_PATH = orig_state
            bot.HEALTH_JOURNAL_CSV = orig_csv
            bot.send_telegram = orig_tg
            bot.ALERT_SCAN_SYMBOLS = orig_syms


if __name__ == "__main__":
    unittest.main(verbosity=2)
