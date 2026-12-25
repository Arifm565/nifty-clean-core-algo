"""
Offline unit tests for 0fce1b6 reliability hardening:
- VIX ltpchp extraction without redundant quotes() call + WEATHER_IV_CRUSH_VIX_CHP reuse + pcr=None on callOi==0
- Safe get_live_ltps() per-item validation accepting midnight `tt` epochs
- Safe send_telegram() HTML preservation & >4096-char Malayalam line-boundary splitting
- 09:10 CPR upper cutoff (>=15:30 IST skipped) & non-spinning attempt persistence
- MARKET_HOLIDAYS=2026-12-25 skipping schedulers
- cpr_scanner pdh==pdl -> FLAT_INVALID & stale source_date warning
- daily_quota_alert_date persistence across restarts
- NIFTY-only option-chain & health-gate symbol guard
"""

import datetime
import html
import os
import re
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
import clean_core_fyers_v3 as bot  # noqa: E402
import cpr_scanner  # noqa: E402


class TestReliabilityHardening(unittest.TestCase):
    def test_buyer_health_ltpchp_no_quotes_and_pcr_none(self):
        sym = "NSE:NIFTY26D2925500CE"
        quotes_called = []

        class MockFyers:
            def optionchain(self, data):
                return {
                    "s": "ok",
                    "data": {
                        "callOi": 0,
                        "putOi": 40000,
                        "indiavixData": {"ltp": 12.1, "ltpchp": -9.2},
                        "optionsChain": [
                            {
                                "symbol": sym,
                                "option_type": "CE",
                                "strike_price": 25500,
                                "ltp": 150.0,
                                "oi": 0,
                                "oichp": 0.0,
                                "greeks": {"delta": 0.52, "theta": -11.0, "gamma": 0.0008, "vega": 11.2, "iv": 13.0},
                            }
                        ],
                    },
                }

            def depth(self, data):
                return {"s": "ok", "d": {sym: {"bids": [{"price": 149.5}], "ask": [{"price": 150.0}]}}}

            def quotes(self, data):
                quotes_called.append(data)
                raise AssertionError("quotes() must NOT be called when indiavixData.ltpchp is present")

        orig_crush = bot.WEATHER_IV_CRUSH_VIX_CHP
        try:
            bot.WEATHER_IV_CRUSH_VIX_CHP = -8.0
            oc_st, gr_st, reasons, metrics = bot.evaluate_buyer_health(MockFyers(), sym, "CE", 25490.0, 50.0, "")
            self.assertEqual(quotes_called, [])
            self.assertIsNone(metrics["pcr"])
            self.assertEqual(oc_st, "UNHEALTHY")
            self.assertEqual(gr_st, "HEALTHY")
            self.assertTrue(any("IV crush" in r and "-8.0%" in r for r in reasons))
        finally:
            bot.WEATHER_IV_CRUSH_VIX_CHP = orig_crush

    def test_nifty_only_guards_reject_sensex(self):
        class DummyFyers:
            def optionchain(self, data):
                raise AssertionError("Must not call API for non-NIFTY symbol")

        with self.assertRaises(ValueError):
            bot._fetch_option_chain_resp_with_expiry(DummyFyers(), symbol="BSE:SENSEX-INDEX")
        oc_st, gr_st, reasons, _ = bot.evaluate_buyer_health(
            DummyFyers(), "BSE:SENSEX26D2480000CE", "CE", 80000.0, 200.0, spot_symbol="BSE:SENSEX-INDEX"
        )
        self.assertEqual((oc_st, gr_st), ("UNHEALTHY", "UNHEALTHY"))
        self.assertIn("NIFTY-only", reasons[0])

    def test_get_live_ltps_per_item_validation_and_midnight_tt(self):
        class MockQuotes:
            def quotes(self, data):
                return {
                    "s": "ok",
                    "d": [
                        # Valid index quote with midnight UTC date epoch `tt` (must be ACCEPTED)
                        {"n": "NSE:NIFTY50-INDEX", "s": "ok", "v": {"lp": 25589.2, "tt": "1689206400"}},
                        {"n": "BAD_ERR", "s": "error", "v": {"lp": 100.0}},
                        {"n": "BAD_V", "s": "ok", "v": None},
                        {"n": "BAD_LP_ZERO", "s": "ok", "v": {"lp": 0}},
                        {"n": "BAD_LP_NEG", "s": "ok", "v": {"lp": -5.0}},
                        "not-a-dict",
                    ],
                }

        bot._QUOTE_WARN_LAST.clear()
        ltps = bot.get_live_ltps(MockQuotes(), ["NSE:NIFTY50-INDEX", "BAD_ERR"])
        self.assertEqual(ltps, {"NSE:NIFTY50-INDEX": 25589.2})

    def test_send_telegram_html_escape_and_oversized_malayalam_split(self):
        sent_payloads = []

        class FakeResp:
            status_code = 200
            text = "ok"

        orig_tok, orig_chat, orig_req = bot.TELEGRAM_BOT_TOKEN, bot.TELEGRAM_CHAT_ID, bot.requests
        try:
            bot.TELEGRAM_BOT_TOKEN = "valid_mock_token_123"
            bot.TELEGRAM_CHAT_ID = "123456789"
            bot.requests = types.SimpleNamespace(
                post=lambda url, json, timeout: (sent_payloads.append(json), FakeResp())[1]
            )

            # 1. Normal HTML stays intact while dynamic error string is escaped
            err_txt = "<Error & Co>"
            ok = bot.send_telegram(f"⚠️ <b>Bot Error:</b> {html.escape(err_txt)}")
            self.assertTrue(ok)
            self.assertEqual(sent_payloads[0]["parse_mode"], "HTML")
            self.assertIn("<b>Bot Error:</b> &lt;Error &amp; Co&gt;", sent_payloads[0]["text"])

            # 2. >4096-char Malayalam HTML message splits cleanly on line boundaries with NO parse_mode
            sent_payloads.clear()
            ml_line = "<b>മലയാളം</b> വിപണി നിരീക്ഷണം: നോ-ട്രേഡ് സോൺ (BC–TC) — ശാന്തമായി കാത്തിരിക്കുക.\n"
            long_msg = ml_line * 80  # > 5,000 chars
            self.assertGreater(len(long_msg), 4096)
            ok2 = bot.send_telegram(long_msg)
            self.assertTrue(ok2)
            self.assertGreaterEqual(len(sent_payloads), 2)
            for p in sent_payloads:
                self.assertNotIn("parse_mode", p)
                self.assertLessEqual(len(p["text"]), bot.TELEGRAM_SAFE_MAX_CHARS)
                self.assertNotIn("<b>", p["text"])
                self.assertIn("മലയാളം", p["text"])
        finally:
            bot.TELEGRAM_BOT_TOKEN, bot.TELEGRAM_CHAT_ID, bot.requests = orig_tok, orig_chat, orig_req

    def test_cpr_cutoff_non_spinning_and_holiday_guard(self):
        orig_state = bot.STATE_PATH
        orig_holidays = bot.MARKET_HOLIDAYS
        orig_fetch = bot.cpr_scanner.fetch_daily_candles
        orig_tg = bot.send_telegram
        fetch_calls = []
        sent_msgs = []
        bot.send_telegram = lambda msg: sent_msgs.append(msg)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                bot.MARKET_HOLIDAYS = {"2026-12-25"}

                def fail_fetch(fyers, sym, days=90):
                    fetch_calls.append(sym)
                    raise RuntimeError("Transient 502")

                bot.cpr_scanner.fetch_daily_candles = fail_fetch

                # 1. Evening restart >= 15:30 IST skips CPR Blueprint
                st = bot.load_bot_state("2026-12-23")
                self.assertFalse(bot.maybe_send_cpr_blueprint(object(), st, datetime.datetime(2026, 12, 23, 15, 30, tzinfo=bot.IST)))
                self.assertEqual(fetch_calls, [])

                # 2. Non-quota error sets last_cpr_attempt_date so second tick does NOT spin
                morning = datetime.datetime(2026, 12, 23, 9, 10, tzinfo=bot.IST)
                self.assertFalse(bot.maybe_send_cpr_blueprint(object(), st, morning))
                n_first = len(fetch_calls)
                self.assertGreater(n_first, 0)
                self.assertEqual(st["last_cpr_attempt_date"], "2026-12-23")
                self.assertFalse(bot.maybe_send_cpr_blueprint(object(), st, morning))
                self.assertEqual(len(fetch_calls), n_first)  # Did NOT re-call!

                # 3. Christmas holiday (2026-12-25 Fri) skips both CPR Blueprint and Weather Card
                xmas = datetime.datetime(2026, 12, 25, 10, 55, tzinfo=bot.IST)
                self.assertTrue(bot.is_market_holiday(xmas))
                st_x = bot.load_bot_state("2026-12-25")
                self.assertFalse(bot.maybe_send_cpr_blueprint(object(), st_x, xmas))
                self.assertFalse(bot.maybe_send_weather_card(object(), st_x, xmas))
                self.assertEqual(len(fetch_calls), n_first)
        finally:
            bot.STATE_PATH = orig_state
            bot.MARKET_HOLIDAYS = orig_holidays
            bot.cpr_scanner.fetch_daily_candles = orig_fetch
            bot.send_telegram = orig_tg

    def test_cpr_flat_bar_and_stale_source_date_and_weather_footer(self):
        # 1. Flat bar (pdh == pdl) -> FLAT_INVALID, NOT NARROW; stale source_date > 5d -> stale_data=True
        df_flat = pd.DataFrame([
            {"trade_date": datetime.date(2026, 12, 10), "high": 25500.0, "low": 25500.0, "close": 25500.0}
        ])
        bp = cpr_scanner.build_cpr_blueprint(df_flat, target_date=datetime.date(2026, 12, 22))
        self.assertEqual(bp["width_label"], "FLAT_INVALID")
        self.assertTrue(bp["flat_bar"])
        self.assertTrue(bp["stale_data"])
        st, reasons, _ = cpr_scanner.evaluate_cpr_context(25600.0, "CE", 50.0, bp)
        self.assertEqual(st, "YELLOW (CAUTION)")
        self.assertTrue(any("Flat/invalid" in r for r in reasons))
        self.assertTrue(any("Stale CPR" in r for r in reasons))
        card = cpr_scanner.format_cpr_blueprint_card("NSE:NIFTY50-INDEX", bp)
        self.assertIn("STALE DATA", card)
        self.assertIn("FLAT/INVALID BAR", card)

        # 2. Honest footer present on Weather Card
        w_html = bot.format_weather_card(
            {
                "regime": "🟢 CLEAR",
                "reasons": [],
                "spot": 25500.0,
                "pcr": None,
                "wall_room_pts": 300.0,
                "vix_ltp": 13.0,
                "vix_chp": 0.5,
                "straddle": 200.0,
                "implied_low": 25300.0,
                "implied_high": 25700.0,
                "res_wall": None,
                "sup_wall": None,
                "atm_ce": {},
                "atm_pe": {},
            },
            "29-12-2026",
        )
        self.assertIn("Not covered: Breaking news, RBI/Fed, FII/DII, NSE breadth.", w_html)

    def test_daily_quota_alert_date_persists_across_restarts(self):
        orig_state = bot.STATE_PATH
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")
                st = bot.load_bot_state("2026-12-22")
                self.assertIsNone(st["daily_quota_alert_date"])
                st["daily_quota_alert_date"] = "2026-12-22"
                bot.save_bot_state(st)

                reloaded = bot.load_bot_state("2026-12-22")
                self.assertEqual(reloaded["daily_quota_alert_date"], "2026-12-22")

                # Next trading day clears it cleanly
                next_day = bot.load_bot_state("2026-12-23")
                self.assertIsNone(next_day["daily_quota_alert_date"])
        finally:
            bot.STATE_PATH = orig_state

    def test_sanitize_order_tag_and_live_order_paths(self):
        # 1. Direct sanitizer edge cases
        self.assertEqual(bot._sanitize_order_tag("CCV32_CE"), "CCV32CE")
        self.assertEqual(bot._sanitize_order_tag("clean-core exit 1!"), "cleancoreexit1")
        self.assertEqual(len(bot._sanitize_order_tag("A" * 45)), 30)
        self.assertEqual(bot._sanitize_order_tag(""), "CleanCore")
        self.assertEqual(bot._sanitize_order_tag("___---   "), "CleanCore")
        self.assertEqual(bot._sanitize_order_tag("Untagged", fallback="CleanCoreEntry"), "CleanCoreEntry")
        self.assertEqual(bot._sanitize_order_tag("un_tagged", fallback="CleanCoreExit"), "CleanCoreExit")

        # 2. Verify every orderTag passed to mocked fyers.place_order() across entry & exit (limit + market fallback)
        captured_payloads = []
        order_seq = {"n": 0}

        class MockOrdersFyers:
            def place_order(self, data):
                captured_payloads.append(data)
                order_seq["n"] += 1
                # Reject the Limit exit (2nd call) so Market fallback (3rd call) also executes
                if order_seq["n"] == 2:
                    return {"s": "error", "code": -99, "message": "limit exit rejected"}
                return {"s": "ok", "id": f"OID{order_seq['n']}"}

            def orderbook(self):
                return {
                    "s": "ok",
                    "orderBook": [
                        {"id": f"OID{k}", "status": 2, "tradedPrice": 150.0, "message": "filled"}
                        for k in (1, 3)
                    ],
                }

        orig_live = bot.LIVE_MODE
        orig_poll = bot._poll_order_fill
        try:
            bot.LIVE_MODE = True
            bot._poll_order_fill = lambda fyers, oid, timeout_sec=bot.ORDER_FILL_TIMEOUT_SEC: ("FILLED", 150.0, "ok")
            mf = MockOrdersFyers()

            ok_in, px_in = bot.execute_verified_entry(mf, "NSE:NIFTY26D2925500CE", 65, 150.0, "CCV32_CE")
            self.assertTrue(ok_in)
            self.assertEqual(px_in, 150.0)

            ok_out, px_out = bot.execute_safe_exit(mf, "NSE:NIFTY26D2925500CE", 65, 150.0, "CCV32_EXIT")
            self.assertTrue(ok_out)
            self.assertEqual(px_out, 150.0)

            self.assertEqual(len(captured_payloads), 3)  # Entry Limit + Exit Limit + Exit Market fallback
            for payload in captured_payloads:
                tag = payload["orderTag"]
                self.assertIsNotNone(re.fullmatch(r"[A-Za-z0-9]{1,30}", tag), f"Invalid orderTag: {tag!r}")
                self.assertNotEqual(tag.lower(), "untagged")
                self.assertEqual(payload["qty"] % 65, 0)
                if payload["type"] == 2:
                    self.assertEqual(payload["limitPrice"], 0)
                    self.assertEqual(payload["stopPrice"], 0)
                elif payload["type"] == 1:
                    self.assertGreater(payload["limitPrice"], 0)
                    self.assertEqual(payload["stopPrice"], 0)
            self.assertEqual([p["orderTag"] for p in captured_payloads], ["CCV32CE", "CCV32EXIT", "CleanCoreMktExit"])
        finally:
            bot.LIVE_MODE = orig_live
            bot._poll_order_fill = orig_poll


if __name__ == "__main__":
    unittest.main(verbosity=2)
