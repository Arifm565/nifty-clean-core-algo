"""
Offline unit tests for the read-only 10:55 AM Option Chain Weather Card.
Uses mocked FYERS options-chain-v3 (greeks="1") responses (zero live API calls).
"""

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

import clean_core_fyers_v3 as bot  # noqa: E402


def _make_chain_resp(
    spot=25500.0,
    call_oi=100000,
    put_oi=105000,
    vix_ltp=13.5,
    vix_ltpchp=-1.2,
    res_strike=25700,
    sup_strike=25400,
    ce_ltp=140.0,
    pe_ltp=130.0,
    ce_theta=-12.0,
    pe_theta=-11.0,
    expiry_date="29-12-2026",
):
    return {
        "s": "ok",
        "data": {
            "callOi": call_oi,
            "putOi": put_oi,
            "expiryData": [{"date": expiry_date, "expiry": "1767000000"}],
            "indiavixData": {"ltp": vix_ltp, "ltpch": -0.16, "ltpchp": vix_ltpchp},
            "optionsChain": [
                {"symbol": "NSE:NIFTY50-INDEX", "strike_price": -1, "ltp": spot},
                {
                    "symbol": f"NSE:NIFTY26D29{int(sup_strike)}PE",
                    "option_type": "PE",
                    "strike_price": sup_strike,
                    "ltp": 85.0,
                    "oi": 90000,
                    "oich": 5000,
                    "oichp": 5.8,
                },
                {
                    "symbol": f"NSE:NIFTY26D29{int(res_strike)}CE",
                    "option_type": "CE",
                    "strike_price": res_strike,
                    "ltp": 80.0,
                    "oi": 95000,
                    "oich": 6000,
                    "oichp": 6.7,
                },
                {
                    "symbol": "NSE:NIFTY26D2925500CE",
                    "option_type": "CE",
                    "strike_price": 25500,
                    "ltp": ce_ltp,
                    "oi": 40000,
                    "oich": 2000,
                    "oichp": 5.2,
                    "greeks": {"delta": 0.53, "gamma": 0.0008, "theta": ce_theta, "vega": 11.5, "iv": 14.2},
                },
                {
                    "symbol": "NSE:NIFTY26D2925500PE",
                    "option_type": "PE",
                    "strike_price": 25500,
                    "ltp": pe_ltp,
                    "oi": 42000,
                    "oich": 2500,
                    "oichp": 6.3,
                    "greeks": {"delta": -0.47, "gamma": 0.0008, "theta": pe_theta, "vega": 11.5, "iv": 14.6},
                },
            ],
        },
    }


class MockFyersWeather:
    def __init__(self, resp=None, exc=None):
        self.resp = resp
        self.exc = exc
        self.calls = []

    def optionchain(self, data):
        self.calls.append(data)
        if self.exc is not None:
            raise self.exc
        return self.resp


class TestWeatherCard(unittest.TestCase):
    def test_clear_regime_and_card_format(self):
        resp = _make_chain_resp(res_strike=25700, sup_strike=25400, call_oi=100000, put_oi=105000, vix_ltpchp=-1.2)
        w = bot.build_option_chain_weather(resp)
        self.assertEqual(w["regime"], "🟢 CLEAR")
        self.assertEqual(w["wall_room_pts"], 300.0)
        self.assertEqual(w["pcr"], 1.05)
        self.assertEqual(w["straddle"], 270.0)
        self.assertEqual((w["implied_low"], w["implied_high"]), (25230.0, 25770.0))
        self.assertEqual(w["reasons"], [])

        bp_nifty = {
            "daily": {
                "bc": 25450.0,
                "tc": 25480.0,
                "pivot": 25465.0,
                "r1": 25600.0,
                "s1": 25350.0,
            }
        }
        thu_dt = datetime.datetime(2026, 12, 31, 10, 55, tzinfo=bot.IST)
        card = bot.format_weather_card(w, "29-12-2026", cpr_blueprint=bp_nifty, now_ist=thu_dt)
        self.assertIn("10:55 PRE-WINDOW BRIEF (NIFTY)", card)
        self.assertIn("Verdict: <b>🟢 CLEAR</b>", card)
        self.assertIn("25,500 (Above CPR)", card)
        self.assertIn("Walls: Support 25,400 | Resistance 25,700 (300 pt room)", card)
        self.assertIn("PCR: <b>1.05</b> | Expected Range: 25,230 – 25,770", card)
        self.assertIn("Watch 11:00–12:59 window. Skip inside 25,450–25,480.", card)
        self.assertIn("Not covered: Breaking news, RBI/Fed, FII/DII, NSE breadth.", card)
        # Ensure raw 8-digit OI counts and raw Greek lines (Gamma/Vega/Theta%/d) are removed
        self.assertNotIn("OI 95,000", card)
        self.assertNotIn("Vega", card)
        self.assertNotIn("Θ%/d", card)
        self.assertNotIn("Γ", card)
        self.assertLess(len(card), 3500)

        # Wednesday card shows observe-only plan
        wed_dt = datetime.datetime(2026, 12, 30, 10, 55, tzinfo=bot.IST)
        wed_card = bot.format_weather_card(w, "29-12-2026", cpr_blueprint=bp_nifty, now_ist=wed_dt)
        self.assertIn("Wednesday No-Trade Day (Observe Only).", wed_card)

    def test_chop_trap_tight_room_and_vix_crush(self):
        w_room = bot.build_option_chain_weather(_make_chain_resp(res_strike=25550, sup_strike=25450))
        self.assertEqual(w_room["regime"], "🔴 CHOP-TRAP")
        self.assertEqual(w_room["wall_room_pts"], 100.0)
        self.assertTrue(any("room" in r.lower() for r in w_room["reasons"]))

        w_vix = bot.build_option_chain_weather(_make_chain_resp(res_strike=25750, sup_strike=25350, vix_ltpchp=-8.5))
        self.assertEqual(w_vix["regime"], "🔴 CHOP-TRAP")
        self.assertTrue(any("vix" in r.lower() for r in w_vix["reasons"]))

    def test_cautious_extreme_pcr_and_high_theta(self):
        w_low = bot.build_option_chain_weather(_make_chain_resp(call_oi=100000, put_oi=55000))
        self.assertEqual(w_low["regime"], "🟡 CAUTIOUS")
        self.assertEqual(w_low["pcr"], 0.55)

        w_high = bot.build_option_chain_weather(_make_chain_resp(call_oi=100000, put_oi=165000))
        self.assertEqual(w_high["regime"], "🟡 CAUTIOUS")
        self.assertEqual(w_high["pcr"], 1.65)

        w_theta = bot.build_option_chain_weather(_make_chain_resp(ce_ltp=100.0, ce_theta=-30.0))
        self.assertEqual(w_theta["regime"], "🟡 CAUTIOUS")
        self.assertTrue(any("theta" in r.lower() for r in w_theta["reasons"]))

    def test_zero_call_oi_pcr_none_and_formatted_na(self):
        w = bot.build_option_chain_weather(_make_chain_resp(call_oi=0, put_oi=80000))
        self.assertIsNone(w["pcr"])
        html = bot.format_weather_card(w, "29-12-2026")
        self.assertIn("PCR: <b>N/A</b>", html)

    def test_scheduler_guards_legacy_state_and_daily_quota_propagation(self):
        orig_state = bot.STATE_PATH
        orig_tg = bot.send_telegram
        sent_msgs = []
        bot.send_telegram = lambda msg: sent_msgs.append(msg)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.STATE_PATH = os.path.join(tmpdir, "bot_state.json")

                # 1. Legacy bot_state.json missing last_weather_date loads cleanly
                bot.atomic_write_json(bot.STATE_PATH, {"date": "2026-12-23", "active_trade": None, "daily_locked": False})
                state = bot.load_bot_state("2026-12-23")
                self.assertIsNone(state["last_weather_date"])

                # 2. Skips after 15:30 IST (evening restart guard)
                mock_ok = MockFyersWeather(resp=_make_chain_resp())
                evening = datetime.datetime(2026, 12, 23, 15, 30, tzinfo=bot.IST)
                self.assertFalse(bot.maybe_send_weather_card(mock_ok, state, evening))
                self.assertEqual(len(mock_ok.calls), 0)

                # 3. Fires once at 10:55 IST (Wed allowed!) with exactly 1 call (strikecount=8, greeks="1")
                morning_wed = datetime.datetime(2026, 12, 23, 10, 55, tzinfo=bot.IST)
                self.assertTrue(bot.maybe_send_weather_card(mock_ok, state, morning_wed))
                self.assertEqual(len(mock_ok.calls), 1)
                self.assertEqual(mock_ok.calls[0]["strikecount"], 8)
                self.assertEqual(mock_ok.calls[0]["greeks"], "1")
                self.assertEqual(state["last_weather_date"], "2026-12-23")
                self.assertEqual(len(sent_msgs), 1)

                # 4. Dedupes when last_weather_date == today
                self.assertFalse(bot.maybe_send_weather_card(mock_ok, state, morning_wed))
                self.assertEqual(len(mock_ok.calls), 1)

                # 5. Propagates -360 daily quota error to bbaa55b circuit breaker
                state_q = {"date": "2026-12-24", "last_weather_date": None}
                thu = datetime.datetime(2026, 12, 24, 10, 55, tzinfo=bot.IST)
                mock_quota = MockFyersWeather(
                    exc=RuntimeError("Option Chain API error: {'code': -360, 'message': \"You've reached the Standard plan limit of 5,000 requests/day.\"}")
                )
                with self.assertRaises(RuntimeError):
                    bot.maybe_send_weather_card(mock_quota, state_q, thu)
                self.assertIsNone(state_q["last_weather_date"])
        finally:
            bot.STATE_PATH = orig_state
            bot.send_telegram = orig_tg


if __name__ == "__main__":
    unittest.main(verbosity=2)
