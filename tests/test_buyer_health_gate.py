"""
Offline unit tests for Buyer Health Gate (Option Chain + Greeks) in clean_core_fyers_v3.py.
Uses mocked FYERS optionchain + depth responses (zero live API calls).
"""

import datetime
import math
import os
import sys
import tempfile
import types
import unittest
from zoneinfo import ZoneInfo

# Stub packages absent in minimal local Windows venvs (Docker installs requirements.txt)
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


class MockFyers:
    def __init__(self, oc_resp: dict, depth_resp: dict):
        self.oc_resp = oc_resp
        self.depth_resp = depth_resp
        self.oc_calls = []
        self.depth_calls = []

    def optionchain(self, data):
        self.oc_calls.append(data)
        return self.oc_resp

    def depth(self, data):
        self.depth_calls.append(data)
        return self.depth_resp


class TestBuyerHealthGate(unittest.TestCase):
    def test_healthy_ce_setup(self):
        sym = "NSE:NIFTY26D2225500CE"
        oc_resp = {
            "s": "ok",
            "data": {
                "callOi": 100000,
                "putOi": 120000,
                "indiavixData": {"ltp": 13.5, "chp": -1.2},
                "optionsChain": [
                    {
                        "symbol": sym,
                        "option_type": "CE",
                        "strike_price": 25500,
                        "ltp": 160.0,
                        "oi": 50000,
                        "oichp": 10.0,
                        "greeks": {"delta": 0.54, "theta": -11.0, "gamma": 0.0008, "vega": 12.1, "iv": 14.5},
                    },
                    {
                        "symbol": "NSE:NIFTY26D2225550CE",
                        "option_type": "CE",
                        "strike_price": 25550,
                        "ltp": 132.0,
                        "oi": 20000,
                        "oichp": 18.0,
                    },
                ],
            },
        }
        depth_resp = {
            "s": "ok",
            "d": {sym: {"bids": [{"price": 159.5}], "ask": [{"price": 160.0}]}},
        }
        mock = MockFyers(oc_resp, depth_resp)
        oc_st, gr_st, reasons, metrics = bot.evaluate_buyer_health(mock, sym, "CE", 25490.0, 55.0, "1766400000")

        self.assertEqual(oc_st, "HEALTHY")
        self.assertEqual(gr_st, "HEALTHY")
        self.assertEqual(reasons, [])
        self.assertEqual(metrics["pcr"], 1.2)
        self.assertEqual(metrics["spread"], 0.5)
        self.assertEqual(mock.oc_calls[0]["greeks"], "1")
        self.assertEqual(len(mock.depth_calls), 1)

    def test_unhealthy_oc_and_greeks_ce(self):
        sym = "NSE:NIFTY26D2225500CE"
        oc_resp = {
            "s": "ok",
            "data": {
                "callOi": 100000,
                "putOi": 80000,
                "indiavixData": {"ltp": 11.2, "chp": -9.5},
                "optionsChain": [
                    {
                        "symbol": sym,
                        "option_type": "CE",
                        "strike_price": 25500,
                        "ltp": 100.0,
                        "oi": 50000,
                        "oichp": 15.0,
                        "greeks": {"delta": 0.35, "theta": -30.0, "gamma": 0.0005, "vega": 8.0, "iv": 11.0},
                    },
                    {
                        "symbol": "NSE:NIFTY26D2225550CE",
                        "option_type": "CE",
                        "strike_price": 25550,
                        "ltp": 75.0,
                        "oi": 90000,
                        "oichp": 55.0,  # Opposing OI wall >= 40%
                    },
                ],
            },
        }
        depth_resp = {
            "s": "ok",
            "d": {sym: {"bids": [{"price": 98.0}], "ask": [{"price": 101.0}]}},  # ₹3.00 spread > ₹1.50
        }
        mock = MockFyers(oc_resp, depth_resp)
        oc_st, gr_st, reasons, metrics = bot.evaluate_buyer_health(mock, sym, "CE", 25495.0, 40.0, "")

        self.assertEqual(oc_st, "UNHEALTHY")
        self.assertEqual(gr_st, "UNHEALTHY")
        joined = " | ".join(reasons)
        self.assertIn("OI Wall", joined)
        self.assertIn("Wide spread", joined)
        self.assertIn("IV crush", joined)
        self.assertIn("Delta", joined)
        self.assertIn("Theta decay", joined)
        self.assertIn("Theta/Delta", joined)
        self.assertEqual(metrics["spread"], 3.0)

    def test_zero_call_oi_pcr_is_none_not_bearish_zero(self):
        sym = "NSE:NIFTY26D2225500PE"
        oc_resp = {
            "s": "ok",
            "data": {
                "callOi": 0,
                "putOi": 50000,
                "indiavixData": {"ltp": 14.0, "ltpchp": 1.0},
                "optionsChain": [
                    {
                        "symbol": sym,
                        "option_type": "PE",
                        "strike_price": 25500,
                        "ltp": 150.0,
                        "oi": 25000,
                        "oichp": 5.0,
                        "greeks": {"delta": -0.52, "theta": -12.0, "gamma": 0.0007, "vega": 11.0, "iv": 15.0},
                    }
                ],
            },
        }
        depth_resp = {
            "s": "ok",
            "d": {sym: {"bids": [{"price": 149.5}], "ask": [{"price": 150.0}]}},
        }
        mock = MockFyers(oc_resp, depth_resp)
        oc_st, gr_st, _, metrics = bot.evaluate_buyer_health(mock, sym, "PE", 25510.0, 60.0, "")
        self.assertEqual(oc_st, "HEALTHY")
        self.assertEqual(gr_st, "HEALTHY")
        self.assertIsNone(metrics["pcr"])
        blk = bot._format_health_block(oc_st, gr_st, [], metrics)
        self.assertIn("PCR: N/A", blk)

    def test_health_journal_csv_append(self):
        orig_csv = bot.HEALTH_JOURNAL_CSV
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bot.HEALTH_JOURNAL_CSV = os.path.join(tmpdir, "health_gate_journal.csv")
                bot.append_health_journal_csv(
                    event="TRADE_EXIT",
                    side="CE",
                    opt_symbol="NSE:NIFTY26D2225500CE",
                    opt_entry=160.0,
                    oc_health="HEALTHY",
                    greek_health="UNHEALTHY",
                    health_reasons=["|Delta| 0.35 outside [0.45, 0.65]"],
                    metrics={"pcr": 1.1, "spread": 0.5, "delta": 0.35},
                    exit_reason="CE TARGET 🎯",
                    gross_pnl_rs=1950.0,
                )
                with open(bot.HEALTH_JOURNAL_CSV, encoding="utf-8") as fh:
                    txt = fh.read()
                self.assertIn("oc_health,greek_health,health_reasons", txt)
                self.assertIn("TRADE_EXIT,CE,NSE:NIFTY26D2225500CE", txt)
                self.assertIn("HEALTHY,UNHEALTHY", txt)
        finally:
            bot.HEALTH_JOURNAL_CSV = orig_csv

    def test_format_health_block_and_trailing_sl_intact(self):
        blk = bot._format_health_block(
            "HEALTHY",
            "UNHEALTHY",
            ["Theta decay 30.0%/d > 25%"],
            {
                "pcr": 1.2,
                "oi_wall_oichp": 18.0,
                "vix_ltp": 13.5,
                "vix_chp": -1.2,
                "spread": 0.5,
                "delta": 0.54,
                "theta": -30.0,
                "theta_pct_day": 0.30,
                "iv": 14.5,
                "gamma": 0.0008,
                "vega": 12.1,
            },
        )
        for token in ("BUYER HEALTH CHECK", "🟢 HEALTHY", "🔴 UNHEALTHY", "PCR: 1.2", "OI Wall: +18.0%", "VIX: 13.50 (-1.2%)", "Spread: ₹0.50", "Δ: 0.54", "Θ: -30.00", "Θ%/d: 30.0%", "IV: 14.5%", "Γ: 0.00080", "Vega: 12.10", "Reason(s):"):
            self.assertIn(token, blk)
        # Ensure Profit Locker math remains completely untouched
        sl, stg, _, chg = bot.evaluate_trailing_sl("PE", 25582.8, 25669.3, 25463.9, 54.0, 0, 25582.8, 25480.8)
        self.assertEqual((sl, stg, chg), (25555.8, 2, True))

    def test_daily_quota_and_rate_limit_classifiers(self):
        daily_err = "Quotes API error: {'code': -360, 'message': \"You've reached the Standard plan limit of 5,000 requests/day.\", 's': 'error'}"
        sec_err = "Option Chain API error: {'code': -360, 'message': \"You've reached the Standard plan limit of 5 requests/second.\", 's': 'error'}"
        self.assertTrue(bot.is_daily_limit_error(daily_err))
        self.assertFalse(bot.is_rate_limit_error(daily_err))
        self.assertFalse(bot.is_daily_limit_error(sec_err))
        self.assertTrue(bot.is_rate_limit_error(sec_err))
        self.assertGreaterEqual(bot.MONITOR_POLL_SEC, 10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
