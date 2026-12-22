---
name: clean-core-invariants
description: Guards Clean Core v3.3 trading bot invariants, Shadow Mode freezes, and deterministic non-AI policy when modifying or auditing src/clean_core_fyers_v3.py, src/cpr_scanner.py, or src/backtest_lab.py. Do not use for unrelated web, Streamlit, or Digital CSC tasks.
---

# Clean Core v3.3 Invariants

Apply this checklist before modifying or auditing any file in `nifty-clean-core-algo`:

1. **Deterministic Non-AI Bot Policy:** Keep all live signals, filters, and Telegram cards strictly deterministic Python. Do **not** embed LLM API calls, speculative 10-indicator weighted confidence scores, or external news/FII/DII scrapers.
2. **Locked Execution & Shadow Mode Defaults:** Preserve `Test-B` (`Mon/Tue/Thu/Fri`, `11:00–12:59 IST`, Qty `65`, `CE 1.4/1.5`, `PE 1.6/2.2`), `Profit Locker (v3.3)`, `-₹2,000` `HardCap`, `15:15 IST` EOD exit, `MONITOR_POLL_SEC=10`, and Shadow Mode defaults (`HEALTH_GATE_BLOCK=false`, `CPR_GATE_BLOCK=false`) unless the user explicitly overrides them.
3. **Secrets & State Hygiene:** Never read, print, stage, or commit `.env`, `data/`, `logs/`, API keys, tokens, or `bot_state.json`. Preserve backward compatibility with legacy `bot_state.json` fields via `.get()` and upgrade CSV headers atomically without dropping prior rows.
4. **Offline Verification First:** After edits, run `python -m py_compile` on all touched/new `.py` files and execute every `tests/test_*.py` suite using mocked clients (zero live FYERS/Telegram calls).
5. **Atomic Commits & Clean Tree:** Keep commits small and single-purpose. Inspect `git status` and `git diff --stat` before committing/pushing.
