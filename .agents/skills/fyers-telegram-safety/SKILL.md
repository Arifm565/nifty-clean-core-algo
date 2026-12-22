---
name: fyers-telegram-safety
description: Enforces FYERS API v3 response schemas, Standard 5,000 req/day quota guards, NSE/BSE contract specs, and safe HTML/Unicode Telegram delivery when adding fetchers, schedulers, or alerts in nifty-clean-core-algo. Do not use for offline-only math or non-FYERS brokers.
---

# FYERS API v3 & Telegram Safety

Apply these rules whenever adding or editing FYERS API calls, schedulers, or Telegram alerts in `nifty-clean-core-algo`:

1. **FYERS v3 Schema Accuracy:**
   - Read India VIX percent change from `indiavixData.ltpchp` first (fallback to `chp`) and reuse `WEATHER_IV_CRUSH_VIX_CHP`.
   - When `callOi <= 0` or missing, return `pcr = None` (`N/A`), never `0.0` or `float("inf")`.
   - In `quotes()`, check top-level `s == "ok"` and validate each item's `s == "ok"`, `n`, dict `v`, and finite `lp > 0`. Do **not** reject index quotes using `now - tt < 60` (`tt` can represent a midnight date epoch).
   - Guard `pdh <= pdl` (`FLAT_INVALID`, never `NARROW`) and stale `source_date` in daily CPR blueprints.
2. **NSE vs BSE Contract Separation:** Never hardcode NIFTY geometry (Tuesday rollover, `50 pt` strike step, `65` lot size, `50–100 pt` OI wall band, `150/250 pt` room) for `BSE:SENSEX-INDEX` (Thursday expiry, `100 pt` step, `20` lot size). Fail/skip cleanly with a warning until symbol-specific specs are configured.
3. **Quota & Scheduler Bounds (`5,000 req/day`):**
   - Bound all daily pre-market/morning schedulers inside `[start_time, 15:29 IST]` so evening restarts never fire stale cards.
   - Skip scheduled fetches on `MARKET_HOLIDAYS` (IST `YYYY-MM-DD`).
   - Persist non-quota attempt dates so failed fetches never spin on `1s`/`30s` loop ticks. Always re-raise `-360` daily quota errors so the circuit breaker sleeps `DAILY_QUOTA_BACKOFF_SEC`.
4. **Telegram HTML & Length Safety:**
   - Escape interpolated dynamic/error text with `html.escape()` **before** inserting into HTML templates — never escape markup tags (`<b>`, `<i>`, `<code>`, `<pre>`) themselves.
   - Guard Telegram's `4,096`-character limit (keeping safe margin `<= 3,900` chars for Malayalam/emoji). If oversized, strip tags and split strictly on line boundaries as plain text (no `parse_mode`) so tags are never sliced mid-tag.
5. **Persisted Dedupe State:** Store daily alert dedupe dates (`last_cpr_date`, `last_weather_date`, `daily_quota_alert_date`) atomically in `bot_state.json` so restarts never resend duplicate alerts.
