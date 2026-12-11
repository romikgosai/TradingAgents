---
name: nepse-tradingagents
description: Run and interpret the NEPSE-adapted TradingAgents research workflow — screen NEPSE scrips, backtest agent decisions against buy-and-hold, review a real portfolio position-by-position, verify holdings/orders/settlement in broker TMS, and turn sell/buy/hold calls into human-reviewed order tickets. Use when analysing NEPSE (Nepal Stock Exchange) stocks with this fork, reviewing a NEPSE portfolio, preparing TMS order tickets, or checking collateral/settlement before trading. Research only: never place orders, never enter broker credentials or captchas, never present output as licensed investment advice.
---

# NEPSE TradingAgents — research workflow skill

This fork of TradingAgents targets NEPSE instead of US equities. Default
`data_vendors` are all `nepse`, the benchmark is the NEPSE Index, and agent
prompts carry NEPSE constraints (long-only, ±15% daily price band, T+2
settlement, 10-share lots, NPR sizing, no US filings/Fed context). No API key
or subscription is needed for market data.

**Hard boundaries (do not cross):**

- Research only. The system never places, amends, or cancels orders. Output is
  an order *ticket* a human reviews and submits in their broker's TMS.
- Never enter TMS/broker credentials, passwords, or captchas for the user.
  If a login is needed, open the tab and hand control to the user.
- Publishing investment advice based on this output requires a SEBON licence.
  Keep output private/research-labelled.
- Never fabricate prices or fundamentals. If a source is unavailable, say so
  (the vendor returns explicit sentinels for unavailable financial statements).

## 1. Setup

```bash
cd TradingAgents
python3 -m venv .venv && .venv/bin/pip install -e .   # or uv sync
export TRADINGAGENTS_CACHE_DIR="$HOME/.tradingagents/nepse-cache"
```

Cache is persistent: OHLCV history, index history, news, and floorsheets are
cached per symbol/date. First runs backfill ~365 sessions per scrip and are
slow; later runs are fast. A full multi-agent review costs roughly 13 minutes
per scrip (deep-think model) — launch detached, don't block on it:

```bash
setsid nohup .venv/bin/python scripts/nepse_holdings.py \
  --holdings NABIL=100,ADBL=50 --run-id live-1130 \
  > /tmp/nepse_holdings.log 2>&1 < /dev/null &
```

Providers: `openai`, `anthropic`, `google`, `xai`, `deepseek`, `ollama`
(local, free), and `opencode` (OpenCode Go, via `OPENCODE_API_KEY` or the
local OpenCode token store). Set via `--provider` or
`TRADINGAGENTS_LLM_PROVIDER` / `TRADINGAGENTS_DEEP_THINK_LLM` /
`TRADINGAGENTS_QUICK_THINK_LLM` in `.env`. Reasoning models ignore
`temperature`; pin a non-reasoning model for tighter run-to-run repeatability.

## 2. What data each analyst actually gets

| Input | NEPSE source | Notes / limits |
|---|---|---|
| Prices, volume | Exchange daily history API (`nepalstock.com.np`), short-lived token un-salted in pure Python | No per-session open price; ~365 days cached; **as-traded prices — bonus/right issues are NOT adjusted**, so long windows spanning a corporate action distort returns and indicators |
| Indicators | Same OHLCV frame via `stockstats` | close/EMA/SMA/RSI/MACD/Bollinger/ATR/VWMA/MFI; verified snapshot grounds exact levels |
| Fundamentals | `tradingagents/dataflows/vendors/nepse/data/quarterly_fundamentals.csv` | **Hand-maintained.** Only scrips someone entered exist (P/E, P/B, EPS, BVPS). Check the CSV before trusting a fundamental call; add scrips quarterly from published reports |
| Balance sheet / cashflow / income | Unavailable | Explicit sentinel, never invented. Do not let agents extrapolate statements that don't exist |
| News | Google News RSS, name-based queries, retried + cached | Quality varies; verify dates, ignore stale hits |
| Sentiment | Broker floorsheet: net buy/sell by member, concentration | **Latest session only.** The floorsheet is not a point-in-time archive — backdated runs get no broker flow. Files cached per date under `$TRADINGAGENTS_CACHE_DIR/nepse/floorsheet-<date>.csv` (`stockSymbol,buyerMemberId,sellerMemberId,contractQuantity,contractRate,contractAmount`) |
| Benchmark | NEPSE Index daily closes (Sharesansar) | Equal-weight basket proxy if the index feed is unreachable |

Today's partial bar: `load_ohlcv(symbol, as_of=today)` includes the live
session as a forming bar. For indicator work use completed sessions
(`as_of` = last completed session) and treat today separately.

## 3. The three-step workflow

### Step 1 — Cheap screen (no LLM cost)

```bash
.venv/bin/python scripts/nepse_screen.py --top 15
```

Turnover, trend, volatility, and audited-valuation ranking over all listed
scrips. Use the shortlist to decide what deserves a 13-minute agent review.
Screens favour liquid, trending names — that's a filter, not a recommendation.

### Step 2 — Backtest the agents before believing them

```bash
.venv/bin/python scripts/nepse_backtest.py --screen 5 --start 2026-06-01 --every 14
```

Each cell is scored on realised alpha vs the NEPSE Index, grouped by rating;
entry is the first close after the decision date (a run reads news published
after that day's close, so same-close entry would be look-ahead). Re-running
with the result's `run_id` skips completed cells; your memory log is never
written by backtests.

**Honesty rules learned the hard way:**

- Always report the buy-and-hold baseline next to any agent score. On the
  calibration sweep behind this skill, no rating tier demonstrated reliable
  alpha over simply holding; agents default to Hold/Underweight on most
  scrips. Treat outputs as a structured second opinion, not an edge.
- LLM runs are non-deterministic: same ticker+date can differ. Report the
  decision, the run_id, and the date; re-run before acting on a stale ticket.
- A grader that only sees Hold/Underweight/Overweight on a rising subset
  flatters itself — check what fraction of cells were actionable.

### Step 3 — Review a real book, position by position

```bash
.venv/bin/python scripts/nepse_holdings.py \
  --holdings NABIL=100,ADBL=50,JBLB=20 --cash 0 --as-of 2026-12-11
```

`--holdings SYM=QTY,...` builds a `PortfolioContext` so sizing reflects the
book that exists (concentration, cash constraint), not a hypothetical.
`--cash` is free buying power — pass the real available trading limit or say
"unknown" (see §4 for why this number is usually smaller than expected).
Outputs land in `~/.tradingagents/results/<run_id>/` as per-scrip JSON with
the final decision and tickets.

**Ticket discipline:** every ticket states side, qty, price/trigger, validity
(GTC vs day), and the invalidation/exit rule. A decision without an exit rule
is not a ticket. Example anatomy:

> Sell 10 × JBLB @ 1246 GTC (board lot) + 4 odd-lot @ 1246. If unfilled after
> 2 sessions closing below 1236, exit protocol: limit 1190. Invalidation:
> close back above SMA20 1259 on rising volume.

## 4. Verify in broker TMS before any ticket is real

TMS (Trading Management System) shows DP holdings, orders, and settlement
**only inside a logged-in browser session** — the stack cannot read them.
Workflow: open the broker TMS tab (e.g. `tms57.nepsetms.com.np` for broker
57), hand login to the user, then read (never write without explicit,
ticket-specific user instruction):

1. **DP Holding page** — symbol, CDS total/free balance, TMS balance. This is
   the source of truth for quantities; update your local holdings after every
   fill. Note the dashboard "last synced" date can be months stale while the
   DP page itself carries current LTP values — trust the page, not the widget.
2. **Order Book / Order Book History / After-Market Orders** — confirm a
   ticket's premise: is an order actually working, filled, expired, or was it
   never placed? (Entries expire: a regular order dies at session end;
   after-market/GTC validity differs by broker — check the page, don't assume.)
   Search history by symbol and by date before claiming "no order exists".
3. **Trade Book** — today's fills only by default.
4. **Fund Settlement / Net Settlement Information** — payable (buys you still
   owe the broker), receivable (sells the broker owes you), each row
   `PAYMENT_DUE` until processed. T+2 settlement date is on the row.
5. **Collateral Statement + dashboard limit** — collateral amount, utilised,
   available. **Available limit is reduced by every unpaid buy**, including
   old ones still marked `PAYMENT_DUE`, and can be only a few percent of the
   collateral. Check this *before* sizing any buy ticket.

### Sale receivable → collateral (“Credit for Sale”)

A settled sell receivable is not dead money:

- TMS has a payment-request flow on the sell-settlement page
  (select row → *Make Payment Request* → *Send Payment Request*; toast
  confirms). The form offers **no payout-vs-collateral choice** — crediting as
  sale collateral vs paying out to bank is broker-side, so instruct the broker
  explicitly which you want.
- When credited, it appears in the Collateral Statement's **Credit for Sale**
  column and raises your limit at your multiplication factor (commonly 1×:
  available = collateral + sale credit − utilised).
- Status stays `PAYMENT_DUE` until the broker approves; re-check the
  Approved/In Progress/Success tabs later (a same-day recheck ~3h after
  submission is reasonable) instead of assuming.
- Net position check: net payable = payable − receivable. Old `PAYMENT_DUE`
  buy rows can sit for years — they still pin the limit until paid/recorded.

## 5. NEPSE constraints that change decisions

- **Lots:** board lot is 10 shares. Residuals <10 trade as odd-lot — separate
  ticket line, may fill worse; don't silently round a 14-share position to 10.
- **All shares sellable:** unlike some markets, full quantity including
  odd-lot remainders can be sold; watch free vs pledged/CDS balance instead.
- **±15% daily circuit:** limit prices near the band may be unfillable; a
  breakdown through a round-number support (e.g. 1200) with 3–4× volume is a
  different signal from a quiet drift through it. Check volume, not just price.
- **T+2:** proceeds and obligations land two sessions later; a same-day
  "sell to fund a buy" usually doesn't work — collateral credit (above) is the
  bridge, if the broker applies it.
- **Fractional/odd-lot and CRN:** buyer must have sufficient balance/CRN
  loading for the broker to be able to take the order; a rejected-for-funds
  order is not a market signal.
- **No retail order API:** everything submitted by hand in TMS. Verify after
  submission (order book refresh) — "I clicked submit" is not verification.

## 6. Reading a sell call — worked pattern

When the question is "sell this holding?", assemble:

1. **Deterministic stats first** (completed sessions): last close; SMA10/20/
   50/200; RSI14/7; MACD + histogram sign; ATR14 %; 1/5/10/20/60d returns;
   volume vs 20d average per session (flag ≥2.5× days); 252d range position;
   20d high/low. A name 2% off its 252-day low, below every moving average,
   RSI <30 is simultaneously "oversold" *and* "broken trend" — surface both;
   oversold is not a reason to hold by itself.
2. **Floorsheet flow** for the breakdown sessions: who sold (concentrated
   member = distribution clue), who absorbed, whether a persistent seller
   repeats the next session.
3. **Agent run** (§3 step 3) for the argued decision + ticket. Cross-check its
   cited levels against (1); discard any price it cites that the verified
   snapshot doesn't support.
4. **TMS state** (§4): quantity/free balance, any working order, available
   limit. Then give the ticket with trigger, validity, and exit rule — and say
   plainly if the premise order was never placed (check history by date and
   symbol before concluding).

## 7. Scheduling the evening routine

`scripts/nepse_post_close.sh` chains index refresh → screen → per-holding
review. It takes holdings from the `NEPSE_HOLDINGS` env var (maintain it
after every fill — the script cannot read TMS). Launch detached:

```bash
setsid nohup scripts/nepse_post_close.sh > /tmp/nepse_post_close.log 2>&1 &
```

Budget ~13 min per holding for deep-think reviews plus data backfill on
first run. Read the log and the per-scrip JSON; don't wait synchronously.

## 8. Failure modes seen in practice

- Run errors with `float(None)`-style crashes when a vendor field is missing
  for a scrip/date — check the per-scrip error in results JSON; the screen
  and deterministic stats still stand. Known: some scrips error out in the
  graph on certain dates while others complete.
- Index/floorsheet endpoints time out sporadically (Sharesansar backfill
  warnings in logs are usually non-fatal; the exchange API carries the run).
- Stale fundamentals: the CSV is only as fresh as its last manual entry —
  check its date coverage per scrip before quoting P/E or EPS.
- Corporate-action distortion: unadjusted prices make pre-bonus windows
  incomparable; shorten the window or note the distortion explicitly.
- Duplicate submissions: if a TMS confirm's outcome is unclear, verify state
  (status/toast/network) before re-sending, and flag possible duplicates to
  the broker/user rather than hiding them.
- Session expiry: TMS logins are short-lived; a detached/later check may find
  the login page. Report that; never attempt credentials or captcha.

## 9. Output checklist

For every analysis delivered, state: date and run_id; data as-of (completed
session vs intraday); deterministic levels used; agent decision verbatim;
ticket (side/qty/price/validity/exit rule); TMS verification status
(holdings, working orders, available limit); and known data gaps
(fundamentals missing, floorsheet unavailable, corporate actions). Label
everything research, not advice.
