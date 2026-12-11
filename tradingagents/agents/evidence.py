"""Evidence-discipline text shared by the agents that choose a rating.

The 25-cell NEPSE backtest of Aug-Oct 2026 rated 21 of 25 cells bearish
(19 Underweight, 2 Sell) and never once said Overweight, while those same
scrips beat the index by 1.9% on average over the following five sessions.
The reports show why: four of the five scrips had no fundamentals at all, and
the debate treated that coverage gap as a finding against the stock, then
landed on "cautious" (Underweight) as the answer to not knowing.

These blocks make the distinction explicit. Missing data is a sizing input,
not a directional one, and a directional rating has to be earned by
evidence that is actually in the reports.
"""

from __future__ import annotations

DATA_GAP_RULE = """**Missing data is not evidence.**
An empty fundamentals report, no news, or a sentiment reading built on zero sources
means that channel is *unknown*, not that it is *negative*. Never cite a data gap as a
reason to sell, trim, or avoid a position; cite it as a reason to size smaller, widen the
stop, or ask for a re-run. If the only thing on your side of the argument is that
something could not be verified, say that plainly and argue for caution rather than for a
lower rating."""

CALIBRATION = """**Calibrate the rating to what the evidence proves.**
- `Underweight` and `Sell` need positive evidence of impairment that is present in the
  reports: deteriorating earnings, margins or asset quality; a broken price level on
  above-average volume; a governance, balance-sheet or liquidity event; or a valuation
  stretched against the company's own history and peers.
- `Overweight` and `Buy` need positive evidence of improvement on the same standard.
- When the evidence is thin, missing or balanced, `Hold` is the correct answer. "I could
  not verify this" is `Hold`, not `Underweight`. On a long-only market a cautious rating
  is a sale, so do not convert uncertainty into caution.
- State the base rate before arguing a direction: NEPSE has risen over the past decade and
  the median listed scrip gains over five sessions more often than it falls. A bearish
  rating has to overcome that base rate, not merely sound prudent.
- Decide on the evidence, not on the debate's order, length or confidence. The bear speaks
  last in each round; that is a speaking order, not an argument."""
