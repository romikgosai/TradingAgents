"""Market rules that constrain what a decision can actually do.

The prompts are written around US equities. On an exchange where a short cannot
be opened, where a stock cannot move more than 15% in a day and where there are
no options, a plan that ignores those rules is not merely risky - it cannot be
executed. This module supplies the block that tells the model so, and returns
nothing for the markets whose defaults the prompts already describe.
"""

from tradingagents.dataflows.closes import configured_core_vendor

NEPSE_RULES = """## Market rules you must respect (NEPSE, Nepal)

- **Long only.** There is no short selling and no derivatives. "Sell" means exit an existing position or stay away; it never means open a short.
- **Daily price band.** A single scrip cannot move more than ±15% from its previous close in a session, so a target beyond that band needs more than one day. Index-level halts apply at 5% and 8%.
- **Lots.** The minimum order is 10 shares, and odd lots below that only trade on the odd-lot board. Size positions in whole multiples of 10 shares.
- **Settlement is T+2.** Cash from a sale is usable two trading days later, so a plan that sells and immediately rebuys the same scrip cannot work.
- **Liquidity is scarce.** Roughly 40-60 of ~270 listed scrips trade meaningfully. A position should be small relative to the scrip's recent daily turnover; a plan that assumes you can exit a large position in one session is wrong.
- **Currency is NPR.** Quote levels and position sizes in Nepali rupees.
- **Session.** Pre-open is 10:30-10:45 NPT and continuous trading runs 11:00-15:00 NPT, Monday to Friday. Orders queued outside the session only execute at the next open.
- **Do not import US context.** SEC filings, Fed policy, Treasury yields, options Greeks, futures, and index-arbitrage talk are not inputs here. Nepali macro runs through Nepal Rastra Bank policy, bank liquidity, deposit and lending rates, remittance inflows, and SEBON regulation - and even then, only where the evidence you were given supports it.

- **Order types are only limit and market.** There are no stop, stop-limit, trailing-stop, bracket or conditional orders, and the odd-lot board trades in its own window. A "stop" is therefore a rule the holder must act on, not an order the broker can hold: write it as a conditional instruction ("leave a GTC limit sell at X" or "sell at the next open after a close below X") and say which one you mean. Never tell the reader to place a stop order.

- **A buy must be funded by the cash in the portfolio block.** There is no margin and no leverage. Never propose a purchase larger than the cash shown, however good the thesis: if the idea is sound but the cash is short, say the position is unfunded and name the largest whole-lot size that does fit. A purchase that cannot be paid for is not a recommendation.

State the entry, the exit, and the stop in whole-rupee levels a broker could actually place, and size the position in shares and rupees rather than in portfolio percentages alone.
"""


def market_rules() -> str:
    """The constraint block for the configured market, or an empty string."""
    return NEPSE_RULES if configured_core_vendor() == "nepse" else ""


__all__ = ["market_rules", "NEPSE_RULES"]
