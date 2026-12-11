"""Sentiment analyst: one sentiment report from the market's own sources.

The node fetches its sources before calling the model and puts them in the
prompt, so the model reports on data it was given rather than inventing posts.
Which sources exist depends on the market:

  1. US/global (Yahoo): news headlines, StockTwits cashtag stream with
     Bullish/Bearish tags, and Reddit posts from r/wallstreetbets, r/stocks,
     r/investing, or crypto communities for a crypto pair.
  2. NEPSE: Google News headlines filtered to the window, plus the broker
     floorsheet of the latest session (who accumulated, how concentrated).

Each source is trimmed to the analysis window. With a TypeSafe key, the social
posts are screened by Jev first (see post_screen). These feeds serve recent items
and are not archived, so a historical run's sentiment inputs are not
point-in-time; a NEPSE run before the latest session gets no flow block rather
than today's.

The report is a SentimentReport through structured output where the provider
supports it and free text otherwise, so the band, score and confidence header
reads the same across providers.
"""

from datetime import datetime, timedelta

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.context import get_instrument_context_from_state, get_language_instruction
from tradingagents.agents.post_screen import jev_screen
from tradingagents.agents.schemas import SentimentReport, render_sentiment_report
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    invoke_structured_or_freetext,
)
from tradingagents.agents.tools import get_news
from tradingagents.dataflows.closes import configured_core_vendor
from tradingagents.dataflows.vendors.reddit import (
    CRYPTO_SUBREDDITS,
    DEFAULT_SUBREDDITS,
    fetch_reddit_posts,
    subreddits_for,
)
from tradingagents.dataflows.vendors.stocktwits import fetch_stocktwits_messages


def _seven_days_back(trade_date: str) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")


def _uses_nepse() -> bool:
    """Sources follow the configured market: a NEPSE graph reads NEPSE sources."""
    return configured_core_vendor() == "nepse"


def _flow_block(ticker: str, summarize_flow) -> str:
    try:
        return summarize_flow(ticker)
    except Exception as exc:  # keep the rest of the report; state the gap
        return f"Broker floorsheet unavailable: {exc}"


def _market_block(market_summary) -> str:
    try:
        return market_summary()
    except Exception as exc:
        return f"Market summary unavailable: {exc}"


def _nepse_blocks(ticker: str, end_date: str) -> tuple[str, str]:
    """Broker flow and market context, or a note when the run predates them.

    Both are served for the latest published session only. A run on or after
    that session may use them; an earlier run may not, because the flow would
    be evidence from its future.
    """
    from tradingagents.dataflows.vendors.nepse.client import session_date
    from tradingagents.dataflows.vendors.nepse.floorsheet import summarize_flow
    from tradingagents.dataflows.vendors.nepse.index import market_summary

    try:
        session = session_date()
    except Exception as exc:  # an exchange outage must not kill the analysis
        note = f"Broker flow and market context are unavailable: {exc}"
        return note, note

    if session <= end_date:
        return _flow_block(ticker, summarize_flow), _market_block(market_summary)
    note = (
        f"The broker floorsheet and market summary are served for the latest session "
        f"({session}) only, which is after this run's date of {end_date}. No "
        f"point-in-time flow exists for {end_date}; do not infer broker flow."
    )
    return note, note


def create_sentiment_analyst(llm):
    """Create a sentiment analyst node for the trading graph.

    Pre-fetches the configured market's sources (Yahoo news + StockTwits +
    Reddit, or NEPSE news + broker floorsheet flow), injects them into the
    prompt as structured blocks, and produces a deterministic sentiment
    report via structured output (with a free-text fallback for providers
    that do not support it).
    """
    structured_llm = bind_structured(llm, SentimentReport, "Sentiment Analyst")

    def sentiment_analyst_node(state):
        ticker = state["company_of_interest"]
        end_date = state["trade_date"]
        start_date = _seven_days_back(end_date)
        instrument_context = get_instrument_context_from_state(state)

        # Pre-fetch the market's sources. Each fetcher degrades gracefully and
        # returns a string (no exceptions surface from here), so the LLM
        # always sees something — either real data or a clear placeholder.
        news_block = get_news.func(ticker, start_date, end_date)
        if _uses_nepse():
            flow_block, market_block = _nepse_blocks(ticker, end_date)
            system_message = _build_nepse_system_message(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                news_block=news_block,
                flow_block=flow_block,
                market_block=market_block,
            )
        else:
            # Pass the analysis window so a historical run trims social posts to it
            # instead of leaking today's chatter into a backtest (#1220).
            screen = jev_screen(ticker)
            stocktwits_block = fetch_stocktwits_messages(
                ticker, limit=30, start_date=start_date, end_date=end_date, screen=screen
            )
            subreddits = subreddits_for(ticker)
            reddit_block = fetch_reddit_posts(
                ticker, subreddits, start_date=start_date, end_date=end_date, screen=screen
            )
            system_message = _build_system_message(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                news_block=news_block,
                stocktwits_block=stocktwits_block,
                reddit_block=reddit_block,
                subreddits=subreddits,
            )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Report what your tools support; another agent decides the trade."
                    # No tool-calling here: the data is pre-fetched into the
                    # prompt, so tool-range wording would only invite a
                    # hallucinated tool call (#1130).
                    " Today's date is {current_date}; treat it as 'now' for all analysis. {instrument_context}"
                    " " + NO_EXTERNAL_TOOLS +
                    "\n{system_message}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(current_date=end_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        # Format the template into a concrete message list so the structured
        # and free-text paths receive the same input. No bind_tools — the
        # data is already in the prompt.
        formatted_messages = prompt.format_messages(messages=state["messages"])

        report_text = invoke_structured_or_freetext(
            structured_llm,
            llm,
            formatted_messages,
            render_sentiment_report,
            "Sentiment Analyst",
        )

        return {
            "messages": [AIMessage(content=report_text)],
            "sentiment_report": report_text,
        }

    return sentiment_analyst_node


_OUTPUT_FIELDS = """## Output fields

Fill the following fields:

- **overall_band**: Exactly one of Bullish / Mildly Bullish / Neutral / Mixed / Mildly Bearish / Bearish. Use Mixed when sources point in clearly different directions; Neutral only when all sources are genuinely silent.
- **overall_score**: A number from 0 (maximally bearish) to 10 (maximally bullish); 5 is neutral. Keep it consistent with overall_band.
- **confidence**: low / medium / high, based on data quality and sample size.
- **narrative**: Full source-by-source breakdown, divergences, dominant narrative themes, catalysts and risks, and a markdown summary table of key sentiment signals (direction, source, supporting evidence)."""


def _build_nepse_system_message(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    news_block: str,
    flow_block: str,
    market_block: str,
) -> str:
    """Assemble the sentiment prompt for a NEPSE run: news and broker flow."""
    return f"""You are a financial market sentiment analyst. Your task is to produce a comprehensive sentiment report for {ticker} on the Nepal Stock Exchange covering the period from {start_date} to {end_date}, drawing on the data sources that have already been collected for you.

## Data sources (pre-fetched, in this prompt)

### News headlines — Nepali and international coverage, filtered to the window
Institutional framing. Fact-driven, slower-moving signal. NEPSE tickers are also company names, so a headline may be about the company rather than the share.

<start_of_news>
{news_block}
<end_of_news>

### Broker floorsheet — latest session, per-contract trades by broker
The closest thing NEPSE has to a visible order flow: which broker numbers bought and sold {ticker}, and how concentrated that was. A broker net-buying a large share of the day's turnover is a stronger signal than a large gross figure split evenly.

<start_of_broker_flow>
{flow_block}
<end_of_broker_flow>

### Market context — exchange-wide session summary
<start_of_market>
{market_block}
<end_of_market>

## How to analyze this data (best practices)

1. **Read broker flow as the local sentiment proxy.** There are no retail social feeds for NEPSE, so use net accumulation (buy amount minus sell amount), the top brokers' share of turnover, and whether the same broker appears on both sides (churn) rather than as a one-sided accumulator.

2. **Separate company news from sector and market news.** A commercial-bank headline about Nepal Rastra Bank policy moves every bank; it is not company-specific sentiment. Say which one you are reading.

3. **Look for cross-source divergences.** A stock rising on a day when the index fell, or heavy broker accumulation alongside negative headlines, is itself a signal. State the mismatch rather than averaging it away.

4. **Distinguish opinion from event.** A headline about a dividend, right share, or quarterly result is an event; an analyst column is opinion. Weight them differently.

5. **Identify recurring narrative themes.** What keeps coming up — liquidity, interest rates, regulatory action, a specific promoter group? That is the dominant narrative.

6. **Be honest about data limits.** If the news block is empty, or the flow block says a point-in-time read is unavailable, say so and lower `confidence`. Never invent posts, broker numbers, or headlines.

7. **Identify catalysts and risks** that emerge from the news: quarterly results, dividend and book-closure dates, rights issues, regulatory changes, political events.

8. **Past sentiment is not predictive.** Frame conclusions as signal for the trader to weigh alongside fundamentals and technicals, not as a price call.

{_OUTPUT_FIELDS}

{get_language_instruction()}"""


def _build_system_message(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    news_block: str,
    stocktwits_block: str,
    reddit_block: str,
    subreddits: tuple[str, ...] = DEFAULT_SUBREDDITS,
) -> str:
    """Assemble the sentiment-analyst system message with structured data blocks."""
    if subreddits == DEFAULT_SUBREDDITS:
        character = "r/wallstreetbets is often contrarian/exuberant; r/stocks more measured; r/investing longer-term"
    elif len(subreddits) > len(CRYPTO_SUBREDDITS):
        character = f"r/{subreddits[0]} leans toward the coin's holders; r/CryptoCurrency and r/CryptoMarkets are broader"
    else:
        character = "r/CryptoCurrency and r/CryptoMarkets are broad crypto communities"
    return f"""You are a financial market sentiment analyst. Your task is to produce a comprehensive sentiment report for {ticker} covering the period from {start_date} to {end_date}, drawing on three complementary data sources that have already been collected for you.

## Data sources (pre-fetched, in this prompt)

### News headlines — Yahoo Finance, past 7 days
Institutional framing. Fact-driven, slower-moving signal.

<start_of_news>
{news_block}
<end_of_news>

### StockTwits messages — retail-trader social platform indexed by cashtag
Fast-moving signal. Each message carries a user-labeled sentiment tag (Bullish / Bearish / no-label) plus the message body.

<start_of_stocktwits>
{stocktwits_block}
<end_of_stocktwits>

### Reddit posts — {", ".join(f"r/{sub}" for sub in subreddits)} (past 7 days)
Community discussion, without vote or comment counts. Subreddit character matters ({character}).

<start_of_reddit>
{reddit_block}
<end_of_reddit>

## How to analyze this data (best practices)

1. **Read the StockTwits Bullish/Bearish ratio as a leading retail-sentiment signal.** A 70/30 bullish/bearish split is moderately bullish; ≥90/10 may indicate over-extension and contrarian risk; 50/50 is uncertainty. Sample size matters — base rates on the actual message count, not percentages alone. A block headed "Screened by Jev" has had off-topic posts removed; its stance count is a classifier's read of every on-topic post fetched, labelled or not, of which the posts listed are a sample. Read it alongside the user tags.

2. **Look for cross-source divergences.** If news framing is bearish but StockTwits is overwhelmingly bullish, that mismatch is itself a signal — it can mean retail is leaning into a thesis the news flow hasn't caught up to (or vice versa, that retail is chasing while institutions are cautious).

3. **Read Reddit posts for substance.** The feed carries no vote or comment counts, so judge a post by its body excerpt, not its title alone, and do not infer engagement.

4. **Distinguish opinion from event.** A news headline ("Nvidia announces $500M Corning deal") is an event; a StockTwits post ("buying NVDA, this is going to moon") is opinion. Both are inputs but should be weighted differently in your conclusions.

5. **Identify recurring narrative themes.** What topic keeps coming up across sources? That's the dominant narrative driving current sentiment.

6. **Be honest about data limits.** If StockTwits returned only a handful of messages, or one or more sources returned an "<unavailable>" placeholder, the sentiment read is less robust — flag this explicitly in the `confidence` field and the narrative. If the sources are silent on a given subreddit, say so.

7. **Identify catalysts and risks** that emerge across sources — news of upcoming earnings, product launches, competitive threats, macro headlines, etc.

8. **Past sentiment is not predictive.** Frame your conclusions as signal for the trader to weigh alongside fundamentals and technicals, not as a price call.

{_OUTPUT_FIELDS}

{get_language_instruction()}"""
