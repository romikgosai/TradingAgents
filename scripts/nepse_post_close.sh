#!/usr/bin/env bash
# Weekday post-close job for the NEPSE book: refresh the index, screen the
# market, then have the graph review every holding.
#
# The holdings list is an input, not something this script can read: TMS
# exposes DP holdings only through a logged-in browser session, so after every
# fill update NEPSE_HOLDINGS (see scripts/nepse_holdings.py --help).
#
# Usage: scripts/nepse_post_close.sh [--no-review]
#   --no-review   refresh + screen only, skip the ~75-minute graph review
#
# Environment:
#   NEPSE_HOLDINGS   "NABIL=100,ADBL=50"      required: your book as SYM=QTY,...
#   NEPSE_CASH       spendable cash, NPR      default: 0 (buy orders are blocked)
#   NEPSE_ALERT_ENABLED / NEPSE_ALERT_TOPIC   passed through to nepse_notify.sh

set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
PY="$REPO/.venv/bin/python"
export TRADINGAGENTS_CACHE_DIR="${TRADINGAGENTS_CACHE_DIR:-$HOME/.tradingagents/cache}"
export TRADINGAGENTS_RESULTS_DIR="${TRADINGAGENTS_RESULTS_DIR:-$HOME/.tradingagents/results}"

HOLDINGS="${NEPSE_HOLDINGS:?Set NEPSE_HOLDINGS to your book, e.g. NABIL=100,ADBL=50}"
# Default cash is zero: with unsettled payments pinning the available trading
# limit, passing your real available limit (TMS dashboard) keeps the manager
# from sizing a purchase the broker would reject. Override via NEPSE_CASH.
CASH="${NEPSE_CASH:-0}"

notify() { "$REPO/scripts/nepse_notify.sh" "$1" >/dev/null 2>&1; }
cd "$REPO" || exit 1

session=$("$PY" -c 'from tradingagents.dataflows.vendors.nepse.client import session_date as s; print(s())' 2>/dev/null)
if [ -z "$session" ]; then
    notify "Post-close job could not read the exchange's session date. The vendor may be down."
    exit 1
fi
echo "== session $session =="

# 1. Index history first: the review measures alpha against it.
if ! "$PY" -c 'from tradingagents.dataflows.vendors.nepse.index import update_daily_cache; update_daily_cache()'; then
    notify "Index history refresh failed before the $session review. Prices and alpha may lag."
fi

# 2. Market screen (fast, always runs).
if ! "$PY" scripts/nepse_screen.py --top 15; then
    notify "Screener failed for $session. The data vendor chain is probably broken."
fi

if [ "${1:-}" = "--no-review" ]; then
    echo "== review skipped =="
    exit 0
fi

# 3. Holding-by-holding review. Slow: one graph run per scrip, ~13 min each.
run="close-$session"
log="$TRADINGAGENTS_RESULTS_DIR/holdings/$run/review.log"
mkdir -p "$(dirname "$log")"
echo "== reviewing $HOLDINGS (cash $CASH) =="
"$PY" scripts/nepse_holdings.py \
    --holdings "$HOLDINGS" \
    --cash "$CASH" \
    --as-of "$session" \
    --run-id "$run" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

if [ "$rc" -ne 0 ]; then
    notify "Holdings review failed for $session (exit $rc). Nothing was traded; see $log."
    exit "$rc"
fi

# Digest for the phone: one line per scrip, the rating, and the first ticket line.
digest=$(awk -F'|' '$3 ~ /^ *[0-9]+ *$/ {gsub(/^ +| +$/,"",$2); gsub(/^ +| +$/,"",$4); printf "%s %s ", $2, $4} END {print ""}' \
    "$TRADINGAGENTS_RESULTS_DIR/holdings/$run/summary.md")
notify "NEPSE review $session

$digest

Full tickets: $TRADINGAGENTS_RESULTS_DIR/holdings/$run/summary.md"
echo "== done =="
