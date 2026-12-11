#!/usr/bin/env bash
# Push an alert to the operator's phone when a step needs a human.
#
#   scripts/nepse_notify.sh "EDIS due today for BANDIPUR 10"
#   printf 'screener failed\n' | scripts/nepse_notify.sh
#
# Topic defaults to the placeholder below — set NEPSE_ALERT_TOPIC to your own
# ntfy URL (e.g. https://ntfy.sh/my-alerts) or NEPSE_ALERT_ENABLED=0 to silence.
set -euo pipefail

topic="${NEPSE_ALERT_TOPIC:-https://ntfy.sh/your-alert-topic}"
enabled="${NEPSE_ALERT_ENABLED:-1}"

message="${*:-}"
if [ -z "$message" ]; then
    message="$(cat)"
fi
if [ -z "$message" ]; then
    message="nepse: alert with no message"
fi

if [ "$enabled" != "1" ]; then
    echo "nepse-notify (disabled): $message" >&2
    exit 0
fi

# Title is the first line so the phone shows it without opening the app.
title="$(printf '%s' "$message" | head -n 1 | cut -c1-120)"

curl -fsS --max-time 15 \
    -H "Title: ${title}" \
    -H "Priority: high" \
    -H "Tags: warning" \
    -d "$message" \
    "$topic" >/dev/null
echo "nepse-notify: sent to ${topic}" >&2
