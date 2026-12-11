# Quarterly fundamentals table

NEPSE has no free machine-readable fundamentals feed. Nepali issuers publish
quarterly reports as PDFs, so the fundamentals analyst reads this table instead:
one row per symbol per reporting period, maintained by hand (or by a scraper you
write) from the issuer's own report.

Set `nepse_fundamentals_csv` to a path outside the package to keep your working
copy separate from upgrades; with no override, this file is used.

## Columns

| Column | Meaning |
|---|---|
| `symbol` | NEPSE ticker, e.g. `NABIL` |
| `period_end` | Quarter end, `YYYY-MM-DD` |
| `fiscal_year` | Nepali fiscal year label, e.g. `2082/83` |
| `quarter` | `Q1`..`Q4` as labelled by the issuer |
| `eps` | Earnings per share for the quarter (NPR, not annualised) |
| `book_value_per_share` | Net worth per share at period end (NPR) |
| `net_profit_mn` | Net profit for the quarter (NPR millions) |
| `revenue_mn` | Operating revenue for the quarter (NPR millions) |
| `paid_up_capital_mn` | Paid-up capital at period end (NPR millions) |
| `notes` | Anything that changes the reading: one-off items, restatements, merger effects |

## Rules

- One row per quarter. Never overwrite history: a restatement is a new row whose
  `notes` says so, so a backtest dated before the restatement still sees the
  original figure.
- `period_end` must be the quarter's end date, not the publication date. The
  vendor filters by `period_end <= analysis date`, so a report published late
  can leak into an earlier backtest. If a figure was published after the quarter
  it covers, say so in `notes`.
- Bank and insurer EPS follow the issuer's own presentation (annualised or not).
  Record which in `notes`; the vendor annualises by multiplying by four, which is
  right only when `eps` is the quarter's own figure.
- Leave a cell empty rather than guessing. Blank means "not reported here".

## Where to get the numbers

- Issuer quarterly report PDFs (investor relations pages, or the NEPSE company
  page notice list).
- Sharesansar and Merolagani publish quarterly result summaries.
- Nepal Rastra Bank's banking statistics for sector aggregates.

Nothing in this file is verified automatically. A wrong row produces a wrong
valuation ratio and a confident, wrong recommendation.
