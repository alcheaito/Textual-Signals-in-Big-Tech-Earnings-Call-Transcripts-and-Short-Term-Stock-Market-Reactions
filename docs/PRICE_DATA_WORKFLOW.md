# Price Data Workflow

We are using Yahoo Finance through `yfinance` for daily event-window prices.

## What the script fills

In `Call Data Template`, the script updates:

- `Price Data Source`
- `Close T-5`
- `Close T-3`
- `Close T-1`
- `Close T0`
- `Close T+1`
- `Close T+2`
- `Benchmark Return T0 to T+1`
- `Pre Return 1D`
- `Pre Return 3D`
- `Pre Return 5D`
- `Post Return 1D`
- `Post Return 2D`
- `Abnormal Return 1D`
- `Binary Label 1D`

## Timing rule

The script uses `Earnings Time` to define the post-event return:

- `After Market`
  - `Post Return 1D = Close(T+1) / Close(T0) - 1`
  - `Post Return 2D = Close(T+2) / Close(T0) - 1`

- `Before Market`
  - `Post Return 1D = Close(T0) / Close(T-1) - 1`
  - `Post Return 2D = Close(T+1) / Close(T-1) - 1`

Pre-event returns are measured relative to `T0`:

- `Pre Return 1D = Close(T0) / Close(T-1) - 1`
- `Pre Return 3D = Close(T0) / Close(T-3) - 1`
- `Pre Return 5D = Close(T0) / Close(T-5) - 1`

## Offset convention

The workbook uses **trading-session offsets**, not calendar-day offsets.

- `T-1` = 1 trading session before the earnings-call date
- `T-3` = 3 trading sessions before the earnings-call date
- `T-5` = 5 trading sessions before the earnings-call date
- `T0` = the trading session on the earnings-call date
- `T+1` = 1 trading session after the earnings-call date
- `T+2` = 2 trading sessions after the earnings-call date

Why this choice:

- stock returns are realized on trading days, not calendar days
- this is the standard convention in event-study style finance work
- it keeps return windows consistent across calls that fall near weekends or holidays

Important interpretation note:

- `T-3` does **not** necessarily mean 3 calendar days before the event
- for example, if an earnings call happens on a Thursday, `T-3` may land on the prior Monday

## Run it

From the project folder:

```bash
python3 scripts/fetch_yahoo_price_data.py --dry-run --limit 5
python3 scripts/fetch_yahoo_price_data.py
```

Optional:

```bash
python3 scripts/fetch_yahoo_price_data.py --tickers AAPL MSFT NVDA
python3 scripts/fetch_yahoo_price_data.py --benchmark XLK
```

## Notes

- The script uses the local `.vendor` folder for Python dependencies.
- If Yahoo Finance changes a ticker response or rate-limits briefly, rerun the script.
- For the write run, the workbook is updated in place:
  - `/Users/alcheaito/Desktop/McGill/Independent Study /data/Big_Tech_Earnings_Call_Analysis_Template.xlsx`
