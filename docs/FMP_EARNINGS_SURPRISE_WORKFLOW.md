# FMP Earnings Surprise Workflow

This workflow fills the workbook's earnings surprise fields from Financial Modeling Prep (FMP).

## Fields Filled

- `EPS Actual`
- `EPS Estimate`
- `EPS Surprise %`
- `Revenue Actual`
- `Revenue Estimate`
- `Revenue Surprise %`

`Guidance Direction` is still a manual field and should be verified from the company's earnings release or investor relations page.

## Setup

Export your FMP API key in the shell before running the script:

```bash
export FMP_API_KEY="your_key_here"
```

## Run

```bash
python3 scripts/fetch_fmp_earnings_surprises.py
```

## Outputs

- workbook updated in place:
  - `data/Big_Tech_Earnings_Call_Analysis_Template.xlsx`
- row-level match log:
  - `outputs/earnings_surprises/fmp_earnings_matches.csv`
- raw FMP responses by symbol:
  - `outputs/earnings_surprises/raw_fmp_responses/`

## Matching Logic

- the script fetches one FMP earnings history payload per ticker
- each workbook row is matched to the nearest FMP earnings report date
- matches are only accepted within `10` days of the call date
- this date-based approach is safer than relying only on fiscal-quarter labels for offset-fiscal companies

## QA Recommendation

After the script runs, spot-check:

- `CRM`
- `SNOW`
- `MU`
- `PANW`
- `INTU`

These are the kinds of companies where fiscal timing can be less intuitive.
