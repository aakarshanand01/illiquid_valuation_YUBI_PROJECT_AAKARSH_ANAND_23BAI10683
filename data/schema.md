# Market Data CSV Schema

The valuation engine accepts real market data in CSV format using two tables (or a joined trade CSV) matching the schema below.

## 1. `bonds.csv`
| Column | Type | Description |
|---|---|---|
| `isin` | string | Unique bond identifier (primary key) |
| `issuer` | string | Issuer identifier |
| `sector` | string | Industry sector (e.g. `FINANCIALS`, `TECH`, `ENERGY`) |
| `rating` | string | Credit rating (`AAA`, `AA`, `A`, `BBB`, `BB`, `B`) |
| `issue_date` | YYYY-MM-DD | Bond issue date |
| `maturity_date` | YYYY-MM-DD | Bond maturity date |
| `coupon_rate` | float | Annual coupon rate in decimal (e.g. `0.055` for 5.5%) |
| `face_value` | float | Par redemption value (default `100.0`) |
| `frequency` | int | Payments per year (`1`, `2`, `4`) |
| `day_count` | string | `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, or `ACT/ACT ISDA` |
| `coupon_type` | string | `ZERO`, `BULLET`, `AMORTIZING`, or `STEP_UP` |
| `seniority` | string | `SECURED`, `SENIOR_UNSECURED`, or `SUBORDINATED` |
| `amount_outstanding` | float | Issue size in USD (e.g. `500000000.0`) |

## 2. `trades.csv`
| Column | Type | Description |
|---|---|---|
| `trade_id` | string | Unique trade identifier |
| `isin` | string | Bond ISIN (foreign key to `bonds.csv`) |
| `trade_date` | YYYY-MM-DD | Execution date |
| `settlement_date` | YYYY-MM-DD | Settlement date (`T+1` or `T+2`) |
| `clean_price` | float | Observed clean trade price per `face_value` |
| `volume` | float | Traded notional in USD |

## 3. `curves.csv`
| Column | Type | Description |
|---|---|---|
| `date` | YYYY-MM-DD | Business date |
| `tenor_years` | float | Benchmark tenor in years (`0.25`, `0.5`, `1`, `2`, `5`, `10`, `15`, `30`) |
| `yield` | float | Benchmark government zero/par yield in decimal |
