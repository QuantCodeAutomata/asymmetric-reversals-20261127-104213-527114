# Asymmetric reversals in historical US common stocks

December 8, 2026. The prior exercise ran the archived strategy in the two fixed QCA and IWB research panels. This extension forms portfolios from independently reconstructed monthly US stock listings, including companies that subsequently exited. Identifiers, exchange and security-type evidence, original filing-date shares, and returns are matched at the time of each rebalance.

| Holding period | Observations | RES gross | ASRES gross | RES net | ASRES net | ASRES − RES net | 95% NW CI, net gap |
|---|---:|---:|---:|---:|---:|---:|---|
| 10.2005–12.2022 | 207 | +0.28 | +0.19 | −0.04 | −0.11 | −0.07 | [−0.49, +0.35] |
| 01.2023–11.2026 | 47 | −0.10 | −0.16 | −0.42 | −0.47 | −0.05 | [−0.48, +0.38] |
| 01–04.12.2026 | MTD | −1.19 | +0.17 | −1.51 | −0.13 | +1.38 | — |

Entries are percent per full month, except the last row which is the December 1–4 holding return. Each book carries $1 long and $1 short. The net scenario charges 10 bp per dollar traded at next-session closes. The first paired holding month is 2005-10. The RES-only history starts in 2003-11. Positive gaps mean ASRES outperformed tradable RES.

Across the two full periods, the portfolios traded 3 778 and 1 650 distinct issues. Of these, 2 025 and 163 have a later dated delisting record. Monthly coverage after FX translation averaged 99.62% / 99.50% of the original absolute RES / ASRES positions through 2022 and 99.85% / 99.84% afterward. The reported estimates value unresolved verified delistings at 70% of the last available trade plus accrued cash, subject to any contractual floor. The entry price is used when an intervening tradable mark is unavailable. Other unknown returns retain observed property, if available, with zero assigned to the remaining component. The cost of rolling unresolved positions is conditional. Sampling intervals condition on these assumptions.

The historical size screen uses 0.003%/0.002% entry/exit thresholds and a cap at the NYSE size 80th percentile. Dated SEC earnings forms and 51 available characteristics proxy for the original inputs. Early ordinary offshore and on-exchange status cannot be resolved for every name. The data start in September 2003. Missing early returns and delisting distributions preclude an exact 1972–2022 CRSP/Compustat replication. Jan 2023 onward is a holdout relative to the paper's sample. Only one entire holding month follows publication in October 2026. Borrow fees and market impact are outside these estimates.

When only securities still trading at the cutoff are included ex post, the net gap changes sign in both eras. The changes are +0.143 and +0.082 percentage points per month. Both 95% confidence intervals on the paired changes span zero.

The aggregate CSV includes equal-weight and frozen-December-2022 comparisons, and a deliberately forward-looking end-of-sample-survivor diagnostic. The private release identifier is `asymrev_allmarket_20261208_r1`. Source notes and assumptions accompany the Russian research release.

## Reproduce the comparison

The period-level estimates, denominators, Newey–West tests and paired controls are included in this directory. With the licensed research release restored locally, run the following command from the repository root. It recomputes 510 portfolio-month returns directly from the signed positions, prices and corporate actions and compares them with the stored monthly P&L.

```bash
python exp/replay_historical_us_market.py /path/to/release/outcomes/portfolio_months.csv --verify-release /path/to/release
```
