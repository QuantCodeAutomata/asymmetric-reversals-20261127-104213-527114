# Asymmetric Reversals on the historical U.S. stock market

QuantCodeAutomata replication review · 9 December 2026 · Prices through the close of 4 December 2026

## Executive summary

**Partial replication.** Both simple residual reversal (RES) and the asymmetric forecast (ASRES) earn positive gross returns in the part of our historical U.S. stock sample that overlaps the paper. Their magnitudes are much smaller, and their ranking reverses. In Table 7, ASRES earns **1.18% per month** and RES **1.07%**. On our common October 2005–December 2022 calendar, the corresponding formation-close estimates are **0.26% and 0.31%**. Trading one close later gives **0.19% and 0.28%**. Both strategies lose money on average before costs over the next 47 full months.

**What the historical listings add.** When we restrict those same historical forecasts to stocks still trading at the end of the study, ASRES moves ahead of RES in both periods. Including stocks that subsequently disappear reverses that ranking. The paired changes are economically measurable, but the uncertainty is large enough to include zero. This extension measures sensitivity to the choice of universe in our reconstruction. The authors already use CRSP returns adjusted for delistings. [Baldi-Lanfranchi, Collin-Dufresne and Daniel, NBER Working Paper 35840](https://www.nber.org/papers/w35840)

## Where our returns diverge from the paper

RES buys the stocks with the lowest past residual returns and sells those with the highest. ASRES buys the highest forecast of future residual return and sells the lowest. A positive number therefore represents a profitable trade for either strategy. Table 1 of the paper prints the reverse subtraction for RES (high minus low, −1.11% over 1972–2022). Table 7 puts both strategies in trading direction on the same calendar and is the primary comparison.

| Gross monthly return | RES | ASRES | ASRES − RES |
|---|---:|---:|---:|
| Paper, Table 7 · Jan 1974–Dec 2022 | +1.07% | +1.18% | +0.11 pp |
| Paper, Table 9 · Apr 2001–Dec 2022 | — | +0.60% | — |
| Historical U.S. listings · Oct 2005–Dec 2022, formation close | +0.31% | +0.26% | −0.05 pp |
| Same 207 months and signals, next close | +0.28% | +0.19% | −0.09 pp |

At formation-close prices, RES falls **0.76 pp** below its Table 7 mean and ASRES **0.92 pp** below its own. Even against the paper’s more recent post-decimalization estimate, ASRES is **0.34 pp** lower. These are descriptive differences across partly overlapping samples. The paper gives separate Table 7 t-statistics of 8.25 for RES and 10.56 for ASRES. It does not report a paired test for their 0.11 pp difference. In our 207 paired months the gross gap has a 95% Newey–West interval of **[−0.43, +0.33] pp** at formation close and **[−0.51, +0.33] pp** at the next close. The source data cannot isolate how much of the shortfall comes from dates, inputs or implementation.

![Gross returns from Tables 1, 7 and 9 and the reconstructed portfolios on the indicated holding periods.](all_market_20261208/figures/paper_and_replay.png)

## What happened after December 2022

Each portfolio carries $1 long and $1 short. The next-close test enters and exits at the following session’s close. Net returns deduct 10 basis points per dollar traded on either side. Borrow fees, short availability and market impact remain outside the calculation. Monthly values are arithmetic means. The last row measures only the indicated holding interval.

| Holding period | RES gross | ASRES gross | RES net | ASRES net | Net ASRES − RES (95% interval) |
|---|---:|---:|---:|---:|---:|
| Oct 2005–Dec 2022 · 207 months | +0.279% | +0.191% | −0.041% | −0.114% | −0.073 pp [−0.493, +0.346] |
| Jan 2023–Nov 2026 · 47 months | −0.098% | −0.162% | −0.417% | −0.470% | −0.053 pp [−0.484, +0.377] |
| 1–4 Dec 2026 · partial | −1.191% | +0.174% | −1.509% | −0.126% | +1.384 pp |

The period from 2023 is outside the authors’ estimation sample. The paper appeared in October 2026 and our review is retrospective. The first full holding month after publication, from the 2 November close to the 1 December close, gave **+3.13% net for RES and +1.04% for ASRES**. That observation is included in the 47-month mean. December is separate. At formation-close prices in the 47-month window the gross difference is +0.007 pp, versus −0.064 pp at next-close prices. Neither interval excludes zero.

![Net monthly means, first complete month after publication and the partial December holding return.](all_market_20261208/figures/holding_windows.png)

## Delistings, survivor selection and settlement values

We used 279 dated listing snapshots to form the eligible universe each month. The original quote history starts on 10 September 2003. Standalone RES starts in November 2003 and earns **+0.36% gross, +0.04% net** over 230 months through December 2022. The asymmetric forecast needs an additional two-year history. The primary comparison therefore starts in October 2005 and uses common candidates and months for both portfolios.

| Unique securities traded in an extreme quintile | Through Dec 2022 | Jan 2023–Nov 2026 |
|---|---:|---:|
| Traded by RES or ASRES | 3,778 | 1,650 |
| Subsequently linked to a delisting record | 2,025 | 163 |
| Exited during an actual holding | 796 | 81 |
| Of those, full holding return unresolved after FX conversion | 680 | 43 |

**Membership test.** We kept the full-market model estimates and monthly signals fixed, then recalculated NYSE quintile breakpoints and capitalization weights among stocks listed in November 2026 with a quote on 4 December. Of the 3,995 distinct securities with paired scores over the historical test, only 1,670 qualify for this retrospective restriction. The exercise uses future information deliberately to measure what a survivor-only backtest would report.

| Net ASRES − RES, next close | Historical listings | End-date survivors only | Survivors minus historical (paired 95% interval) |
|---|---:|---:|---:|
| Oct 2005–Dec 2022 | −0.073 pp | +0.069 pp | +0.143 pp [−0.011, +0.296] |
| Jan 2023–Nov 2026 | −0.053 pp | +0.029 pp | +0.082 pp [−0.007, +0.171] |

Most of the shift comes from RES. The survivor restriction lowers its net mean by 0.126 and 0.060 pp in the two periods, while raising ASRES by 0.017 and 0.022 pp. The sign flips in both point estimates. Neither 95% interval for the next-close shift establishes its size or even its sign in the population. At formation close, the post-2022 gross shift is +0.082 pp [+0.002, +0.161]. This sensitivity to execution timing further limits the inference.

![Paired change in the net ASRES minus RES spread when the same signals are re-sorted among end-date survivors.](all_market_20261208/figures/survivor_selection.png)

**Settlement test.** Keeping the historical constituents fixed, we traced OTC marks, cash consideration, successor shares and foreign-currency payments. For unresolved confirmed exits, the main scenario retains accrued cash and values the remaining claim at 70% of the last observed trade, subject to a known contractual floor. Entry price substitutes when an intervening tradable mark is missing. For other gaps we carry observed property and assume zero change on the unresolved component. Historical inclusion and exact measurement of the last payout are separate problems.

| Value assigned to an unresolved exit, as a share of last trade | 100% | 70% (main) | 0% |
|---|---:|---:|---:|
| Net ASRES − RES · Oct 2005–Dec 2022 | −0.060 pp | −0.073 pp | −0.104 pp |
| Net ASRES − RES · Jan 2023–Nov 2026 | −0.048 pp | −0.053 pp | −0.066 pp |

Average absolute-weight coverage after currency conversion exceeded 99.5% for each strategy in both full periods. Nevertheless, every position needed for the next-close gross comparison was fully valued in only **3 of 207** and **7 of 47** months. The payoff scenarios preserve the negative sign of the estimated gap in each period. Actual settlements can fall outside these scenarios. The confidence intervals condition on the selected valuations.

## Scope of replication

The daily decomposition uses 51 available firm characteristics and FF49 industries. We use SEC earnings filings as known by the formation date, including public 8-K Item 2.02 and the earlier Item 12, with periodic filings as a fallback. The model estimates 21-session forecast coefficients from outcomes observable by formation. We apply the size entry/exit thresholds and cap weights at the NYSE 80th size percentile. Unresolved early security types, historically revised size series, and market/factor proxies near the cutoff limit comparability. Using quarter-confirmed earnings dates instead of first-public dates raises the post-2022 net gap by **0.089 pp** on the same months, with a 95% interval of **[−0.013, +0.192]**.

The earlier QCA and IWB work also examined daily model fit, residual and systematic sorts, signed residuals and idiosyncratic volatility, anomaly spanning, impulse responses and ASRES forecasting. Industry controls improved fit on both panels. The small panels did not identify the unrestricted 1,008-slope impulse response. Evidence for anomaly spanning and a faster rebound after losses remained inconclusive. The historical-market update extends the RES/ASRES portfolio comparison. The six earlier experiments and their supporting tables are preserved in the [7 December panel audit](https://github.com/Dovakinking/asymmetric-reversals-20261127-104213-527114/blob/4d9356997e1ea6909832ff919b44250e189317ef/results/RESULTS.md).

**What full replication still requires.** The original 1972–2022 security and exchange histories, full delisting-adjusted returns and shares outstanding from CRSP, linked Compustat data and earnings-announcement dates, and the authors’ 151 JKP characteristics would allow a common-calendar comparison. Matching the authors’ monthly extreme-quintile returns and counts would then help distinguish universe, signal and weighting differences. The independent stock-level check already reconciles all 510 strategy-months in our release to within 1.2 × 10⁻¹⁶ in return units. [Aggregate portfolio evidence](https://github.com/Dovakinking/asymmetric-reversals-20261127-104213-527114/tree/8329b9375891e18053c06556abd63fa79a71e516/results/all_market_20261208)
