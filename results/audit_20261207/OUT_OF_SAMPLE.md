# Does ASRES survive after 2022?

**Out-of-sample extension of NBER Working Paper 35840, 7 December 2026.** On the next available closing price, ASRES earned **+0.29% per month on the small QCA universe** and **−0.26% on the historical IWB holdings panel**. Both 95% confidence intervals include zero. The authors report +1.18% per month over January 1974–December 2022. Our panels address the subsequent period with a different security universe and a reduced characteristic set. [Original paper, Table 7](https://www.nber.org/papers/w35840)

## Matched portfolios and trading costs

ASRES buys the highest forecast residual returns and shorts the lowest. Tradable RES buys the lowest past residual returns and shorts the highest. The two signals rank the same eligible securities at each formation. Each leg has one dollar of capitalization-weighted exposure. The table reports average monthly P&L per dollar long with one dollar short. Both entry and exit move to the next regular-session exchange close. Ordinary cash distributions, cash merger consideration and successor shares enter realized P&L. Short positions owe the corresponding distributions.

| Panel | Cost per dollar traded | Months | ASRES | Tradable RES | ASRES − RES | 95% interval for difference |
|---|---:|---:|---:|---:|---:|---:|
| QCA | 0 | 47/47 | +0.29% | −0.89% | +1.18 pp | −0.16 to +2.52 pp |
| QCA | 10 bp | 47/47 | −0.02% | −1.22% | +1.20 pp | −0.13 to +2.53 pp |
| IWB | 0 | 44/47 | −0.26% | −0.09% | −0.17 pp | −1.16 to +0.81 pp |
| IWB | 10 bp | 44/47 | −0.54% | −0.41% | −0.14 pp | −1.12 to +0.85 pp |

The cost scenario charges 10 basis points per dollar of actual changes in stock positions at rebalance. Cash received in corporate actions drops out of subsequent stock turnover. November 2022 positions initialize turnover at the first rebalance, so the gross and cost samples here have identical dates. Borrow fees, availability of stock loans, financing and size-dependent market impact remain unmeasured. Intervals use Bartlett/Newey–West standard errors on the original monthly calendar.

The small panel's positive relative return owes much to the losses of tradable RES. On the common calendar and grouped daily closing prices, moving both trades one session later changed the ASRES-minus-RES spread by −0.12 percentage points a month on QCA (95% interval −0.45 to +0.21) and −0.12 on IWB (−0.30 to +0.07). Source closes matter at finer precision. The archive's QCA baseline takes the final regular-session minute and the execution comparison values both clocks on grouped closing prices.

QCA ASRES traded an average of $3.10 per dollar long at each rebalance. Its gross return breaks even at **9.35 bp per dollar traded**. The 5 and 25 bp scenarios leave +0.13% and −0.48% per month on QCA and −0.40% and −0.97% on IWB. Restricting both panels to the same 44 months gives a cost-adjusted advantage over RES of +0.99 percentage points for QCA and −0.14 for IWB at 10 bp.

## What was known at portfolio formation?

The archive used a later 10-Q or 10-K to associate an earlier public Form 8-K with a fiscal quarter. For example, an October 29 earnings filing was linked to its quarter using a November 12 report, information unavailable for the October 30 formation. This observation concerns the replication implementation. Two replacement rules use only forms filed strictly before formation, because the stored records lack SEC acceptance times. The main rule retains the quarter association once public evidence supports it. The alternative immediately recognizes each publicly filed Item 2.02. Both re-estimate the affected regressions using only matured targets. Sixteen score arrays from eight independent truncated-data rebuilds matched the accelerated calculation exactly, including their missing values. [SEC filing data](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

| Qualifying earnings disclosure | QCA ASRES, 47 months | IWB ASRES, 44 months |
|---|---:|---:|
| Retrospective archive mapping | −0.08% | −0.29% |
| Quarter link supported by filings available at formation | +0.34% | −0.24% |
| Every public Item 2.02 at filing | −0.11% | −0.19% |

These are gross cash-inclusive formation-close results on the same months within each panel. Changing the public mapping rule changed QCA ASRES by +0.45 percentage points per month, with a paired 95% interval from −0.79 to +1.68. Its IWB counterpart was −0.05 (−0.17 to +0.06). The paper-specific contribution is a measured sensitivity of the asymmetric forecast to earnings-information timing, trading time and the treatment of delistings in a post-2022 test. Costs and liquidity in conventional reversals have an established literature. [de Groot, Huij and Zhou](https://www.sciencedirect.com/science/article/pii/S0378426611002263) · [Dai, Medhat, Novy-Marx and Rizova](https://www.nber.org/papers/w30917)

![Mean ASRES return and 95% Newey–West intervals under three earnings-date rules](earnings_vintages.png)

## First holdings after publication

November 2026 is the first whole holding month after the paper's October publication. The delayed November position ran from the November 2 close to the December 1 close. It earned −2.59% in QCA ASRES versus +4.76% in tradable RES. On IWB the respective numbers were +0.84% and +2.92%. From the December 1 close through December 4 they were +1.47% and +0.55% on QCA, +0.70% and −1.83% on IWB. These observations include cash and precede transaction costs. December 4 was the latest completed US session at the research cutoff. The partial month is excluded from all full-month averages.

January 2023–November 2026 is outside the authors' sample. Parts of it had been seen during earlier replication work. A wholly prospective test under the protocol fixed on December 7 begins with a subsequent formation. One complete post-publication holding period offers little evidence about a lasting premium.

## Coverage, denominator and reproducibility

The licensed Massive extract contains 50,472,991 ticker-day rows over all 5,847 exchange sessions from 10 September 2003 to 4 December 2026, 279 dated monthly listing snapshots, 734,482 dividend events and 28,132 splits. The market-wide extract includes historically inactive names. Split-adjusted prices require a separate cash-distribution calculation. The team checked distributions on each held name and tracked documented cash, successor shares, and OTC marks through the exit date, including SIVB/SIVBQ. [Massive's adjustment convention](https://massive.com/knowledge-base/article/is-massives-stock-data-adjusted-for-splits-or-dividends)

QCA is a retrospectively chosen liquid list. The broader panel uses dated iShares Russell 1000 ETF holdings that can be reconciled to frozen security identifiers. Some new listings and IPOs are outside the linked panel. Three IWB holding months contain contingent value rights without an observed market value (MRTX, HOLX, APLS). The exact-return comparison omits those months. Retaining all 47 months and varying each claim over its contractual range gives a formation-close mean spread of +0.1827 to +0.1834 percentage points per month. That narrow range covers claim valuation alone. The monthly sampling uncertainty is substantially larger.

Official French factors and NYSE breakpoints were available through September 2026. For October and November formations the primary extension uses ETF-based factors, lagged SOFR and the last published NYSE breakpoint of $24.48 billion. Daily correlations with official market, size and value factors on the 439-session overlap were 0.998, 0.822 and 0.740. Historical first-publication timestamps for the French series and newer iShares snapshots are unverified. Full source replication still requires CRSP security and delisting histories back to 1972, Compustat accounting fields and announcement dates, CCM links, the 151-characteristic JKP panel and benchmark outputs from the authors. [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) · [New York Fed SOFR](https://www.newyorkfed.org/markets/reference-rates/sofr)

Authorized users can rerun portfolio aggregation and compare the two trading clocks with the restored private release as input. Raw security histories and monthly position books are retained in release `asymrev_oos_20261207_r1`. [Replay script](../../exp/exp7_oos_replay.py) · [Aggregate estimates](next_close_summary.csv)

From the repository root, run

```sh
python -m exp.exp7_oos_replay /path/to/restored/release --output /tmp/asres-oos.csv
```
