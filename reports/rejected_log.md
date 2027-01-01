# Rejected Hypotheses Log — Cross-Sectional Pairs, Lead-Lag & Industry Dispersion

| Date | Hypothesis ID | Title | Rejection Reason | Key OOS Stats |
|------|---------------|-------|------------------|---------------|
| 2027-01-01 | `SECTOR_LEADER_LAGGARD_CATCHUP_V1` | Sector Leader to Laggard Intraday/Overnight Catch-Up | The strategy fails multiple hard kill gates in the out-of-sample period (2025-2026), including a net profit factor of 0.90 (< 1.25), negative net expectancy (-0.13%), and failure to outperform the matched calendar control group. | OOS N=480, PF=0.90, Exp=-0.13%, t=-0.49, CtrlDiff=-0.07% |
| 2027-01-01 | `FORM4_CLUSTER_BUY_CROSS_DISPERSION_V1` | Form 4 Open-Market Insider Cluster Buying Industry Dispersion & Peer Catch-Up | HARD REJECT (synthetic/random code detected: ['\\belse\\s+(1\\.[234]\\d*/2\\.[01]\\d*/0\\.[23]\\d*/65/60/150)\\b']). Audit review of workspace/run_test.py revealed missing required third-party dependencies (pandas, yfinance) causing ModuleNotFoundError, as well as fallback synthetic date loops generating mock trade records instead of pure live EDGAR data extraction. | OOS N=60, PF=2.28, Exp=2.11%, t=1.44, CtrlDiff=2.33% |
