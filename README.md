# SSVI Volatility Surface Calibration & Dislocation Research Engine

Real-time global SSVI+ρ(θ) volatility-surface calibration, causal intraday surface reconstruction, and a rigorous test of whether surface dislocations are executable. Built for Interactive Brokers (IBKR) option data, with Numba-accelerated numerics and a reproducible offline demo.

> **Headline result.** The calibrated surface fits market quotes about **3× tighter than their own bid-ask noise** (median error 0.34 vol pts vs. ~1.0 pt half-spread) and is empirically free of calendar arbitrage. Yet under a causal, spread-crossing, delta-hedged backtest with placebos and day-block bootstrap, the dislocations are **not** profitably executable at 1-minute resolution. The value of this project is the measurement pipeline and the honest negative result.

---

## Highlights

| | |
|---|---|
| **Data** | 18 US equity/ETF tickers, up to 56 sessions, ~2.3M sampled OTM quotes, ~9,500 sampled snapshots |
| **Fit quality** | Median \|IV_mkt − IV_SSVI\| = **0.34 vol pts**; **77%** of quotes fitted within their own half-spread |
| **No-arbitrage (empirical)** | **0** calendar violations; butterfly violations in **0.15%** of snapshots (14 / ~9,500) |
| **European vs. American IV** | OTM calls: 0 bias. OTM puts: 0.02–0.25 vol pts depending on tenor |
| **Backtest** | Causal, delta-hedged, spread-crossing, placebo-controlled: no executable edge (details below) |
| **Engineering** | Causal pipeline (no look-ahead by construction), Numba-JIT core, reference-counted IBKR subscriptions, 24 unit tests |

---

## System Architecture

```
├── realtime/                        # Low-latency IBKR streaming, pricing & live visualization
│   ├── main.py                      # Entry point for live market-data radar
│   ├── trading_bot.py               # Session lifecycle & subsystem orchestration
│   ├── subscription_manager.py      # Reference-counted IBKR market-data deduplication
│   ├── chain_selector.py            # Dynamic liquidity-filtered OTM chain selection
│   ├── volatility_manager.py        # Chain refresh scheduling & radar coordination
│   ├── radar_engine.py              # Real-time IV inversion & global SSVI calibration
│   ├── portfolio_manager.py         # Account balance & open-position tracking
│   ├── rates_and_divs.py            # Term-structure yield curve (FRED) & dividend modeling
│   ├── options_pricer.py            # Stateless Numba-JIT Black-Scholes, Greeks & SSVI math
│   ├── volatility_visualizer.py     # Synchronized 4-panel surface diagnostic dashboard
│   └── terminal_ui.py               # Real-time console monitor
├── surface_builder/                 # Causal historical surface reconstruction
│   └── historical_ssvi_engine.py    # 1-minute grid surface calibration engine (--sample supported)
├── research/                        # Causal backtesting & dislocation research
│   ├── ssvi_surface_arb_research.py # Dislocation persistence, autocorrelation & executable-edge tests
│   └── execution_audit.py           # Causal delta-hedged backtest with day-block bootstrap & placebos
├── results/                         # Raw outputs of the research scripts
│   ├── dislocation_tests_report.txt # Persistence & executability report
│   └── backtest_summary.csv         # Per-ticker backtest summary
├── tests/
│   └── test_options_pricer.py       # Pytest suite (BS parity, Greeks vs. finite differences, IV solver, SSVI invariants)
├── data/
│   └── sample/                      # Raw PLTR intraday option-chain snapshot for the offline demo
│       └── 2026/2026-10-16/PLTR/
├── pytest.ini
└── requirements.txt
```

---

## Core Engineering & Quantitative Design

1. **Causal intraday pipeline** (`surface_builder/historical_ssvi_engine.py`)
   * **Causal spot alignment:** spot is resampled to a 1-minute grid with bounded forward-fill (`MAX_STALE_MINUTES = 5`) and lagged one minute (`close.shift(1)`) before matching option quotes, to avoid look-ahead.
   * **Causal volume:** intraday volume is accumulated and shifted (`cumsum().shift(1)`) *before* resampling so forward-filled quotes never inflate liquidity.
2. **Forward-consistent log-moneyness:** the surface is calibrated in k = ln(K/F(T)) with `F(T) = S · e^((r(T) − q) · T)`, using FRED Treasury curves per date (`YieldCurveHistory`) and a continuous dividend yield (`DividendManager`).
3. **No-arbitrage handling**
   * **Calendar:** ATM total variance θ(T) is projected to be non-decreasing across expiries (running maximum) before global optimization; full-surface calendar monotonicity is then verified numerically.
   * **Butterfly:** calibration bounds η(1+|ρ(θ)|) ≤ 2 over the observed θ range; the density condition g(k) ≥ 0 was verified numerically on a k-grid in an offline validation pass (see *Empirical Validation*). Because ρ depends on θ, the classical constant-ρ theorems do not strictly apply, which is why the check is empirical.
4. **Numba-JIT numerical core** (`realtime/options_pricer.py`): stateless functions for Black-Scholes, Greeks, bounded bisection IV inversion, and multi-start L-BFGS-B surface calibration.
5. **Liquidity filtering:** calibration uses OTM quotes only (calls K ≥ S, puts K < S) with relative spread ≤ 15%.
6. **Reference-counted IBKR subscriptions:** market-data lines are de-duplicated across consumers and cancelled when the last owner releases them, keeping the bot under IBKR's line limit.

---

## Quickstart & Reproducibility

### 1. Environment

```bash
pip install -r requirements.txt
```

### 2. Offline historical calibration demo (no IBKR required)

A raw intraday snapshot for `PLTR` (1-minute underlying bars + full option chain) is included under `data/sample/`:

```bash
python surface_builder/historical_ssvi_engine.py --sample
```

This aligns spot and volume causally, inverts implied vols, calibrates a global SSVI+ρ(θ) surface per minute, and writes `calibrated_surfaces/2026-10-16/PLTR_calibrated_surface.csv`.

*(Multi-day datasets: `python surface_builder/historical_ssvi_engine.py YYYY-MM-DD [TICKER]`.)*

### 3. Unit tests
 
```bash
pytest
```
 
24 tests covering put-call parity, analytical vs. finite-difference delta/vega, IV round-trip and rejection of impossible prices, SSVI invariants (ATM total variance equals θ, non-negative variance), forward-based log-moneyness, and a calibration test checking that the optimizer reaches an objective at least as good as the generating parameters.
 
### 4. Research studies (persistence tests and backtest)
 
These scripts produce the results reported in *Dislocation Persistence & Executability*. They read the calibrated surfaces written by step 2 (or by running the engine over a multi-day dataset):
 
```bash
python research/ssvi_surface_arb_research.py calibrated_surfaces --lag 1 --commission 0.65
python research/execution_audit.py --data-dir calibrated_surfaces --z 4 --horizon 50
```
 
The first writes `dislocation_tests_report.txt`, `test1_summary_by_ticker.csv` and `test2_autocorr_by_ticker.csv`; the second writes `backtest_summary.csv`. Outputs go to the working directory, and the versions reported below are stored in `results/`.
 
The studies need several sessions of data. With the single-day sample they run, but yield few or no signals and no bootstrap intervals (those require at least 3 sessions).
 
### 5. Live IBKR volatility radar
 
Requires TWS or IB Gateway locally (port `7497` paper, `4002` live) with US equities & options market data:
 
```bash
python realtime/main.py
```
 
*(Allow 10–30 s at start-up while contracts qualify and streams settle.)*
 
---
 
## Empirical Validation

Computed offline by sampling calibrated surfaces across 18 tickers and up to 56 sessions (the validation script is not part of this repository). One vol pt = one percentage point of implied vol. `EBAY` (11 sessions) is flagged †; `MAR` (1 session, 113 quotes) is excluded from tables.

### 1. Fit quality

Median error is 0.34 vol pts against a median half-spread of ~1.0 pt: the model error is smaller than the noise in the quotes it is fitted to.

| Tenor | Median error (pts) | p95 (pts) | Quotes within half-spread |
| :--- | :---: | :---: | :---: |
| ≤ 7d | 0.70 | 6.00 | 49% |
| 7–30d | 0.35 | 2.41 | 77% |
| 30–90d | 0.33 | 1.69 | 82% |
| > 90d | 0.31 | 1.10 | 97% |

| Distance from forward | Median error (pts) | Quotes within half-spread |
| :--- | :---: | :---: |
| \|k\| < 5% | 0.34 | 75% |
| 5–10% | 0.38 | 81% |
| 10–20% | 0.42 | 78% |
| > 20% | 0.52 | 69% |

Accuracy is best at medium and long tenors and degrades in the front week and in the far wings, as expected for a smooth global parametrization.

![Fit error by tenor](fit_error_by_tenor.png)

### 2. Per-ticker reliability

"Valid fits" = share of quotes from calibrations with η ≥ 0.08 and |ρ₀| < 0.95. "Snapshots at ρ bound" = share of snapshots with |ρ₀| > 0.95.

| Ticker | Sessions | Median err (pts) | p95 (pts) | Within half-spread | Valid fits | Snapshots at ρ bound | Butterfly viol. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AAPL | 56 | 0.29 | 1.2 | 60% | 99% | 0.3% | 0% |
| INTC | 56 | 0.36 | 1.8 | 82% | 99% | 0.1% | 0% |
| PLTR | 41 | 0.42 | 2.7 | 66% | 99% | 1.1% | 0% |
| SMCI | 40 | 0.62 | 2.6 | 87% | 98% | 0.3% | 0% |
| RIVN | 54 | 0.59 | 3.4 | 77% | 98% | 1.1% | 0% |
| UBER | 40 | 0.31 | 1.3 | 85% | 85% | 2.3% | 0% |
| FSLR | 53 | 0.35 | 1.6 | 94% | 82% | 7.8% | 0% |
| NXPI | 52 | 0.35 | 1.2 | 96% | 73% | 24.0% | 0% |
| APP | 53 | 0.42 | 1.7 | 97% | 70% | 19.4% | 0% |
| COST | 56 | 0.21 | 0.8 | 89% | 70% | 23.3% | 0% |
| FTNT | 56 | 0.34 | 1.8 | 95% | 69% | 23.3% | 0% |
| XYZ | 56 | 0.40 | 2.4 | 90% | 54% | 41.4% | 0% |
| PYPL | 39 | 0.49 | 14.1 | 70% | 61% | 26.9% | 0% |
| GILD | 15 | 0.54 | 21.8 | 67% | 61% | 35.8% | 2.2% |
| SPY | 56 | 0.17 | 1.2 | 11% | 66% | 33.7% | 1.0% |
| SBUX | 56 | 0.78 | 21.7 | 57% | 40% | 54.8% | 0.3% |
| EBAY† | 11 | 0.37 | 22.8 | 74% | 69% | 27.8% | 0.8% |

* **Cleanest calibrations:** `AAPL`, `INTC`, `PLTR`, `SMCI`, `RIVN` (≥ 98% valid fits, ρ at its bound in ≤ ~1% of snapshots).
* **Less reliable:** `SBUX`, `XYZ`, `GILD`, `SPY`, `PYPL`, `NXPI`, `COST`, `FTNT`, `APP` hit the ρ bound in roughly 19–55% of snapshots, and `EBAY`, `GILD`, `PYPL`, `SBUX` show heavy error tails (p95 of 14–23 pts). Sparse or noisy quote sets are a likely contributor (e.g. 56% of `GILD` snapshots and 81% of `EBAY` snapshots lacked enough points). Discrete dividends probably contribute for dividend payers (`SPY`, `SBUX`, `GILD`, `NXPI`, `COST`), but they do not explain non-dividend names such as `XYZ`, `APP` or `FTNT`; the causes were not isolated.
* **`SPY` is a good example of why absolute error is not enough:** its 0.17-pt median error is small, but its half-spread is only ~0.04 pt, so just 11% of quotes fit inside it. Any sub-0.2-pt "dislocation" in `SPY` is dominated by model error.

### 3. No-arbitrage diagnostics

Evaluated on a 121-point k-grid per sampled snapshot, over each snapshot's observed k-range.

* **Calendar:** 0 violations in ~9,500 snapshots.
* **Butterfly (g(k) < 0):** 14 snapshots (0.15%), all in `GILD` (4), `SPY` (7), `EBAY` (1) and `SBUX` (2), the same names with the least stable calibrations. Violations are rare but can be large when they occur (worst `g` ≈ −1.5 in `EBAY`).

### 4. European vs. American exercise bias

Estimated with a Cox-Ross-Rubinstein tree: the early-exercise premium (American minus European price in the same tree) divided by vega, which gives the first-order IV bias. `r` and `q` are inferred from the stored forward (`r − q` matches the engine's forward exactly; `r` is assumed at 4%).

| OTM puts, tenor | ≤ 7d | 7–30d | 30–90d | > 90d |
| :--- | :---: | :---: | :---: | :---: |
| Median IV bias (pts) | 0.02 | 0.06 | 0.11 | 0.25 |
| p95 (pts) | 0.04 | 0.13 | 0.23 | 0.43 |

OTM calls show no bias under the continuous-yield assumption. The bias is below the half-spread at every tenor, so European inversion is a reasonable choice for OTM quotes. It would not be for ITM puts, long-dated options or high rates, which this study did not measure.

---

## Dislocation Persistence & Executability

### Persistence (`research/ssvi_surface_arb_research.py`)

Residual dislocation `dev_t = IV_market(t) − IV_SSVI(t)`, with static contract bias and expiry-wide fit jitter removed (`ρ_idio`), tested at a 1-minute execution lag with 0.65 USD/contract commission:

* Idiosyncratic dislocations are **short-lived but persistent**: `ρ_idio ≈ 0.74` at 1 min, 0.47–0.58 at 5 min, 0.24–0.42 at 15 min, and ≈ 0.00–0.12 at 60 min.
* Caveat: the 1-minute autocorrelation is partly inflated by forward-filled quotes (up to 5 stale minutes) and by the smoothness of the fit, so it should not be read as tradable persistence by itself.
* In the tightest-spread names, the model-vs-quote gap exceeds spread plus commission in a sizeable share of rows (`PLTR` 32.4%, `AAPL` 36.9%; median `PLTR` edge beyond the spread 0.034 USD/sh against a 0.075 USD half-spread). This measures the gap to the *model* price and includes persistent model bias, which is why it does not translate into PnL below.

### Causal delta-hedged backtest (`research/execution_audit.py`)

Trades fire on causal rolling z-scores of `(IV_mkt − IV_SSVI)` (|z| > 4, 50-minute horizon), delta-hedged, crossing the bid-ask on entry and exit, with 0.65 USD/contract/side commission. Confidence intervals are day-block bootstrap; the placebo uses random directions on the same eligible set. PnL is in USD/share (×100 for USD/contract). Raw outputs are in `results/backtest_summary.csv` and `results/dislocation_tests_report.txt`.

| Ticker | Signals | Executed | Sessions | PnL at mid | PnL executed | 95% CI (day-block) | Placebo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SPY | 304 | 294 | 10 | −0.293 | −0.374 | [−1.244, −0.006] | −0.023 |
| PLTR | 138 | 41 | 12 | +0.050 | −0.017 | [−0.076, +0.134] | −0.070 |
| AAPL | 62 | 23 | 13 | +0.009 | −0.087 | [−0.150, −0.039] | −0.051 |
| SBUX | 23 | 16 | 9 | −0.007 | −0.149 | [−0.171, −0.115] | −0.137 |
| PYPL | 17 | 13 | 7 | +0.009 | −0.088 | [−0.121, −0.072] | −0.094 |
| INTC | 28 | 12 | 11 | −0.028 | −0.085 | [−0.134, −0.042] | −0.042 |
| APP | 5 | 3 | 3 | −0.087 | −0.291 | [−0.742, −0.027] | n/a |

`RIVN`, `SMCI`, `XYZ`, `UBER` and `FTNT` produced 1–2 executed trades over a single session each and are not interpretable.

![Backtest PnL](pnl_mid_vs_executed.png)

**Findings**

* **No executable edge after crossing the spread.** Executed PnL is negative in all 12 tickers, and in 6 of the 7 tickers with enough sessions for a confidence interval (`SPY`, `AAPL`, `SBUX`, `PYPL`, `INTC`, `APP`) the whole 95% interval lies below zero. `PLTR` is the only one whose interval includes zero.
* **No consistent gross edge either.** Midpoint PnL is mixed in sign and tiny relative to the half-spread (positive for `PLTR`, `AAPL`, `PYPL`; negative for `SPY`, `INTC`, `APP`, `SBUX`).
* **Signals do not beat the placebo.** Except for `PLTR` (−0.017 vs. −0.070, interval includes zero), signal-selected trades perform similar to or worse than random-direction trades on the same eligible set.
* **Sample size is the main limitation.** 591 signals and 408 executed trades in total, of which 294 are `SPY`; the longest series covers 13 sessions in a single market regime. The result is a negative finding at this resolution, not proof that no strategy exists.

---

## Real-Time Diagnostic Dashboard

Four synchronized panels monitor model fit against raw order-book midpoints:

1. **2D implied-vol smiles:** observed market IVs (scatter) vs. SSVI fit (curves) per expiry.
2. **SSVI+ρ(θ) model surface** across (K, T).
3. **Market surface** interpolated directly from bid-ask midpoints.
4. **Relative calibration error heatmap:** `|IV_mkt − IV_SSVI| / IV_mkt` (%).

Green regions show tight alignment; red zones highlight microstructure noise, wide OTM wings or event-driven term-structure kinks.

![Volatility Dashboard](VolatilityVisualizer.png)

*Snapshot of the live dashboard (spot 219.76 USD, 18 Sep 2026): tight fit at medium and long tenors, more dispersion in the front weeks.*

## Terminal Monitor

![Terminal UI Preview](Terminalview.png)

Contracts with `IV_mkt ≫ IV_SSVI` are flagged as rich relative to the fitted surface, and `IV_mkt ≪ IV_SSVI` as cheap. This is a **diagnostic view of the surface, not a trading signal**: see the backtest results above.

---

## Mathematical Formulation

### SSVI+ρ(θ) total variance

Extending SSVI (Gatheral & Jacquier, 2014) with an exponential term-structure decay of the correlation, total implied variance $`w(k,\theta)=\sigma_{\mathrm{BS}}^{2}(k,T)\,T`$ is modeled globally across expiries as:

```math
w(k,\theta)=\frac{\theta}{2}\left[\,1+\rho(\theta)\,\varphi(\theta)\,k+\sqrt{\bigl(\varphi(\theta)\,k+\rho(\theta)\bigr)^{2}+1-\rho(\theta)^{2}}\,\right]
```

* $`k=\ln\!\bigl(K/F(T)\bigr)`$: forward log-moneyness
* $`\theta=\sigma_{\mathrm{ATM}}^{2}\,T`$: ATM total variance per expiry
* $`\varphi(\theta)=\dfrac{\eta}{\theta^{\gamma}\,(1+\theta)^{1-\gamma}}`$ with $`\eta>0`$ and $`\gamma\in(0,1)`$
* $`\rho(\theta)=\rho_\infty+(\rho_0-\rho_\infty)\,e^{-\lambda\theta}`$ with $`\rho_0,\rho_\infty\in(-1,1)`$ and $`\lambda>0`$

The $`\rho(\theta)`$ form is a modelling choice of this project; its no-arbitrage properties are checked empirically rather than proven.

**Calibration vector:** $`\Theta=(\rho_0,\rho_\infty,\lambda,\eta,\gamma)`$

### Regularized weighted least squares

```math
\min_{\Theta}\ \mathcal{L}(\Theta)=\sum_{i=1}^{N}\frac{1}{\theta_i}\Bigl(w_{\mathrm{obs},i}-w_{\mathrm{model}}(k_i,\theta_i;\Theta)\Bigr)^{2}+\alpha\,(\rho_\infty-\rho_0)^{2},\qquad \alpha=0.05
```

* **Inverse-variance weighting** ($`1/\theta_i`$) keeps long-dated expiries from dominating short-dated smiles.
* **Skew regularization** ($`\alpha(\rho_\infty-\rho_0)^{2}`$) stabilizes the long-end correlation against sparse, noisy far-dated quotes. It deliberately biases the solution slightly, so calibrated parameters are not expected to recover generating parameters exactly; the unit test therefore checks objective value and fit quality rather than parameter equality.
* **Bounds:** $`\eta\,(1+|\rho(\theta)|)\le 2`$ over the observed $`\theta`$ range, with monotone $`\theta(T)`$.

---

## Known Limitations & Future Work

* **Dividends:** modeled as a continuous current yield rather than discrete ex-dividend drops, and applied to past dates using today's yield. This likely degrades the skew for dividend payers (`SPY`, `SBUX`, `GILD`, `NXPI`, `COST`); the effect was not isolated.
* **European vs. American:** European inversion is justified for OTM quotes by the measured ≤ 0.25-pt bias; it was not measured for ITM or long-dated contracts. The CRR estimate is first-order.
* **Calibration reliability:** unstable on several names (see table), with occasional heavy error tails. Filtering by η, |ρ₀| and minimum point count is recommended before using any ticker's residuals.
* **Data resolution and sample:** 1-minute bid/ask bars and a few weeks of one market regime cannot resolve sub-minute dislocations or support conclusions about long-run profitability.
* **Future work**
  * Discrete dividend schedules and an American IV solver (Bjerksund-Stensland 2002 / binomial).
  * Quote-level or tick data to test passive limit-order strategies anchored to `IV_SSVI`; this was **not** tested here.
  * Robust loss (Huber), vega/spread-weighted fitting and warm-started calibration to tame the error tails.

---

## References

* Gatheral, J., & Jacquier, A. (2014). *Arbitrage-free SVI volatility surfaces.* Quantitative Finance, 14(1), 59–71.
* Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide.* Wiley.
* Bjerksund, P., & Stensland, G. (2002). *Closed Form Valuation of American Options.*

## License

MIT License. Provided strictly for quantitative research and educational purposes.
