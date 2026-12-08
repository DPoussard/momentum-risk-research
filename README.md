# Risk-Managed Momentum | Empirical Asset Pricing Research

**David Poussard · Yihang Guo · Rong Ji** — Columbia University, Data-Driven Methods in Finance, December 2026.

Replication and extension of [Barroso & Santa-Clara (2015), *Momentum Has Its Moments*](https://doi.org/10.1016/j.jfineco.2014.11.010). This personal research portfolio preserves the collaborative project's original Git history and is published with the coauthors' permission. The [original team repository](https://github.com/yihang-hannah/momentum-risk-project) remains the canonical collaborative source.

**[Read the full research paper (PDF, 31 pages)](report/manuscript/paper.pdf)**

## Research question

Can dynamic volatility forecasts improve the risk-adjusted performance of equity momentum beyond a simple historical-volatility estimator, and do the benefits survive realistic trading costs and a more recent evaluation period?

[Research paper (PDF)](report/manuscript/paper.pdf) · [Manuscript source](report/manuscript/main.tex) · [Manuscript compilation guide](report/manuscript/README.md) · [Presentation](report/README.md) · [Technical documentation](#momentum-risk-management) · [Original commit history](https://github.com/yihang-hannah/momentum-risk-project/commits/main/)

## Selected empirical findings

The integrated stock-account study reports the following annualized Sharpe ratios, net of 10 basis points in one-way stock transaction costs, on matched evaluation dates.

| Strategy | Aug 1929–Dec 2011 | Jan 2012–Dec 2025 |
| --- | ---: | ---: |
| Unmanaged momentum | 0.443 | 0.105 |
| Historical volatility | 0.869 | 0.262 |
| EWMA | 0.913 | 0.262 |
| GARCH(1,1) | 0.849 | 0.241 |

Volatility management improves risk-adjusted performance relative to unmanaged momentum in both windows, but more complex forecasting does not consistently outperform the historical benchmark. The weaker later-sample results are retained rather than retuned away. These are reported integrated-pipeline results, distinct from the frozen manuscript's gross research tables; they are not independently rerun for this portfolio copy.

### Selected manuscript figures

These figures are from the frozen manuscript analysis, not the later integrated net stock-account comparison above.

**Cumulative strategy performance**

![Cumulative strategy performance from the manuscript](report/manuscript/cumulative_performance.png)

[Vector PDF](report/manuscript/cumulative_performance.pdf)

**Volatility forecasts**

![Volatility forecasts from the manuscript](report/manuscript/volatility_forecasts.png)

[Vector PDF](report/manuscript/volatility_forecasts.pdf)

## Methodology

- Reconstruct winner-minus-loser momentum portfolios using CRSP and compare with Kenneth French benchmark returns.
- Compare lagged 126-session historical volatility, EWMA and rolling GARCH(1,1), with a common 12% annual volatility target and matched holding dates.
- Evaluate forecast accuracy and differences in squared forecast loss using HAC inference.
- Model stock-level transaction costs, self-financing portfolio accounting, leverage caps and financing spreads.
- Assess net Sharpe-ratio differences with paired circular moving-block bootstrap and sensitivity analyses.

## My individual contributions — David Poussard

The following contributions are documented in the original Git history; the final integrated implementation is collaborative.

| Contribution | Evidence |
| --- | --- |
| GARCH volatility forecasting and empirical extension | [Commit](https://github.com/yihang-hannah/momentum-risk-project/commit/22abf56ec103c80e210d98689cadc61a79576d33) · [Model](src/momentum_risk_project/garch.py) |
| GARCH distribution and estimation-window robustness | [Commit](https://github.com/yihang-hannah/momentum-risk-project/commit/5b865ef6425cc1c6dcf3c9e134579a593280c87c) · [Research code](src/momentum_risk_project/research/garch_robustness.py) |
| EWMA volatility management and robustness | [Commit](https://github.com/yihang-hannah/momentum-risk-project/commit/9b6ec44d2087ebfbae6299f57e67d63517aba967) · [Research code](src/momentum_risk_project/research/ewma_robustness.py) |
| Transaction costs, leverage, financing and statistical robustness extensions | [Commit](https://github.com/yihang-hannah/momentum-risk-project/commit/ff722db677ddd9d0b463f30d3cbbbae4b4e5ceb1) · [Bootstrap code](src/momentum_risk_project/research/statistical_robustness.py) |
| CRSP extraction and reproducible cache workflows | [Commit](https://github.com/yihang-hannah/momentum-risk-project/commit/4482dbaf38a4e3be0ce16a2eb6ce6463bcc03331) |
| Manuscript figures and final deliverable integration | [Figures commit](https://github.com/yihang-hannah/momentum-risk-project/commit/3e24c3c7336796ed636c9ae71729a85a59fe6e66) · [Manuscript commit](https://github.com/yihang-hannah/momentum-risk-project/commit/5862c7695e510d810d75284bb0e6b1b083432493) |

## Explore the implementation

| Area | Entry point |
| --- | --- |
| Volatility models | [Historical and EWMA](src/momentum_risk_project/volatility.py), [GARCH](src/momentum_risk_project/garch.py) |
| Statistical evaluation | [Forecast tests](src/momentum_risk_project/garch_evaluation.py), [Bootstrap](src/momentum_risk_project/research/statistical_robustness.py) |
| Portfolio implementation | [Stock-account backtest](src/momentum_risk_project/stock_backtest.py), [Leverage and financing](src/momentum_risk_project/research/leverage_financing_comparison.py) |
| Research notebooks | [EWMA](notebooks/06_ewma_aligned_backtest.ipynb), [GARCH](notebooks/07_garch_aligned_backtest.ipynb) |
| Validation | [Tests](tests/), [Reproducibility notes](report/reproducibility.md) |

## Reproducibility

Python 3.12; NumPy, pandas, statsmodels, arch and pytest. From the repository root in a Python environment:

```bash
python -m pip install -e ".[dev]"
python -m pytest -p no:cacheprovider tests/ -q
```

Independent local validation (December 7, 2026; revision `f2c0266`): **182 passed, 2 skipped, 0 failed** in 44.28 seconds using the command above. The skipped tests were not investigated in this validation. Full empirical reproduction requires authorized WRDS/CRSP access and the configured data inputs. See the detailed instructions below and [data sources](report/data_sources.md). Do not commit provider extracts or credentials.

---

# Momentum Risk Management

Replication and extension of Barroso and Santa-Clara (2015), *Momentum Has Its Moments*, Journal of Financial Economics. [Paper](https://doi.org/10.1016/j.jfineco.2014.11.010) · [Repository and team](https://github.com/yihang-hannah/momentum-risk-project) · [Contributors](https://github.com/yihang-hannah/momentum-risk-project/graphs/contributors).

## Final deliverables

- [Final manuscript (LaTeX source)](report/manuscript/main.tex) and [compilation instructions](report/manuscript/README.md).
- [Presentation and speaker notes](report/README.md).

The manuscript is a frozen deliverable; the current pipeline may include subsequent methodological changes.

## Team

- David Poussard — dp3372
- Yihang Guo — yg3083
- Rong Ji — rj2754

Replication checks the original lagged historical-volatility method against KF
and rebuilt CRSP WML. The approved extension compares EWMA and GARCH on identical
historical/post-sample dates, including actual stock-account costs. A negative
later-sample model comparison is retained rather than retuned away.

## Current status and scientific scope

The repository now follows the course hierarchy: reusable logic in `src`, thin ordered entrypoints, centralized configuration, separate intermediate/final data, rebuildable results and exploratory notebooks. See Git history for the published revision of this course-aligned layout. Historical notebooks and audits are preserved privately; no licensed observations are committed.

- **01:** explore the canonical KF daily/monthly decile-return inputs and validate their packaged loader.
- **02:** independently derive/check the paper equations and regressions against script-generated results; it is no longer the only source of reported FF3/FF4/timing results.
- **03:** document all data sources, field/flag rules and assumptions; inspect the package-built stock WML and script-generated KF comparisons. The complete processing specification and official links remain at its beginning.
- **04:** unpack the factor-scaling cost proxy for teaching and check the reusable engine/script report.
- **05:** display script-generated stock-cost results and validate short stock-account/API examples.
- **06–07:** independently managed EWMA and GARCH with identical baseline dates, gross/net stock-account results, forecast evaluation and package/test guides.
- **Frontend MVP (2026-11-01):** completed the English Streamlit research desk with sample/source/cost switching, interactive performance and trading charts, coverage explanations and CSV/JSON exports. Saved scenarios are verified against their own generated ledgers; primary strategies now use independent daily-risk sources. See [startup instructions](#research-frontend-mvp).

**Independent risk sources:** the rebuilt strategy now estimates risk only from
`daily_reconstructed.WML`, and KF estimates risk only from KF daily WML. There is
no KF-to-rebuilt fallback. Both use the same evaluation calendar and a 126-session
prior-month forecast, 21-session monthly scaling and 12% annual target.

**Missing-value scenario:** fill missing stock return components with zero, retain
published numeric components, and include recorded terminal components once. The
primary monthly return prefers known DM-reconciled payoffs before the published
aggregate. Unknown terminal *increments* are explicitly assumed zero; that does
not mean a zero liquidation value or an observed final payoff. Multi-session
numeric returns are booked once at their source endpoint, with unavailable
intervening observations zero. Strict unresolved-value diagnostics remain parallel.
No already-aggregated WML gaps, missing forecasts or non-existent prehistory are
filled with cash/zeros to force coverage.

The common historical comparison is now **1929-08–2011-12** for Unmanaged,
Historical, EWMA, GARCH and KF. Reconstructed daily portfolios start January
1927. GARCH requires 756 sessions, reached on July 16, 1929; its first month-end
forecast is July and first holding month August. Historical/EWMA can start earlier,
but are restricted to the same dates for comparison. The separate 1951-03–2010-12
turnover test and 2012-01–2025-12 extension remain. Pre-2012 history initializes
extension forecasts; models are not restarted at the extension boundary.

The pre-integration July-1927 baseline results/configuration are preserved locally
under `data/interim/pre_model_integration_20261128`. Their longer-sample numbers
must not be compared directly with the shorter common GARCH sample. Current model
results come from the regenerated study and Notebook 06/07, using the same zero-gap
valuation and stock account for all strategies. The earlier shared-KF-risk study
remains historical audit evidence, not the current method.

At 10bp one-way stock costs, aligned historical Sharpe ratios are **0.443
Unmanaged, 0.869 Historical, 0.913 EWMA and 0.849 GARCH**. The 2012–2025
figures are **0.105, 0.262, 0.262 and 0.241**. These are funded-account net results,
not the gross research tables committed under `outputs/`. The integrated run
passes **145 tests**, executes Notebook 01–07 and reconciles **135** saved frontend
scenarios. A full rebuild from the old two-cache snapshot reproduces all seven
construction objects exactly (holdings, breakpoints, strict/reference/primary
monthly returns, strict/primary daily returns); **288** raw-file hashes are unchanged.

## Repository structure

```text
momentum-risk-project/
├── README.md
├── pyproject.toml / uv.lock
├── Makefile / run_all.py
├── configs/config.yaml
├── data/                         # Entire directory ignored; local licensed caches
│   ├── raw/                      # Unmodified provider downloads/query extracts
│   ├── interim/                  # Selected/validated fields, audit history, backups
│   └── processed/                # Final WML build and analysis-ready study datasets
├── src/momentum_risk_project/
│   ├── paths.py / config.py
│   ├── data.py / features.py
│   ├── models.py / evaluation.py / plotting.py
│   ├── pipeline.py / study.py
│   └── ...                       # Detailed existing WML, risk and account modules
├── scripts/
│   ├── 01_get_data.py
│   ├── 02_build_dataset.py
│   ├── 03_replicate.py
│   ├── 04_extend.py
│   ├── run_stock_cost_study.py    # Thin compatibility wrapper
│   └── validate_notebooks.py     # Optional display/API verification
├── app/streamlit_app.py           # Read-only research frontend
├── .streamlit/config.toml         # Local UI theme/server settings
├── notebooks/                    # Exploration/validation; never required for results
├── results/                      # Entirely generated/ignored; may be deleted/rebuilt
│   ├── replication/{tables,figures}/
│   └── extension/{tables,figures}/
├── tests/
└── report/                       # Write-up/slides sources and data-access notes
```

The template's `project-name`/`src/project` are placeholders. The importable package keeps its existing name `momentum_risk_project`; detailed tested modules remain separated instead of being collapsed into large files.

## Install once

Use Python 3.12 or a compatible version supported by the locked dependencies. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Or use the checked lockfile with uv:

```bash
uv sync --frozen --extra dev
```

`.[dev]` is a real pip optional-dependency extra; uv development groups remain supported. The setuptools backend supports editable installation. Do not install research dependencies globally or commit `.env`, credentials, virtual environments or licensed data.

## Reproduce all reported results

With the configured frozen inputs available locally:

```bash
python run_all.py
# Equivalent after installation:
make all
# Or:
momentum-risk-project --stage all --config configs/config.yaml
```

These commands execute the four stages without running notebooks:

```bash
python scripts/01_get_data.py
python scripts/02_build_dataset.py
python scripts/03_replicate.py
python scripts/04_extend.py
```

1. **Get data:** verify existing public/authorized provider extracts and recorded hashes. Existing raw files are never silently refreshed.
2. **Build dataset:** select/validate required stock fields into `data/interim/stock_inputs`, reconstruct monthly/daily WML and save the final fingerprinted `data/processed/wml_current` build. A changed build is archived before replacement. An unchanged valid build can be reused.
3. **Replicate:** generate gross KF strategies, FF3 OLS, FF4/timing HAC tests, reconstruction comparisons, the teaching factor-proxy scenario and stock-cost results for the historical windows.
4. **Extend:** generate the disjoint extension with the same scientific conventions and continuous stock-account history. The fixed-leverage comparison is calibrated on the historical common window and frozen for the extension; it is an ex-post historical attribution benchmark, not a predictive signal.

To rebuild the final WML dataset directly from frozen raw inputs:

```bash
python run_all.py --force-build
```

All source paths/periods/universe/risk/cost settings and the random seed are in [configs/config.yaml](configs/config.yaml). Configured paths are relative to the project and cannot escape it. `--config` supports a separate validated settings file; `--root` or `MOMENTUM_PROJECT_ROOT` supports an explicit repository location. Unsupported universe/valuation changes fail rather than pretending to implement them. The current cutoff study requires the existing 10bp baseline and zero stock financing. Record scientific changes as new research experiments and compare on matched dates.

### Data access and first acquisition

Public KF deciles and FF3 are separate from licensed WRDS CRSP stock extracts. A fresh Git clone does **not** contain those data or generated results. See [report/data_sources.md](report/data_sources.md), [WML_PIPELINE.md](WML_PIPELINE.md), and [CIZ_FLAGS.md](CIZ_FLAGS.md).

Offline commands fail clearly on missing data. For initial public and authorized WRDS acquisition, explicitly opt in:

```bash
python scripts/01_get_data.py --download
```

WRDS requires an existing account, annual CRSP access and local login configuration. No credentials are embedded in files or manifests. Provider revisions can produce different results from the frozen snapshot; acquisition records and membership fingerprints must match before daily-return filling. Do not replace a partial universe with artificial zero returns.

### Optional external CRSP cache

By default, CRSP data are cached inside the project directory using the
paths defined in `configs/config.yaml`.

To store large CRSP extracts outside the repository (for example, to
avoid cloud-synced folders), set the `MOMENTUM_CRSP_CACHE` environment
variable before running the pipeline.

**Windows PowerShell:**

```powershell
$env:MOMENTUM_CRSP_CACHE = "C:\Columbia_Data\momentum-risk-project\crsp_cache"
```

**macOS/Linux:**

```bash
export MOMENTUM_CRSP_CACHE="$HOME/momentum-crsp-cache"
```

The override applies to both `raw_cache` and `daily_cache` for a newly acquired
combined extraction. The frozen local research snapshot uses the original
`03_stock_full_20261031` monthly/event cache plus the separately attested
`03_quality_daily_20261031` daily cache; those default paths are retained for
compatibility. Do not point the daily path at an older base cache without its
current membership attestation. All other paths remain relative to the repository.

The environment variable must be set in each new terminal session.
Do not commit downloaded CRSP data or WRDS credentials to Git.

After configuring the cache, run:

```bash
python scripts/01_get_data.py --download
python run_all.py
```

`data/raw` stores the original downloaded/query-extract bytes, including their provider/extraction manifests. Query-joined provider rows are retained as originally downloaded; the validated field-selected working dataset is in `data/interim`. All original raw bytes are preserved during this refactor. Old `outputs` reports, diagnostic inputs and notebook snapshots are retained under `data/interim/research_history`, `data/interim/reference`, and `data/interim/refactor_baseline_20261101`. They are optional audit evidence, **not inputs required to regenerate current reported results**. Original provenance is retained, not rewritten to impersonate a new provider snapshot.

## Results map

The output tree can be removed and regenerated with `python run_all.py`. Only final data/caches under `data` may accelerate the run; previous result CSVs/plots and notebook execution are never required.

- `results/replication/tables/paper_available_common/`: gross four-strategy metrics/returns/weights, monthly sigma, FF3/FF4/timing tests, factor coverage, reconstructed/KF comparisons, construction audit, factor-proxy ledger/summary and run manifest.
- `results/replication/tables/paper_turnover_test/`: the same baseline diagnostics on the paper's distinct turnover window.
- `results/extension/tables/extension_disjoint/`: the disjoint extension's baseline/factor/reconstruction reports.
- `results/{replication,extension}/tables/stock_costs/`: scope-filtered stock-account/cost metrics, turnover, significance cutoffs, coverage, monthly ledger and directional observations. Their manifest links the continuous analysis-ready study and input/code fingerprints.
- `results/{replication,extension}/figures/`: gross strategy wealth/drawdown and KF/rebuilt stock-study wealth, drawdown and cost sensitivity.
- `data/processed/stock_study/`: final continuous study returns/metrics, strict account/own-risk coverage and fingerprints. Licensed PERMNO-level transitions/trades are under its `stock_trades/` subdirectory. These are private final analysis-ready data, not publication assets.

The accepted windows are **1929-08–2011-12**, **1951-03–2010-12** (separate paper turnover check), and **2012-01–2025-12**. The common start reflects GARCH's 756-session warm-up rather than the shorter Historical/EWMA warm-up. The extension is post-sample, not wholly post-publication. No removed auxiliary windows are restored.

## Research frontend MVP

**Status: implemented and browser-tested.** The app uses real verified study data, not demo values. Desktop and narrow-screen layouts, scenario switching and an actual CSV download were checked.

After installing the project, activate its environment and start the interface from the repository root:

```bash
source .venv/bin/activate
python -m streamlit run app/streamlit_app.py
# Equivalent from the repository root:
make app
```

Open `http://127.0.0.1:8501`. The server binds to localhost. The frontend reads
verified saved study scenarios and does not acquire data, fit models, send
orders or change source/config/result files. Generate the configured dataset
with `python run_all.py` first; a fresh clone without local results shows clear
setup instructions rather than mock performance. You do not need to rerun the pipeline for each UI change: once the saved study exists, switching views is read-only and immediate. Stop the local server with Ctrl+C in its terminal. This launch is local; pushing the code to GitHub does not host a public website.

Select the historical, paper-turnover-test or extension window, rebuilt versus
KF WML, gross/net returns, an exact saved one-way fee scenario, starting capital
and funded/paper-style accounting. Explore interactive wealth, drawdown, monthly
returns, actual stock turnover, fee drag, applied weights and cost sensitivity.
Export the selected monthly series and scenario/provenance JSON. Starting capital
only rebases displayed wealth; source returns and the continuous historical
stock-account history are preserved.

KF is explicitly gross-only because it has no constituent stock-cost ledger.
Rebuilt results now use their own daily risk and the explicit stock-component-zero scenario; the coverage tab shows the separate strict diagnostics.
No interpolated fees, invented returns or automatic cash substitution are used.
The Risk estimator selector supports Historical, EWMA and GARCH for rebuilt WML.
The Model comparison tab displays all four strategies on identical dates with
gross/net wealth, drawdown, metrics, forecast risk and downloadable monthly
returns. Each selected model also has stock turnover, costs and fee sensitivity.
KF remains a separate gross Historical-risk benchmark, with the same dates.

The frontend and risk-source tests verify independent risk, no KF fallback, component-zero handling, point-in-time weights and scenario consistency.

Presentation lives in `app/streamlit_app.py`; read-only scenario selection,
provenance checks and metrics delegation are in `dashboard.py`, with interactive
charts in `dashboard_charts.py`. All three models reuse the same stock-account engine and explicit valuation policy.

```bash
python -m pytest tests/test_dashboard.py -q
```

## Package API and modules

- `paths.py`, `config.py`: root-relative locations, settings validation and config digest.
- `data.py`: public loaders/cleaning and the acquisition facade; `features.py` exposes the current construction API. Detailed ranking, quality, stock reconstruction and daily valuation logic stays in its existing modules.
- `models.paper_strategies`: four-strategy gross comparison, lagged risk weights and historical fixed-leverage reference.
- `evaluation.factor_tests`, `evaluation.describe`: independent reported factor/timing statistics and performance; `plotting.py` generates all official figures.
- `wml_pipeline.load_build`, `estimate_risk`, `WMLBuild.targets/backtest`: the current stock-construction artifact, already lagged holding-month risk weights, signed targets and explicit-policy stock accounts.
- `study.run_study`: complete stock-cost study as a package function; `pipeline.py` owns the four-stage orchestration.
- `backtest.run_backtest`: the factor-scaling cost proxy used by the Notebook 04 teaching scenario. It does not observe constituent turnover.
- `paper_turnover.py`, `stock_backtest.py`: separate normalized-leg turnover/cutoff diagnostics and actual self-funded stock fees. The latter uses price/ex-distribution drift and monthly distribution cash.

```python
from momentum_risk_project.config import load_config, configured_path
from momentum_risk_project.paths import project_root
from momentum_risk_project.wml_pipeline import load_build
import pandas as pd

root = project_root()
config = load_config(root=root)
build = load_build(configured_path(config, "build", root))
months = pd.period_range("2012-01", "2025-12", freq="M")
weights = pd.Series(1.0, index=months)  # +1 long / -1 short; a new account episode
ledger, trades = build.backtest(
    weights, return_policy="reconstructed_zero_missing", transaction_cost_bps=10,
    financing_cost_bps=0,
)
```

Each call starts a new account. For continuous comparisons, run once over the full consecutive calendar, then slice. `reconstructed_zero_missing` is the explicit complete primary scenario; `dm` stops on unknown valuations and `published_reference` is a legacy diagnostic. `estimate_risk` already returns holding-month weights, while `strategies.volatility_managed_momentum` accepts origin-month sigma and shifts once internally. Never apply both lags.

## Validation

```bash
python -m pytest -p no:cacheprovider tests/ -q
python -m pytest tests/test_pipeline.py -q
make notebooks
```

The tests use synthetic/local fixtures, not live WRDS queries. Notebook checks are optional, require generated results and validate presentation/independent derivations; they are not the production pipeline. Every notebook ends with focused module tests and the full-suite command. The repository refactor passed **103 tests**; frontend tests additionally cover scenario selection, integrity/missing-data states, exports, initial drawdown and UI control behavior. All existing 93 behavioral tests are retained, with 10 additional refactor tests for paths/config, immutable-cache verification, missing inputs, packaged equations/regressions and orchestration.

The refactor is checked against original numerical baselines for monthly/daily WML, risk weights, gross strategies, stock fees/ledgers, cutoff/turnover metrics and independently calculated regressions. Raw-byte fingerprints and original manifests are preserved. See [report/reproducibility.md](report/reproducibility.md) for the final validation evidence and how to repeat it. Missing economic values remain unresolved even when software tests pass.

## Integrated risk models and new notebooks

The remote EWMA/GARCH research implementations are now integrated into the
production stock study, front end and two English presentation notebooks:

- **06_ewma_aligned_backtest.ipynb:** EWMA recursion, 126-session initialization,
  decay 0.94, prior-month forecasts, aligned gross/net comparison against
  Unmanaged/Historical, forecast errors/HAC tests, stock fee sensitivity and a
  separate gross KF comparison.
- **07_garch_aligned_backtest.ipynb:** rolling zero-mean normal GARCH(1,1),
  756-session estimation and a 21-session variance-sum forecast. The same dates,
  costs, baseline tables, timing checks and KF comparison apply. Convergence
  failures remain missing; the complete study raises instead of substituting
  Historical/KF weights or cash.
- **model_risk.py:** common origin-month forecast adapter, source/parameter/code/
  package-version fingerprints and persistent forecast reuse. `holding_risk`
  maps each origin to its next holding month once and rejects interior gaps.
- **study.py:** computes Historical/EWMA/GARCH own-stock weights and runs every
  strategy through the same continuous funded account and Appendix B diagnostics.
  No fees are inferred for KF. `model_forecasts.csv/json` and per-model risk weights
  live in `data/processed/stock_study`; source data stay private.

From the repository root:

```bash
python run_all.py
python -m pytest -q
python -m momentum_risk_project.own_risk_validation
python scripts/validate_notebooks.py
python -m streamlit run app/streamlit_app.py
```

The first pipeline run fits monthly GARCH models from the verified own-stock
series. Later unchanged runs reuse fingerprinted forecasts. Notebook/front-end
reads do not fit models. To reuse holding-month weights in another notebook:

```python
from momentum_risk_project.model_risk import model_risk
risks, forecasts = model_risk(build, months, config["risk"], study_folder, allow_fit=False)
weights = risks["ewma"].weight  # or "garch" / "historical"; already lagged
view = snapshot.select("extension_disjoint", model="garch", cost=10)
aligned = snapshot.model_comparison("paper_available_common", basis="net", cost=10)
```

Changing scientific parameters invalidates forecasts/results and requires
regeneration. Do not select decay, training windows or costs based on extension
performance. Research logic formerly in scripts 05–19 now lives in `src/momentum_risk_project/research`; those scripts are thin compatibility wrappers. Parameters are centralized under `research.modules` in the config. Their generated files belong under `results/extension/research`. Old `outputs/` snapshots are privately archived under `data/interim/pre_professor_guidelines_20261128/legacy_outputs`, not inputs to the deck. Existing alternative GARCH distributions,
EWMA decays, leverage and bootstrap scripts remain separate robustness analyses.

## Collaboration

The remote alias is `ieor4576`; the repository name is `momentum-risk-project`. Work on a personal named branch, fetch before integrating, and do not use `git add .` over licensed/local data. No raw data, generated results or credentials belong in Git. Review code/config changes together with tests and regenerated result manifests. See the detailed methodology guides for remaining economic assumptions; software refactoring does not resolve provider-vintage or terminal-payoff uncertainty.

### Independent-risk verification

Run `python -m momentum_risk_project.own_risk_validation` after `python run_all.py`
to reconcile source-derived weights, gross returns, funded-account identities and
all saved frontend scenarios. `pytest -q` covers component-zero handling, known
delisting exactly once, lagged risk, independent inputs and rejection of old
shared-KF-risk manifests. `validation.py` is only the historical layout-migration
audit; its old numerical-equality baseline is not the current scientific policy.

## Presentation and final-submission reproduction

Open [report/presentation.html](report/presentation.html) offline. Use arrow keys
for the 10 main slides, N for the English script, and A for the unpresented Q&A
appendix. Start rehearsal explicitly; the clock warns at 7:30 and stops at 8:00.
Suggested speaker allocation and cumulative handoff times are in
[report/speaker_notes.md](report/speaker_notes.md). Actual delivery must be rehearsed;
a word-count estimate cannot guarantee an individual speaker's pace.

`python run_all.py` rebuilds every numerical input and regenerates the HTML deck,
its JSON evidence and the script. No notebook, committed old result or external
web service is required once licensed caches are available. A grader can trace
slide values through `report/deck_data.json` to fingerprinted CSV inputs. Published
paper Table 3 values are explicit labelled references in `configs/config.yaml`,
not estimates produced by our code. Original and current dates are disclosed.

Approximate local runtimes (hardware/cache dependent):

- 01 verification: 5–30 seconds; initial licensed WRDS acquisition can take hours.
- 02 unchanged build: seconds; forced century-scale reconstruction: roughly 2–5 minutes.
- 03/04 reports and all stock-account fee scenarios: roughly 2–5 minutes cold;
  cached exports are substantially faster. First GARCH forecasts add roughly 20–60 seconds.
- Daily execution comparison (four strategies, 0/10bp, endpoint branches): roughly
  6–10 minutes cold on the frozen local sample; full cold pipeline roughly 10–15
  minutes. Verified warm reuse avoids replay.
- 20 HTML/evidence/script generation: roughly 1–5 seconds.
- Full unit tests: roughly 5–15 seconds; optional Notebook 01–07 validation: 1–3 minutes.

The PowerPoint companion is `report/presentation.pptx`. It has editable tables,
charts and speaker notes derived from the same `deck_data.json`. Re-export with
`node scripts/21_export_pptx.mjs .` in a Node environment providing
`@oai/artifact-tool`; `ARTIFACT_TOOL_ENTRY` can point at its installed entry module.
That optional export dependency is separate from reproducing all slide numbers
and the complete HTML version with Python. No Node dependency is needed to view
or present the HTML offline.

Numerical/figure map:

- Slides 2–3 paper references: config `paper.table3`, supplied author manuscript Table 3.
- Slide 3 regenerated gross replication: `data/processed/stock_study/metrics.csv`,
  `method=gross`, common historical window; produced by stages 03/04 and `study.py`.
- Slides 6–7: the same metrics, `method=funded_account`, one-way 10bp, identical dates.
- Slide 8: monthly versus next-close Sharpe, from the study metrics and
  `results/extension/execution/metrics.csv` (10bp; optional actual-endpoint liquidation).
- Slide 9: `results/extension/execution/endpoints.csv`; assumptions and source coverage
  in `assumptions.json`. The dated current-provider terminal audit is fingerprinted.
- Q&A appendix A1–A3: formation, missing-price/return, delisting and execution policies;
  Notebook 03 section 1 and `CIZ_FLAGS.md` document the full field-specific rules.
- Appendix A4–A5: full four-model next-close results on both aligned windows.
- Appendix A6: source and residual audit; A7: original monthly 0/10/50bp sensitivity;
  A8: forecast accuracy/HAC; A9: metric definitions and interpretation.
- Complete machine-readable monthly/execution metrics and endpoints are copied to
  `results/extension/tables/presentation/`; the script includes every appendix table.
- HTML bar figures and native PowerPoint charts use those exact table values;
  the complete evidence payload is `results/extension/tables/presentation/evidence.json`.

Optional distribution/window/decay, leverage and bootstrap robustness tools remain
separate experiments. They are not needed to regenerate a number in the main deck.
Use 06 before 05/07, then 10/11 and 19 for legacy forecast-comparison figures;
12 precedes 15/16; 16 precedes 17/18. All calculations now live in `src`, with
scientific experiment settings in the YAML and results under `results/extension`.
Checkpoint 1 was reported by the team as 100; no additional corrective feedback
was supplied. See [report/requirements_status.md](report/requirements_status.md).

### Execution realism sensitivity (separate from replication)

The original monthly paper account remains unchanged. The independent daily
account in `src/momentum_risk_project/execution.py` separates month-end decisions
from next-close execution, gates observations by declared availability dates,
and offers scheduled actual-endpoint liquidation. Only pre-existing positions
earn the execution-session return; fees apply only to fills.

Known effective-dated CRSP `H`/`S` halts are checked even without a return row and
override prices. Unknown conditions are separate. A positive `TR` close and
active status form the fill proxy; `BA` midpoint observations do not confirm a
closing trade. Missing returns remain zero increments, never permission to fill.
DAY attempts expire and are resubmitted against the frozen target until the next
monthly decision. These order choices follow course Week 1
`financial_foundations.pdf` p.2 and Week 3 `equity_foundations.pdf` p.3, while the
specific resubmission and close-price policies are project assumptions.

Ordinary information is assumed available after close. Known terminal increments
are applied once, no earlier than recorded economic/source dates, only to the
position owned at that event. A later listing cannot receive an old payoff.
Unresolved terminal positions retain the explicit zero-increment valuation;
no automatic cash settlement is inferred. These snapshots do not establish true
historical publication times. Funding on negative cash is supported by the API;
the comparison uses zero financing, with no short-locate, impact or capacity model.

Risk weights come only from the execution account's own zero-fee unit-WML history,
with separate Historical, EWMA and GARCH forecasts. KF remains an independent
published gross benchmark. All comparisons use identical configured dates.
Optional liquidation applies only at the actual final session, not the end of a
rebased display window. Unfilled positions remain disclosed.

**Exit-quote data update, 2026-11-30.** The WRDS supplement is complete for
1927–2025: 4,212,027 distinct daily components were added and
1,641,552 exact overlap rows verified. Original selected
stock-month observations remain frozen; conflicting values are rejected.
`source_reconciliation.csv` reports each year. The 15,353,342
stored source response rows include overlaps across requests and are not a count
of new observations. Query cutoffs are materialized once; equivalent legacy plans
remain valid. Only exits before any possible prior TR entry can be skipped;
older broad downloads are preserved. Completed caches verify without rewriting
timestamps or reconnecting. Licensed data stay local and ignored.

At 10bp, requested final liquidation reduces the Historical residual book
exposure from about 430% to **1.0208% of NAV**, and the remaining
position count from 3,553 to **813**. Of these, **812** lack usable
terminal returns and **1** has only a BA closing observation. A separate current
WRDS check found zero numeric DelRet values for those 812 claims. They are not
confirmed future cash: many valued/closed records lack a valid return link.
The remaining book balances are conditional on zero-increment valuation.

For Historical at 10bp without forced endpoint liquidation, the monthly-paper
versus supplemented daily Sharpe comparison is **0.869 versus
0.827** in 1929-08–2011-12 and **0.262 versus
0.240** in 2012–2025. These differences combine execution timing,
coverage, independently estimated risk and settlement assumptions; they are not
an isolated estimate of one-session delay or live implementation shortfall.
Risk management still lowers volatility and drawdown relative to unmanaged WML
under this scenario. Five original paper-result files remain unchanged.

Rebuild, acquire explicitly, test and launch:

```bash
python run_all.py                    # offline rebuild using verified caches
python run_all.py --download         # explicit authorized acquisition + rebuild
python scripts/run_execution_study.py
python -m momentum_risk_project.execution_data  # resumable exit supplement only
python -m pytest tests/ -q
streamlit run app/streamlit_app.py
```

Settings live under `execution` in `configs/config.yaml`. Aggregate outputs,
forecasts, assumptions and fingerprints are in `results/extension/execution/`;
private stock-event, event-owned claim and residual ledgers are in
`data/processed/execution_study/`. Raw exits use
`data/raw/execution_exit_quotes/`; normalized data use
`data/interim/execution_inputs/`. The independent current-provider terminal check
is preserved in `data/interim/terminal_source_audit_20261130/`.

The front end's **Execution realism** tab compares funded accounts on the same
calendar with saved 0/10bp cases, actual-endpoint liquidation, unfilled-order
categories and downloads. Choose 0bp for the before-fee comparison. Notebooks
03–07 document the latest rules; 05–07 include saved model comparisons.
Notebook 02 is unchanged. Original paper panels retain the
replication convention.

The private event ledger records every fill and blocked-state transition;
repeated identical DAY expirations remain exact daily/monthly counts rather than
millions of duplicate rows. `unknown_order_days` counts stock-order attempts
across sessions, not unique stocks. Unobserved out-of-universe return rows can
remain after a successful request if the provider returns no record.
