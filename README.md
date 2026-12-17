# InsureModel AI

**Independent insurance ML research and portfolio project** · [Dashboard deployment](https://firozkotta.github.io/insuremodel-ai/) · [Versioned benchmark evidence](docs/assets/results.json)

[Three-minute demo](DEMO.md) · [Model cards](MODEL_CARDS.md) · [Loss analysis](https://firozkotta.github.io/insuremodel-ai/#loss) · [SHAP comparison](https://firozkotta.github.io/insuremodel-ai/#explain)

## Can a model predict how many claims arrive and still miss the cost?

**Yes.** On 133,760 reconciled holdout policies the model predicted 5,303 claims against 5,266 observed. The average severity estimate was 2,431 against 1,962 observed. Together those estimates put aggregate loss **24.8% above observed loss** (12.89 million versus 10.33 million in source monetary units).

**Decision — keep the loss model in research.** Investigate large claims and missing amounts before relying on this estimate. The dashboard lets reviewers stress severity, compare explanations across three frequency models and quantify a proposed additive model edit before recording a review.

[![Observed loss, model estimates and claim reconciliation](images/loss.jpg)](https://firozkotta.github.io/insuremodel-ai/#loss)

This project is not affiliated with or endorsed by Chubb, State Farm, MetLife, Georgia Tech, Microsoft Research, or the original research authors. It is not a production pricing, underwriting, claims adjudication or consumer decision system.

## Research inspiration and original enhancements

Inspired by GAM Changer (Wang et al., KDD 2022), an interactive system for domain experts and data scientists to inspect and edit generalized additive models. See [the paper](https://doi.org/10.1145/3534678.3539074), [the live research demo](https://interpret.ml/gam-changer/), and [the MIT-licensed original repository](https://github.com/interpretml/gam-changer). This project is an independent implementation; it does not copy GAM Changer's source code or user interface. The original authors retain credit for their research.

The original contribution of InsureModel AI is the integration of an insurance-specific statistical and ML benchmark with a reproducible model risk workflow: exposure weighting, conventional actuarial baseline, transparent additive model scenario editing, held-out cohort calibration, simulated monitoring, evidence-based explanation, documented controls and automated validation/deployment.

## Real dataset and benchmark

The dataset is [freMTPL2freq, OpenML ID 41214](https://www.openml.org/d/41214), attributed to Christophe Dutang and Arthur Charpentier (CASdatasets). See [source documentation](https://dutangc.github.io/CASdatasets/reference/freMTPL.html). The OpenML copy declares CC0. Raw data is downloaded reproducibly rather than checked into this repository. Only aggregate results are published.

The current benchmark was empirically trained on real historical data. No synthetic or estimated performance is presented as measured.

**Benchmark run:** `freq-0c9cbec030-20261217T113840Z` · 678,013 valid policies · 358,499.4 policy-years · 36,102 claims.
Split: 406,807 training / 135,603 validation / 135,603 holdout policies.

| Model | Validation Poisson deviance ↓ | Holdout Poisson deviance ↓ | Holdout O/E |
|---|---:|---:|---:|
| Gradient boosted trees | 0.5782 | 0.5790 | 0.9977 |
| Explainable Boosting Machine | 0.6037 | 0.6028 | 0.9980 |
| Poisson GLM | 0.6100 | 0.6085 | 0.9980 |
| Additive binned GAM | 0.6104 | 0.6086 | 0.9971 |
| Portfolio mean | 0.6265 | 0.6271 | 1.0004 |

Validation leader: **Gradient boosted trees**. Editable quantitative review candidate: **Additive binned GAM**. These are held-out benchmark metrics, not business impact or realized savings.

### What drives the predictions?

Prior bonus/malus had the largest mean absolute SHAP value for all three explained models in the sample. The boosted trees assigned more importance to vehicle age than the GLM did. The chart describes model behavior on 256 policies. It cannot establish causation.

[![Feature contributions for three frequency models](images/shap.jpg)](https://firozkotta.github.io/insuremodel-ai/#explain)

### Methodology

- The separate loss experiment joins [freMTPL2sev, OpenML 41215](https://www.openml.org/d/41215) by policy ID. It keeps policies with matching counts and preserves split membership. See the [model cards](MODEL_CARDS.md) for exclusions, severity selection and limitations.

- Predict annual claim frequency, y = claim count / observed exposure, with exposure as the weight.
- Include vehicle power, vehicle age, prior bonus/malus, brand and fuel type as features. Driver age, region, area and density are intentionally held out of model inputs and retained for subgroup diagnostics only. Proxy bias remains possible.
- Reject invalid values and all duplicated policy-ID rows; the policy ID itself is not a predictor. Use a seeded 60/20/20 policy-disjoint split stratified on claim presence, with no temporal assumptions.
- Compare the training portfolio mean, regularized Poisson GLM, binned additive Poisson GAM, gradient-boosted trees (Poisson loss) and InterpretML Explainable Boosting Machine (Poisson objective).
- Fit on training data; rank by **validation exposure-normalized Poisson deviance**. Report holdout results separately. The editable GAM is kept as a distinct explainable review candidate, even if a benchmark model has lower deviance.
- Validate calibration using observed/expected claims (O/E) and risk deciles; report subgroup performance only for cells with at least 100 policies and 40 policy-years. A group with fewer than 30 claims is flagged as uncertain.
- Compare exposure-weighted score distributions in fixed training-reference bins. A named stress test reweights older vehicles (age >15 years) by a factor of three. Neither comparison represents live temporal drift.

### Interactive model editing

The independent model editor displays the binned additive GAM's learned rate factors. It uses **validation aggregate sufficient statistics** rather than revealing individual policy records.

For a single-bin change δ to the log-rate, new predicted claims in that bin equal existing expected claims times exp(δ). The change to the summed Poisson deviance is:

```text
Δ deviance = 2 × [expected_claims × (exp(δ) − 1) − observed_claims × δ]
```

The dashboard divides that difference by total validation exposure and evaluates the new aggregate O/E. The tests compare this exact calculation against row-by-row recalculation. A scenario can be staged with a rationale, reviewed locally, rejected or recommended for independent revalidation. No model artifact or live deployment is changed. The example 1% relative deviance deterioration and O/E 0.95–1.05 review gates are illustrative, not insurer policy.

## Run locally

Python 3.12 is recommended.

```bash
git clone https://github.com/firozkotta/insuremodel-ai.git
cd insuremodel-ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download public data, fit frequency and severity models, and export aggregate results.
python -m src.train

# Execute tests and serve the interactive dashboard.
python -m unittest discover -s tests -v
python -m src.serve --port 8000
```

Open http://127.0.0.1:8000/. The committed aggregate report can also be explored immediately with `python -m http.server 8000 --directory docs` without retraining.

Use `--cache-dir data/cache` to configure the OpenML cache (default). A user-provided compatible CSV can be supplied via `--csv` and is clearly marked with its hash. CSV mode skips the public severity join. `--no-ebm` is an explicit optional-development mode that records the EBM omission; the full published benchmark includes EBM. Python, NumPy, scikit-learn and InterpretML versions are recorded in the JSON.

### Optional generative evidence assistant

GitHub Pages serves a static, deterministic assistant grounded in the JSON report. If a browser reports an on-device language model already available, users can opt into generated summaries. This option does not initiate a model download. Verify generated text against the displayed evidence.

For a locally configured generative mode, set your own OpenAI API key and model in environment variables (do not commit them), then launch the local server:

```bash
# Set OPENAI_API_KEY securely in your shell first.
export OPENAI_MODEL="your-enabled-model-id"
python -m src.serve --port 8000
```

Open http://127.0.0.1:8000/?assistant=local. The local endpoint sends the aggregate evidence and your question to the configured OpenAI model. No raw policy records are sent, no key is exposed to the browser, and the user should never enter personal or confidential data. The assistant falls back to evidence summaries if the endpoint is not configured or fails. Generative responses are advisory and must be checked against the report. The optional API integration is not tested with a paid API key.

## System architecture

```mermaid
flowchart LR
  A[OpenML 41214 policies] --> B[Data checks and policy-disjoint split]
  B --> C[Train 5 frequency models]
  C --> D[Validation and holdout evaluation]
  B --> K[Reconcile claim counts within splits]
  L[OpenML 41215 amounts] --> K
  K --> M[Refit frequency and compare severity models]
  M --> N[Holdout aggregate loss]
  N --> E
  C --> O[Sampled SHAP for three models]
  O --> E
  D --> E[Versioned aggregate results.json]
  E --> F[GitHub Pages dashboard]
  F --> G[Controlled scenario editor]
  G --> H[Browser-local advisory review ledger]
  E --> I[Evidence summaries]
  E --> J[Optional local LLM endpoint]
```

| Component | Implementation |
|---|---|
| Data and statistical models | Python, pandas, NumPy, scikit-learn, InterpretML |
| Dashboard | Original responsive HTML, CSS and JavaScript, no runtime frontend dependencies |
| Governance | Single-bin scenario preview; revision-scoped local browser ledger and JSON export |
| Monitoring | Score-band PSI and simulated portfolio stress |
| CI/CD | GitHub Actions Python and browser tests, manual retraining artifact, Pages deployment |
| GenAI | Opt-in on-device summaries, optional local server with API access, deterministic fallback |

### Deployment

The repository includes three workflows:

- **Validate research portfolio**: unit and browser smoke tests on main, PRs, or manual dispatch.
- **Retrain public benchmark**: reproducibly retrains all models; outputs a JSON artifact for review. Does not automatically promote results.
- **Deploy research dashboard**: publishes the `docs/` directory from main to GitHub Pages.

Enable Pages in repository Settings → Pages, select **GitHub Actions** as Source. The Pages workflow can then be dispatched manually. The URL is https://firozkotta.github.io/insuremodel-ai/. A successful deployment run must be verified before listing the demo as live.

### Tests

```bash
python -m unittest discover -s tests -v
npm ci
npx playwright install chromium
python -m http.server 8000 --directory docs &
npm test
```

Browser tests cover benchmark load, severity stress, SHAP, scenario staging and reviewer decisions, local persistence, subgroup views, monitoring, assistant, report export and responsive layout.

## Limitations and responsible use

- Historical French motor data, not a current US or Chubb portfolio. No individual premiums, underwriting or adjudication.
- No date field supports a temporal out-of-sample drift claim; random holdout cannot substitute for temporal, regional or external validation.
- Model scores and group calibration are analytical diagnostics, not actuarial certification, a compliance determination or proof of equal treatment.
- The model editor previews one existing bin only. Reviews are browser-local and unverified, not authenticated, enterprise audit records. An independently revalidated model is required before any production consideration.
- The public assistant defaults to deterministic summaries and optional generative output needs a valid configured model and human verification.
- No individual records, claims files, customer data, job/client materials or credentials are committed.

## Attribution

- Wang, Z. J., Kale, A., Nori, H., Stella, P., Nunnally, M. E., Chau, D. H., Vorvoreanu, M., Vaughan, J. W., and Caruana, R. (2022). *Interpretability, Then What? Editing Machine Learning Models to Reflect Human Knowledge and Values*. KDD. DOI: 10.1145/3534678.3539074.
- Dutang, C. and Charpentier, A. [CASdatasets](https://github.com/dutangc/CASdatasets); [OpenML freMTPL2freq](https://www.openml.org/d/41214).
- [InterpretML](https://github.com/interpretml/interpret): Explainable Boosting Machine; third-party library used via its published package.

This independent project's implementation is available for portfolio review. Third-party components retain their own licenses.
