# InsureModel AI model cards

[Dashboard](https://firozkotta.github.io/insuremodel-ai/) · [Run evidence](docs/assets/results.json) · [Demo](DEMO.md)

These experiments use historical French motor insurance records. Their intended audience is a technical or actuarial reviewer. They do not authorize pricing, underwriting or claims decisions.

## 1. Annual claim frequency

**Target.** Claim count divided by exposure. Exposure in policy-years weights training and evaluation. The five inputs are vehicle power, vehicle age, bonus/malus, brand and fuel type. Location and driver age are reserved for diagnostics. Correlated inputs can still encode group differences.

**Evaluation.** A seeded policy-level split stratified by claim presence assigns 406,807 policies to training, 135,603 to validation and 135,603 to holdout. Among five candidates, gradient boosted trees had the lowest validation Poisson deviance (0.5782). Holdout deviance was 0.5790 versus 0.6271 for the portfolio mean, a 7.7% reduction. This measures prediction error. No financial savings were measured.

**Interpretation.** The dashboard compares the trees, Poisson GLM and binned additive GAM. For each of 256 sampled holdout policies, it evaluates all 32 feature subsets using 32 training rows to supply omitted features. Exact Shapley sums for that empirical background reconstruct annual predicted rates within 1e-8. The bars average absolute contributions in claims per policy-year. They hide direction and can change with the sample or background. Combining correlated features from different policies can create implausible examples.

**Controls.** Inspect decile and subgroup calibration before considering a change. Only the binned GAM supports scenario edits. A review entry stays in the browser. It does not retrain a model.

## 2. Positive claim severity

**Population.** Of 26,639 amount rows, 195 had no matching policy. A further 9,117 policies had inconsistent counts and were excluded along with one linked amount. The remaining 668,896 policies include zero-claim policies. Only the 26,443 positive claims enter severity evaluation, split into 15,876 training, 5,301 validation and 5,266 holdout claims by policy. Missing amounts may be systematic. Results apply only to this reconciled population.

| Candidate | Validation Gamma deviance | Holdout Gamma deviance | Holdout mean absolute error |
|---|---:|---:|---:|
| Training mean | 1.5715 | 1.5113 | 2,089.11 |
| Regularized Gamma GLM | 1.6473 | 1.5732 | 2,010.21 |

**Decision.** Select the training mean on validation Gamma deviance. The GLM uses the five binned frequency inputs and has lower holdout absolute error. These metrics reward different behavior. Switching metrics after seeing the holdout would compromise independent evaluation.

## 3. Aggregate loss

Refit a Poisson-loss boosted tree on reconciled training policies. For each holdout policy, multiply annual frequency by exposure and predicted amount per claim, then sum. This assumes the severity estimate adequately represents the expected cost per claim given the available inputs.

| Holdout measure | Predicted | Observed |
|---|---:|---:|
| Claims | 5,302.76 | 5,266 |
| Mean severity | 2,431.31 | 1,961.86 |
| Aggregate loss | 12,892,668 | 10,331,132 |

Amounts retain source units. The Gamma alternative yields 12,002,012. The largest observed claim represents 3.57% of holdout loss. The dashboard stress slider scales severity while keeping frequency fixed. It illustrates sensitivity and supplies no probability or confidence interval.

**Release decision.** Keep this experiment in research. Investigate missing amounts, compare tail concentrations across splits, bootstrap at policy level and test on an independent period before reconsidering. The random split cannot establish performance on a future book.
