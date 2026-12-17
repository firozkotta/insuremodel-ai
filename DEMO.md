# Three-minute InsureModel AI walkthrough

Open the [dashboard](https://firozkotta.github.io/insuremodel-ai/) and keep the [model cards](MODEL_CARDS.md) available for questions.

### 0:00–0:35 · Set up the decision

“Would you trust a loss estimate if the predicted number of claims was within 1% of the actual count?”

Open Experiments. Explain that the five frequency models use the same policy split and exposure weighting. Point to the 7.7% reduction in holdout Poisson deviance versus the portfolio mean. Explain why the team would still need to evaluate claim amounts.

### 0:35–1:30 · Trace the error

Open [Severity & loss](https://firozkotta.github.io/insuremodel-ai/#loss). Start with the count reconciliation. Explain that excluding policies with missing amounts changes the population. Compare 5,303 expected claims with 5,266 observed. Then compare average amounts of 2,431 and 1,962.

“The aggregate estimate came in 24.8% high. Most of the error came from severity. I would pause deployment and investigate which claims drove that difference.”

Move the slider to +20%. Point out the additional 2.58 million in estimated loss under fixed frequency. Reset it. This is a hypothetical shock.

### 1:30–2:05 · Explain the models

Open [SHAP comparison](https://firozkotta.github.io/insuremodel-ai/#explain). Compare the vehicle-age bars. Explain that the chart summarizes how much each input changes predictions on average in absolute terms. It cannot tell a reviewer whether a particular older vehicle increases or decreases predicted risk.

### 2:05–3:00 · Demonstrate oversight

Open Model editor. Change one GAM bin, inspect validation deviance and observed-to-expected claims, then reset the change. Show where a reviewer can record a rationale. Clarify that the editor affects a separate model from the boosted trees.

Close with the release decision. “I would ask the data owner to reconcile the missing amounts, have an actuary review large claims, and reserve a new period for independent validation.”

## Interview follow-ups

**Why keep a simple baseline?** The training mean won on validation Gamma deviance. A more complex model must demonstrate improvement against the chosen objective.

**Would you use GenAI to calculate loss?** The numerical pipeline calculates every estimate. Optional language generation summarizes evidence for human review. The dashboard works with generation disabled.

**What would production require?** Validate against the target portfolio and time period, quantify uncertainty, define monitoring and escalation thresholds, and replace the local review ledger with authenticated approvals and durable audit records.
