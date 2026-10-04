# AFL Home Win Prediction Model: Mathematical Methodology (Current Logistic Pipeline)

## Abstract

This document describes the current production logistic pipeline used for AFL home win prediction. The model is a custom confidence-weighted logistic learner trained on engineered home-minus-away team differentials, with quantile-ordinal feature encoding, intercept-only L2 stabilization, and post-hoc probability calibration.

## 1. Prediction Problem

Given a match feature vector $\mathbf{x}$, predict:

$$y = \begin{cases}
1 & \text{home team wins} \\
0 & \text{otherwise}
\end{cases}$$

The model outputs a win probability:

$$\hat{p}(y=1\mid\mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x}) = \frac{1}{1 + e^{-\mathbf{w}^\top \mathbf{x}}}.$$

## 2. Feature Construction

### 2.1 Team-level net features

Match features are built as home-minus-away differentials:

$$\text{net}_k = f_k(\text{home}) - f_k(\text{away}).$$

Current primary net features include:

- net_fantasy6
- net_disposal6
- net_inexperience
- net_team_won
- net_team_margin
- net_team_more_shots
- net_team_shot_margin
- net_advantage_count
- net_mg6
- net_si6
- net_to6
- net_ed6
- net_cp6
- net_cl6
- net_i50_6
- net_r50_6

Plus one binary feature:

- away_team_travel

When z-score mode is enabled, additional home and away z-score features are appended.

### 2.2 Rolling and lag logic

Player-derived rolling stats are built with lag to prevent leakage:

$$r_{p,t} = \operatorname{roll}(s_{p,t-1}, \dots),$$

using a rolling window length of $20$ by default. Team-level player-derived features are formed by averaging player rows within team and round.

Team outcomes (wins, margin, shot metrics) are computed with exponentially decayed weighting over recent matches.

## 3. Preprocessing and Encoding

### 3.1 Imputation

Continuous features are mean-imputed:

$$x_j \leftarrow \begin{cases}
x_j & \text{if observed} \\
\mu_j & \text{if missing}
\end{cases}$$

Binary features are imputed with zero.

### 3.2 Quantile ordinal binning

Configured continuous features are transformed with quantile binning (default 5 bins). Each bin is ordinally encoded to a symmetric scale:

$$\{-2,-1,0,1,2\}.$$

This is ordinal encoding, not one-hot expansion.

### 3.3 Final design matrix

The logistic learner is wrapped in a degree-1 polynomial transform with bias term:

$$\tilde{\mathbf{x}} = [1, x_1, \dots, x_d],$$

so training occurs directly on linear terms plus intercept.

## 4. Training Objective and Optimizer

### 4.1 Batch confidence selection

For each mini-batch, predictions are computed and confidence is defined as:

$$c_i = |\hat{p}_i - 0.5|.$$

Only the top fraction $q$ (default $q=0.2$) most confident samples in the batch are used for the gradient update.

### 4.2 Gradient and penalties

For selected samples $\mathcal{T}$:

$$\nabla_{\mathbf{w}} = -\frac{1}{|\mathcal{T}|}\sum_{i\in\mathcal{T}}(y_i-\hat{p}_i)\tilde{\mathbf{x}}_i
\; + \; \lambda_1\,\mathrm{sign}(\mathbf{w})
\; + \; \lambda_0\,[w_0,0,\dots,0]^\top.$$

Implementation details:

- L1 is applied to all coefficients except intercept.
- Intercept receives L2-only stabilization.
- Update rule: $\mathbf{w}\leftarrow\mathbf{w} - \eta\nabla_{\mathbf{w}}$.

### 4.3 Default logistic hyperparameters

- learning rate $\eta = 0.01$
- batch size $B = 512$
- max iterations $\tau_{\max} = 5000$
- confidence fraction $q = 0.2$
- L1 penalty $\lambda_1 = 0.01$
- intercept L2 $\lambda_0 = 0.01$

## 5. Calibration

After model fit, a post-hoc calibrator is trained (default isotonic). Let $p_{\text{raw}}$ denote raw model probabilities and $g(\cdot)$ the calibration map:

$$p_{\text{cal}} = g\big(p_{\text{raw}}\big).$$

Reported probabilities in downstream pipelines are calibrated probabilities when calibration is enabled.

## 6. Evaluation

Primary reported metrics include:

- test accuracy
- test log loss
- train accuracy and train log loss
- top-confidence accuracy slices (for example top 10%, top 30%)
- reliability and calibration diagnostics in reports

## 7. Notes on Feature Semantics

- net_inexperience is computed as home minus away. Because higher inexperience is disadvantageous, interpretation differs from positively oriented skill metrics.
- net_to6 is turnover-related and treated with inverse sign logic in the constructed advantage-count feature.

## 8. Assumptions and Limitations

### 8.1 Assumptions

- Stationary-enough relationship between engineered features and outcome.
- Informative signal is captured by pre-match rolling aggregates.
- Linear logit structure on encoded features is adequate for baseline prediction.

### 8.2 Limitations

- No explicit sequence model over full match histories.
- Binary target ignores draw-specific modeling.
- Performance depends on engineered aggregate quality and lineup/player data coverage.
- Confidence-selected gradient updates bias optimization toward high-confidence cases.

## 9. Summary

The current logistic system is a regularized, confidence-focused linear classifier operating on quantile-ordinal transformed AFL team differential features, with post-hoc calibration for probability quality. It remains an interpretable baseline and production reference model.

---

## Implementation Alignment (Current)

- Model class: src/models/logistic_model.py
- Training orchestration: scripts/utils/training_pipeline.py
- Feature preparation: src/utils/feature_preparation.py
- Feature definitions: config/columns.py
- Hyperparameters and toggles: config/settings.py