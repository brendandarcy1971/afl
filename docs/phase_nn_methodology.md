# AFL Home Win Prediction Model: Phase-Structured Neural Network Methodology

## Abstract

This document describes the Phase NN methodology used in the AFL prediction stack. The model decomposes match state into five football phases, learns one latent score per phase, then jointly predicts match margin, outcome probability, and uncertainty. Compared with a single linear logit, this architecture captures non-linear within-phase effects while preserving interpretable phase outputs.

## 1. Prediction Targets

For each match, define:

$$y = \begin{cases}
1 & \text{home team wins} \\
0 & \text{otherwise}
\end{cases}$$

and signed margin target $m \in \mathbb{R}$ (home score minus away score).

The model predicts:

- win probability $\hat{p}$
- margin mean $\hat{\mu}$
- match-specific uncertainty $\hat{\sigma} > 0$

## 2. Input Features

The Phase NN is trained on the same engineered pre-match feature matrix as the logistic pipeline.

Core net feature groups:

- contest: net_disposal6, net_ed6, net_to6, net_cp6, net_cl6
- territory: net_mg6, net_i50_6, net_r50_6
- chance: net_si6, net_team_more_shots
- finish: net_team_shot_margin, net_team_margin, net_fantasy6
- context: net_team_won, net_inexperience, away_team_travel, net_advantage_count

Optional z-score features can also be present in the input matrix. Phase subnet slicing uses configured column indices from the training feature order.

## 3. Preprocessing

For the neural path:

1. continuous features are mean-imputed
2. binary features are zero-imputed
3. continuous features are standardized with z-scaling
4. final matrix is reindexed to training column order

Unlike the logistic path, the neural path does not quantile-bin features.

## 4. Architecture

Let $\mathbf{x} \in \mathbb{R}^d$ be one match input vector.

### 4.1 Phase subnetworks

Five phase subnetworks are used:

$$s_k = f_k(\mathbf{x}_{I_k}), \quad k \in \{1,\dots,5\}$$

where $I_k$ is the feature index set for phase $k$, and each $f_k$ is a small MLP with:

- repeated blocks: Linear -> BatchNorm -> ReLU -> Dropout
- scalar linear output

Stacking phase scores gives:

$$\mathbf{s} = [s_1, s_2, s_3, s_4, s_5]^\top.$$

### 4.2 Dual heads

Two heads operate on $\mathbf{s}$:

$$\hat{\mu} = h_{\mu}(\mathbf{s})$$

$$\hat{\sigma} = \operatorname{Softplus}(h_{\sigma}(\mathbf{s}))$$

so $\hat{\sigma}$ is strictly positive.

### 4.3 Outcome probability from margin distribution

The model maps $(\hat{\mu}, \hat{\sigma})$ to home-win probability using a normal CDF:

$$\hat{p} = \Phi\!\left(\frac{\hat{\mu}}{\hat{\sigma}+\epsilon}\right).$$

This links outcome probability to both expected advantage and uncertainty.

## 5. Loss Function and Training

### 5.1 Combined objective

For each sample, the training objective combines:

1. Gaussian negative log-likelihood for margin

$$\mathcal{L}_{\text{NLL}} = \frac{1}{2}\frac{(m-\hat{\mu})^2}{\hat{\sigma}^2+\epsilon} + \log(\hat{\sigma}+\epsilon)$$

2. Binary cross-entropy for outcome

$$\mathcal{L}_{\text{BCE}} = -y\log(\hat{p}) - (1-y)\log(1-\hat{p})$$

Total loss:

$$\mathcal{L} = \mathbb{E}[\mathcal{L}_{\text{NLL}}] + \lambda_{\text{BCE}}\,\mathbb{E}[\mathcal{L}_{\text{BCE}}].$$

### 5.2 Optimization

- optimizer: Adam
- mini-batch training
- early stopping on validation BCE
- dropout and weight decay for regularization

Margin targets are normalized during training:

$$m' = \frac{m-\mu_m}{\sigma_m},$$

with predictions transformed back to points for reporting.

## 6. Calibration

After neural training, a post-hoc calibrator is fit on model probabilities using the shared calibration pipeline (default isotonic). Final deployed probabilities use calibrated outputs when enabled.

## 7. Interpretation Outputs

The Phase NN exposes interpretable phase scores for each match. Positive phase score means home-side advantage in that phase domain.

The production web pipeline also computes player attribution proxies using phase gradients and player-level feature shares. These are explanatory diagnostics, not causal player effects.

## 8. Evaluation Metrics

Primary reported metrics include:

- test accuracy
- test log loss
- top-confidence accuracy slices
- margin MAE and RMSE in points
- average predicted sigma
- calibration diagnostics

## 9. Assumptions and Limitations

### 9.1 Assumptions

- engineered pre-match features sufficiently summarize team state
- phase decomposition is a useful inductive structure
- margin residuals are reasonably modeled by heteroscedastic Gaussian noise

### 9.2 Limitations

- still depends on aggregate engineered inputs rather than event-level sequences
- sensitive to data coverage and lineup/player matching quality
- gradient attributions are local and approximate
- post-hoc calibration quality can drift as season distribution shifts

## 10. Summary

The Phase NN extends the logistic baseline by modeling non-linear phase structure and explicit predictive uncertainty while retaining interpretable football phase outputs. It supports richer match narratives (phase edges, margin uncertainty, player influence proxies) without requiring new raw data sources.

---

## Implementation Alignment (Current)

- Model class: src/models/phase_nn.py
- Training pipeline: pipelines/train_phase_nn.py
- Feature preparation: src/utils/feature_preparation.py (nn_mode)
- Phase definitions: config/columns.py
- Calibration integration: scripts/utils/calibration_pipeline.py
- Phase web outputs: scripts/generate_phase_web_data.py
