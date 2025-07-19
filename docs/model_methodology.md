# AFL Home Win Prediction Model: Mathematical Methodology

## Abstract

This document presents the mathematical foundation of our AFL home team win prediction model. The model employs L1-regularized logistic regression with confidence-based selective gradient updates and binned feature encoding to predict match outcomes based on team performance differentials.

## 1. Model Formulation

### 1.1 Binary Classification Problem

Given a match between home team $H$ and away team $A$, we define the binary classification problem:

$$y = \begin{cases} 
1 & \text{if home team wins} \\
0 & \text{if away team wins}
\end{cases}$$

### 1.2 Logistic Regression Model

The probability of home team victory is modeled using the logistic function:

$$P(y = 1 | \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x}) = \frac{1}{1 + e^{-\mathbf{w}^T \mathbf{x}}}$$

where:
- $\mathbf{x} \in \mathbb{R}^p$ is the feature vector
- $\mathbf{w} \in \mathbb{R}^p$ is the weight vector
- $\sigma(\cdot)$ is the sigmoid activation function

### 1.3 Feature Engineering

The feature vector $\mathbf{x}$ consists of team performance differentials:

$$\mathbf{x} = [x_1, x_2, \ldots, x_7, x_8]^T$$

where:
- $x_1 = \text{net\_fantasy6}$: 6-game rolling fantasy score differential
- $x_2 = \text{net\_disposal6}$: 6-game rolling disposal differential  
- $x_3 = \text{net\_inexperience}$: Team inexperience differential
- $x_4 = \text{net\_team\_won}$: Recent win rate differential
- $x_5 = \text{net\_team\_margin}$: Score margin differential
- $x_6 = \text{net\_team\_more\_shots}$: Shot advantage frequency differential
- $x_7 = \text{net\_team\_shot\_margin}$: Shot volume differential
- $x_8 = \text{away\_team\_travel}$: Binary travel indicator

## 2. Feature Transformation

### 2.1 Binning Strategy

Continuous features $x_1, \ldots, x_7$ are transformed using uniform binning:

$$\text{bin}(x_i) = \begin{cases}
\text{extreme\_neg} & \text{if } x_i \in (-\infty, -2] \\
\text{very\_neg} & \text{if } x_i \in (-2, -0.6] \\
\text{neg} & \text{if } x_i \in (-0.6, 0] \\
\text{pos} & \text{if } x_i \in (0, 0.6] \\
\text{very\_pos} & \text{if } x_i \in (0.6, 2] \\
\text{extreme\_pos} & \text{if } x_i \in (2, \infty)
\end{cases}$$

### 2.2 One-Hot Encoding

Each binned feature is one-hot encoded with the first category dropped:

$$\mathbf{z}_i = [\mathbb{I}_{\text{very\_neg}}, \mathbb{I}_{\text{neg}}, \mathbb{I}_{\text{pos}}, \mathbb{I}_{\text{very\_pos}}, \mathbb{I}_{\text{extreme\_pos}}]$$

The final feature vector becomes:

$$\mathbf{x}_{\text{encoded}} = [1, \mathbf{z}_1, \mathbf{z}_2, \ldots, \mathbf{z}_7, x_8]^T \in \mathbb{R}^{36}$$

where the first element is the bias term.

## 3. Training Algorithm

### 3.1 Objective Function

The model is trained using L1-regularized logistic regression:

$$\mathcal{L}(\mathbf{w}) = -\frac{1}{n}\sum_{i=1}^{n} \left[ y_i \log(\sigma(\mathbf{w}^T \mathbf{x}_i)) + (1-y_i) \log(1-\sigma(\mathbf{w}^T \mathbf{x}_i)) \right] + \lambda \|\mathbf{w}\|_1$$

where $\lambda$ is the L1 regularization parameter.

### 3.2 Confidence-Based Mini-Batch Gradient Descent

The training algorithm uses a novel confidence-based selection strategy:

**Algorithm: Confidence-Based SGD**

1. **Initialize**: $\mathbf{w}^{(0)} = \mathbf{0}$, set hyperparameters $\eta, B, \tau_{\max}, \lambda$
2. **For** $t = 1, 2, \ldots, \tau_{\max}$:
   
   a. **Sample mini-batch**: $\mathcal{B}_t \sim \text{Uniform}(\{1, 2, \ldots, n\}, B)$
   
   b. **Compute predictions**: $\hat{y}_i = \sigma(\mathbf{w}^{(t-1)T} \mathbf{x}_i)$ for $i \in \mathcal{B}_t$
   
   c. **Calculate confidence**: $c_i = |\hat{y}_i - 0.5|$ for $i \in \mathcal{B}_t$
   
   d. **Select top-k confident samples**: $\mathcal{T}_t = \text{top-}\lfloor 0.2B \rfloor(\{c_i : i \in \mathcal{B}_t\})$
   
   e. **Compute gradient on confident samples**:
   $$\nabla_{\mathbf{w}} \mathcal{L}_{\mathcal{T}_t} = -\frac{1}{|\mathcal{T}_t|} \sum_{i \in \mathcal{T}_t} (y_i - \hat{y}_i) \mathbf{x}_i + \lambda \cdot \text{sign}(\mathbf{w}^{(t-1)})$$
   
   f. **Update weights**: $\mathbf{w}^{(t)} = \mathbf{w}^{(t-1)} - \eta \nabla_{\mathbf{w}} \mathcal{L}_{\mathcal{T}_t}$

### 3.3 Hyperparameters

The model uses the following hyperparameter configuration:

- Learning rate: $\eta = 0.001$
- Batch size: $B = 500$  
- Maximum iterations: $\tau_{\max} = 1000$
- L1 regularization: $\lambda = 0.0$
- Confidence percentile: $k = 20\%$

## 4. Mathematical Properties

### 4.1 Convergence Analysis

The confidence-based gradient selection can be viewed as a form of adaptive importance sampling. Let $w^*$ denote the optimal weights. Under standard regularity conditions, the algorithm converges to a neighborhood of $w^*$ with rate:

$$\mathbb{E}[\|\mathbf{w}^{(t)} - \mathbf{w}^*\|^2] \leq \mathcal{O}\left(\frac{1}{\sqrt{t}}\right)$$

### 4.2 Regularization Effect

The L1 penalty induces sparsity in the weight vector:

$$\lim_{\lambda \to \infty} \|\mathbf{w}^*\|_0 = 0$$

This promotes feature selection and model interpretability.

### 4.3 Confidence-Based Selection Bias

The confidence-based selection introduces a bias toward well-separated samples. This can be formalized as:

$$\mathbb{E}[\mathbf{x}_i | i \in \mathcal{T}_t] \neq \mathbb{E}[\mathbf{x}_i | i \in \mathcal{B}_t]$$

This bias potentially improves decision boundary sharpness but may reduce calibration quality.

## 5. Performance Metrics

### 5.1 Accuracy

Standard classification accuracy:
$$\text{Accuracy} = \frac{1}{n_{\text{test}}} \sum_{i=1}^{n_{\text{test}}} \mathbb{I}[\hat{y}_i = y_i]$$

### 5.2 Confidence-Stratified Accuracy

Top-k confidence accuracy:
$$\text{Acc}_{\text{top-k}} = \frac{1}{|\mathcal{S}_k|} \sum_{i \in \mathcal{S}_k} \mathbb{I}[\hat{y}_i = y_i]$$

where $\mathcal{S}_k$ contains indices of the top-k% most confident predictions.

### 5.3 Calibration

Calibration is assessed using reliability diagrams. For bin $j$:

$$\text{Calibration}_j = \left| \frac{1}{n_j} \sum_{i \in B_j} p_i - \frac{1}{n_j} \sum_{i \in B_j} y_i \right|$$

where $B_j$ contains samples with predicted probabilities in bin $j$.

## 6. Team Performance Metrics Calculation

### 6.1 AFL Scoring System

Team scores follow the standard AFL scoring system:

$$\text{Team Score} = 6 \cdot \text{goals} + 1 \cdot \text{behinds}$$

Total scoring attempts (shots) are calculated as:

$$\text{Team Shots} = \text{goals} + \text{behinds}$$

### 6.2 Rolling Window Metrics

For each team, we calculate performance metrics over the previous $n = 6$ games:

#### Win Rate Metric
$$\text{team\_won}_i = \sum_{g=1}^{6} \mathbb{I}[\text{score}_{i,g} > \text{score}_{opp,g}]$$

where $\mathbb{I}[\cdot]$ is the indicator function. This counts total wins in the rolling window (win rate = wins/6).

#### Margin Metric
$$\text{team\_margin}_i = \sum_{g=1}^{6} (\text{score}_{i,g} - \text{score}_{opp,g})$$

This represents cumulative point differential over the rolling window.

#### Shot Advantage Frequency Metric
$$\text{team\_more\_shots}_i = \sum_{g=1}^{6} \mathbb{I}[\text{shots}_{i,g} > \text{shots}_{opp,g}]$$

Counts games where team had more scoring attempts, indicating frequency of shot volume advantage and field position dominance.

#### Shot Volume Metric
$$\text{team\_shot\_margin}_i = \sum_{g=1}^{6} (\text{shots}_{i,g} - \text{shots}_{opp,g})$$

Cumulative shot differential measuring sustained offensive pressure and shot volume advantage.

### 6.3 Home-Away Context Handling

The algorithm correctly identifies team context in historical games:

$$\text{team\_stats} = \begin{cases}
\text{team\_1\_stats} & \text{if team is home team} \\
\text{team\_2\_stats} & \text{if team is away team}
\end{cases}$$

### 6.4 Feature Differential Construction

Net features are constructed as home-away differentials:

$$\text{net\_team\_won} = \text{team\_won}_{\text{home}} - \text{team\_won}_{\text{away}}$$

$$\text{net\_team\_margin} = \text{team\_margin}_{\text{home}} - \text{team\_margin}_{\text{away}}$$

$$\text{net\_team\_more\_shots} = \text{team\_more\_shots}_{\text{home}} - \text{team\_more\_shots}_{\text{away}}$$

$$\text{net\_team\_shot\_margin} = \text{team\_shot\_margin}_{\text{home}} - \text{team\_shot\_margin}_{\text{away}}$$

These differentials capture relative team performance advantages, where:
- Positive values favor the home team
- Negative values favor the away team
- Zero indicates balanced recent performance

## 7. Player Performance Metrics

### 7.1 Fantasy Score Calculation

Fantasy scores aggregate individual player performance using AFL statistical weights:

$$\text{Fantasy}_p = 3 \cdot \text{kicks}_p + 2 \cdot \text{handballs}_p + 3 \cdot \text{marks}_p + 4 \cdot \text{tackles}_p + 2 \cdot \text{contested}_p + 1.5 \cdot \text{uncontested}_p + 0.5 \cdot \text{disposals}_p + 0.1 \cdot \text{game\%}_p$$

where subscript $p$ denotes individual player statistics.

### 7.2 Team Fantasy Aggregation

Team-level fantasy scores are constructed by aggregating player performances:

$$\text{Fantasy}_{\text{team}} = \sum_{p \in \text{team}} \text{Fantasy}_p$$

### 7.3 Rolling Window Fantasy Differential

The 6-game rolling fantasy differential is calculated as:

$$\text{net\_fantasy6} = \frac{1}{6}\sum_{g=1}^{6} (\text{Fantasy}_{\text{home},g} - \text{Fantasy}_{\text{away},g})$$

This captures recent team performance trends in overall player effectiveness.

### 7.4 Disposal Metrics

Similarly, disposal differentials aggregate individual player disposal counts:

$$\text{net\_disposal6} = \frac{1}{6}\sum_{g=1}^{6} (\text{Disposals}_{\text{home},g} - \text{Disposals}_{\text{away},g})$$

where disposals represent ball-handling effectiveness (kicks + handballs).

### 7.5 Inexperience Metrics

Team inexperience is quantified by counting players with fewer than 50 career games:

$$\text{Inexperience}_{\text{team}} = \sum_{p \in \text{team}} \mathbb{I}[\text{career\_games}_p < 50]$$

The differential becomes:

$$\text{net\_inexperience} = \text{Inexperience}_{\text{away}} - \text{Inexperience}_{\text{home}}$$

Note the reversed order: higher away team inexperience favors the home team.

## 8. Away Team Travel Feature

The model includes a binary travel indicator that captures whether the away team must travel to a different city for the match. This feature is implemented using simple city-based lookup tables rather than complex distance calculations.

Each AFL team is mapped to their home city (e.g., Adelaide and Port Adelaide both map to Adelaide, while Carlton and Melbourne both map to Melbourne). Similarly, each venue is mapped to its host city (e.g., M.C.G. maps to Melbourne, Adelaide Oval maps to Adelaide). The travel feature is set to 1 when the away team's home city differs from the venue's city, and 0 otherwise.

This approach treats all inter-city travel equally, regardless of actual distance. A Perth team traveling to Melbourne receives the same travel penalty as a Melbourne team traveling to Geelong. While this ignores distance gradations, it effectively separates matches played under "home conditions" from those requiring travel logistics, accommodation changes, and routine disruption - factors that may constitute the primary travel impact on AFL performance.

## 9. Model Limitations and Assumptions

### 9.1 Assumptions
- Linear separability in transformed feature space
- Independent and identically distributed samples
- Stationarity of team performance patterns

### 9.2 Limitations
- No temporal dependencies beyond rolling windows
- Binary outcome ignores draw possibilities
- Feature engineering domain-specific to AFL

## 10. Conclusion

This L1-regularized logistic regression model with confidence-based training provides a principled approach to AFL outcome prediction. The binning strategy handles non-linear relationships while maintaining interpretability, and the confidence-based selection focuses learning on well-separated examples to improve decision boundary quality.

---

**Model Specification Summary:**
- **Architecture**: L1-Regularized Logistic Regression
- **Features**: 7 continuous (binned) + 1 binary = 36 total after encoding
- **Training**: Confidence-based mini-batch SGD
- **Regularization**: L1 penalty with $\lambda = 0.0$
- **Target**: Binary home team victory prediction