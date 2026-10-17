"""Phase-structured neural network for AFL match prediction.

Architecture:
  Five PhaseSubNets (one per game phase) each produce a scalar phase score.
  Two heads over the concatenated phase scores:
    - margin_head  → predicted margin (signed, positive = home win)
    - sigma_head   → match-specific uncertainty (Softplus, always positive)
  Win probability = normal_CDF(margin / sigma)

Phase groupings are defined in config/columns.py PHASE_FEATURES.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import norm
from typing import Dict, List, Optional


class PhaseSubNet(nn.Module):
    """MLP for one game phase. Input: n_features → scalar phase score.

    Architecture: n_layers hidden layers of hidden_dim units each, with
    BatchNorm + ReLU + Dropout after each hidden layer, then a linear output.
    """

    def __init__(self, n_features: int, hidden_dim: int, dropout: float = 0.1, n_layers: int = 2):
        super().__init__()
        layers = []
        in_dim = n_features
        for _ in range(n_layers):
            layers += [
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # (batch,)


class PhaseNN(nn.Module):
    """Phase-structured neural network.

    Args:
        phase_feature_indices: dict mapping phase name → list of column indices
            in the full feature matrix. Derived from PHASE_FEATURES at init time.
        hidden_dim: hidden units per PhaseSubNet
        dropout: dropout rate
    """

    PHASE_NAMES = ['contest', 'territory', 'chance', 'finish', 'context']

    def __init__(
        self,
        phase_feature_indices: Dict[str, List[int]],
        hidden_dim: int = 16,
        dropout: float = 0.1,
        n_layers: int = 2,
        fusion_dim: int = 16,
    ):
        super().__init__()
        normalized = {}
        for phase, indices in phase_feature_indices.items():
            canonical = {
                'accumulation': 'contest',
                'conversion': 'finish',
                'momentum': 'context',
                'pressure_transition': 'pressure_transition',
            }.get(phase, phase)
            normalized[canonical] = indices
            if canonical in {'contest', 'finish', 'context'} and phase in {'accumulation', 'conversion', 'momentum'}:
                normalized[canonical] = indices
        ordered_keys = list(dict.fromkeys(normalized.keys()))
        self.phase_feature_indices = {phase: normalized[phase] for phase in ordered_keys}
        self.PHASE_NAMES = list(self.phase_feature_indices.keys())
        n_phases = len(self.PHASE_NAMES)

        # One sub-network per phase
        self.subnets = nn.ModuleDict({
            phase: PhaseSubNet(len(indices), hidden_dim, dropout, n_layers)
            for phase, indices in self.phase_feature_indices.items()
        })

        # Fusion head: MLP over phase scores → margin
        self.margin_head = nn.Sequential(
            nn.Linear(n_phases, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )

        # Uncertainty head: MLP over phase scores → σ (always positive)
        self.sigma_head = nn.Sequential(
            nn.Linear(n_phases, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
            nn.Softplus(),
        )

    def _phase_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Compute phase scores. Returns (batch, n_phases)."""
        scores = []
        for phase in self.PHASE_NAMES:
            indices = self.phase_feature_indices[phase]
            phase_x = x[:, indices]
            scores.append(self.subnets[phase](phase_x))
        return torch.stack(scores, dim=1)

    def forward(self, x: torch.Tensor):
        """Returns (win_prob, margin, sigma) all as (batch,) tensors."""
        phase_scores = self._phase_scores(x)
        margin = self.margin_head(phase_scores).squeeze(-1)
        sigma = self.sigma_head(phase_scores).squeeze(-1)
        # Win prob from normal CDF: P(margin > 0) = Φ(margin / σ)
        win_prob = torch.special.ndtr(margin / (sigma + 1e-6))
        return win_prob, margin, sigma

    def phase_scores_numpy(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Return phase scores as dict of numpy arrays. For inference."""
        self.eval()
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32)
            scores = self._phase_scores(xt)  # (batch, 5)
        result = {}
        for i, phase in enumerate(self.PHASE_NAMES):
            result[phase] = scores[:, i].numpy()
        return result

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """sklearn-compatible: returns 1D win probability array."""
        self.eval()
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32)
            win_prob, _, _ = self.forward(xt)
        return win_prob.numpy()

    def predict_margin_sigma(self, x: np.ndarray):
        """Returns (margin_array, sigma_array) as numpy."""
        self.eval()
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32)
            _, margin, sigma = self.forward(xt)
        return margin.numpy(), sigma.numpy()

    def predict(self, x: np.ndarray) -> np.ndarray:
        """sklearn-compatible: returns binary predictions."""
        return (self.predict_proba(x) >= 0.5).astype(int)

    def player_phase_gradients(self, x_single: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute gradient of each phase score w.r.t. each input feature.

        Used for player attribution: gradient tells us how much a unit change
        in each feature moves each phase score at the current input values.

        Args:
            x_single: (1, n_features) numpy array for one match

        Returns:
            dict mapping phase_name → (n_features,) gradient array
        """
        self.eval()
        xt = torch.tensor(x_single, dtype=torch.float32, requires_grad=True)
        phase_scores = self._phase_scores(xt)  # (1, 5)

        gradients = {}
        for i, phase in enumerate(self.PHASE_NAMES):
            grad = torch.autograd.grad(
                phase_scores[0, i], xt, retain_graph=True
            )[0]
            gradients[phase] = grad.detach().numpy().squeeze()

        return gradients

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_margin_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        max_epochs: int = 500,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        bce_lambda: float = 0.5,
        batch_size: int = 256,
        early_stopping_patience: int = 20,
        verbose: bool = True,
    ):
        """Train end-to-end with combined Gaussian NLL + BCE loss.

        Args:
            X_train: (n, n_features) scaled feature matrix
            y_train: (n,) binary win labels
            y_margin_train: (n,) actual margin values (positive = home win)
            X_val: optional validation features for early stopping
            y_val: optional validation labels
            max_epochs: maximum training epochs
            lr: Adam learning rate
            weight_decay: L2 regularisation
            bce_lambda: weight of BCE loss alongside Gaussian NLL
            batch_size: mini-batch size
            early_stopping_patience: epochs without improvement before stopping
        """
        optimizer = torch.optim.Adam(
            self.parameters(), lr=lr, weight_decay=weight_decay
        )

        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.float32)
        m_t = torch.tensor(y_margin_train, dtype=torch.float32)

        dataset = TensorDataset(X_t, y_t, m_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_val_loss = float('inf')
        patience_counter = 0
        self.loss_history_ = []

        for epoch in range(max_epochs):
            self.train()
            epoch_loss = 0.0

            for xb, yb, mb in loader:
                optimizer.zero_grad()
                win_prob, margin, sigma = self.forward(xb)

                # Gaussian NLL on margin
                gaussian_nll = 0.5 * ((mb - margin) ** 2 / (sigma ** 2 + 1e-6)) + torch.log(sigma + 1e-6)
                gaussian_nll = gaussian_nll.mean()

                # BCE on win outcome
                win_prob_clipped = win_prob.clamp(1e-7, 1 - 1e-7)
                bce = -(yb * torch.log(win_prob_clipped) + (1 - yb) * torch.log(1 - win_prob_clipped))
                bce = bce.mean()

                loss = gaussian_nll + bce_lambda * bce
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            self.loss_history_.append(avg_loss)

            # Early stopping on validation BCE if provided
            if X_val is not None and y_val is not None:
                self.eval()
                with torch.no_grad():
                    xv = torch.tensor(X_val, dtype=torch.float32)
                    yv = torch.tensor(y_val, dtype=torch.float32)
                    wp, _, _ = self.forward(xv)
                    wp = wp.clamp(1e-7, 1 - 1e-7)
                    val_bce = -(yv * torch.log(wp) + (1 - yv) * torch.log(1 - wp)).mean().item()

                if val_bce < best_val_loss - 1e-5:
                    best_val_loss = val_bce
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        if verbose:
                            print(f"  Early stopping at epoch {epoch + 1} (val BCE: {val_bce:.4f})")
                        break

            if verbose and (epoch + 1) % 50 == 0:
                print(f"  Epoch {epoch + 1}/{max_epochs} — loss: {avg_loss:.4f}")

        return self
