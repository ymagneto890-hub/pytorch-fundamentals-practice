"""Red Neuronal Densa Multicapa (FlexibleMLP) — Semana 4."""

import torch.nn as nn

from .blocks import LinearBlock


class FlexibleMLP(nn.Module):
    def __init__(self, in_features, hidden_dims, out_features=1, activation="relu", dropout_rate=0.0, use_batch_norm=False):
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims debe contener al menos una capa oculta (ej. [64, 32]).")

        blocks = []
        prev_dim = in_features
        for dim in hidden_dims:
            blocks.append(
                LinearBlock(
                    in_features=prev_dim,
                    out_features=dim,
                    activation=activation,
                    dropout_rate=dropout_rate,
                    use_batch_norm=use_batch_norm,
                )
            )
            prev_dim = dim

        self.feature_extractor = nn.Sequential(*blocks)
        self.head = nn.Linear(prev_dim, out_features)

    def forward(self, x):
        return self.head(self.feature_extractor(x))
