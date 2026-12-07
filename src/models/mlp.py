"""
mlp.py -- M3, C2 and C3 of design.md section 3.

  M3_mlp          MLP on ECFP4 (2048 bits) || AAC (20 dims)
  C2_ligand_only  the SAME network with the ENTIRE TARGET VIEW removed (ECFP4 only)
  C3_target_only  the SAME network with the ENTIRE DRUG VIEW removed   (AAC only)

C2 and C3 are the single-view controls of design 8.1 rows A2/A3: if C2 is close to the
full model, the model never used the protein; if C3 is close, it never used the drug.
Using one class for all three guarantees the controls differ from M3 in the input view
ONLY -- no architectural advantage for either side.

Tunable hyperparameters, exactly four (design 6):
  hidden     capacity        M3/C2 {256,512,1024}   C3 {64,128,256}
  lr         learning rate   log-U[1e-4, 3e-3]
  dropout    regularisation  {0.0, 0.1, 0.2, 0.3, 0.5}
  n_layers   granularity     M3/C2 {2,3,4}          C3 {1,2,3}

The ECFP4 block enters as float 0/1 (no scaling: it is binary). The AAC block is
standardised with mu/sigma fitted on the TRAINING ROWS ONLY (data.py, design 5.1).
"""

from __future__ import annotations

import torch
import torch.nn as nn

VIEW_BY_SETTING = {
    "M3_mlp": ("ecfp", "aac"),
    "C2_ligand_only": ("ecfp",),
    "C3_target_only": ("aac",),
}
HIDDEN_SPACE = {
    "M3_mlp": [256, 512, 1024],
    "C2_ligand_only": [256, 512, 1024],
    "C3_target_only": [64, 128, 256],
}
LAYERS_SPACE = {
    "M3_mlp": [2, 3, 4],
    "C2_ligand_only": [2, 3, 4],
    "C3_target_only": [1, 2, 3],
}


class FeatureMLP(nn.Module):
    needs = ("features",)

    def __init__(self, in_dim: int, hidden: int = 512, n_layers: int = 3,
                 dropout: float = 0.2, setting: str = "M3_mlp"):
        super().__init__()
        self.setting = setting
        layers: list[nn.Module] = []
        d = in_dim
        for i in range(n_layers):
            w = max(32, hidden // (2**i))
            layers += [nn.Linear(d, w), nn.ReLU(), nn.Dropout(dropout)]
            d = w
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, batch: dict) -> torch.Tensor:
        return self.net(batch["features"]).squeeze(-1)

    @staticmethod
    def search_space(trial, dataset: str, setting: str = "M3_mlp") -> dict:
        return {
            "hidden": trial.suggest_categorical("hidden", HIDDEN_SPACE[setting]),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3, 0.5]),
            "n_layers": trial.suggest_categorical("n_layers", LAYERS_SPACE[setting]),
        }

    @staticmethod
    def default_params(setting: str = "M3_mlp") -> dict:
        return {"hidden": HIDDEN_SPACE[setting][1], "lr": 1e-3, "dropout": 0.2,
                "n_layers": LAYERS_SPACE[setting][-2]}
