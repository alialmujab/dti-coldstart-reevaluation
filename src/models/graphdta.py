"""
graphdta.py -- M2 of design.md section 3 (table row M2).

Re-implementation following the published description of
  Nguyen, Le, Quinn, Nguyen, Le & Venkatesh (2021), "GraphDTA: predicting drug-target
  binding affinity with graph neural networks", Bioinformatics 37(8):1140-1147,
  10.1093/bioinformatics/btaa921  (the GIN variant, which design 3 pins).
  Year 2021 per design.md changelog C7 (CrossRef-verified; the advance article is 2020).
Not the authors' code (design 3(b)).

Drug view : GIN over the RDKit molecular graph; atoms are nodes with the 78-dim
            feature vector of the original work (see data.py `_atom_features`),
            bonds are undirected edges; global ADD pooling.
Target view: the same character CNN as M1 but with its hyperparameters FIXED
            (32 filters, width 8), so that M2's four tunable degrees of freedom stay
            on the drug side -- the equal-degrees-of-freedom requirement of design 6.

Tunable hyperparameters, exactly four (design 6):
  gin_hidden   capacity          {64, 128, 256}
  lr           learning rate     log-U[1e-4, 3e-3]
  dropout      regularisation    {0.0, 0.1, 0.2, 0.3}
  n_gin_layers granularity       {2, 3, 5}
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_add_pool

from .deepdta import CharCNN


class GraphDTA(nn.Module):
    setting = "M2_graphdta"
    needs = ("graph_batch", "prot_tokens")

    def __init__(self, protein_vocab_size: int, node_dim: int = 78,
                 gin_hidden: int = 128, n_gin_layers: int = 5, dropout: float = 0.2,
                 embed_dim: int = 128, prot_filters: int = 32, prot_width: int = 8):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        in_dim = node_dim
        for _ in range(n_gin_layers):
            mlp = nn.Sequential(
                nn.Linear(in_dim, gin_hidden), nn.ReLU(),
                nn.Linear(gin_hidden, gin_hidden),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            self.bns.append(nn.BatchNorm1d(gin_hidden))
            in_dim = gin_hidden
        self.drug_head = nn.Sequential(
            nn.Linear(gin_hidden, gin_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(gin_hidden, 128),
        )
        self.prot = CharCNN(protein_vocab_size, embed_dim, prot_filters, prot_width)
        self.head = nn.Sequential(
            nn.Linear(128 + self.prot.out_dim, 1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        g = batch["graph_batch"]
        h = g.x
        for conv, bn in zip(self.convs, self.bns):
            h = torch.relu(bn(conv(h, g.edge_index)))
        h = global_add_pool(h, g.batch)
        h = self.drug_head(h)
        p = self.prot(batch["prot_tokens"])
        return self.head(torch.cat([h, p], dim=1)).squeeze(-1)

    @staticmethod
    def search_space(trial, dataset: str) -> dict:
        return {
            "gin_hidden": trial.suggest_categorical("gin_hidden", [64, 128, 256]),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3]),
            "n_gin_layers": trial.suggest_categorical("n_gin_layers", [2, 3, 5]),
        }

    @staticmethod
    def default_params() -> dict:
        return {"gin_hidden": 128, "lr": 1e-3, "dropout": 0.2, "n_gin_layers": 5}
