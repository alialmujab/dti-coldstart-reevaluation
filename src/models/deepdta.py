"""
deepdta.py -- M1 of design.md section 3 (table row M1).

Re-implementation following the published description of
  Oztuerk, Oezguer & Ozkirimli (2018), "DeepDTA: deep drug-target binding affinity
  prediction", Bioinformatics 34(17):i821-i829, 10.1093/bioinformatics/bty593,
NOT the authors' code (design 3(b): provenance is stated plainly in the paper and the
R6 calibration replication is the evidence that the re-implementation is in the right
regime).

Architecture as described: a character embedding of the (label-encoded) SMILES string
and of the amino-acid sequence, each followed by three 1-D convolutions with
  n, 2n, 3n   filters
and a global max-pool, then concatenation and a 1024-1024-512-1 MLP head.

Tunable hyperparameters, exactly four, from the matched search space of design 6:
  n_filters       capacity                {32, 64, 96, 128}
  lr              learning rate           log-U[1e-4, 3e-3]   (handled by train.py)
  dropout         regularisation          {0.0, 0.1, 0.2, 0.3}
  filter_width    granularity             {4, 6, 8}   (protein branch uses 2x, as the
                                                       original used 4 for SMILES and
                                                       8 for the sequence)
Everything else is fixed and shared (design 6, "Fixed (not tuned)").
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CharCNN(nn.Module):
    """Embedding -> 3 x (Conv1d + ReLU) -> global max-pool."""

    def __init__(self, vocab_size: int, embed_dim: int, n_filters: int,
                 width: int, padding_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, n_filters, kernel_size=width), nn.ReLU(),
            nn.Conv1d(n_filters, n_filters * 2, kernel_size=width), nn.ReLU(),
            nn.Conv1d(n_filters * 2, n_filters * 3, kernel_size=width), nn.ReLU(),
        )
        self.out_dim = n_filters * 3

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens).transpose(1, 2)      # (B, embed, L)
        h = self.conv(h)
        return h.amax(dim=2)                        # global max-pool over positions


class DeepDTA(nn.Module):
    setting = "M1_deepdta"
    needs = ("drug_tokens", "prot_tokens")

    def __init__(self, smiles_vocab_size: int, protein_vocab_size: int,
                 n_filters: int = 32, filter_width: int = 4, dropout: float = 0.1,
                 embed_dim: int = 128):
        super().__init__()
        self.drug = CharCNN(smiles_vocab_size, embed_dim, n_filters, filter_width)
        self.prot = CharCNN(protein_vocab_size, embed_dim, n_filters, 2 * filter_width)
        d = self.drug.out_dim + self.prot.out_dim
        self.head = nn.Sequential(
            nn.Linear(d, 1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        h = torch.cat([self.drug(batch["drug_tokens"]),
                       self.prot(batch["prot_tokens"])], dim=1)
        return self.head(h).squeeze(-1)

    @staticmethod
    def search_space(trial, dataset: str) -> dict:
        """design 6: capacity / lr / dropout / granularity -- four categories."""
        return {
            "n_filters": trial.suggest_categorical("n_filters", [32, 64, 96, 128]),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3]),
            "filter_width": trial.suggest_categorical("filter_width", [4, 6, 8]),
        }

    @staticmethod
    def default_params() -> dict:
        """The published DeepDTA centre of the search space (design 6, last note)."""
        return {"n_filters": 32, "lr": 1e-3, "dropout": 0.1, "filter_width": 4}
