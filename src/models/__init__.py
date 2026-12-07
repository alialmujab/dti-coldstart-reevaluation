"""
models/ -- the three models and the neural controls of design.md section 3.

  M1_deepdta      DeepDTA, CNN over SMILES characters x CNN over the sequence   (deepdta.py)
  M2_graphdta     GraphDTA, GIN over the RDKit graph x CNN over the sequence    (graphdta.py)
  M3_mlp          MLP on ECFP4 + AAC                                            (mlp.py)
  C2_ligand_only  MLP on ECFP4 only            (target view removed)            (mlp.py)
  C3_target_only  MLP on AAC only              (drug view removed)              (mlp.py)
  C1a/C1b RF, Z1 constant predictor, Z2 nearest-neighbour copier                (baselines.py)

All neural settings share the batch contract of `build_batch`: a dict of tensors
already on the target device, so training code is identical across settings.
"""

from .deepdta import DeepDTA
from .graphdta import GraphDTA
from .mlp import FeatureMLP

NEURAL_SETTINGS = ("M1_deepdta", "M2_graphdta", "M3_mlp", "C2_ligand_only", "C3_target_only")
TREE_SETTINGS = ("C1a_rf_ecfp", "C1b_rf_ecfp_aac")
ANALYTIC_SETTINGS = ("Z1_constant", "Z2_nn_copy")

__all__ = ["DeepDTA", "GraphDTA", "FeatureMLP",
           "NEURAL_SETTINGS", "TREE_SETTINGS", "ANALYTIC_SETTINGS"]
