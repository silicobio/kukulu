"""Shared biological constants."""

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS, start=1)}
CHAIN_TYPE_TO_INDEX = {"heavy": 1, "light": 2, "antigen": 3, "unknown": 0}
