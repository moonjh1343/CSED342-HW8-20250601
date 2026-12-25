# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
#
# Each experiment is a named preset. Select one when training:
#   HW8_PRESET=rope python train.py --module model_refined ...
# Evaluation and sampling read the settings saved in the checkpoint instead.
import os
from dataclasses import dataclass

PRESETS = {
    "baseline": {},  # same architecture as Problem 2
    "preln": dict(norm_position="pre"),
    "preln_nodrop": dict(norm_position="pre", dropout=0.0),
    "rope": dict(norm_position="pre", dropout=0.0, pos_encoding="rope"),
    "rope_swiglu": dict(norm_position="pre", dropout=0.0, pos_encoding="rope", mlp_type="swiglu"),
    "rope_swiglu_drop": dict(norm_position="pre", dropout=0.1, pos_encoding="rope", mlp_type="swiglu"),
}
_P = PRESETS[os.environ.get("HW8_PRESET", "rope_swiglu_drop")]


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = _P.get("dropout", 0.1)
    norm_position: str = _P.get("norm_position", "post")   # "post" (Add & Norm) or "pre"
    pos_encoding: str = _P.get("pos_encoding", "learned")  # "learned" or "rope"
    mlp_type: str = _P.get("mlp_type", "gelu")             # "gelu" or "swiglu"

    def __post_init__(self):
        if self.norm_position not in ("post", "pre") or self.pos_encoding not in ("learned", "rope") \
                or self.mlp_type not in ("gelu", "swiglu"):
            raise ValueError("Invalid refinement setting.")
