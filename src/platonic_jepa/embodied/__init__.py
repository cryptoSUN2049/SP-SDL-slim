"""Independent clean-room Embodied World Model package (Stage 1 Baseline + Stage 2 SP-SDL Surpassing Edition).

Zero code copied from third-party reproductions; built cleanly on top of:
  - Official bit-exact `platonic_jepa.losses.sadl.OfficialSADL` (Stage 1 baseline)
  - Our `platonic_jepa.losses.spsdl.SPSDLRegularizer` (Stage 2 regularizer)
  - Stage 2 Architectural Surpassing Suite:
      1. Norm-flexible projectors (`bn` / `ln` / `rmsnorm`) eliminating late BN outlier collapse
      2. Causal GRU + Episode-Anchor (`z_t - z_0`) Memory Tangent Field breaking long-horizon Markov aliasing
      3. Language-Conditioned Spatial FiLM Modulation disambiguating identical visual distractors
      4. Contrastive Residual Odd-Symmetric Polarity Fiber eliminating lexical axis drift
"""

from .architecture import (
    CausalWorldPredictor,
    MultiViewFiLMVisualEncoder,
    NormConfigurableProjector,
    PlatonicEmbodiedWorldModel,
    TangentIntentField,
    ZeroSearchMotorHead,
)
from .losses import EmbodiedLossBundle, linear_cka, tangent_alignment_loss

__all__ = [
    "CausalWorldPredictor",
    "EmbodiedLossBundle",
    "MultiViewFiLMVisualEncoder",
    "NormConfigurableProjector",
    "PlatonicEmbodiedWorldModel",
    "TangentIntentField",
    "ZeroSearchMotorHead",
    "linear_cka",
    "tangent_alignment_loss",
]
