"""SP-SDL public convenience API."""
from platonic_jepa.losses.sadl import OfficialSADL
from platonic_jepa.losses.spsdl import (
    SPSDLRegularizer,
    cross_fitted_z_to_h_transmission,
    finite_batch_capacity_upper_bound,
    norm_agnostic_correlation_capacity,
    sqrt_spectral_excitation_capacity,
)
from platonic_jepa.losses.spsdl_candidates import (
    SPSDLv31PerfRegularizer,
    SPSDLv33ForwardRegularizer,
    build_spsdl_candidate,
    cross_fitted_forward_h_to_z_transmission,
)

# Paper naming aliases
SPSDL = SPSDLv33ForwardRegularizer
SPSDLRev = SPSDLRegularizer

__all__ = [
    "OfficialSADL",
    "SPSDL",
    "SPSDLRev",
    "SPSDLRegularizer",
    "SPSDLv31PerfRegularizer",
    "SPSDLv33ForwardRegularizer",
    "build_spsdl_candidate",
    "cross_fitted_forward_h_to_z_transmission",
    "cross_fitted_z_to_h_transmission",
    "finite_batch_capacity_upper_bound",
    "norm_agnostic_correlation_capacity",
    "sqrt_spectral_excitation_capacity",
]
__version__ = "3.3.0"
