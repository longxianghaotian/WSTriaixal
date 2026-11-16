import operator
from dataclasses import dataclass, field, asdict
from typing import Literal
import numpy as np

from .parameters import PotentialParameters
from .utils import floats_close



@dataclass(slots=True)
class TriaxialDeformation:
    beta  : float = 0.0
    gamma : float = 0.0

    def is_close(self, other) -> bool:
        if not isinstance(other, TriaxialDeformation):
            return False
        return floats_close(self.beta, other.beta) and floats_close(self.gamma, other.gamma)

    def todict(self):
        return asdict(self)

@dataclass(slots=True)
class BasisConfig:
    nmax_proton             : int = 16
    nmax_neutron            : int = 16
    basis_truncation_mode   : int = 1       ## ttmp

    basis_frequency_calc_mode : int = 0
    basis_frequency_calc_factor : float = 41.0

@dataclass(frozen=True, slots=True)
class CoulombEllipsoid1DConfig:
    initial_order: int = 32
    max_order: int = 256
    batch_size: int = 512
    atol_mev: float = 1e-10
    rtol: float = 1e-11
    root_atol: float = 1e-13
    root_rtol: float = 1e-13
    root_maxiter: int = 80

    def __post_init__(self):
        for name in ("initial_order", "max_order", "batch_size", "root_maxiter"):
            value = getattr(self, name)
            try:
                integer = operator.index(value)
            except TypeError as exc:
                raise ValueError(f"{name} must be a positive integer") from exc
            if isinstance(value, (bool, np.bool_)) or integer < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(integer))
        if self.max_order < 2*self.initial_order:
            raise ValueError("max_order must allow at least one order doubling")
        for name in ("atol_mev", "rtol", "root_atol", "root_rtol"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.atol_mev == 0 or self.root_atol == 0:
            raise ValueError("atol_mev and root_atol must be positive")
        if self.root_rtol < 4*np.finfo(float).eps:
            raise ValueError("root_rtol is below the float64 resolution")

@dataclass(slots=True)
class IntegrationConfig:
    coulomb_ellipsoid_1d_config  : CoulombEllipsoid1DConfig = field(default_factory=CoulombEllipsoid1DConfig)
    potential_gauss_hermite_nodes_count : int = 30

    def todict(self):
        return asdict(self)

@dataclass(slots=True)
class EnergyTruncationConfig:
    energy_mode : Literal["all", "interval"] = "all"
    energy_low  : float = None
    energy_high : float = None

    def todict(self):
        return asdict(self)
    
    def _interval_check(self):
        if self.energy_mode == "interval":
            energy_low = self.energy_low
            energy_high = self.energy_high
            if (energy_low is None) or (energy_high is None):
                raise ValueError("missing energy interval")
            elif energy_low > energy_high:
                raise ValueError("unexpected energy interval")

@dataclass(slots=True)
class OutputConfig:
    include_nucleus_data            : bool = True
    include_deformation_data        : bool = True
    include_potential_data          : bool = True
    include_geometry_data           : bool = False
    include_integration_data        : bool = True
    include_energy_truncation_data  : bool = True
    include_basis_data              : bool = True
    include_basis_set               : bool = False
    include_eigenvector             : bool = False

    ## ??
    json_prettify : bool = False


@dataclass(slots=True)
class WoodsSaxonTriaxialInput:
    proton_number               : int
    neutron_number              : int
    potential_parameters        : PotentialParameters
    deformation                 : TriaxialDeformation = field(default_factory=TriaxialDeformation)
    basis_config                : BasisConfig = field(default_factory=BasisConfig)
    integration_config          : IntegrationConfig = field(default_factory=IntegrationConfig)
    energy_truncation_config    : EnergyTruncationConfig = field(default_factory=EnergyTruncationConfig)
    output_config               : OutputConfig = field(default_factory=OutputConfig)
