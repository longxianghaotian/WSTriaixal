from dataclasses import dataclass, field, asdict
from math import floor, sqrt

from .geometry import EllipsoidTriaxialDeformationGeometry
from .physics import ParticleKind, rest_energy_mev, HBAR_C_MEV_FM

@dataclass(slots=True)
class HarmonicOscillatorMetadata:
    hbar_omega0     : float
    hbar_omega_x    : float
    hbar_omega_y    : float
    hbar_omega_z    : float
    beta0           : float
    beta_x          : float
    beta_y          : float
    beta_z          : float

    def nn_max_calc(self, n_max: int, truncation_mode: int):
        if truncation_mode == 0:
            return n_max
        elif truncation_mode == 1:
            Ec = (n_max + 3.0/4.0) * self.hbar_omega0
            nx_max = floor((Ec - self.hbar_omega_y/2.0 - self.hbar_omega_z/2.0)/self.hbar_omega_x - 1.0/2.0)
            ny_max = floor((Ec - self.hbar_omega_z/2.0 - self.hbar_omega_x/2.0)/self.hbar_omega_y - 1.0/2.0)
            nz_max = floor((Ec - self.hbar_omega_x/2.0 - self.hbar_omega_y/2.0)/self.hbar_omega_z - 1.0/2.0)
            return max((nx_max, ny_max, nz_max))
        else:
            raise ValueError(f"unknown truncation mode: {truncation_mode}")

    def todict(self):
        return asdict(self)

@dataclass(slots=True)
class HarmonicOscillatorBasisState:
    nx      : int
    ny      : int
    nz      : int
    ersigma : int
    parity  : int | None = None

    def _parity_calc(self):
        if (self.nx + self.ny + self.nz) % 2 == 0:
            self.parity = 1
        else:
            self.parity = -1


@dataclass(slots=True)
class HarmonicOscillatorBasisSet:
    positive_parity_states: list[HarmonicOscillatorBasisState] = field(default_factory=list)
    negative_parity_states: list[HarmonicOscillatorBasisState] = field(default_factory=list)
    index_map_positive: dict[tuple[int, int, int], int] = field(default_factory=dict)
    index_map_negative: dict[tuple[int, int, int], int] = field(default_factory=dict)

    def _add_state(self, nx: int, ny: int, nz: int):
        ## 2qk = 1
        m1 = (nx + ny) % 2
        if m1 == 0:
            ersigma = 1
        elif m1 == 1:
            ersigma = -1
        else:
            raise ValueError(f"unexpected (nx + ny) mod 2:{m1}")

        m2 = (nx + ny + nz) % 2
        if m2 == 0:
            parity = 1
        elif m2 == 1:
            parity = -1
        else:
            raise ValueError(f"unexpected (nx + ny + nz) mod 2:{m2}")

        basis_state = HarmonicOscillatorBasisState(nx, ny, nz, ersigma, parity)
        if parity == 1:
            idx = len(self.positive_parity_states)
            self.positive_parity_states.append(basis_state)
            self.index_map_positive[(nx, ny, nz)] = idx
        else:
            idx = len(self.negative_parity_states)
            self.negative_parity_states.append(basis_state)
            self.index_map_negative[(nx, ny, nz)] = idx

    def todict(self):
        result = {
            "positive_parity" : [(state.nx, state.ny, state.nz, state.ersigma) for state in self.positive_parity_states],
            "negative_parity" : [(state.nx, state.ny, state.nz, state.ersigma) for state in self.negative_parity_states]
        }
        return result


## input params for ?? ttmp
@dataclass(slots=True)
class TruncationInput:
    n_max : int
    HOmetadata : HarmonicOscillatorMetadata | None

@dataclass(slots=True)
class NnMaxCalculationInput:
    n_max : int
    HOmetadata : HarmonicOscillatorMetadata | None
    Ec : float | None


def harmonic_oscillator_metadata_calc(Am, V0, geometry: EllipsoidTriaxialDeformationGeometry, particle: ParticleKind, basis_frequency_calc_mode, basis_frequency_calc_factor):
    q = geometry.semi_axis_z_fm / geometry.semi_axis_x_fm
    p = geometry.semi_axis_z_fm / geometry.semi_axis_y_fm

    if basis_frequency_calc_mode == 0:
        hbar_omega0 = basis_frequency_calc_factor * Am**(-1.0/3.0)
    elif basis_frequency_calc_mode == 1:
        hbar_omega0 = 0.979 * abs(V0) * Am**(-1.0/3.0)
    else:
        raise ValueError(f"unknown basis frequency calculation mode: {basis_frequency_calc_mode}")
        
    hbar_omega_z = hbar_omega0 * (q*p)**(-1.0/3.0)
    hbar_omega_x = hbar_omega_z * q
    hbar_omega_y = hbar_omega_z * p

    t = rest_energy_mev(particle) / HBAR_C_MEV_FM**2
    beta0 = sqrt(t * hbar_omega0)
    beta_x = sqrt(t * hbar_omega_x)
    beta_y = sqrt(t * hbar_omega_y)
    beta_z = sqrt(t * hbar_omega_z)

    harmonic_oscillator_metadata = HarmonicOscillatorMetadata(
        hbar_omega0, hbar_omega_x, hbar_omega_y, hbar_omega_z,
        beta0, beta_x, beta_y, beta_z
    )

    return harmonic_oscillator_metadata


def harmonic_oscillator_basis_generate(n_max: int, HOmetadata: HarmonicOscillatorMetadata, truncation_mode: int):
    if truncation_mode == 0:
        ## spherical criterion
        basis_truncation_criterion = harmonic_oscillator_basis_truncation_criterion_spherical
        truncation_input = TruncationInput(n_max, None)
        nx_max = n_max
        ny_max_calc = ny_max_calc_inx_spherical
        nz_max_calc = nz_max_calc_inx_iny_spherical
        NMCinput = NnMaxCalculationInput(n_max, None, None)
    elif truncation_mode == 1:
        ## deformed criterion
        basis_truncation_criterion = harmonic_oscillator_basis_truncation_criterion_deformed
        truncation_input = TruncationInput(n_max, HOmetadata)
        Ec = (n_max + 3.0/4.0) * HOmetadata.hbar_omega0
        nx_max = floor((Ec - HOmetadata.hbar_omega_y/2.0 - HOmetadata.hbar_omega_z/2.0)/HOmetadata.hbar_omega_x - 1.0/2.0)
        ny_max_calc = ny_max_calc_inx_deformed
        nz_max_calc = nz_max_calc_inx_iny_deformed
        NMCinput = NnMaxCalculationInput(n_max, HOmetadata, Ec)
    else:
        raise ValueError(f"unknown truncation mode: {truncation_mode}")


    ## 
    basis_set = HarmonicOscillatorBasisSet()
    for nx in range(nx_max + 1):
        ny_max = ny_max_calc(nx, NMCinput)
        for ny in range(ny_max + 1):
            nz_max = nz_max_calc(nx, ny, NMCinput)
            for nz in range(nz_max + 1):
                if not basis_truncation_criterion(nx, ny, nz, truncation_input):
                    continue

                ## for all (nx, ny, nz), there exists a unique sigma such that qk = +1/2
                basis_set._add_state(nx, ny, nz)

    return basis_set




def harmonic_oscillator_basis_truncation_criterion_spherical(nx, ny, nz, truncation_input: TruncationInput) -> bool:
    n_max = truncation_input.n_max
    return nx + ny + nz <= n_max

def harmonic_oscillator_basis_truncation_criterion_deformed(nx, ny, nz, truncation_input: TruncationInput) -> bool:
    n_max = truncation_input.n_max
    HOmetadata = truncation_input.HOmetadata

    nl = (nx + 1.0/2.0) * HOmetadata.hbar_omega_x + (ny + 1.0/2.0) * HOmetadata.hbar_omega_y + (nz + 1.0/2.0) * HOmetadata.hbar_omega_z
    nr = (n_max + 3.0/4.0) * HOmetadata.hbar_omega0

    return nl <= nr


##
def ny_max_calc_inx_spherical(nx, NMCinput: NnMaxCalculationInput):
    n_max = NMCinput.n_max
    return n_max - nx

def nz_max_calc_inx_iny_spherical(nx, ny, NMCinput: NnMaxCalculationInput):
    n_max = NMCinput.n_max
    return n_max - nx - ny

def ny_max_calc_inx_deformed(nx, NMCinput: NnMaxCalculationInput):
    #n_max = NMCinput.n_max
    HOmetadata = NMCinput.HOmetadata
    Ec = NMCinput.Ec

    ny_max = floor((Ec - (nx + 1.0/2.0)*HOmetadata.hbar_omega_x - HOmetadata.hbar_omega_z/2.0)/HOmetadata.hbar_omega_y - 1.0/2.0)
    return ny_max

def nz_max_calc_inx_iny_deformed(nx, ny, NMCinput: NnMaxCalculationInput):
    #n_max = NMCinput.n_max
    HOmetadata = NMCinput.HOmetadata
    Ec = NMCinput.Ec

    nz_max = floor((Ec - (nx + 1.0/2.0)*HOmetadata.hbar_omega_x - (ny + 1.0/2.0)*HOmetadata.hbar_omega_y)/HOmetadata.hbar_omega_z - 1.0/2.0)
    return nz_max


