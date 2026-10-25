from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy.linalg import hessenberg, eigh_tridiagonal

EnergyMode = Literal["all", "interval"]

@dataclass(slots=True)
class EigenResult:
    eigenvalue: float
    eigenvector: np.ndarray | None


def hamiltonian_tridiagonalize(hamiltonian_matrix: np.ndarray, compute_eigenvectors: bool):
    if compute_eigenvectors:
        Tt, Qq = hessenberg(hamiltonian_matrix, calc_q=True)
    else:
        Tt = hessenberg(hamiltonian_matrix, calc_q=False)
        Qq = None

    d = np.diag(Tt).copy()
    e = np.diag(Tt, k=1).copy()
    return d, e, Qq

def tridiagonal_eigen(d, e, compute_eigenvectors: bool, energy_mode: EnergyMode, energy_low: float | None, energy_high: float | None):
    if energy_mode == "all":
        select = "a"
        select_range = None
    elif energy_mode == "interval":
        select = "v"
        energy_low_in = np.nextafter(energy_low, -np.inf)
        select_range = (energy_low_in, energy_high)
    else:
        raise ValueError(f"unknown energy mode: {energy_mode}")

    if compute_eigenvectors:
        eva, evec_tri = eigh_tridiagonal(d, e, eigvals_only=False, select=select, select_range=select_range)
    else:
        eva = eigh_tridiagonal(d, e, eigvals_only=True, select=select, select_range=select_range)
        evec_tri = None

    return eva, evec_tri


def hamiltonian_solve(hamiltonian_matrix: np.ndarray, compute_eigenvectors: bool = True, energy_mode: EnergyMode = "all", energy_low: float | None = None, energy_high: float | None = None):
    if energy_mode == "interval":
        check_energy_interval(energy_low, energy_high)

    d, e, Qq = hamiltonian_tridiagonalize(hamiltonian_matrix, compute_eigenvectors)
    eva, evec_tri = tridiagonal_eigen(d, e, compute_eigenvectors, energy_mode, energy_low, energy_high)

    if compute_eigenvectors:
        evec = Qq @ evec_tri
        return [EigenResult(eigenvalue, evec[:, i].copy()) for i, eigenvalue in enumerate(eva)]
    else:
        return [EigenResult(eigenvalue, None) for eigenvalue in eva]




## unilateral intervals are not supported
def check_energy_interval(energy_low: float | None, energy_high: float | None):
    if (energy_low is None) or (energy_high is None):
        raise ValueError("missing energy interval")
    elif energy_low > energy_high:
        raise ValueError("unexpected energy interval")



