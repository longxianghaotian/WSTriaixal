from math import sqrt
from typing import Literal
import numpy as np

from .basis import HarmonicOscillatorBasisState, HarmonicOscillatorMetadata
from .physics import ParticleKind, rest_energy_mev, HBAR_C_MEV_FM

def spatial_scalar_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, hermite_table, coeff_table, scalar_field_table):
    if (bra.nx + ket.nx) % 2 != 0:
        return 0.0
    if (bra.ny + ket.ny) % 2 != 0:
        return 0.0
    if (bra.nz + ket.nz) % 2 != 0:
        return 0.0

    f_phase = (-1.0) ** ((bra.ny - ket.ny) // 2)

    Ax = hermite_table[bra.nx, :] * hermite_table[ket.nx, :]
    Ay = hermite_table[bra.ny, :] * hermite_table[ket.ny, :]
    Az = hermite_table[bra.nz, :] * hermite_table[ket.nz, :]

    integral = np.einsum("i,j,k,ijk->", Ax, Ay, Az, coeff_table * scalar_field_table)
    return f_phase * integral

def kinetic_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, HOmetadata: HarmonicOscillatorMetadata):
    if bra.ersigma != ket.ersigma:
        return 0.0

    f_phase = (-1.0) ** ((bra.ny - ket.ny) // 2)
    hox = HOmetadata.hbar_omega_x
    hoy = HOmetadata.hbar_omega_y
    hoz = HOmetadata.hbar_omega_z

    val = 0.0
    if bra.nx == ket.nx and bra.ny == ket.ny and bra.nz == ket.nz:
        val = 1.0/4.0 * (hox * (2*ket.nx + 1) + hoy * (2*ket.ny + 1) + hoz * (2*ket.nz+1))
    elif bra.nx == ket.nx and bra.ny == ket.ny:
        if bra.nz + 2 == ket.nz:
            val = -1.0/4.0 * hoz * sqrt(ket.nz * (bra.nz + 1))
        elif bra.nz - 2 == ket.nz:
            val = -1.0/4.0 * hoz * sqrt(bra.nz * (ket.nz + 1))
    elif bra.ny == ket.ny and bra.nz == ket.nz:
        if bra.nx + 2 == ket.nx:
            val = -1.0/4.0 * hox * sqrt(ket.nx * (bra.nx + 1))
        elif bra.nx - 2 == ket.nx:
            val = -1.0/4.0 * hox * sqrt(bra.nx * (ket.nx + 1))
    elif bra.nz == ket.nz and bra.nx == ket.nx:
        if bra.ny + 2 == ket.ny:
            val = -1.0/4.0 * hoy * sqrt(ket.ny * (bra.ny + 1))
        elif bra.ny - 2 == ket.ny:
            val = -1.0/4.0 * hoy * sqrt(bra.ny * (ket.ny + 1))
        
    return f_phase * val

def central_potential_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, hermite_table, coeff_table, potential_table):
    if bra.ersigma != ket.ersigma:
        return 0.0
    return spatial_scalar_matrix_element(bra, ket, hermite_table, coeff_table, potential_table)

## same as central
def coulomb_potential_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, hermite_table, coeff_table, coulomb_table):
    if bra.ersigma != ket.ersigma:
        return 0.0
    return spatial_scalar_matrix_element(bra, ket, hermite_table, coeff_table, coulomb_table)


def s_of_spin_orbit_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, hermite_table, coeff_table, spin_orbit_table):
    if bra.nx < 0 or bra.ny < 0 or bra.nz < 0:
        return 0.0
    if ket.nx < 0 or ket.ny < 0 or ket.nz < 0:
        return 0.0

    return spatial_scalar_matrix_element(bra, ket, hermite_table, coeff_table, spin_orbit_table)

## (Σ′|σ*|Σ)
def spin_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, op: Literal["z", "plus", "minus"]):
    es = ket.ersigma
    esp = bra.ersigma

    if op == "z":
        if es == esp:
            return es
        else:
            return 0.0

    elif op == "plus":
        if esp == 1 and es == -1:
            return 2.0
        else:
            return 0.0

    elif op == "minus":
        if esp == -1 and es == 1:
            return 2.0
        else:
            return 0.0

    else:
        raise ValueError(f"unknown spin operator: {op}")

def bx_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, HOmetadata: HarmonicOscillatorMetadata, hermite_table, coeff_table, spin_orbit_table):
    bx_prefix = sqrt((HOmetadata.hbar_omega_y*HOmetadata.hbar_omega_z) / HOmetadata.hbar_omega0**2)

    nx = ket.nx
    ny = ket.ny
    nz = ket.nz
    nxp = bra.nx
    nyp = bra.ny
    nzp = bra.nz

    val = 0.0
    if not nyp == 0:
        ccoeff = -sqrt(nyp * (nz + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp-1, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx, ny, nz+1, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not ny == 0:
        ccoeff = -sqrt(ny * (nzp + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp, nzp+1, 1)
        cket = HarmonicOscillatorBasisState(nx, ny-1, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not nz == 0:
        ccoeff = sqrt(nz * (nyp + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp+1, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx, ny, nz-1, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not nzp == 0:
        ccoeff = sqrt(nzp * (ny + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp, nzp-1, 1)
        cket = HarmonicOscillatorBasisState(nx, ny+1, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    return bx_prefix * val

## "Thechanges of sign in By are involved by the phase factor of the basis functions." from refs[01]
def by_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, HOmetadata: HarmonicOscillatorMetadata, hermite_table, coeff_table, spin_orbit_table):
    by_prefix = sqrt((HOmetadata.hbar_omega_z*HOmetadata.hbar_omega_x) / HOmetadata.hbar_omega0**2)
    
    nx = ket.nx
    ny = ket.ny
    nz = ket.nz
    nxp = bra.nx
    nyp = bra.ny
    nzp = bra.nz

    val = 0.0
    if not nzp == 0:
        ccoeff = -sqrt(nzp * (nx + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp, nzp-1, 1)
        cket = HarmonicOscillatorBasisState(nx+1, ny, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not nz == 0:
        ccoeff = sqrt(nz * (nxp + 1))
        cbra = HarmonicOscillatorBasisState(nxp+1, nyp, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx, ny, nz-1, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not nx == 0:
        ccoeff = -sqrt(nx * (nzp + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp, nzp+1, 1)
        cket = HarmonicOscillatorBasisState(nx-1, ny, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not nxp == 0:
        ccoeff = sqrt(nxp * (nz + 1))
        cbra = HarmonicOscillatorBasisState(nxp-1, nyp, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx, ny, nz+1, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    return by_prefix * val

def bz_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, HOmetadata: HarmonicOscillatorMetadata, hermite_table, coeff_table, spin_orbit_table):
    bz_prefix = sqrt((HOmetadata.hbar_omega_x*HOmetadata.hbar_omega_y) / HOmetadata.hbar_omega0**2)

    nx = ket.nx
    ny = ket.ny
    nz = ket.nz
    nxp = bra.nx
    nyp = bra.ny
    nzp = bra.nz

    val = 0.0
    if not nxp == 0:
        ccoeff = -sqrt(nxp * (ny + 1))
        cbra = HarmonicOscillatorBasisState(nxp-1, nyp, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx, ny+1, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not nx == 0:
        ccoeff = -sqrt(nx * (nyp + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp+1, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx-1, ny, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not ny == 0:
        ccoeff = sqrt(ny * (nxp + 1))
        cbra = HarmonicOscillatorBasisState(nxp+1, nyp, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx, ny-1, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    if not nyp == 0:
        ccoeff = sqrt(nyp * (nx + 1))
        cbra = HarmonicOscillatorBasisState(nxp, nyp-1, nzp, 1)
        cket = HarmonicOscillatorBasisState(nx+1, ny, nz, 1)
        val += ccoeff * s_of_spin_orbit_matrix_element(cbra, cket, hermite_table, coeff_table, spin_orbit_table)

    return bz_prefix * val
    

def spin_orbit_matrix_element(bra: HarmonicOscillatorBasisState, ket: HarmonicOscillatorBasisState, HOmetadata: HarmonicOscillatorMetadata, hermite_table, coeff_table, spin_orbit_table, particle: ParticleKind):
    vso_prefix = HOmetadata.hbar_omega0 * rest_energy_mev(particle) / (2.0 * HBAR_C_MEV_FM**2)

    Bx = bx_matrix_element(bra, ket, HOmetadata, hermite_table, coeff_table, spin_orbit_table)
    By = by_matrix_element(bra, ket, HOmetadata, hermite_table, coeff_table, spin_orbit_table)
    Bz = bz_matrix_element(bra, ket, HOmetadata, hermite_table, coeff_table, spin_orbit_table)
    B_plus  = Bx - By
    B_minus = Bx + By

    sme_z     = spin_matrix_element(bra, ket, "z")
    sme_plus  = spin_matrix_element(bra, ket, "plus")
    sme_minus = spin_matrix_element(bra, ket, "minus")

    vso = vso_prefix * (2.0 * Bz * sme_z + B_plus * sme_minus + B_minus * sme_plus)

    return vso

def hamiltonian_matrix_block_build(states: list[HarmonicOscillatorBasisState], HOmetadata: HarmonicOscillatorMetadata, hermite_table, coeff_table, potential_table, spin_orbit_table, coulomb_table, particle: ParticleKind):
    states_count = len(states)
    hamiltonian_block = np.zeros((states_count, states_count))
    for i in range(0, states_count):
        bra = states[i]
        for j in range(i, states_count):
            ket = states[j]
            Tij = kinetic_matrix_element(bra, ket, HOmetadata)
            Vij = central_potential_matrix_element(bra, ket, hermite_table, coeff_table, potential_table)
            VCoij = 0.0
            if particle == "proton":
                VCoij = coulomb_potential_matrix_element(bra, ket, hermite_table, coeff_table, coulomb_table)
            VSOij = spin_orbit_matrix_element(bra, ket, HOmetadata, hermite_table, coeff_table, spin_orbit_table, particle)
            hamiltonian_block[i, j] = Tij + Vij + VCoij + VSOij
            if i != j:
                hamiltonian_block[j, i] = hamiltonian_block[i, j]

    return hamiltonian_block










## for test
def hamiltonian_matrix_block_build_wholecalc(states: list[HarmonicOscillatorBasisState], HOmetadata: HarmonicOscillatorMetadata, hermite_table, coeff_table, potential_table, spin_orbit_table, coulomb_table, particle: ParticleKind):
    states_count = len(states)
    hamiltonian_block = np.zeros((states_count, states_count))
    for i in range(0, states_count):
        bra = states[i]
        for j in range(0, states_count):
            ket = states[j]
            Tij = kinetic_matrix_element(bra, ket, HOmetadata)
            Vij = central_potential_matrix_element(bra, ket, hermite_table, coeff_table, potential_table)
            VCoij = 0.0
            if particle == "proton":
                VCoij = coulomb_potential_matrix_element(bra, ket, hermite_table, coeff_table, coulomb_table)
            VSOij = spin_orbit_matrix_element(bra, ket, HOmetadata, hermite_table, coeff_table, spin_orbit_table, particle)
            hamiltonian_block[i, j] = Tij + Vij + VCoij + VSOij

    return hamiltonian_block

