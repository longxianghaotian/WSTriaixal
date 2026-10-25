from typing import Literal
import numpy as np
from scipy.constants import physical_constants

## physics constants and derived quantities; too lazy to get them from scipy
## don't be lazy??
HBAR_C_MEV_FM = physical_constants["Planck constant over 2 pi times c in MeV fm"][0]
HBAR_MEV_S = physical_constants["Planck constant over 2 pi in eV s"][0] * 1e-6
PROTON_REST_ENERGY_MEV = physical_constants["proton mass energy equivalent in MeV"][0]
NEUTRON_REST_ENERGY_MEV = physical_constants["neutron mass energy equivalent in MeV"][0]
ONE_OVER_4PI_EPSILON_0 = 1.0 / (4.0 * np.pi * physical_constants["electric constant"][0])
ELECTRON_CHARGE = physical_constants["elementary charge"][0]

E_SQUARED_OVER_4PI_EPSILON_0_MEV_FM = ELECTRON_CHARGE * ONE_OVER_4PI_EPSILON_0 * 1e9

ELEMENT_NAMES = {1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr", 37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 43: "Tc", 44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn", 51: "Sb", 52: "Te", 53: "I", 54: "Xe", 55: "Cs", 56: "Ba", 57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 61: "Pm", 62: "Sm", 63: "Eu", 64: "Gd", 65: "Tb", 66: "Dy", 67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu", 72: "Hf", 73: "Ta", 74: "W", 75: "Re", 76: "Os", 77: "Ir", 78: "Pt", 79: "Au", 80: "Hg", 81: "Tl", 82: "Pb", 83: "Bi", 84: "Po", 85: "At", 86: "Rn", 87: "Fr", 88: "Ra", 89: "Ac", 90: "Th", 91: "Pa", 92: "U", 93: "Np", 94: "Pu", 95: "Am", 96: "Cm", 97: "Bk", 98: "Cf", 99: "Es", 100: "Fm", 101: "Md", 102: "No", 103: "Lr", 104: "Rf", 105: "Db", 106: "Sg", 107: "Bh", 108: "Hs", 109: "Mt", 110: "Ds", 111: "Rg", 112: "Cn", 113: "Nh", 114: "Fl", 115: "Mc", 116: "Lv", 117: "Ts", 118: "Og"}

ParticleKind = Literal["proton", "neutron"]

def rest_energy_mev(particle: ParticleKind) -> float:
    if particle == "proton":
        return PROTON_REST_ENERGY_MEV
    if particle == "neutron":
        return NEUTRON_REST_ENERGY_MEV
    raise ValueError(f"Unsupported particle kind: {particle}.")

## $ \frac {\hbar^2}{2m} $
def kinetic_prefactor_mev_fm2(particle: ParticleKind) -> float:
    return (HBAR_C_MEV_FM**2) / (2.0 * rest_energy_mev(particle))

## $ \left( \frac {\hbar}{2mc} \right)^2 $; used in wsbeta
def spin_orbit_length_squared_fm2(particle: ParticleKind) -> float:
    return (HBAR_C_MEV_FM / (2.0 * rest_energy_mev(particle))) ** 2
