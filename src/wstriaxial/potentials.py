from dataclasses import dataclass
from math import sin, cos
import numpy as np
from scipy.special import eval_hermite, factorial

from .geometry import EllipsoidTriaxialDeformationGeometry
from .utils import floats_close
from .physics import ParticleKind, E_SQUARED_OVER_4PI_EPSILON_0_MEV_FM
from .parameters import PotentialParameters, NucleusParameters
from .basis import HarmonicOscillatorMetadata

@dataclass(slots=True)
class GaussLegendreQuadratureNodes:
    nodes_count: int
    nodes: np.ndarray
    weights: np.ndarray

@dataclass(slots=True)
class GaussHermiteQuadratureNodes:
    nodes_count: int
    nodes: np.ndarray
    weights: np.ndarray

class CoulombQuadraturePrecomputedData:
    z_array2d: np.ndarray
    cos_phi_array2d: np.ndarray
    sin_phi_array2d: np.ndarray
    rhoS_sq_table: np.ndarray
    rhoS_table: np.ndarray
    pian_rhoS_sq_over_pian_z_table: np.ndarray
    pian_rhoS_over_pian_phi_table: np.ndarray

    def __init__(self, z_array2d, cos_phi_array2d, sin_phi_array2d, rhoS_sq_table, rhoS_table, pian_rhoS_sq_over_pian_z_table, pian_rhoS_over_pian_phi_table):
        self.z_array2d = z_array2d
        self.cos_phi_array2d = cos_phi_array2d
        self.sin_phi_array2d = sin_phi_array2d
        self.rhoS_sq_table = rhoS_sq_table
        self.rhoS_table = rhoS_table
        self.pian_rhoS_sq_over_pian_z_table = pian_rhoS_sq_over_pian_z_table
        self.pian_rhoS_over_pian_phi_table = pian_rhoS_over_pian_phi_table

class PrecomputedTables:
    hermite_table: np.ndarray
    coeff_table: np.ndarray
    potential_table: np.ndarray
    spin_orbit_table: np.ndarray
    coulomb_table: np.ndarray | None

    def __init__(self, hermite_table, coeff_table, potential_table, spin_orbit_table, coulomb_table):
        self.hermite_table    = hermite_table
        self.coeff_table      = coeff_table
        self.potential_table  = potential_table
        self.spin_orbit_table = spin_orbit_table
        self.coulomb_table    = coulomb_table


## potential value compute for 1 point
def ws_potential_central_calc(x_fm, y_fm, z_fm, V0, a0, geometry: EllipsoidTriaxialDeformationGeometry):
    lr = geometry.lr_calc(x_fm, y_fm, z_fm)
    Vr = V0 / (1.0 + np.exp(lr / a0))

    return Vr

## currently, same as central potential
def sr_of_spin_orbit_calc(x_fm, y_fm, z_fm, kappa, a0, geometry: EllipsoidTriaxialDeformationGeometry):
    lr = geometry.lr_calc(x_fm, y_fm, z_fm)
    Sr = kappa / (1.0 + np.exp(lr / a0))

    return Sr

def coulomb_nodes_precompute(geometry: EllipsoidTriaxialDeformationGeometry, GLnodes: GaussLegendreQuadratureNodes):
    weights = GLnodes.weights
    z_nodes = geometry.semi_axis_z_fm * GLnodes.nodes
    phi_nodes = np.pi * (GLnodes.nodes + 1.0)

    return weights, z_nodes, phi_nodes

def coulomb_quadrature_data_precompute(geometry: EllipsoidTriaxialDeformationGeometry, z_nodes, phi_nodes):
    a = geometry.semi_axis_x_fm
    b = geometry.semi_axis_y_fm
    c = geometry.semi_axis_z_fm

    z_array2d = z_nodes[:, np.newaxis]
    phi_array2d = phi_nodes[np.newaxis, :]
    cos_phi_array2d = np.cos(phi_array2d)
    sin_phi_array2d = np.sin(phi_array2d)

    rhoS_sq_numerator = 1.0 - (z_array2d / c)**2
    rhoS_sq_denominator = (cos_phi_array2d / a)**2 + (sin_phi_array2d / b)**2
    rhoS_sq_table = rhoS_sq_numerator / rhoS_sq_denominator
    rhoS_table = np.sqrt(rhoS_sq_table)
    pian_rhoS_sq_over_pian_z_table = -2.0 * z_array2d / (c**2 * rhoS_sq_denominator)
    pian_rhoS_over_pian_phi_table = (sin_phi_array2d * cos_phi_array2d * rhoS_sq_numerator * (a**(-2) - b**(-2))) / (rhoS_table * rhoS_sq_denominator**2)

    coulomb_quadrature_precompute_data = CoulombQuadraturePrecomputedData(z_array2d, cos_phi_array2d, sin_phi_array2d, rhoS_sq_table, rhoS_table, pian_rhoS_sq_over_pian_z_table, pian_rhoS_over_pian_phi_table)

    return coulomb_quadrature_precompute_data

def coulomb_potential_calc(x_fm, y_fm, z_fm, geometry: EllipsoidTriaxialDeformationGeometry, coulomb_potential_energy_prefix, coulomb_weights, coulomb_quadrature_precompute_data: CoulombQuadraturePrecomputedData):
    z0 = z_fm
    rho0 = np.sqrt(x_fm**2 + y_fm**2)
    if floats_close(rho0, 0.0):
        phi0 = 0.0
    else:
        phi0 = np.arctan2(y_fm, x_fm)
        if phi0 < 0.0:
            phi0 += 2.0 * np.pi

    z_array2d = coulomb_quadrature_precompute_data.z_array2d
    cos_phi_array2d = coulomb_quadrature_precompute_data.cos_phi_array2d
    sin_phi_array2d = coulomb_quadrature_precompute_data.sin_phi_array2d
    rhoS_sq_table = coulomb_quadrature_precompute_data.rhoS_sq_table
    rhoS_table = coulomb_quadrature_precompute_data.rhoS_table
    pian_rhoS_sq_over_pian_z_table = coulomb_quadrature_precompute_data.pian_rhoS_sq_over_pian_z_table
    pian_rhoS_over_pian_phi_table = coulomb_quadrature_precompute_data.pian_rhoS_over_pian_phi_table

    sin_phi0 = sin(phi0)
    cos_phi0 = cos(phi0)
    z_minus_z0 = z_array2d - z0
    er_rhoS_rho0_cos_phi_minus_phi0 = 2.0*rhoS_table*rho0*(cos_phi_array2d*cos_phi0 + sin_phi_array2d*sin_phi0)

    integrand_denominator = np.sqrt(z_minus_z0**2 + rhoS_sq_table + rho0**2 - er_rhoS_rho0_cos_phi_minus_phi0)
    integrand_numerator = -z_minus_z0*pian_rhoS_sq_over_pian_z_table + 2.0*rhoS_sq_table - er_rhoS_rho0_cos_phi_minus_phi0 - 2.0*rho0*pian_rhoS_over_pian_phi_table*(sin_phi_array2d*cos_phi0 - cos_phi_array2d*sin_phi0)

    eps = 1.0e-12
    integrand = np.divide(integrand_numerator, integrand_denominator, out=np.zeros_like(integrand_numerator), where=(integrand_denominator > eps))
    integral = np.einsum("ij,i,j->", integrand, coulomb_weights, coulomb_weights)

    coulomb_potential_energy = coulomb_potential_energy_prefix * integral * geometry.semi_axis_z_fm * np.pi

    return coulomb_potential_energy

## potential value tables precompute
def potential_tables_precompute(nucleus_pars: NucleusParameters, potential_pars: PotentialParameters, n_max, geometry_central: EllipsoidTriaxialDeformationGeometry, geometry_spin_orbit: EllipsoidTriaxialDeformationGeometry, geometry_coulomb: EllipsoidTriaxialDeformationGeometry | None, GHnodes: GaussHermiteQuadratureNodes, GLnodes: GaussLegendreQuadratureNodes | None, HOmetadata: HarmonicOscillatorMetadata, particle: ParticleKind, basis_truncation_mode: int) -> PrecomputedTables:
    nodes_count = GHnodes.nodes_count
    nodes = GHnodes.nodes
    weights = GHnodes.weights

    ## h(nn_max+1) may be used in recursion of computation of spin orbit
    nn_max = HOmetadata.nn_max_calc(n_max, basis_truncation_mode)
    hermite_table = hermite_table_precompute(nn_max + 1, GHnodes)    
    coeff_table = np.einsum("i,j,k->ijk", weights, weights, weights)

    Xx = nodes / HOmetadata.beta_x
    Yy = nodes / HOmetadata.beta_y
    Zz = nodes / HOmetadata.beta_z

    potential_table = np.zeros((nodes_count, nodes_count, nodes_count))
    spin_orbit_table = np.zeros((nodes_count, nodes_count, nodes_count))
    coulomb_table = None
    if particle == "proton":
        v0 = potential_pars.v0P
        av = potential_pars.avP
        kappa = potential_pars.capasoP
        aso = potential_pars.asoP
    elif particle == "neutron":
        v0 = potential_pars.v0N
        av = potential_pars.avN
        kappa = potential_pars.capasoN
        aso = potential_pars.asoN
    else:
        raise ValueError(f"unknown particle: {particle}")

    for i, x in enumerate(Xx):
        for j, y in enumerate(Yy):
            for k, z in enumerate(Zz):
                potential_table[i, j, k] = ws_potential_central_calc(x, y, z, v0, av, geometry_central)
                spin_orbit_table[i, j, k] = sr_of_spin_orbit_calc(x, y, z, kappa, aso, geometry_spin_orbit)

    if particle == "proton":
        coulomb_table = np.zeros((nodes_count, nodes_count, nodes_count))
        coulomb_potential_energy_prefix = E_SQUARED_OVER_4PI_EPSILON_0_MEV_FM * (nucleus_pars.proton_number - 1) / (4.0 * geometry_coulomb.volume_calc())
        coulomb_weights, z_nodes, phi_nodes = coulomb_nodes_precompute(geometry_coulomb, GLnodes)
        coulomb_quadrature_precompute_data = coulomb_quadrature_data_precompute(geometry_coulomb, z_nodes, phi_nodes)
        for i, x in enumerate(Xx):
            for j, y in enumerate(Yy):
                for k, z in enumerate(Zz):
                    coulomb_table[i, j, k] = coulomb_potential_calc(x, y, z, geometry_coulomb, coulomb_potential_energy_prefix, coulomb_weights, coulomb_quadrature_precompute_data)

    precomputed_tables = PrecomputedTables(hermite_table, coeff_table, potential_table, spin_orbit_table, coulomb_table)

    return precomputed_tables


## za xiang
def gauss_legendre_quadrature_nodes_generate(n_points) -> GaussLegendreQuadratureNodes:
    nodes, weights = np.polynomial.legendre.leggauss(n_points)
    return GaussLegendreQuadratureNodes(nodes_count=n_points, nodes=nodes, weights=weights)

def gauss_hermite_quadrature_nodes_generate(n_points) -> GaussHermiteQuadratureNodes:
    nodes, weights = np.polynomial.hermite.hermgauss(n_points)
    return GaussHermiteQuadratureNodes(nodes_count=n_points, nodes=nodes, weights=weights)

def hermite_table_precompute(n_max: int, GHnodes: GaussHermiteQuadratureNodes):
    hermite_table = np.zeros((n_max + 1, GHnodes.nodes_count))
    for i in range(n_max + 1):
        hermite_table[i, :] = hermite_normalized(i, GHnodes.nodes)

    return hermite_table

def hermite_normalized(n: int, nodes: np.ndarray):
    H_n = eval_hermite(n, nodes)
    norm = np.sqrt(2.0**n * factorial(n) * np.sqrt(np.pi))
    return H_n / norm
