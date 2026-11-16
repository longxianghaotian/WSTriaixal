from dataclasses import dataclass
import numpy as np
from scipy.special import eval_hermite, expit, factorial
from scipy.integrate import fixed_quad

from .config import CoulombEllipsoid1DConfig
from .geometry import EllipsoidTriaxialDeformationGeometry
from .physics import ParticleKind, E_SQUARED_OVER_4PI_EPSILON_0_MEV_FM
from .parameters import PotentialParameters, NucleusParameters
from .basis import HarmonicOscillatorMetadata

@dataclass(slots=True)
class GaussHermiteQuadratureNodes:
    nodes_count: int
    nodes: np.ndarray
    weights: np.ndarray

class QuadratureTables:
    hermite_table: np.ndarray
    coeff_table: np.ndarray

    def __init__(self, hermite_table, coeff_table):
        self.hermite_table = hermite_table
        self.coeff_table = coeff_table

class PotentialTables:
    potential_table: np.ndarray
    spin_orbit_table: np.ndarray
    coulomb_table: np.ndarray | None

    def __init__(self, potential_table, spin_orbit_table, coulomb_table):
        self.potential_table  = potential_table
        self.spin_orbit_table = spin_orbit_table
        self.coulomb_table    = coulomb_table

## Vcentral, Sr
def woods_saxon_profile_calc(x, y, z, strength, diffuseness, geometry: EllipsoidTriaxialDeformationGeometry):
    lr = geometry.lr_calc(x, y, z)
    value = strength * expit(-np.asarray(lr) / diffuseness)

    if np.ndim(value) == 0:
        return float(value)
    else:
        return value

def local_potential_calc(x_axis, y_axis, z_axis, geometry_central, geometry_spin_orbit, v0, av, kappa, aso):
    x = np.asarray(x_axis, dtype=np.float64)[:, None, None]
    y = np.asarray(y_axis, dtype=np.float64)[None, :, None]
    z = np.asarray(z_axis, dtype=np.float64)[None, None, :]
    central = woods_saxon_profile_calc(x, y, z, v0, av, geometry_central)
    spin_orbit = woods_saxon_profile_calc(x, y, z, kappa, aso, geometry_spin_orbit)

    return np.ascontiguousarray(central), np.ascontiguousarray(spin_orbit)

## coulomb ellipsoid 1D quadrature
def _geometry_scale(geometry: EllipsoidTriaxialDeformationGeometry):
    axes = np.asarray([geometry.semi_axis_x_fm, geometry.semi_axis_y_fm,
                       geometry.semi_axis_z_fm], dtype=np.float64)
    if np.any(~np.isfinite(axes)) or np.any(axes <= 0):
        raise ValueError("ellipsoid semi-axes must be finite and positive")
    radius = float(axes.max())
    d = (axes/radius)**2
    if np.any(d == 0):
        raise ValueError("axis ratio underflows float64")
    return radius, d

def _exterior_lambda(q2, d, options: CoulombEllipsoid1DConfig, *, stats=None):
    result = np.zeros(len(q2), dtype=np.float64)
    indices = np.flatnonzero(np.sum(q2 / d, axis=1) > 1.0)
    if stats is not None:
        stats.update(exterior_points=len(indices), evaluations=0, newton_steps=0, bisection_steps=0, max_updates=0)
    if not len(indices):
        return result

    q = q2[indices]
    r2 = np.sum(q, axis=1)
    lo = np.maximum(0.0, np.nextafter(r2 - d.max(), -np.inf))
    hi = np.nextafter(np.maximum(0.0, r2 - d.min()), np.inf)
    lo = np.where(np.sum(q / (d + lo[:, None]), axis=1) < 1.0, 0.0, lo)
    hi = np.where(np.sum(q / (d + hi[:, None]), axis=1) > 1.0, r2, hi)
    x = lo + (hi - lo) / 2
    previous_step = hi - lo
    eps = np.finfo(float).eps

    # Initial evaluation plus at most root_maxiter updates.
    for iteration in range(options.root_maxiter + 1):
        denominator = d + x[:, None]
        terms = q / denominator
        total = np.sum(terms, axis=1)
        f = total - 1.0
        derivative = -np.sum(terms / denominator, axis=1)
        lo = np.where(f > 0.0, x, lo)
        hi = np.where(f <= 0.0, x, hi)

        midpoint = lo + (hi - lo) / 2
        mid_tol = options.root_atol + options.root_rtol * np.abs(midpoint)
        bracket_done = hi - lo <= 2 * mid_tol

        # |F'| decreases with u, so |F'(hi)| is its minimum on [lo,hi].
        # The mean-value theorem bounds the root error by |F(x)|/|F'(hi)|.
        den_hi = d + hi[:, None]
        min_slope = np.sum((q / den_hi) / den_hi, axis=1)
        root_tol = options.root_atol + options.root_rtol * np.abs(x)
        # Floating-point cushion, not a formal interval-arithmetic certificate.
        residual = np.abs(f) + 8 * eps * (1.0 + np.abs(total))
        residual_done = (np.isfinite(min_slope) & (min_slope > 0.0) & (residual <= min_slope * root_tol))
        done = bracket_done | residual_done
        result[indices[done]] = np.where(bracket_done, midpoint, x)[done]
        if stats is not None:
            stats["evaluations"] += len(indices)
            stats["max_updates"] = iteration
        if np.all(done):
            return result
        if iteration == options.root_maxiter:
            break

        # Remove converged points: no further Newton or derivative work for them.
        keep = ~done
        indices, q = indices[keep], q[keep]
        lo, hi, x = lo[keep], hi[keep], x[keep]
        f, derivative = f[keep], derivative[keep]
        midpoint, previous_step = midpoint[keep], previous_step[keep]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = -f / derivative
            candidate = x + step
        accept = (np.isfinite(candidate) & np.isfinite(derivative) & (derivative < 0.0) & (candidate > lo) & (candidate < hi) & (candidate != x) & (np.abs(step) <= 0.5 * previous_step))
        next_x = np.where(accept, candidate, midpoint)
        previous_step = np.abs(next_x - x)
        x = next_x
        if stats is not None:
            stats["newton_steps"] += int(accept.sum())
            stats["bisection_steps"] += int((~accept).sum())

    raise RuntimeError(f"ellipsoid root did not converge for {(~done).sum()} points")

def _finite_interval_kernel(t, q2, d, u):
    t2 = np.atleast_1d(t)**2
    length = 1.0+u
    ratios = (d+u[:, None])/length[:, None]
    # Positive interpolation avoids cancellation at t=1 for small semi-axes.
    denom = (1.0-t2)[None, None, :] + ratios[:, :, None]*t2
    numerator = 1.0-np.sum((q2/length[:, None])[:, :, None]*t2/denom, axis=1)
    return 2.0/np.sqrt(length[:, None])*numerator/np.sqrt(np.prod(denom, axis=1))


def _integrate_at_order(q2, d, u, prefix, order):
    integral, _ = fixed_quad(_finite_interval_kernel, 0.0, 1.0, args=(q2, d, u), n=order)
    values = prefix * integral
    if not np.isfinite(values).all():
        raise FloatingPointError("non-finite Coulomb integral")
    return values

def _integrate_chunk(points, radius, d, effective_charge, options: CoulombEllipsoid1DConfig):
    with np.errstate(over="ignore"):
        q2 = (points/radius)**2
    if not np.isfinite(q2).all() or not np.isfinite(q2.sum(axis=1)).all():
        raise ValueError("normalized coordinates exceed float64 range")
    # Compute roots once; all quadrature orders reuse them.
    u = _exterior_lambda(q2, d, options)
    prefix = 0.75*E_SQUARED_OVER_4PI_EPSILON_0_MEV_FM*effective_charge/radius

    order = options.initial_order
    previous = _integrate_at_order(q2, d, u, prefix, order)
    while order < options.max_order:
        order = min(2*order, options.max_order)
        current = _integrate_at_order(q2, d, u, prefix, order)
        difference = np.abs(current-previous)
        tolerance = np.maximum(options.atol_mev, options.rtol*np.abs(current))
        if np.all(difference <= tolerance):
            return current
        previous = current
    failed = difference > tolerance
    raise RuntimeError(
        f"Coulomb quadrature did not converge at order {order}: "
        f"{failed.sum()} points; max order difference {difference.max():.3e} MeV"
    )

def coulomb_ellipsoid_potential_calc(x, y, z, geometry, effective_charge, *, options: CoulombEllipsoid1DConfig):
    radius, d = _geometry_scale(geometry)
    charge = float(effective_charge)
    if not np.isfinite(charge) or charge < 0:
        raise ValueError("effective_charge must be finite and nonnegative")
    coordinates = [np.asarray(v, dtype=np.float64) for v in (x, y, z)]
    if any(not np.isfinite(v).all() for v in coordinates):
        raise ValueError("coordinates must be finite")
    x, y, z = np.broadcast_arrays(*coordinates)
    result = np.empty(x.shape, dtype=np.float64, order="C")
    if charge == 0:
        result.fill(0.0)
    else:
        flat = result.reshape(-1)
        for start in range(0, flat.size, options.batch_size):
            stop = min(start+options.batch_size, flat.size)
            points = np.column_stack((x.flat[start:stop], y.flat[start:stop], z.flat[start:stop]))
            flat[start:stop] = _integrate_chunk(points, radius, d, charge, options)

    if np.ndim(result) == 0:
        return float(result)
    else:
        return result

def quadrature_tables_precompute(GHnodes: GaussHermiteQuadratureNodes, nn_max: int) -> QuadratureTables:
    ## h(nn_max+1) may be used in recursion of computation of spin orbit
    hermite_table = hermite_table_precompute(nn_max + 1, GHnodes)
    coeff_table = np.einsum("i,j,k->ijk", GHnodes.weights, GHnodes.weights, GHnodes.weights)
    return QuadratureTables(hermite_table, coeff_table)

## potential value tables precompute
def potential_tables_precompute(nucleus_pars: NucleusParameters, potential_pars: PotentialParameters,  geometry_central: EllipsoidTriaxialDeformationGeometry, geometry_spin_orbit: EllipsoidTriaxialDeformationGeometry, geometry_coulomb: EllipsoidTriaxialDeformationGeometry | None, GHnodes: GaussHermiteQuadratureNodes, HOmetadata: HarmonicOscillatorMetadata, particle: ParticleKind, coulomb_options: CoulombEllipsoid1DConfig) -> PotentialTables:
    nodes = GHnodes.nodes

    Xx = nodes / HOmetadata.beta_x
    Yy = nodes / HOmetadata.beta_y
    Zz = nodes / HOmetadata.beta_z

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

    central_table, spin_orbit_table = local_potential_calc(Xx, Yy, Zz, geometry_central, geometry_spin_orbit, v0, av, kappa, aso)

    if particle == "proton":
        effective_charge = nucleus_pars.proton_number - 1
        coulomb_table = coulomb_ellipsoid_potential_calc(Xx[:, None, None], Yy[None, :, None], Zz[None, None, :], geometry_coulomb, effective_charge, options=coulomb_options)
        
    potential_tables = PotentialTables(central_table, spin_orbit_table, coulomb_table)

    return potential_tables


## za xiang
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
