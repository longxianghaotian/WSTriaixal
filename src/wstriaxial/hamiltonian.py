from dataclasses import dataclass
import numpy as np

from .basis import HarmonicOscillatorBasisState, HarmonicOscillatorMetadata, HarmonicOscillatorBasisSet
from .physics import ParticleKind, rest_energy_mev, HBAR_C_MEV_FM

KINDS = {0: 0, 3: 1, 5: 2, 6: 3}

SHIFTS = {
    1: ((1, -1, 2, 1, -1), (2, 1, 1, -1, -1), (1, 1, 2, -1, 1), (2, -1, 1, 1, 1)),
    2: ((2, -1, 0, 1, -1), (0, 1, 2, -1, 1), (2, 1, 0, -1, -1), (0, -1, 2, 1, 1)),
    3: ((0, -1, 1, 1, -1), (1, 1, 0, -1, -1), (0, 1, 1, -1, 1), (1, -1, 0, 1, 1)),
}


@dataclass
class StateArrays:
    """
    D = len(states)

    n           (D, 3, )    int32
    ersigma     (D, )       int8
    parity_flag (D, )       uint8
    """
    n: np.ndarray
    ersigma: np.ndarray
    parity_flag: np.ndarray


@dataclass
class FieldPlan:
    """
    U = len(keys_unique)
    R = len(keys_raw)

    keys        (U, 3)
    inverse     (R,)
    destination (R,)
    coefficient (R,)
    component   (R,)
    """
    keys: np.ndarray
    inverse: np.ndarray
    destination: np.ndarray
    coefficient: np.ndarray
    component: np.ndarray


@dataclass
class AssemblyPlan:
    states: list[StateArrays]
    offsets: np.ndarray
    radix: int
    fields: tuple[FieldPlan, FieldPlan]
    upper_only: bool


def state_arrays_get(states: list[HarmonicOscillatorBasisState]) -> StateArrays:
    raw = np.asarray([(state.nx, state.ny, state.nz, state.ersigma) for state in states], dtype=np.int64).reshape(-1, 4)
    _state_array_validate(raw)
    n = np.ascontiguousarray(raw[:, :3], dtype=np.int32)
    ersigma = raw[:, 3].astype(np.int8)
    parity_flag = ((n & 1) @ np.array([4, 2, 1], dtype=np.int32)).astype(np.uint8)

    return StateArrays(n, ersigma, parity_flag)

def pair_tiles_gen(states: StateArrays, tile=64, upper_only=True):
    if tile < 1:
        raise ValueError("tile must be positive")
    labels = states.parity_flag + 8 * (states.ersigma == 1)
    groups = [(int(label), np.flatnonzero(labels == label)) for label in np.unique(labels)]

    for ga, (la, ia) in enumerate(groups):
        for gb in range(ga, len(groups)):
            lb, ib = groups[gb]
            kind_flag = (la & 7) ^ (lb & 7)

            if kind_flag not in (0, 3, 5, 6):
                continue
            if ((la & 8) == (lb & 8)) != (kind_flag in (0, 6)):
                continue
            kind = KINDS[kind_flag]

            for ra in range(0, len(ia), tile):
                first_column = ra if (ga == gb) else 0
                for cb in range(first_column, len(ib), tile):
                    row, col = np.broadcast_arrays(ia[ra:ra+tile, None], ib[None, cb:cb+tile])
                    if ga == gb:
                        keep = (row <= col)
                        i, j = row[keep], col[keep]
                    else:
                        i = np.minimum(row, col).ravel()
                        j = np.maximum(row, col).ravel()
                    if not upper_only:
                        off = (i != j)
                        i, j = np.concatenate((i, j[off])), np.concatenate((j, i[off]))
                    if i.size:
                        yield kind, i, j

def scalar_keys(a, b, radix):
    lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
    if np.any(lo < 0) or np.any(hi >= radix) or np.any((a + b) & 1):
        raise ValueError("invalid scalar request")
    keys = lo * radix + hi
    ## (-1)**((nyp-ny)/2)
    phase = 1 - 2 * (((a[:, 1] - b[:, 1]) // 2) & 1)
    return keys, phase


def request_chunks_gen(states: StateArrays, offset, radix, tile=64, upper_only=True):
    d = len(states.n)
    for kind, i, j in pair_tiles_gen(states, tile, upper_only):
        na, nb = states.n[i], states.n[j]
        if kind == 0:
            keys, phase = scalar_keys(na, nb, radix)
            yield 0, keys, offset + i*d + j, phase.astype(float), np.zeros(len(i), dtype=np.int8)
            continue

        spin = np.full(len(i), 2.0)
        if kind == 2:
            spin *= states.ersigma[i]
        elif kind == 3:
            spin *= states.ersigma[j]
        for ba, bs, ka, ks, sign in SHIFTS[kind]:
            valid = (na[:, ba] + bs >= 0) & (nb[:, ka] + ks >= 0)
            aa, bb = na[valid], nb[valid]
            ladder = sign * np.sqrt((aa[:, ba].astype(float) + (bs == 1)) * (bb[:, ka].astype(float) + (ks == 1)))
            aa[:, ba] += bs
            bb[:, ka] += ks
            keys, phase = scalar_keys(aa, bb, radix)
            yield 1, keys, offset + i[valid]*d + j[valid], ladder*phase*spin[valid], np.full(len(keys), kind, dtype=np.int8)


def build_plan(blocks, pair_tile=64, upper_only=True):
    if pair_tile < 1:
        raise ValueError("pair tile must be positive")
    states = [state_arrays_get(block) for block in blocks]
    sizes = [len(state.n)**2 for state in states]
    offsets = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
    radix = max((int(state.n.max()) for state in states if state.n.size), default=0) + 2

    pending = [[], []]
    for state, offset in zip(states, offsets[:-1]):
        for field, *chunk in request_chunks_gen(state, offset, radix, pair_tile, upper_only):
            if len(chunk[0]) != 0:
                pending[field].append(chunk)

    fields = []
    for chunks in pending:
        if len(chunks) != 0:
            keys, dst, coef, kind = [np.concatenate(parts) for parts in zip(*chunks)]
            unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        else:
            unique = np.empty((0, 3), dtype=np.int64)
            inverse = np.empty(0, dtype=np.int64)
            dst = np.empty(0, dtype=np.int64)
            coef = np.empty(0, dtype=float)
            kind = np.empty(0, dtype=np.int8)
        fields.append(FieldPlan(unique, inverse, dst, coef, kind))
    return AssemblyPlan(states, offsets, radix, tuple(fields), upper_only)


def weighted_fields_calc(coeff, potential, spin_orbit, coulomb, particle: ParticleKind):
    if particle not in ("neutron", "proton"):
        raise ValueError(f"Unsupported particle kind: {particle}")
    if particle == "proton" and coulomb is None:
        raise ValueError("protons require a Coulomb table")
    wpc = np.array(potential, dtype=np.float64, order="C", copy=True)
    if particle == "proton":
        np.add(wpc, coulomb, out=wpc)
    np.multiply(wpc, coeff, out=wpc)

    wpso = np.empty_like(wpc)
    np.multiply(spin_orbit, coeff, out=wpso)

    return wpc, wpso


def pair_products(plan: AssemblyPlan, hermite, tile=256):
    if tile < 1:
        raise ValueError("product tile must be positive")
    if hermite.shape[0] < plan.radix:
        raise ValueError("Hermite table must cover maximum quantum number plus one")
    codes = np.unique(np.concatenate([field.keys.ravel() for field in plan.fields]))
    p = np.empty((len(codes), hermite.shape[1]), dtype=np.float64)
    for start in range(0, len(codes), tile):
        end = start + tile
        lo, hi = np.divmod(codes[start:end], plan.radix)
        np.multiply(hermite[lo], hermite[hi], out=p[start:end])
    ids = tuple(np.searchsorted(codes, field.keys) for field in plan.fields)
    return p, ids

## weighted must be C-contiguous
def contract_unique(weighted, products, ids, z_tile=8, y_tile=64, value_tile=512):
    if min(z_tile, y_tile, value_tile) < 1:
        raise ValueError("contraction tile sizes must be positive")
    output = np.empty(len(ids), dtype=np.float64)
    if len(ids) == 0:
        return output
    q = products.shape[1]
    if weighted.shape != (q, q, q) or not weighted.flags.c_contiguous:
        raise ValueError("expected C-contiguous weighted field with shape (Q,Q,Q)")
    order = np.lexsort((ids[:, 1], ids[:, 2]))
    ordered = ids[order]
    zs, zstarts, zcounts = np.unique(ordered[:, 2], return_index=True, return_counts=True)
    # C-contiguous W(i,j,k) -> view W((i,j),k); transpose is a view too.
    w_matrix = weighted.reshape(q*q, q)
    for z0 in range(0, len(zs), z_tile):
        z1 = min(z0 + z_tile, len(zs))
        r = (products[zs[z0:z1]] @ w_matrix.T).reshape(z1-z0, q, q)
        for zr in range(z0, z1):
            start = int(zstarts[zr])
            stop = start + int(zcounts[zr])
            local = ordered[start:stop]
            ys, ystarts = np.unique(local[:, 1], return_index=True)
            for y0 in range(0, len(ys), y_tile):
                y1 = min(y0 + y_tile, len(ys))
                t = products[ys[y0:y1]] @ r[zr-z0].T
                a = int(ystarts[y0])
                b = int(ystarts[y1]) if y1 < len(ys) else len(local)
                for v0 in range(a, b, value_tile):
                    v1 = min(v0 + value_tile, b)
                    rows = local[v0:v1]
                    ty = np.searchsorted(ys[y0:y1], rows[:, 1])
                    values = np.einsum("bi,bi->b", products[rows[:, 0]], t[ty])
                    output[order[start+v0:start+v1]] = values
    return output


def prefactors(HOmetadata: HarmonicOscillatorMetadata, particle: ParticleKind):
    mass = rest_energy_mev(particle)
    hbar_omega = np.array([HOmetadata.hbar_omega_x, HOmetadata.hbar_omega_y, HOmetadata.hbar_omega_z])
    eta = np.sqrt(hbar_omega[[1, 2, 0]] * hbar_omega[[2, 0, 1]] / HOmetadata.hbar_omega0**2)
    cso = HOmetadata.hbar_omega0 * mass / (2 * HBAR_C_MEV_FM**2)
    return np.concatenate(([1.0], cso * eta))


def scatter_field(flat, field: FieldPlan, values, factors, tile=4096) -> None:
    if tile < 1:
        raise ValueError("scatter tile must be positive")
    for start in range(0, len(field.inverse), tile):
        part = slice(start, start + tile)
        contribution = values[field.inverse[part]] * field.coefficient[part]
        contribution *= factors[field.component[part]]
        np.add.at(flat, field.destination[part], contribution)


def add_kinetic(matrix, states: StateArrays, HOmetadata: HarmonicOscillatorMetadata, upper_only=True):
    n, ersigma = states.n, states.ersigma
    hbar_omega = np.array([HOmetadata.hbar_omega_x, HOmetadata.hbar_omega_y, HOmetadata.hbar_omega_z])
    d = len(n)
    diagonal = np.arange(d)
    matrix[diagonal, diagonal] += (2.0*n + 1.0) @ (hbar_omega/4)
    index = {(*map(int, row), int(spin)): i for i, (row, spin) in enumerate(zip(n, ersigma))}
    phase = (-1, 1, -1)
    for i, (row, spin) in enumerate(zip(n, ersigma)):
        for axis in range(3):
            neighbor = row.copy()
            neighbor[axis] += 2
            j = index.get((*map(int, neighbor), int(spin)))
            if j is None:
                continue
            m = float(row[axis])
            value = phase[axis] * hbar_omega[axis]/4 * np.sqrt((m+1)*(m+2))
            if upper_only:
                matrix[min(i, j), max(i, j)] += value
            else:
                matrix[i, j] += value
                matrix[j, i] += value


def evaluate_plan(plan: AssemblyPlan, products, ids, HOmetadata: HarmonicOscillatorMetadata, coeff, potential, spin_orbit, coulomb, particle, *, z_tile=8, y_tile=64, value_tile=512):
    flat = np.zeros(int(plan.offsets[-1]), dtype=np.float64)
    matrices = [flat[int(a):int(b)].reshape(len(s.n), len(s.n)) for s, a, b in zip(plan.states, plan.offsets[:-1], plan.offsets[1:])]
    if len(flat) == 0:
        return matrices

    factors = prefactors(HOmetadata, particle)
    weighted = weighted_fields_calc(coeff, potential, spin_orbit, coulomb, particle)
    for field, axis_ids, w in zip(plan.fields, ids, weighted):
        values = contract_unique(w, products, axis_ids, z_tile, y_tile, value_tile)
        scatter_field(flat, field, values, factors)
    for matrix, states in zip(matrices, plan.states):
        add_kinetic(matrix, states, HOmetadata, plan.upper_only)
        if plan.upper_only:
            for row in range(len(matrix)):
                matrix[row+1:, row] = matrix[row, row+1:]

    return matrices


def hamiltonian_matrix_blocks_build(basis_set: HarmonicOscillatorBasisSet, HOmetadata: HarmonicOscillatorMetadata, hermite_table, coeff_table, potential_table, spin_orbit_table, coulomb_table, particle: ParticleKind, pair_tile=64, z_tile=8, y_tile=64, value_tile=512):
    if particle not in ("neutron", "proton"):
        raise ValueError(f"Unsupported particle kind: {particle}")
    if min(pair_tile,z_tile, y_tile, value_tile) < 1:
            raise ValueError("tile sizes must be positive")

    blocks_states = [basis_set.positive_parity_states, basis_set.negative_parity_states]
    assembly_plan = build_plan(blocks_states, pair_tile)
    if assembly_plan.offsets[-1] == 0:
        return np.zeros((0, 0)), np.zeros((0, 0))
    products, ids = pair_products(assembly_plan, hermite_table)

    H_positive, H_negative = evaluate_plan(assembly_plan, products, ids, HOmetadata, coeff_table, potential_table, spin_orbit_table, coulomb_table, particle, z_tile=z_tile, y_tile=y_tile, value_tile=value_tile)

    return H_positive, H_negative


def states_validate(states: list[HarmonicOscillatorBasisState]) -> None:
    raw = np.asarray([(s.nx, s.ny, s.nz, s.ersigma) for s in states], dtype=np.int64).reshape(-1, 4)
    _state_array_validate(raw)


def _state_array_validate(raw) -> None:
    if np.any(raw[:, :3] < 0) or np.any(~np.isin(raw[:, 3], (-1, 1))):
        raise ValueError("nonnegative quantum numbers and spin +/-1 are required")
    if raw.size and np.max(raw[:, :3]) > np.iinfo(np.int32).max - 2:
        raise ValueError("quantum numbers exceed int32 representation")
    if len(np.unique(raw, axis=0)) != len(raw):
        raise ValueError("requires unique (nx, ny, nz, spin) states")
