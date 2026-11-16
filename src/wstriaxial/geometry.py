from dataclasses import dataclass, asdict
from math import cos, sqrt
import numpy as np

from .utils import floats_close


## 
@dataclass(slots=True)
class EllipsoidTriaxialDeformationGeometry:
    radius_scale_fm  : float
    beta             : float
    gamma            : float
    semi_axis_x_fm   : float
    semi_axis_y_fm   : float
    semi_axis_z_fm   : float

    def __init__(self, radius_scale_fm: float, shape_factors: EllipsoidTriaxialDeformationShapeFactors):
        self.radius_scale_fm = radius_scale_fm
        self.beta            = shape_factors.beta
        self.gamma           = shape_factors.gamma
        self.semi_axis_x_fm, self.semi_axis_y_fm, self.semi_axis_z_fm = ellipsoid_semi_axes_calc(
            radius_scale_fm, shape_factors.fa, shape_factors.fb, shape_factors.fc, shape_factors.chi)

    def lr_calc(self, x, y, z):
        return ellipsoid_lr_calc(x, y, z, self.semi_axis_x_fm, self.semi_axis_y_fm, self.semi_axis_z_fm)

    def volume_calc(self):
        return 4.0 * np.pi / 3.0 * self.semi_axis_x_fm * self.semi_axis_y_fm * self.semi_axis_z_fm

    def todict(self):
        return asdict(self)


@dataclass(slots=True)
class EllipsoidTriaxialDeformationShapeFactors:
    beta : float
    gamma: float
    fa   : float
    fb   : float
    fc   : float
    chi  : float

    def __init__(self, beta: float, gamma: float):
        self.beta  = beta
        self.gamma = gamma
        self.fa, self.fb, self.fc, self.chi = ellipsoid_shape_factors_calc(beta, gamma)


def ellipsoid_shape_factors_calc(beta: float, gamma: float):
    fa = 1.0 + beta * sqrt(5.0/(4.0*np.pi)) * cos(gamma - 2.0*np.pi/3.0)
    fb = 1.0 + beta * sqrt(5.0/(4.0*np.pi)) * cos(gamma - 4.0*np.pi/3.0)
    fc = 1.0 + beta * sqrt(5.0/(4.0*np.pi)) * cos(gamma)

    chi = (fa * fb * fc) ** (1.0/3.0)

    return fa, fb, fc, chi

def ellipsoid_semi_axes_calc(r0, fa, fb, fc, chi):
    semi_axis_x = r0 * fa / chi
    semi_axis_y = r0 * fb / chi
    semi_axis_z = r0 * fc / chi

    return semi_axis_x, semi_axis_y, semi_axis_z


def ellipsoid_lr_calc(x, y, z, semi_axis_x, semi_axis_y, semi_axis_z) -> float | np.ndarray:
    """Scalar -> float; broadcast-compatible arrays -> float64 ndarray.

    Retain the existing v <= 1e-12 convention at/near the origin.
    
    examples:
    x  (Nx, None, None),
    y  (None, Ny, None),
    z  (None, None, Nz),
    w  (Nx, Ny, Nz),
    v  (Nx, Ny, Nz),
    lr (Nx, Ny, Nz),
    """
    x, y, z = (np.asarray(q, dtype=np.float64) for q in (x, y, z))
    a, b, c = semi_axis_x, semi_axis_y, semi_axis_z
    w = np.sqrt((x/a)**2 + (y/b)**2 + (z/c)**2)
    v = np.sqrt(x*x/a**4 + y*y/b**4 + z*z/c**4)
    lr = np.zeros_like(w)
    np.divide(w*(w-1.0), v, out=lr, where=v > 1e-12)

    if np.ndim(lr) == 0:
        return float(lr)
    else:
        return lr
