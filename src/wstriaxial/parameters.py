from dataclasses import dataclass, asdict

from .physics import spin_orbit_length_squared_fm2, ELEMENT_NAMES


@dataclass(slots=True)
class NucleusParameters:
    proton_number   : int
    neutron_number  : int
    mass_number     : int

    def __init__(self, proton_number, neutron_number):
        self.proton_number   = proton_number
        self.neutron_number  = neutron_number
        self.mass_number     = proton_number + neutron_number

    def todict(self):
        result = {
            "name"  : f"{ELEMENT_NAMES[self.proton_number]}{self.mass_number}",
            "z"     : self.proton_number,
            "n"     : self.neutron_number,
            "a"     : self.mass_number
        }
        return result

@dataclass(slots=True)
class PotentialParameters:
    ## potential parameters for wstriaxial (13 parameters)
    v0N      : float
    avN      : float
    rvN      : float
    capasoN  : float
    asoN     : float
    rsoN     : float
    v0P      : float
    avP      : float
    rvP      : float
    capasoP  : float
    asoP     : float
    rsoP     : float
    rchP     : float

    def todict(self):
        return asdict(self)


@dataclass(slots=True)
class PotentialParametersWSBeta:
    ## potential parameters for old version WSBeta (9 parameters)
    lambda_proton: float
    lambda_neutron: float
    r0_spin_orbit_proton_fm: float
    r0_spin_orbit_neutron_fm: float
    r0_central_proton_fm: float
    r0_central_neutron_fm: float
    kappa: float
    v0_base_mev: float
    diffuseness_fm: float


def convert_old_potential_parameters(
    proton_number: int,
    neutron_number: int,
    old_parameters: PotentialParametersWSBeta,
) -> PotentialParameters:
    ## 
    if not isinstance(old_parameters, PotentialParametersWSBeta):
        raise TypeError("old_parameters must be PotentialParameterWSBeta.")
    if proton_number <= 0 or neutron_number <= 0:
        raise ValueError("proton_number and neutron_number must be positive.")
    
    mass_number = proton_number + neutron_number
    a_one_third = mass_number ** (1.0 / 3.0)
    asymmetry = (neutron_number - proton_number) / mass_number
    v0_proton = old_parameters.v0_base_mev * (1.0 + old_parameters.kappa * asymmetry)
    v0_neutron = old_parameters.v0_base_mev * (1.0 - old_parameters.kappa * asymmetry)

    
    rv_proton = old_parameters.r0_central_proton_fm * a_one_third
    rv_neutron = old_parameters.r0_central_neutron_fm * a_one_third
    rso_proton = old_parameters.r0_spin_orbit_proton_fm * a_one_third
    rso_neutron = old_parameters.r0_spin_orbit_neutron_fm * a_one_third
    av = old_parameters.diffuseness_fm
    return PotentialParameters(
        v0N=-v0_neutron,
        avN=av,
        rvN=rv_neutron,
        capasoN=old_parameters.lambda_neutron * v0_neutron * spin_orbit_length_squared_fm2("neutron"),
        asoN=av,
        rsoN=rso_neutron,
        v0P=-v0_proton,
        avP=av,
        rvP=rv_proton,
        capasoP=old_parameters.lambda_proton * v0_proton * spin_orbit_length_squared_fm2("proton"),
        asoP=av,
        rsoP=rso_proton,
        rchP=rv_proton,
    )

## preset potential parameters, from ref1987.table1
POTENTIAL_PARAMETERS_PRESET_WSBETA = {
    "blomqvist_wahlborn": PotentialParametersWSBeta(
        lambda_proton=32.0,
        lambda_neutron=32.0,
        r0_spin_orbit_proton_fm=1.270,
        r0_spin_orbit_neutron_fm=1.270,
        r0_central_proton_fm=1.270,
        r0_central_neutron_fm=1.270,
        kappa=0.67,
        v0_base_mev=51.0,
        diffuseness_fm=0.67
    ),
    "rost": PotentialParametersWSBeta(
        lambda_proton=17.8,
        lambda_neutron=31.5,
        r0_spin_orbit_proton_fm=0.932,
        r0_spin_orbit_neutron_fm=1.280,
        r0_central_proton_fm=1.275,
        r0_central_neutron_fm=1.347,
        kappa=0.86,
        v0_base_mev=49.6,
        diffuseness_fm=0.70
    ),
    "chepurnov": PotentialParametersWSBeta(
        lambda_proton=None,
        lambda_neutron=None,
        r0_spin_orbit_proton_fm=1.240,
        r0_spin_orbit_neutron_fm=1.240,
        r0_central_proton_fm=1.240,
        r0_central_neutron_fm=1.240,
        kappa=0.63,
        v0_base_mev=53.3,
        diffuseness_fm=0.63
    ),
    "optimal": PotentialParametersWSBeta(
        lambda_proton=None,
        lambda_neutron=None,
        r0_spin_orbit_proton_fm=None,
        r0_spin_orbit_neutron_fm=None,
        r0_central_proton_fm=1.275,
        r0_central_neutron_fm=1.347,
        kappa=0.86,
        v0_base_mev=49.6,
        diffuseness_fm=0.70
    ),
    "universal": PotentialParametersWSBeta(
        lambda_proton=36.0,
        lambda_neutron=35.0,
        r0_spin_orbit_proton_fm=1.200,
        r0_spin_orbit_neutron_fm=1.310,
        r0_central_proton_fm=1.275,
        r0_central_neutron_fm=1.347,
        kappa=0.86,
        v0_base_mev=49.6,
        diffuseness_fm=0.70
    )
}

