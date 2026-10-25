#import os
import json
import numpy as np

from .parameters import NucleusParameters
from .config import WoodsSaxonTriaxialInput
from .geometry import EllipsoidTriaxialDeformationGeometry
from .basis import HarmonicOscillatorMetadata, HarmonicOscillatorBasisSet
from .postprocess import HamiltonianResult

def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.integer):
        return int(obj)

    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def energy_levels_data_opt_process(neutron_result: HamiltonianResult, proton_result: HamiltonianResult):
    data_result = {}
    data_result["neutron"] = [{"index": idx, "energy": energy_level.energy, "parity": energy_level.parity, "erqk": energy_level.erqk, "block_index": energy_level.block_index} for idx, energy_level in enumerate(neutron_result.single_particle_level)]
    data_result["proton"] = [{"index": idx, "energy": energy_level.energy, "parity": energy_level.parity, "erqk": energy_level.erqk, "block_index": energy_level.block_index} for idx, energy_level in enumerate(proton_result.single_particle_level)]

    return data_result

def energy_levels_data_with_wavefunction_opt_process(neutron_result: HamiltonianResult, proton_result: HamiltonianResult):
    data_result = {}
    data_result["neutron"] = [{"index": idx, "energy": energy_level.energy, "parity": energy_level.parity, "erqk": energy_level.erqk, "block_index": energy_level.block_index, "wavefunction_coefficients": neutron_result.positive_result[energy_level.block_index].eigenvector if (energy_level.parity == 1) else neutron_result.negative_result[energy_level.block_index].eigenvector} for idx, energy_level in enumerate(neutron_result.single_particle_level)]
    data_result["proton"] = [{"index": idx, "energy": energy_level.energy, "parity": energy_level.parity, "erqk": energy_level.erqk, "block_index": energy_level.block_index, "wavefunction_coefficients": proton_result.positive_result[energy_level.block_index].eigenvector if (energy_level.parity == 1) else proton_result.negative_result[energy_level.block_index].eigenvector} for idx, energy_level in enumerate(proton_result.single_particle_level)]

    return data_result

def wstriaxial_output_build(wstriaxial_input: WoodsSaxonTriaxialInput, nucleus_data: NucleusParameters, neutron_central_geometry: EllipsoidTriaxialDeformationGeometry, neutron_SO_geometry: EllipsoidTriaxialDeformationGeometry, proton_central_geometry: EllipsoidTriaxialDeformationGeometry, proton_SO_geometry: EllipsoidTriaxialDeformationGeometry, proton_coulomb_geometry: EllipsoidTriaxialDeformationGeometry, neutron_harmonic_oscillator_metadata: HarmonicOscillatorMetadata, proton_harmonic_oscillator_metadata: HarmonicOscillatorMetadata, neutron_basis_set: HarmonicOscillatorBasisSet, proton_basis_set: HarmonicOscillatorBasisSet, neutron_result: HamiltonianResult, proton_result: HamiltonianResult):
    data_opt = {}
    output_config = wstriaxial_input.output_config

    if output_config.include_nucleus_data:
        data_opt["nuclide"] = nucleus_data.todict()

    if output_config.include_deformation_data:
        data_opt["deformation"] = wstriaxial_input.deformation.todict()

    if output_config.include_potential_data:
        data_opt["potential"] = wstriaxial_input.potential_parameters.todict()

    if output_config.include_geometry_data:
        data_opt["geometry"] = {
            "neutron_central"   : neutron_central_geometry.todict(),
            "neutron_spin_orbit": neutron_SO_geometry.todict(),
            "proton_central"    : proton_central_geometry.todict(),
            "proton_spin_orbit" : proton_SO_geometry.todict(),
            "proton_coulomb"    : proton_coulomb_geometry.todict()
        }

    if output_config.include_integration_data:
        data_opt["integration"] = wstriaxial_input.integration_config.todict()

    if output_config.include_energy_truncation_data:
        data_opt["energy_truncation"] = wstriaxial_input.energy_truncation_config.todict()

    if output_config.include_basis_data:
        data_opt["basis_data"] = {
            "neutron" : neutron_harmonic_oscillator_metadata.todict(),
            "proton"  : proton_harmonic_oscillator_metadata.todict()
        }

    if output_config.include_basis_set:
        data_opt["basis_set"] = {
             "neutron" : neutron_basis_set.todict(),
             "proton"  : proton_basis_set.todict()
    }

    if output_config.include_eigenvector:
        data_opt["energy_levels"] = energy_levels_data_with_wavefunction_opt_process(neutron_result, proton_result)
    else:
        data_opt["energy_levels"] = energy_levels_data_opt_process(neutron_result, proton_result)

    return data_opt

def wstriaxial_json_output(data_opt, opt_path):
    with open(opt_path, "w", encoding="utf8") as file:
        json.dump(data_opt, file, indent=4, default=json_default)

