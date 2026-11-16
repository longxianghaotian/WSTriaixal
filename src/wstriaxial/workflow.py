

from .parameters import PotentialParameters, NucleusParameters
from .config import TriaxialDeformation, BasisConfig, IntegrationConfig, EnergyTruncationConfig, OutputConfig, WoodsSaxonTriaxialInput
from .geometry import EllipsoidTriaxialDeformationShapeFactors, EllipsoidTriaxialDeformationGeometry
from .basis import harmonic_oscillator_metadata_calc, harmonic_oscillator_basis_generate
from .potentials import quadrature_tables_precompute, potential_tables_precompute, gauss_hermite_quadrature_nodes_generate
from .hamiltonian import hamiltonian_matrix_blocks_build
from .solver import hamiltonian_solve
from .postprocess import HamiltonianResult
from .io_module import wstriaxial_output_build, wstriaxial_json_output


def geometry_data_process(deformation: TriaxialDeformation, potential_parameters: PotentialParameters):
    shape_factors = EllipsoidTriaxialDeformationShapeFactors(deformation.beta, deformation.gamma)
    neutron_central_geometry = EllipsoidTriaxialDeformationGeometry(potential_parameters.rvN, shape_factors)
    neutron_SO_geometry = EllipsoidTriaxialDeformationGeometry(potential_parameters.rsoN, shape_factors)
    proton_central_geometry = EllipsoidTriaxialDeformationGeometry(potential_parameters.rvP, shape_factors)
    proton_SO_geometry = EllipsoidTriaxialDeformationGeometry(potential_parameters.rsoP, shape_factors)
    proton_coulomb_geometry = EllipsoidTriaxialDeformationGeometry(potential_parameters.rchP, shape_factors)

    return neutron_central_geometry, neutron_SO_geometry, proton_central_geometry, proton_SO_geometry, proton_coulomb_geometry

def basis_data_process(mass_number: int, potential_parameters: PotentialParameters, basis_config: BasisConfig, neutron_central_geometry: EllipsoidTriaxialDeformationGeometry, proton_central_geometry: EllipsoidTriaxialDeformationGeometry):
    neutron_harmonic_oscillator_metadata = harmonic_oscillator_metadata_calc(mass_number, potential_parameters.v0N, neutron_central_geometry, "neutron", basis_config.basis_frequency_calc_mode, basis_config.basis_frequency_calc_factor)
    proton_harmonic_oscillator_metadata = harmonic_oscillator_metadata_calc(mass_number, potential_parameters.v0P, proton_central_geometry, "proton", basis_config.basis_frequency_calc_mode, basis_config.basis_frequency_calc_factor)

    neutron_basis_set = harmonic_oscillator_basis_generate(basis_config.nmax_neutron, neutron_harmonic_oscillator_metadata, basis_config.basis_truncation_mode)
    proton_basis_set = harmonic_oscillator_basis_generate(basis_config.nmax_proton, proton_harmonic_oscillator_metadata, basis_config.basis_truncation_mode)

    return neutron_harmonic_oscillator_metadata, proton_harmonic_oscillator_metadata, neutron_basis_set, proton_basis_set

def wstriaxial_hamiltonian_solve(energy_truncation_config: EnergyTruncationConfig, output_config: OutputConfig, neutron_hamiltonian_positive, neutron_hamiltonian_negative, proton_hamiltonian_positive, proton_hamiltonian_negative):
    if energy_truncation_config.energy_mode == "all":
        neutron_result_positive = hamiltonian_solve(neutron_hamiltonian_positive, output_config.include_eigenvector, energy_truncation_config.energy_mode)
        neutron_result_negative = hamiltonian_solve(neutron_hamiltonian_negative, output_config.include_eigenvector, energy_truncation_config.energy_mode)
        proton_result_positive = hamiltonian_solve(proton_hamiltonian_positive, output_config.include_eigenvector, energy_truncation_config.energy_mode)
        proton_result_negative = hamiltonian_solve(proton_hamiltonian_negative, output_config.include_eigenvector, energy_truncation_config.energy_mode)
    elif energy_truncation_config.energy_mode == "interval":
        energy_low = energy_truncation_config.energy_low
        energy_high = energy_truncation_config.energy_high
        neutron_result_positive = hamiltonian_solve(neutron_hamiltonian_positive, output_config.include_eigenvector, energy_truncation_config.energy_mode, energy_low, energy_high)
        neutron_result_negative = hamiltonian_solve(neutron_hamiltonian_negative, output_config.include_eigenvector, energy_truncation_config.energy_mode, energy_low, energy_high)
        proton_result_positive = hamiltonian_solve(proton_hamiltonian_positive, output_config.include_eigenvector, energy_truncation_config.energy_mode, energy_low, energy_high)
        proton_result_negative = hamiltonian_solve(proton_hamiltonian_negative, output_config.include_eigenvector, energy_truncation_config.energy_mode, energy_low, energy_high)
    else:
        raise ValueError(f"unexpected energy truncation mode: {energy_truncation_config.energy_mode}")

    return neutron_result_positive, neutron_result_negative, proton_result_positive, proton_result_negative


def wstriaxial_single_particle_energy_calc(wstriaxial_input: WoodsSaxonTriaxialInput, opt_path):
    nucleus_data = NucleusParameters(wstriaxial_input.proton_number, wstriaxial_input.neutron_number)

    neutron_central_geometry, neutron_SO_geometry, proton_central_geometry, proton_SO_geometry, proton_coulomb_geometry = geometry_data_process(wstriaxial_input.deformation, wstriaxial_input.potential_parameters)

    neutron_harmonic_oscillator_metadata, proton_harmonic_oscillator_metadata, neutron_basis_set, proton_basis_set = basis_data_process(nucleus_data.mass_number, wstriaxial_input.potential_parameters, wstriaxial_input.basis_config, neutron_central_geometry, proton_central_geometry)

    GHnodes = gauss_hermite_quadrature_nodes_generate(wstriaxial_input.integration_config.potential_gauss_hermite_nodes_count)

    nn_max = max(neutron_harmonic_oscillator_metadata.nn_max_calc(wstriaxial_input.basis_config.nmax_neutron, wstriaxial_input.basis_config.basis_truncation_mode), proton_harmonic_oscillator_metadata.nn_max_calc(wstriaxial_input.basis_config.nmax_proton, wstriaxial_input.basis_config.basis_truncation_mode))
    quadrature_tables = quadrature_tables_precompute(GHnodes, nn_max)

    neutron_precomputed_tables = potential_tables_precompute(nucleus_data, wstriaxial_input.potential_parameters, neutron_central_geometry, neutron_SO_geometry, None, GHnodes, neutron_harmonic_oscillator_metadata, "neutron", wstriaxial_input.integration_config.coulomb_ellipsoid_1d_config)
    proton_precomputed_tables = potential_tables_precompute(nucleus_data, wstriaxial_input.potential_parameters, proton_central_geometry, proton_SO_geometry, proton_coulomb_geometry, GHnodes, proton_harmonic_oscillator_metadata, "proton", wstriaxial_input.integration_config.coulomb_ellipsoid_1d_config)

    neutron_hamiltonian_positive, neutron_hamiltonian_negative = hamiltonian_matrix_blocks_build(neutron_basis_set, neutron_harmonic_oscillator_metadata, quadrature_tables.hermite_table, quadrature_tables.coeff_table, neutron_precomputed_tables.potential_table, neutron_precomputed_tables.spin_orbit_table, None, "neutron")
    proton_hamiltonian_positive, proton_hamiltonian_negative = hamiltonian_matrix_blocks_build(proton_basis_set, proton_harmonic_oscillator_metadata, quadrature_tables.hermite_table, quadrature_tables.coeff_table, proton_precomputed_tables.potential_table, proton_precomputed_tables.spin_orbit_table, proton_precomputed_tables.coulomb_table, "proton")

    neutron_result_positive, neutron_result_negative, proton_result_positive, proton_result_negative = wstriaxial_hamiltonian_solve(wstriaxial_input.energy_truncation_config, wstriaxial_input.output_config, neutron_hamiltonian_positive, neutron_hamiltonian_negative, proton_hamiltonian_positive, proton_hamiltonian_negative)

    neutron_result = HamiltonianResult(neutron_result_positive, neutron_result_negative, neutron_basis_set)
    neutron_result.single_particle_level_get()
    proton_result = HamiltonianResult(proton_result_positive, proton_result_negative, proton_basis_set)
    proton_result.single_particle_level_get()

    data_opt = wstriaxial_output_build(wstriaxial_input, nucleus_data, neutron_central_geometry, neutron_SO_geometry, proton_central_geometry, proton_SO_geometry, proton_coulomb_geometry, neutron_harmonic_oscillator_metadata, proton_harmonic_oscillator_metadata, neutron_basis_set, proton_basis_set, neutron_result, proton_result)
    wstriaxial_json_output(data_opt, opt_path)

