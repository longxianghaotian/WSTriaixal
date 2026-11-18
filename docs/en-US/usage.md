# Usage

Use `wstriaxial` to calculate proton and neutron single-particle energy levels of triaxially deformed nuclei in a Woods-Saxon potential. The Pb208 example shows how to set the potential and deformation parameters and run a calculation. The following sections explain the input options and JSON output fields.

## Installation

From the repository root, run the following command with Python 3.14 or newer. The package depends on NumPy and SciPy.

```sh
python -m pip install .
```

## Minimal Example: Pb208

This example calculates single-particle energy levels for a triaxially deformed Pb208 nucleus using the **universal** parameter preset.

Set `beta = 0.3` and `gamma = 0.1` radians.

```python
from wstriaxial import (
    BasisConfig,
    IntegrationConfig,
    POTENTIAL_PARAMETERS_PRESET_WSBETA,
    TriaxialDeformation,
    WoodsSaxonTriaxialInput,
    convert_old_potential_parameters,
    wstriaxial_single_particle_energy_calc,
)

z = 82
n = 126
beta = 0.3
gamma = 0.1  # gamma in radians
preset = POTENTIAL_PARAMETERS_PRESET_WSBETA["universal"]
potential_parameters = convert_old_potential_parameters(z, n, preset)
opt_path = f"levels_Z{z}_N{n}_beta{beta:.2f}_gamma{gamma:.2f}.json"
ws_input = WoodsSaxonTriaxialInput(
    proton_number=z,
    neutron_number=n,
    potential_parameters=potential_parameters,
    deformation=TriaxialDeformation(beta=beta, gamma=gamma),
    basis_config=BasisConfig(nmax_proton=18, nmax_neutron=18),
    integration_config=IntegrationConfig(potential_gauss_hermite_nodes_count=30),
)
wstriaxial_single_particle_energy_calc(ws_input, opt_path)
```

The script writes a JSON file in the current directory. The `energy_levels.neutron` and `energy_levels.proton` arrays list the levels in ascending energy order. Each entry gives the energy of one Kramers pair, in MeV.

## Input Configuration

Calculation configurations are consolidated in `WoodsSaxonTriaxialInput`. The proton number, neutron number, and potential parameters are required, while all other parameters are optional and use default settings if omitted. The output file path `opt_path` is passed separately when invoking the calculation function.

| Configuration Parameter | Description and Usage |
| --- | --- |
| `proton_number`, `neutron_number` | Proton and neutron numbers of the nuclide (e.g., 82 and 126 for Pb208). |
| `potential_parameters` | Potential parameters used in the calculation. You can pass a custom `PotentialParameters` instance directly, or generate one for a specific nuclide using a WSBeta preset. When using a preset, `convert_old_potential_parameters` should be used to generate the corresponding `PotentialParameters` for the nuclide. |
| `deformation` | `TriaxialDeformation` quadrupole deformation parameters, where `beta` is the dimensionless deformation parameter and `gamma` is the deformation parameter in radians. |
| `basis_config` | `BasisConfig` harmonic oscillator basis configuration, where `nmax_proton` and `nmax_neutron` control the basis truncation for protons and neutrons, respectively. |
| `integration_config` | `IntegrationConfig` numerical integration configuration, including the number of Gauss-Hermite quadrature nodes for the Hamiltonian and the integration settings for the proton Coulomb potential. |
| `energy_truncation_config` | `EnergyTruncationConfig` selects either all energy levels or a specified energy interval. For interval-based solving, set `energy_mode` to `"interval"` and specify `energy_low` and `energy_high` in MeV. |
| `output_config` | `OutputConfig` selects additional data to write to the JSON output. For example, setting `include_eigenvector=True` computes and outputs the wavefunction expansion coefficients. |

## JSON Output Fields

`energy_levels` is always written. The other top-level fields listed in the table below are controlled by `OutputConfig`, with `geometry` and `basis_set` disabled by default. Output of wavefunction expansion coefficients is also disabled by default.

| Field | Description |
| --- | --- |
| `energy_levels` | Single-particle energy levels, divided into `neutron` and `proton` groups. |
| `nuclide` | Nuclide name, proton number, neutron number, and mass number. |
| `deformation` | The `beta` and `gamma` values used in the calculation. |
| `potential` | The actual potential parameters used in the calculation. |
| `integration` | The numerical integration settings used in the calculation. |
| `energy_truncation` | Energy level solver mode and the lower and upper energy bounds used for interval solving. |
| `basis_data` | Harmonic oscillator basis calculation parameters for neutrons and protons, such as the oscillator energy scales along each axis. |
| `geometry` | Ellipsoidal geometry for each potential, including the three semi-axis lengths. Enable with `include_geometry_data=True`. |
| `basis_set` | Harmonic oscillator basis states for neutrons and protons, grouped by parity. Enable with `include_basis_set=True`. |

The following fields describe each energy level entry.

| Field | Description |
| --- | --- |
| `index` | Zero-based index of the energy level within the corresponding particle's energy level list, sorted in ascending order of energy. |
| `energy` | Single-particle energy in MeV. |
| `parity` | Parity: `+1` for positive parity, `-1` for negative parity. |
| `erqk` | Signature flag. The workflow outputs `1`. |
| `block_index` | Zero-based position of the energy level within the solution of the corresponding parity block. |
| `wavefunction_coefficients` | Wavefunction expansion coefficients in the harmonic oscillator basis. Enable with `include_eigenvector=True`. |

