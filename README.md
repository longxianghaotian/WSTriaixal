# WSTriaixal
English | [简体中文](docs/zh-CN/README.md)

Calculation of Single-Particle Energies for Triaxially Deformed Nuclei in Woods-Saxon Potential

`wstriaxial` is a Python package that computes neutron and proton single-particle energy levels. The calculation takes the proton and neutron numbers, Woods-Saxon potential parameters, and quadrupole deformation as inputs, and writes the energy levels to a JSON file.

## Installation

From the repository root, run the following command with Python 3.14 or newer. The package depends on NumPy and SciPy.

```sh
python -m pip install .
```

## Quick start

This example calculates single-particle energy levels for a triaxially deformed Pb208 nucleus using the **universal** parameter preset.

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

## Usage

[**Usage**](docs/en-US/usage.md) covers configuring the calculation and reading the JSON output.
