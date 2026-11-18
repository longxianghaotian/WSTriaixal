# WSTriaixal
[English](../en-US/README.md) | 简体中文

基于 Woods-Saxon 势的三轴形变核单粒子能计算

`wstriaxial` 是用来计算质子和中子单粒子能级的 Python 包。程序根据质子数、中子数、Woods-Saxon 势参数、四极形变参数计算单粒子能级，并可将结果写入 JSON 文件。

## 安装

在仓库根目录下运行如下命令，要求 Python 版本为 3.14 或以上。NumPy 和 SciPy 会作为依赖项安装。

```sh
python -m pip install .
```

## 快速开始

这是一个示例，使用 **universal** 势参数预设计算三轴形变 Pb208 核的单粒子能级数据。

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

脚本在当前目录下写入 JSON 文件。`energy_levels.neutron` 和 `energy_levels.proton` 分别列出中子和质子能级，按能量升序排列。每条记录给出一对 Kramers 简并态的能量，单位为 MeV。

## 使用说明

[**使用说明**](./usage.md)介绍如何设置计算参数和读取 JSON 输出。
