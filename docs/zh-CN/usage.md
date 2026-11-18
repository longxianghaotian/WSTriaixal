# 使用说明

使用 `wstriaxial` 计算基于 Woods-Saxon 势的三轴形变核的质子和中子单粒子能级。下面以 Pb208 为例，演示如何指定势参数和形变并运行计算。后续两节介绍计算配置和 JSON 输出字段。

## 安装

在仓库根目录下使用 Python 3.14 或更高版本运行以下命令。NumPy 和 SciPy 会作为依赖安装。

```sh
python -m pip install .
```

## Pb208 极简示例

使用 **universal** 势场参数预设计算三轴形变 Pb208 核的单粒子能级数据。

形变参数取 `beta = 0.3` 和 `gamma = 0.1`，其中 `gamma` 的单位为弧度。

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

## 计算配置输入说明

以 `WoodsSaxonTriaxialInput` 汇总计算配置。质子数、中子数和势场参数为必填项，其余配置为可选项，省略时使用默认配置。输出文件路径 `opt_path` 在调用计算函数时单独传入。

| 配置项 | 含义及用法 |
| --- | --- |
| `proton_number`、`neutron_number` | 核素的质子数和中子数，如 Pb208 为 82 和 126。 |
| `potential_parameters` | 计算使用的势参数。可直接传入自定义的 `PotentialParameters`，亦可用 `convert_old_potential_parameters` 将 WSBeta 预设转换为对应核素的势参数。 |
| `deformation` | `TriaxialDeformation` 四极形变参数，其中 `beta` 是无量纲形变参数，`gamma` 是以弧度为单位的形变参数。 |
| `basis_config` | `BasisConfig` 谐振子基组配置，其中 `nmax_proton` 和 `nmax_neutron` 分别控制质子和中子的基组截断。 |
| `integration_config` | `IntegrationConfig` 数值积分配置，包括哈密顿量的高斯厄米求积节点数和质子库仑势的积分配置。 |
| `energy_truncation_config` | `EnergyTruncationConfig` 选择全部能级或指定能量区间。区间求解时，将 `energy_mode` 设为 `"interval"`，并以 MeV 给出 `energy_low` 和 `energy_high`。 |
| `output_config` | `OutputConfig` 选择写入 JSON 的附加数据。例如，设 `include_eigenvector=True` 可计算并输出波函数展开系数。 |

## JSON 输出字段

`energy_levels` 始终写入。下表中的其他顶层字段由 `OutputConfig` 控制，其中 `geometry` 和 `basis_set` 默认关闭。波函数展开系数的输出默认关闭。

| 字段 | 含义 |
| --- | --- |
| `energy_levels` | 单粒子能级，分为 `neutron`（中子）和 `proton`（质子）两组。 |
| `nuclide` | 核素名称、质子数、中子数和质量数。 |
| `deformation` | 本次计算使用的 `beta` 和 `gamma`。 |
| `potential` | 本次计算实际使用的势参数。 |
| `integration` | 本次计算使用的数值积分设置。 |
| `energy_truncation` | 能级求解模式，以及区间求解所用的能量上下限。 |
| `basis_data` | 中子和质子的谐振子基组计算参数，如各轴谐振子能量尺度等。 |
| `geometry` | 各势场对应的椭球几何参数，如三个半轴长度。用 `include_geometry_data=True` 开启。 |
| `basis_set` | 中子和质子的谐振子基集，按正、负宇称分组。用 `include_basis_set=True` 开启。 |

能级记录中的字段含义如下。

| 字段 | 含义 |
| --- | --- |
| `index` | 该能级在对应粒子能级列表中的索引，按能量升序排序，从 0 开始。 |
| `energy` | 单粒子能量，单位为 MeV。 |
| `parity` | 宇称，`+1` 为正宇称，`-1` 为负宇称。 |
| `erqk` | 旋称标志，当前流程中只包含 `1`。 |
| `block_index` | 能级在对应宇称块的求解结果中的位置，从 0 开始。 |
| `wavefunction_coefficients` | 该能级在谐振子基组上的波函数展开系数，仅在开启 `include_eigenvector` 时写入。 |

