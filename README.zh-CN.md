# Vector3DP

[English](README.md) | **简体中文**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](installation/profiles.json)
[![GUI: PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)](MultiAxisPrinting-dev/)
[![Compute: PyTorch](https://img.shields.io/badge/Compute-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Platform: Windows, Linux and macOS](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-555555)](INSTALL.md)

<p align="center">
  <img src="MultiAxisPrinting-dev/resources/logos/dml-vector-3dp-logo.svg" alt="Vector3DP — 数字制造实验室" width="640">
</p>

**面向多轴 3D 打印的场引导规划、切片与工具路径生成软件。**

Vector3DP 是由[曼彻斯特大学](https://www.manchester.ac.uk/)[数字制造实验室（DML）](https://digitalmanufacturing.uk/)开发、面向科研和教学的桌面应用。它将原有 MultiAxisPrinting 界面及 FEA 实现，与 [MAP](https://github.com/neelotpal-d/MAP) 的标量场、曲面支撑、工具路径规划及 Bambu 导出组装后端整合在一起。

## SIGGRAPH Asia 2026 · 吉隆坡

Vector3DP 是 **SIGGRAPH Asia 2026** 课程 [Computational Fabrication with Multi-Axis 3D Printing: Principles and Hands-on Practice](https://sa2026.conference-schedule.org/presentation/?id=crs_108&sess=sess184) 的上机实践平台。

**2026 年 12 月 2 日 · 马来西亚吉隆坡会议中心。** 课程安排、材料和讲者信息见[课程网站](https://ryantaoliu.github.io/Vector3DP/)。

<details>
<summary>课程流程</summary>

[![课程流程与内容概览](docs/assets/readme/workflow-overview.jpg)](docs/assets/readme/workflow-overview.jpg)

</details>

## 主要功能

| 阶段 | 功能 |
|---|---|
| 几何与 FEA | 导入表面或体网格，生成四面体，设置边界条件并查看应力结果。 |
| 场生成 | 为固定轴和五轴流程生成平面场或神经标量场。 |
| 切片与支撑 | 提取平面或曲面层，生成支撑树、支撑实体及支撑层。 |
| 工具路径 | 生成轮廓和填充，计算支撑高度并查看路径。 |
| 导出 | 导出坐标与法向、固定轴笛卡尔 G-code，以及受支持的 Bambu G-code/3MF。 |
| 项目 | 保存和恢复项目，转移便携项目，比较已保存的场与结果。 |

```text
几何 / FEA → 标量场 → 模型层与支撑 → 工具路径 → 导出
```

笛卡尔 G-code 为固定轴运动。将五轴路径点转换为旋转轴运动，需要对应机型的后处理器。详见[导出指南](GENERAL_EXPORTS.md)。

<details>
<summary>场生成控件</summary>

<img src="docs/assets/five-axis.png" alt="桌面应用中的五轴神经标量场控件" width="580">

</details>

## 示例结果

[![多轴实物打印样件](docs/assets/readme/printing-results.jpg)](docs/assets/readme/printing-results.jpg)

*多轴打印样件。*

## 安装与启动

**推荐：选择适合系统的安装包。**

| 平台 | 下载 | 安装与启动 |
|---|---|---|
| Windows x86-64 | [Windows 安装程序（.exe）](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Windows.exe) | 打开 EXE，选择 **Install / Check**，完成后选择 **Launch interface**。以后使用已安装的快捷方式。 |
| macOS 14+，Apple Silicon 或 Intel | [macOS 安装包（.zip）](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-macOS.zip) | 完整解压 ZIP，打开 **Install MultiAxisPrinting.app**。安装后从 `~/Applications` 启动 **MultiAxisPrinting.app**。 |
| Linux x86-64 | [Linux 安装程序（.sh）](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Linux.sh) | 运行 `bash MultiAxisPrinting-Setup-Linux.sh`，之后使用应用菜单中的快捷方式。 |

安装包及快捷方式仍使用 **MultiAxisPrinting** 名称。安装程序会提供 Python、依赖及原生加速模块。Windows/Linux 自动选择兼容的 NVIDIA CUDA 或回退到 CPU；macOS 使用 CPU。

Linux 需要 glibc 2.35+，例如 Ubuntu 22.04/24.04。交互式视窗需要正常工作的显卡驱动。Mac 安装可能提示安装 Apple Command Line Tools。详见[系统要求](INSTALL.md)。

<details>
<summary>Mac 安装器无法打开？先尝试 Bash</summary>

如果 Finder 提示 “The file can’t be found”，打开终端，输入 `bash` 和一个空格，将 **Install MultiAxisPrinting.command** 拖入终端并回车。请保留完整解压文件夹：该命令需要安装器 `.app` 内的文件。

已有旧版 Mac 安装？参阅 [Mac 更新说明](EXISTING_MAC_UPDATE.md)。

</details>

[安装包被拦截？](DOWNLOAD_SECURITY.md) · [安装帮助](INSTALLERS.md) · [发布验证记录](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json)

<a id="manual-installation"></a>

## 手动源码安装（备用方案）

<details>
<summary>ZIP/克隆安装，包括已有 Conda 的情况</summary>

**1. Conda。** 已有 Anaconda 或 Miniforge？直接使用。否则按 [Miniforge 安装步骤](INSTALLERS.md#step-1-install-miniforge-once)安装。Windows 也可使用[终端安装方案](WINDOWS_PORTABLE_STEPS.md)，无需预装 Git、Python 或 Conda。

**2. 应用文件。** 已有包含 `setup.py` 和 `launch.py` 的文件夹？跳过下载。否则二选一：

- 下载[源码 ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip)，或选择 **Code → Download ZIP**，然后解压。
- 使用 [Git](https://git-scm.com/downloads) 克隆。已有 Git 则跳过安装：

```text
git clone --depth 1 --single-branch --branch main https://github.com/RyanTaoLiu/Vector3DP.git
```

三个系统使用同一份源码。ZIP 解压目录为 `Vector3DP-main`，克隆目录为 `Vector3DP`。

**3. 配置环境。** Windows 打开 **Anaconda Prompt / Miniforge Prompt**；Mac/Linux 打开可使用 Conda 的终端。运行 `conda activate base`，再进入应用目录。例如 Windows 命令提示符使用 `cd /d "%USERPROFILE%\Vector3DP"`，Mac/Linux 使用 `cd "$HOME/Vector3DP"`。请按实际文件夹位置修改路径。

```text
python setup.py --device auto
```

安装程序会安装或检查依赖及原生加速模块。已配置过此文件夹？改用 `python setup.py --check-only --device auto`。看到 **Setup passed** 后继续。检查或修复环境前，请关闭应用。

**4. 启动。**

```text
python launch.py --installed-runtime
```

以后激活 `base`、进入同一目录并运行启动命令即可。成功安装后跳过下载及安装步骤。设备选择和故障排查见[手动安装说明](INSTALLERS.md#manual-installation-optional)。

</details>

## 课程说明与最新讲义

安装后打开 **Help → Course Instructions**。从[按练习分类的配套文件](course_reporting/web/supplied-files/index.html)或[完整操作示例](course_reporting/COMPLETED_WORKED_EXAMPLES.md)开始。

如只阅读课程，下载[源码 ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip)，完整解压后在浏览器打开 `course_reporting/web/instructions.html`。请保留整个文件夹，并打开解压后的 HTML 文件；GitHub 文件预览显示源码。

Windows、macOS 和 Linux 共用同一套讲义。[更新阅读副本](COURSE_NOTES.md)无需重新安装应用。已安装指南保留发布时的版本；新增应用功能需要匹配的应用更新。

通过 **File → Export Course Result…** 在本地保存比较报告。详见[课程报告与已保存场的比较](course_reporting/README.md)。

## 快速上手

1. 从 `MultiAxisPrinting-dev/data/mesh/` 导入模型。初次使用可选择重网格化立方体 `cube_40mm_surface_2mm.obj`，其他输入见[测试模型](TEST_MODELS.md)。
2. 按照[入门指南](docs/start.html)生成场、切片层和工具路径。应力对齐场需要 FEA 结果。
3. 查看结果并保存项目。转移到其他电脑时，使用便携项目导出以包含关联文件。

## 使用文档

| 文档 | 内容 |
|---|---|
| [用户指南](docs/index.html) | 界面操作、算法与参数。 |
| [场生成预设](README_PRESETS.md) | 预设及场生成设置。 |
| [课程切片](COURSE_SLICING.md) | 模型与支撑切片流程。 |
| [表面场工具路径](SURFACE_FIELD_TOOLPATHS.md) | 表面场流程。 |
| [导出指南](GENERAL_EXPORTS.md) | G-code、路径点格式及导出设置。 |
| [机型配置](machine_profiles/README.md) | 打印机相关设置。 |

## 项目与文件结构

<details>
<summary>查看组件目录</summary>

```text
MultiAxisPrinting-dev/          # 原有界面、FEA、可视化及适配
MultiAxisFieldGenerator/        # MAP：五轴标量场
ThreeAxisCollisionGenerator/    # MAP：固定轴场与碰撞检查
CurvedSupportGenerator/         # MAP：曲面支撑及支撑层
external_projected_pipeline/    # MAP：工具路径及支撑高度
standalone_bambu_layer_slicer/  # MAP：Bambu 程序组装
machine_profiles/              # 打印机与导出配置
installation/                  # 安装、依赖配置及原生加速模块
course_reporting/              # 课程练习及比较工具
docs/                          # 用户指南及算法参考
MAP_BACKEND_LOCK.json           # 固定的 MAP 后端版本与哈希
```

</details>

## 相关论文与引用

Vector3DP 基于以下论文的方法。如果你在研究中使用了 Vector3DP，请引用这些论文。

- **Neural Slicer for Multi-Axis 3D Printing.** Tao Liu, Tianyu Zhang, Yongxue Chen, Yuming Huang, Charlie C. L. Wang. *ACM Transactions on Graphics* 43(4), Article 85, 2024. [DOI](https://doi.org/10.1145/3658212) · [代码](https://github.com/RyanTaoLiu/NeuralSlicer)
- **Implicit Neural Field-Based Process Planning for Multi-Axis Manufacturing: Direct Control over Collision Avoidance and Toolpath Geometry.** Neelotpal Dutta\*, Tianyu Zhang\*, Tao Liu, Yongxue Chen, Charlie C. L. Wang. *Computer-Aided Design*, 104086, 2026. \*共同第一作者。 [DOI](https://doi.org/10.1016/j.cad.2026.104086) · [arXiv](https://arxiv.org/abs/2511.17578) · [项目主页](https://neelotpal-d.github.io/Implicit_MultiAxis/)
- **S³-Slicer: A General Slicing Framework for Multi-Axis 3D Printing.** Tianyu Zhang, Guoxin Fang, Yuming Huang, Neelotpal Dutta, Sylvain Lefebvre, Zekai Murat Kilic, Charlie C. L. Wang. *ACM Transactions on Graphics* 41(6), Article 277, 2022. SIGGRAPH Asia 2022 最佳论文奖。 [DOI](https://doi.org/10.1145/3550454.3555516) · [项目主页](https://guoxinfang.github.io/S3_Slicer) · [代码](https://github.com/zhangty019/S3_DeformFDM)
- **Neural Co-Optimization of Structural Topology, Manufacturable Layers, and Path Orientations for Fiber-Reinforced Composites.** Tao Liu, Tianyu Zhang, Yongxue Chen, Weiming Wang, Yu Jiang, Yuming Huang, Charlie C. L. Wang. *ACM Transactions on Graphics* 44(4), Article 128, 2025. [DOI](https://doi.org/10.1145/3730922) · [项目主页](https://ryantaoliu.github.io/NeuralTOMO/) · [代码](https://github.com/RyanTaoLiu/NeuralTOMO)

<details>
<summary>BibTeX</summary>

```bibtex
@article{liu2024neuralslicer,
  title     = {Neural Slicer for Multi-Axis 3D Printing},
  author    = {Liu, Tao and Zhang, Tianyu and Chen, Yongxue and Huang, Yuming and Wang, Charlie C. L.},
  journal   = {ACM Transactions on Graphics},
  volume    = {43},
  number    = {4},
  articleno = {85},
  year      = {2024},
  doi       = {10.1145/3658212}
}

@article{dutta2026implicit,
  title     = {Implicit Neural Field-Based Process Planning for Multi-Axis Manufacturing: Direct Control over Collision Avoidance and Toolpath Geometry},
  author    = {Dutta, Neelotpal and Zhang, Tianyu and Liu, Tao and Chen, Yongxue and Wang, Charlie C. L.},
  journal   = {Computer-Aided Design},
  pages     = {104086},
  year      = {2026},
  doi       = {10.1016/j.cad.2026.104086}
}

@article{zhang2022s3slicer,
  title     = {S$^3$-Slicer: A General Slicing Framework for Multi-Axis 3D Printing},
  author    = {Zhang, Tianyu and Fang, Guoxin and Huang, Yuming and Dutta, Neelotpal and Lefebvre, Sylvain and Kilic, Zekai Murat and Wang, Charlie C. L.},
  journal   = {ACM Transactions on Graphics},
  volume    = {41},
  number    = {6},
  articleno = {277},
  year      = {2022},
  doi       = {10.1145/3550454.3555516}
}

@article{liu2025neuraltomo,
  title     = {Neural Co-Optimization of Structural Topology, Manufacturable Layers, and Path Orientations for Fiber-Reinforced Composites},
  author    = {Liu, Tao and Zhang, Tianyu and Chen, Yongxue and Wang, Weiming and Jiang, Yu and Huang, Yuming and Wang, Charlie C. L.},
  journal   = {ACM Transactions on Graphics},
  volume    = {44},
  number    = {4},
  articleno = {128},
  year      = {2025},
  doi       = {10.1145/3730922}
}
```

</details>

## 团队与联系方式

| 事宜 | 联系人 | 邮箱 |
|---|---|---|
| 项目咨询与使用反馈 | [Neelotpal Dutta](https://github.com/neelotpal-d)<br>[Tao Liu](https://ryantaoliu.github.io/) | [neelotpal.dutta@manchester.ac.uk](mailto:neelotpal.dutta@manchester.ac.uk)<br>[tao.liu@manchester.ac.uk](mailto:tao.liu@manchester.ac.uk) |
| DML 科研咨询 | [Prof. Charlie C. L. Wang](https://mewangcl.github.io/) | [charlie.wang@manchester.ac.uk](mailto:charlie.wang@manchester.ac.uk) |

[报告问题或提出功能建议](https://github.com/RyanTaoLiu/Vector3DP/issues)。请附上操作系统、CPU/GPU、相关安装或启动输出，以及复现步骤。

## 致谢与许可

原有界面及 FEA 保留其原作者署名。MAP 后端及第三方组件的署名见 [AUTHORS.md](AUTHORS.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

仓库及组件许可信息见 [LICENSE](LICENSE) 和 [LICENSE_STATUS.md](LICENSE_STATUS.md)。第三方组件保留其随附的许可条款。

Vector3DP 根据 GNU 通用公共许可证第 3 版（GPL-3.0）发布。我们欢迎工业合作与技术转移。如需商业许可，或希望将我们的多轴切片与工具路径规划技术集成到专有产品中，请联系 [Prof. Charlie C. L. Wang](mailto:charlie.wang@manchester.ac.uk)。

---

<p align="center">
  <a href="https://digitalmanufacturing.uk/">
    <img src="course_reporting/web/lesson-assets/dml-official-logo.png" alt="Digital Manufacturing Lab（数字制造实验室）" height="86">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.manchester.ac.uk/">
    <img src="docs/assets/logos/university-of-manchester.png" alt="The University of Manchester（曼彻斯特大学）" width="206">
  </a>
</p>
