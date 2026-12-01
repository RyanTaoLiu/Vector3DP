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

Vector3DP 是由[曼彻斯特大学（The University of Manchester）](https://www.manchester.ac.uk/)[数字制造实验室（Digital Manufacturing Lab，DML）](https://digitalmanufacturing.uk/)开发的桌面应用，将几何处理、有限元分析（FEA）、神经标量场生成、曲面切片、支撑生成和工具路径导出整合到统一的图形界面中。

项目面向计算设计与增材制造的科研和教学。用户可以查看几何、场、切片层和工具路径等中间结果，比较不同规划目标，并保存项目以继续分析和处理。数值计算后端集成自 [MAP](https://github.com/neelotpal-d/MAP)。

已安装应用、快捷方式和现有安装包文件名仍使用 **MultiAxisPrinting**。**Vector3DP/main** 是主要源码与文档仓库。

## 安装与启动

**推荐：选择适合系统的安装包。** [全部下载](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01)均公开，无需原仓库访问权限。

| 平台 | 下载 | 安装与启动 |
|---|---|---|
| Windows x86-64 | [Windows 安装程序（.exe）](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Windows.exe) | 打开 EXE，选择 **Install / Check**，完成后选择 **Launch interface**。以后使用已安装的快捷方式。 |
| macOS 14+，Apple Silicon 或 Intel | [macOS 安装包（.zip）](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-macOS.zip) | 完整解压 ZIP，打开 **Install MultiAxisPrinting.app**。安装完成后，从 `~/Applications` 打开 **MultiAxisPrinting.app**。 |
| Linux x86-64 | [Linux 安装程序（.sh）](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Linux.sh) | 运行 `bash MultiAxisPrinting-Setup-Linux.sh`，之后从应用菜单打开 **MultiAxisPrinting**。 |

安装程序会创建独立的 Miniforge/Python 环境，并安装固定版本依赖及原生加速模块，无需另装 Conda/Python。Windows/Linux 自动选择可用的 NVIDIA CUDA 或回退到 CPU；macOS 使用 CPU，可能提示安装 Apple Command Line Tools。

**Mac 备用入口：**如果 Finder 提示 “The file can’t be found”，打开终端，输入 `bash` 和一个空格，将 **Install MultiAxisPrinting.command** 拖入终端并回车。请保留完整解压文件夹：该命令需要安装器 `.app` 内的文件。

**安装包被拦截？** [Windows 帮助](DOWNLOAD_SECURITY.md#windows) · [macOS 帮助](DOWNLOAD_SECURITY.md#macos) · [Linux 帮助](DOWNLOAD_SECURITY.md#linux)。如需终端安装，请使用下方[手动 ZIP/克隆步骤](#manual-installation)。系统要求、安装位置和故障排查见[安装说明](INSTALLERS.md)。

遇到已删除控件错误的现有 Mac 用户可使用 [Mac UI 更新包](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Mac-UI-Fix-20261201.zip)。测试范围见[发布验证记录](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json)。

## 课程说明与最新讲义

**从这里开始：**[课程说明](course_reporting/web/instructions.html) · [按练习分类的配套文件](course_reporting/web/supplied-files/index.html) · [更新课程讲义](COURSE_NOTES.md)。

安装后打开 **Help → Course Instructions**。如只阅读课程，无需安装：下载[当前源码 ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip)，完整解压后在浏览器打开 `course_reporting/web/instructions.html`。请保留整个文件夹。GitHub 的 HTML 文件预览显示源码；阅读指南时应打开解压后的文件。

Windows、macOS 和 Linux 共用同一套讲义。更新这份阅读副本**无需重新安装应用，也无需重新构建安装包**。已安装的指南保留发布时的版本；需要新增应用功能的练习仍须使用匹配的应用版本。

通过 **File → Export Course Result…** 保存本地报告和 ZIP 备份，无需参与者编号、账号或提交。**Tools → Compare saved scalar fields…** 使用应用的本地服务比较相同 FEA 单元。详见[课程报告与比较](course_reporting/README.md)及[完整操作示例](course_reporting/COMPLETED_WORKED_EXAMPLES.md)。

## 主要功能

| 阶段 | 功能 |
|---|---|
| 几何与分析 | 导入和查看表面网格、体网格，生成四面体网格，设置 FEA 边界条件并处理应力结果。 |
| 场生成 | 生成平面场和神经标量场，支持固定轴与五轴流程中的支撑友好、应力对齐等优化目标。 |
| 切片与支撑 | 提取平面或曲面模型层，生成曲面支撑树、支撑几何及支撑层。 |
| 工具路径规划 | 生成轮廓和填充路径，处理支撑高度，查看路径及其几何数据。 |
| 导出 | 导出路径坐标与法向、固定轴笛卡尔 G-code，以及受支持的 Bambu G-code/3MF 打印任务。 |
| 项目与教学 | 保存和恢复项目，导出便携项目，完成课程练习，比较已保存的场与课程结果。 |

主要工作流程：

```text
几何 / FEA → 标量场 → 模型层与支撑层 → 工具路径 → 导出
```

五轴路径点交换格式包含坐标和法向；将其转换为机床旋转轴运动，需要对应机型的后处理器。通用笛卡尔 G-code 导出器生成固定轴运动。详见[导出格式与流程](GENERAL_EXPORTS.md)。

<details>
<summary>查看桌面应用的场生成控件</summary>

<img src="docs/assets/five-axis.png" alt="桌面应用中的五轴神经标量场控件" width="580">

*五轴场控件：优化目标、几何约束、工具参考及高级设置。*

</details>

## 示例结果

以下示例来自[课程网站](https://ryantaoliu.github.io/Vector3DP/)，使用本仓库 [`web` 分支](https://github.com/RyanTaoLiu/Vector3DP/tree/web)中的原始图片。

[![蓝色背景下的实物打印样件](docs/assets/readme/printing-results.jpg)](docs/assets/readme/printing-results.jpg)

*课程材料中展示的实物打印样件。*

## 快速上手

1. 启动界面，从 `MultiAxisPrinting-dev/data/mesh/` 导入示例。初次使用可选择重网格化立方体 `cube_40mm_surface_2mm.obj`。
2. 按照[入门指南](docs/start.html) 选择场生成流程，生成切片层并查看结果。应力对齐流程需要合适的 FEA 结果；熟悉基本流程时可以先使用纯几何示例。
3. 生成工具路径，检查路径几何和高度，再选择对应打印机或下游软件的导出方式。
4. 保存项目以便后续继续操作；需要将关联文件转移到其他电脑时，使用便携项目导出功能。

桌面界面的 **Help** 菜单提供界面 Wiki 和课程说明入口。离线页面也可以直接在浏览器中打开。

## SIGGRAPH Asia 2026 · 吉隆坡

Vector3DP 是 **SIGGRAPH Asia 2026** 课程 [Computational Fabrication with Multi-Axis 3D Printing: Principles and Hands-on Practice](https://sa2026.conference-schedule.org/presentation/?id=crs_108&sess=sess184) 的上机实践平台，会议举办地为**马来西亚吉隆坡（Kuala Lumpur，KL）**。

课程于 **2026 年 12 月 2 日**在**吉隆坡会议中心（Kuala Lumpur Convention Centre，KLCC）**举行。[大会](https://asia.siggraph.org/2026/)日期为 **2026 年 12 月 1–4 日**。课程安排、教学材料与讲者信息见[课程网站](https://ryantaoliu.github.io/Vector3DP/)。

<details>
<summary>查看课程流程图（点击图片可放大）</summary>

[![课程流程与内容概览](docs/assets/readme/workflow-overview.jpg)](docs/assets/readme/workflow-overview.jpg)

*课程流程与内容概览，点击图片可查看原始分辨率的大图。*

</details>

<a id="manual-installation"></a>

## 手动源码安装（备用方案）

<details>
<summary>展开：已有 Conda、ZIP/克隆及启动步骤</summary>

**1. 已有 Anaconda 或 Miniforge？跳过安装 Conda，直接使用已有环境管理器。** 否则按 [Miniforge 安装步骤](INSTALLERS.md#step-1-install-miniforge-once)安装。Windows 也可使用[自动下载 Python 的手动安装方法](WINDOWS_PORTABLE_STEPS.md)，无需预装 Git、Python 或 Conda。

**2. 获取应用文件：ZIP 或克隆，二选一。已有完整应用文件夹？跳过下载。**

- ZIP：下载[公开的 main 源码 ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip)并解压；也可在仓库选择 **Code → Download ZIP**。应用目录名为 `Vector3DP-main`。
- 克隆：已有 Git 则直接使用；否则先安装 [Git](https://git-scm.com/downloads)，再运行：

```text
git clone --depth 1 --single-branch --branch main https://github.com/RyanTaoLiu/Vector3DP.git
```

克隆目录名为 `Vector3DP`。已有发布文件 `application.zip` 解压出的完整应用目录也可继续使用。三个系统使用同一份源码；安装程序会选择对应的环境和加速模块。进入包含 `setup.py` 和 `launch.py` 的实际应用目录，保留已有项目及其他安装。

**3. 创建应用环境。** Windows 打开 **Anaconda Prompt / Miniforge Prompt**；Mac/Linux 打开可使用 Conda 的终端。运行 `conda activate base`，再进入应用目录。例如 Windows 命令提示符使用 `cd /d "%USERPROFILE%\Vector3DP"`，Mac/Linux 使用 `cd "$HOME/Vector3DP"`；路径不同时请替换。

```text
python setup.py --device auto
```

此文件夹的运行环境已配置？改用 `python setup.py --check-only --device auto` 检查。看到 **Setup passed** 后继续。安装程序会创建独立环境并自动安装或检查依赖及原生加速模块。需要明确使用 CPU 时，将首次安装命令改为 `python setup.py --device cpu`。如失败，请保留文件和错误输出。

**4. 启动。** 安装检查通过后运行：

```text
python launch.py --installed-runtime
```

以后进入同一文件夹，激活 `base` 并运行启动命令即可；已成功安装时跳过下载及安装。检查或修复环境前请关闭应用。详见[手动安装说明](INSTALLERS.md#manual-installation-optional)和[Windows 简明步骤](WINDOWS_INSTALL.md#manual-setup)。


</details>

## 支持的平台

| 平台 | 计算设备 | 要求 |
|---|---|---|
| Windows x86-64 | NVIDIA CUDA 可用时使用 GPU，否则使用 CPU | 正常工作的桌面/OpenGL 驱动；仓库包含原生支撑计算加速模块。 |
| Linux x86-64 | NVIDIA CUDA 可用时使用 GPU，否则使用 CPU | glibc 2.35 或更新版本，例如 Ubuntu 22.04/24.04，以及 [INSTALL.md](INSTALL.md) 中列出的桌面库；仓库包含原生支撑计算加速模块。 |
| macOS 14+，Apple Silicon | CPU | 安装过程中按提示提供 Apple Command Line Tools。 |
| macOS 14+，Intel | CPU | 安装过程中按提示提供 Apple Command Line Tools，使用独立的依赖配置。 |

GPU 为可选配置。Windows/Linux 上使用 CUDA 需要兼容的 NVIDIA 驱动；交互式视窗还需要正常工作的图形驱动。

## 使用文档

| 文档 | 内容 |
|---|---|
| [离线用户指南](docs/index.html) | 入门流程、界面操作、算法与参数。 |
| [内置测试模型](TEST_MODELS.md) | 示例几何、FEA 输入及推荐的初次使用流程。 |
| [场生成预设](README_PRESETS.md) | 场生成方法的预设与流程设置。 |
| [课程切片指南](COURSE_SLICING.md) | 模型/支撑切片与教学流程。 |
| [表面场工具路径](SURFACE_FIELD_TOOLPATHS.md) | 表面场流程及其可用操作。 |
| [导出指南](GENERAL_EXPORTS.md) | 笛卡尔 G-code、路径点格式与导出设置。 |
| [机型配置](machine_profiles/README.md) | 打印机相关配置与设置。 |
| [课程配套页面](course_reporting/web/instructions.html) | 浏览器中的课程练习与教学材料。 |
| [课程报告工具](course_reporting/README.md) | 本地结果报告、已保存场的比较及命令行工具。 |

## 项目与文件结构

<details>
<summary>查看项目目录</summary>

```text
Vector3DP/
├── launch.py                       # 桌面应用启动入口
├── setup.py                        # 创建或检查应用运行环境
├── MultiAxisPrinting-dev/          # 图形界面、FEA、可视化与流程适配
│   ├── src/                        # 应用源代码
│   ├── resources/                  # 图标、标志与界面资源
│   └── data/mesh/                  # 示例网格与 FEA 输入
├── MultiAxisFieldGenerator/        # 五轴神经标量场生成
├── ThreeAxisCollisionGenerator/    # 固定轴场生成与碰撞检查
├── CurvedSupportGenerator/         # 曲面支撑树、支撑几何与支撑层
├── external_projected_pipeline/    # 工具路径、支撑高度与基础导出
├── standalone_bambu_layer_slicer/  # Bambu G-code 组装与 3MF 打包
├── machine_profiles/               # 打印机与导出配置
├── installation/                   # 平台配置、依赖锁定文件与原生加速模块
├── course_reporting/               # 课程页面、练习、比较与报告工具
├── docs/                           # 离线用户指南与算法参考
├── third_party/                    # 第三方许可证与声明
├── MAP_BACKEND_LOCK.json            # 固定版本的后端源码清单与哈希
├── README.md                       # 英文项目介绍
└── README.zh-CN.md                  # 中文项目介绍
```

安装时创建的 Python 环境保存在 `.runtime/` 下。通过 **File → Run reports…** 查看计算任务与报告；项目和最终导出文件的保存位置由用户选择。

</details>

## 团队与联系方式

Vector3DP 是**英国曼彻斯特大学工程学院数字制造实验室（Digital Manufacturing Lab，DML）**研究工作的一部分。实验室由 **Prof. Charlie C. L. Wang** 领导，研究方向包括计算设计、数字制造、机器人与几何计算。

| 事宜 | 联系人 | 联系方式 |
|---|---|---|
| 项目咨询、使用反馈与合作 | [Neelotpal Dutta](https://github.com/neelotpal-d)<br>[Tao Liu](https://ryantaoliu.github.io/) | [neelotpal.dutta@manchester.ac.uk](mailto:neelotpal.dutta@manchester.ac.uk) · [GitHub](https://github.com/neelotpal-d)<br>[tao.liu@manchester.ac.uk](mailto:tao.liu@manchester.ac.uk) |
| DML 科研合作咨询 | Prof. Charlie C. L. Wang | [changling.wang@manchester.ac.uk](mailto:changling.wang@manchester.ac.uk) |

- **学校：**[曼彻斯特大学](https://www.manchester.ac.uk/)
- **实验室：**[Digital Manufacturing Lab](https://digitalmanufacturing.uk/) · [团队成员](https://digitalmanufacturing.uk/team/)
- **问题反馈与功能建议：**[GitHub Issues](https://github.com/RyanTaoLiu/Vector3DP/issues)

反馈问题时，请附上操作系统、CPU/GPU 型号、安装或启动输出，以及能复现问题的小型输入文件或操作步骤。

## 致谢与许可

Vector3DP 将现有 MultiAxisPrinting 界面、FEA 实现与 [MAP](https://github.com/neelotpal-d/MAP) 数值计算后端整合在一起。作者署名与组件声明见 [AUTHORS.md](AUTHORS.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

仓库许可证见 [LICENSE](LICENSE)，其他源码与组件许可信息见 [LICENSE_STATUS.md](LICENSE_STATUS.md)。第三方组件保留各自随附的许可条款。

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
