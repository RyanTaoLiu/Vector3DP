# Vector3DP

**English** | [简体中文](README.zh-CN.md)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](installation/profiles.json)
[![GUI: PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)](MultiAxisPrinting-dev/)
[![Compute: PyTorch](https://img.shields.io/badge/Compute-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Platform: Windows, Linux and macOS](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-555555)](INSTALL.md)

<p align="center">
  <img src="MultiAxisPrinting-dev/resources/logos/dml-vector-3dp-logo.svg" alt="Vector3DP — Digital Manufacturing Lab" width="640">
</p>

**Field-guided planning, slicing and toolpath generation for multi-axis 3D printing.**

Vector3DP is a desktop application for research and teaching, developed within the [Digital Manufacturing Lab (DML)](https://digitalmanufacturing.uk/), [The University of Manchester](https://www.manchester.ac.uk/). It combines the original MultiAxisPrinting interface and FEA implementation with [MAP](https://github.com/neelotpal-d/MAP) backends for scalar fields, curved supports, toolpath planning and Bambu export assembly.

## SIGGRAPH Asia 2026 · Kuala Lumpur

Vector3DP is the hands-on platform for [Computational Fabrication with Multi-Axis 3D Printing: Principles and Hands-on Practice](https://sa2026.conference-schedule.org/presentation/?id=crs_108&sess=sess184) at **SIGGRAPH Asia 2026**.

**2 December 2026 · Kuala Lumpur Convention Centre, Malaysia.** See the [course website](https://ryantaoliu.github.io/Vector3DP/) for the agenda, materials and presenters.

<details>
<summary>Course workflow</summary>

[![Course workflow and overview](docs/assets/readme/workflow-overview.jpg)](docs/assets/readme/workflow-overview.jpg)

</details>

## Main capabilities

| Stage | Capabilities |
|---|---|
| Geometry and FEA | Import surface/volume meshes, generate tetrahedra, set boundary conditions and inspect stress results. |
| Fields | Generate planar and neural scalar fields for fixed-axis and five-axis workflows. |
| Layers and supports | Extract planar or curved layers and generate support trees, solids and layers. |
| Toolpaths | Generate contours and infill, calculate supporting heights and inspect paths. |
| Export | Export positions/normals, fixed-axis Cartesian G-code and supported Bambu G-code/3MF jobs. |
| Projects | Save and reopen projects, transfer portable projects and compare saved fields/results. |

```text
Geometry / FEA → Scalar fields → Layers and supports → Toolpaths → Export
```

Cartesian G-code is fixed-axis. Five-axis point exports require a machine-specific postprocessor for rotary-axis motion. See the [export guide](GENERAL_EXPORTS.md).

<details>
<summary>Field-generation controls</summary>

<img src="docs/assets/five-axis.png" alt="Five-axis neural scalar-field controls in the desktop interface" width="580">

</details>

## Example results

[![Physical multi-axis printing examples](docs/assets/readme/printing-results.jpg)](docs/assets/readme/printing-results.jpg)

*Multi-axis printing examples.*

## Install and launch

<!-- BEGIN INTERFACE INSTALLERS -->
**Recommended: choose your installer.**

| Platform | Download | Install and launch |
|---|---|---|
| Windows x86-64 | [Windows installer (.exe)](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Windows.exe) | Open the EXE, choose **Install / Check**, then **Launch interface**. Use the installed shortcut later. |
| macOS 14+, Apple Silicon or Intel | [macOS installer (.zip)](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-macOS.zip) | Extract the complete ZIP and open **Install MultiAxisPrinting.app**. After setup, launch **MultiAxisPrinting.app** from `~/Applications`. |
| Linux x86-64 | [Linux installer (.sh)](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Linux.sh) | Run `bash MultiAxisPrinting-Setup-Linux.sh`, then use the application-menu shortcut. |
<!-- END INTERFACE INSTALLERS -->

Installer and shortcut names still use **MultiAxisPrinting**. Setup supplies Python, dependencies and native accelerators. Windows/Linux select compatible NVIDIA CUDA or CPU fallback; macOS uses CPU.

Linux needs glibc 2.35+ (such as Ubuntu 22.04/24.04). A working graphics driver is needed for the viewport. Mac setup may request Apple Command Line Tools. See [platform requirements](INSTALL.md).

<details>
<summary>Mac installer does not open? Try Bash first</summary>

If Finder reports “The file can’t be found”, open Terminal, type `bash` and a space, drag **Install MultiAxisPrinting.command** into Terminal, then press Return. Keep the complete extracted folder together: the command uses files inside the installer `.app`.

Updating an older Mac installation? See the [Mac update instructions](EXISTING_MAC_UPDATE.md).

</details>

[Installer blocked?](DOWNLOAD_SECURITY.md) · [Installation help](INSTALLERS.md) · [Release verification](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json)

<a id="manual-installation"></a>

## Manual/source installation (fallback)

<details>
<summary>ZIP/clone setup, including existing Conda installations</summary>

**1. Conda.** Already have Anaconda or Miniforge? Reuse it. Otherwise follow the [Miniforge setup steps](INSTALLERS.md#step-1-install-miniforge-once). Windows also has a [terminal setup option](WINDOWS_PORTABLE_STEPS.md) without preinstalled Git, Python or Conda.

**2. Application files.** Already have a folder containing `setup.py` and `launch.py`? Skip downloading. Otherwise choose one:

- [Download the source ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip), or use **Code → Download ZIP**, then extract it.
- Clone with [Git](https://git-scm.com/downloads). If Git is already installed, skip installing it:

```text
git clone --depth 1 --single-branch --branch main https://github.com/RyanTaoLiu/Vector3DP.git
```

The same source works on Windows, macOS and Linux. ZIP extraction creates `Vector3DP-main`; cloning creates `Vector3DP`.

**3. Setup.** Open **Anaconda Prompt / Miniforge Prompt** on Windows, or a Conda-enabled terminal on Mac/Linux. Run `conda activate base`, then change to the application folder. For example, Windows Command Prompt: `cd /d "%USERPROFILE%\Vector3DP"`; Mac/Linux: `cd "$HOME/Vector3DP"`. Use your actual folder path.

```text
python setup.py --device auto
```

Setup installs/checks dependencies and native accelerators. Already configured this folder? Use `python setup.py --check-only --device auto`. Wait for **Setup passed**. Close the application before checking or repairing its environment.

**4. Launch.**

```text
python launch.py --installed-runtime
```

On later visits, activate `base`, enter the same folder and run only the launch command. Skip downloading and setup after a successful installation. See [manual setup details](INSTALLERS.md#manual-installation-optional) for device selection and troubleshooting.

</details>

## Course instructions and current notes

After installation, open **Help → Course Instructions**. Start with the [supplied files by exercise](course_reporting/web/supplied-files/index.html) or the [complete worked example](course_reporting/COMPLETED_WORKED_EXAMPLES.md).

To read without installing, [download the source ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip), extract it and open `course_reporting/web/instructions.html` in your browser. Keep the folder together. Open the extracted HTML file; GitHub's file view displays source.

Windows, macOS and Linux use the same notes. [Refresh your reading copy](COURSE_NOTES.md) without reinstalling the application. Installed guides keep their release version; new application features need a matching application update.

Save comparisons locally with **File → Export Course Result…**. See [course reports and saved-field comparison](course_reporting/README.md).

## Getting started

1. Import a model from `MultiAxisPrinting-dev/data/mesh/`. The remeshed cube, `cube_40mm_surface_2mm.obj`, is a useful first input; see [test models](TEST_MODELS.md).
2. Follow the [getting-started guide](docs/start.html) to generate a field, layers and toolpaths. Stress-aligned fields require FEA results.
3. Inspect the results and save your project. Use portable project export to transfer its referenced files to another computer.

## Documentation

| Resource | Contents |
|---|---|
| [User guide](docs/index.html) | Interface operations, algorithms and parameters. |
| [Field recipes](README_PRESETS.md) | Presets and field-generation settings. |
| [Course slicing](COURSE_SLICING.md) | Model and support slicing workflows. |
| [Surface-field toolpaths](SURFACE_FIELD_TOOLPATHS.md) | Surface-field workflows. |
| [Export guide](GENERAL_EXPORTS.md) | G-code, point formats and export settings. |
| [Machine profiles](machine_profiles/README.md) | Printer-specific settings. |

## Project structure

<details>
<summary>View the component folders</summary>

```text
MultiAxisPrinting-dev/          # Original interface, FEA, visualization and adapters
MultiAxisFieldGenerator/        # MAP: five-axis scalar fields
ThreeAxisCollisionGenerator/    # MAP: fixed-axis fields and collision checks
CurvedSupportGenerator/         # MAP: curved supports and support layers
external_projected_pipeline/    # MAP: toolpaths and supporting heights
standalone_bambu_layer_slicer/  # MAP: Bambu program assembly
machine_profiles/              # Printer/export profiles
installation/                  # Setup, dependency profiles and native helpers
course_reporting/              # Course exercises and comparison tools
docs/                          # User guide and algorithm reference
MAP_BACKEND_LOCK.json           # Pinned MAP backend versions and hashes
```

</details>

## Publications and citation

Vector3DP builds on the following papers. If you use Vector3DP in your research, please cite them.

- **Neural Slicer for Multi-Axis 3D Printing.** Tao Liu, Tianyu Zhang, Yongxue Chen, Yuming Huang and Charlie C. L. Wang. *ACM Transactions on Graphics* 43(4), Article 85, 2024. [DOI](https://doi.org/10.1145/3658212) · [Code](https://github.com/RyanTaoLiu/NeuralSlicer)
- **Implicit Neural Field-Based Process Planning for Multi-Axis Manufacturing: Direct Control over Collision Avoidance and Toolpath Geometry.** Neelotpal Dutta\*, Tianyu Zhang\*, Tao Liu, Yongxue Chen and Charlie C. L. Wang. *Computer-Aided Design*, 104086, 2026. \*Joint first authors. [DOI](https://doi.org/10.1016/j.cad.2026.104086) · [arXiv](https://arxiv.org/abs/2511.17578) · [Project page](https://neelotpal-d.github.io/Implicit_MultiAxis/)
- **S³-Slicer: A General Slicing Framework for Multi-Axis 3D Printing.** Tianyu Zhang, Guoxin Fang, Yuming Huang, Neelotpal Dutta, Sylvain Lefebvre, Zekai Murat Kilic and Charlie C. L. Wang. *ACM Transactions on Graphics* 41(6), Article 277, 2022. SIGGRAPH Asia 2022 Best Paper Award. [DOI](https://doi.org/10.1145/3550454.3555516) · [Project page](https://guoxinfang.github.io/S3_Slicer) · [Code](https://github.com/zhangty019/S3_DeformFDM)
- **Neural Co-Optimization of Structural Topology, Manufacturable Layers, and Path Orientations for Fiber-Reinforced Composites.** Tao Liu, Tianyu Zhang, Yongxue Chen, Weiming Wang, Yu Jiang, Yuming Huang and Charlie C. L. Wang. *ACM Transactions on Graphics* 44(4), Article 128, 2025. [DOI](https://doi.org/10.1145/3730922) · [Project page](https://ryantaoliu.github.io/NeuralTOMO/) · [Code](https://github.com/RyanTaoLiu/NeuralTOMO)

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

## Team and contact

| Enquiries | Contact | Email |
|---|---|---|
| Project questions and feedback | [Neelotpal Dutta](https://github.com/neelotpal-d)<br>[Tao Liu](https://ryantaoliu.github.io/) | [neelotpal.dutta@manchester.ac.uk](mailto:neelotpal.dutta@manchester.ac.uk)<br>[tao.liu@manchester.ac.uk](mailto:tao.liu@manchester.ac.uk) |
| DML research enquiries | [Prof. Charlie C. L. Wang](https://mewangcl.github.io/) | [charlie.wang@manchester.ac.uk](mailto:charlie.wang@manchester.ac.uk) |

[Report a bug or request a feature](https://github.com/RyanTaoLiu/Vector3DP/issues). Include your operating system, CPU/GPU, relevant setup/launch output and steps to reproduce the issue.

## Acknowledgements and licensing

The original interface and FEA retain their original authorship. MAP backend and third-party credits are recorded in [AUTHORS.md](AUTHORS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

See [LICENSE](LICENSE) and [LICENSE_STATUS.md](LICENSE_STATUS.md) for repository and component licence information. Third-party components retain their accompanying terms.

Vector3DP is released under the GNU General Public License v3.0 (GPL-3.0). We welcome opportunities for industrial collaboration and technology transfer. For commercial licensing or integration of our multi-axis slicing and toolpath planning technologies into proprietary products, please contact [Prof. Charlie C. L. Wang](mailto:charlie.wang@manchester.ac.uk).

---

<p align="center">
  <a href="https://digitalmanufacturing.uk/">
    <img src="course_reporting/web/lesson-assets/dml-official-logo.png" alt="Digital Manufacturing Lab" height="86">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.manchester.ac.uk/">
    <img src="docs/assets/logos/university-of-manchester.png" alt="The University of Manchester" width="206">
  </a>
</p>
