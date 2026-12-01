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

Vector3DP is a desktop application developed within the [Digital Manufacturing Lab (DML)](https://digitalmanufacturing.uk/), [The University of Manchester](https://www.manchester.ac.uk/). It brings geometry processing, finite element analysis (FEA), neural scalar-field generation, curved slicing, support generation and toolpath export into one graphical workspace.

The project supports research and teaching in computational design and additive manufacturing. Users can inspect intermediate geometry, fields, layers and toolpaths, compare planning objectives, and save projects for further work. Numerical backend components are integrated from [MAP](https://github.com/neelotpal-d/MAP).

The installed application, shortcuts and existing installer filenames use the **MultiAxisPrinting** name. **Vector3DP/main** is the primary source and documentation repository.

## Install and launch

<!-- BEGIN INTERFACE INSTALLERS -->
**Recommended: choose your installer.** [All downloads](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01) are public.

| Platform | Download | Install and launch |
|---|---|---|
| Windows x86-64 | [Windows installer (.exe)](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Windows.exe) | Open the EXE, choose **Install / Check**, then **Launch interface**. Use the installed shortcut later. |
| macOS 14+, Apple Silicon or Intel | [macOS installer (.zip)](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-macOS.zip) | Extract the complete ZIP and open **Install MultiAxisPrinting.app**. After setup, open **MultiAxisPrinting.app** in `~/Applications`. |
| Linux x86-64 | [Linux installer (.sh)](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Linux.sh) | Run `bash MultiAxisPrinting-Setup-Linux.sh`, then open **MultiAxisPrinting** from the application menu. |
<!-- END INTERFACE INSTALLERS -->

Setup supplies a dedicated Miniforge/Python environment, pinned dependencies and native accelerators. No separate Conda/Python installation is needed. Windows/Linux select usable NVIDIA CUDA or CPU fallback; macOS uses CPU and may request Apple Command Line Tools.

**Mac alternative:** if Finder reports “The file can’t be found”, open Terminal, type `bash` followed by a space, drag **Install MultiAxisPrinting.command** into Terminal, and press Return. Keep the entire extracted folder together: the command uses files inside the installer `.app`.

**Installer blocked?** [Windows help](DOWNLOAD_SECURITY.md#windows) · [macOS help](DOWNLOAD_SECURITY.md#macos) · [Linux help](DOWNLOAD_SECURITY.md#linux). Prefer terminal setup? Use the [manual ZIP/clone steps below](#manual-installation). See [installation details](INSTALLERS.md) for requirements, installed folders and troubleshooting.

Existing Mac users affected by deleted-widget errors can use the [Mac UI updater](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Mac-UI-Fix-20261201.zip). See the [release verification](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json) for tested scope.

## Course instructions and current notes

**Start here:** [Course instructions](course_reporting/web/instructions.html) · [Supplied files by exercise](course_reporting/web/supplied-files/index.html) · [Refresh the course notes](COURSE_NOTES.md).

After installation, open **Help → Course Instructions**. To read without installing, [download the current source ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip), extract it and open `course_reporting/web/instructions.html` in your browser. Keep the extracted folder together. GitHub's HTML file view displays source; open the extracted file to read the guide.

The same notes serve Windows, macOS and Linux. Refreshing this reading copy does **not** require reinstalling the application or rebuilding an installer. Installed guides retain their release snapshot; exercises requiring newer application features need the matching application version.

Use **File → Export Course Result…** for local reports and ZIP backups. No participant ID, account or submission is required. **Tools → Compare saved scalar fields…** compares matching FEA cells through the application's local service. See [course reports and comparison](course_reporting/README.md) and the [complete worked example](course_reporting/COMPLETED_WORKED_EXAMPLES.md).

## Main capabilities

| Stage | Capabilities |
|---|---|
| Geometry and analysis | Import and inspect surface/volume meshes, generate tetrahedral meshes, and work with FEA boundary conditions and stress results. |
| Field generation | Create planar and neural scalar fields, including support-friendly and stress-aligned objectives for fixed-axis and five-axis workflows. |
| Slicing and supports | Extract planar or curved model layers; generate curved support trees, support geometry and support layers. |
| Toolpath planning | Generate contours and infill, process supporting heights, and inspect paths and their associated geometric data. |
| Export | Export toolpath positions/normals, fixed-axis Cartesian G-code, and supported Bambu G-code/3MF jobs. |
| Projects and teaching | Save and reopen projects, transfer portable projects, follow course exercises, and compare saved fields and course results. |

The main workflow is:

```text
Geometry / FEA → Scalar fields → Model and support layers → Toolpaths → Export
```

Five-axis point exchange carries positions and normals; converting these into rotary-axis machine motion requires a suitable machine-specific postprocessor. The general Cartesian G-code exporter produces fixed-axis motion. See [export formats and workflows](GENERAL_EXPORTS.md).

<details>
<summary>See the desktop field-generation controls</summary>

<img src="docs/assets/five-axis.png" alt="Five-axis neural scalar-field controls in the desktop interface" width="580">

*Five-axis field controls: objectives, geometry constraints, tool reference and advanced settings.*

</details>

## Example results

Visual examples from the [course website](https://ryantaoliu.github.io/Vector3DP/), using the original images from this repository's [`web` branch](https://github.com/RyanTaoLiu/Vector3DP/tree/web).

[![Physical printing examples against a blue background](docs/assets/readme/printing-results.jpg)](docs/assets/readme/printing-results.jpg)

*Physical fabrication examples presented in the course materials.*

## Getting started

1. Launch the interface and import an example from `MultiAxisPrinting-dev/data/mesh/`. The remeshed cube, `cube_40mm_surface_2mm.obj`, is a useful first input.
2. Follow the [getting-started guide](docs/start.html) to choose a field workflow, generate layers and inspect the results. Stress-aligned workflows need suitable FEA results; geometry-only examples can be used to learn the basic sequence.
3. Generate toolpaths, inspect their geometry and heights, then choose the export route for your printer or downstream software.
4. Save the project to continue later. Use portable project export when transferring the referenced files to another computer.

The desktop **Help** menu provides access to the interface wiki and course instructions. The offline pages can also be opened directly in a browser.

## SIGGRAPH Asia 2026 · Kuala Lumpur

Vector3DP is the hands-on software platform for [Computational Fabrication with Multi-Axis 3D Printing: Principles and Hands-on Practice](https://sa2026.conference-schedule.org/presentation/?id=crs_108&sess=sess184), a course at **SIGGRAPH Asia 2026 in Kuala Lumpur (KL), Malaysia**.

The course takes place on **2 December 2026** at the **Kuala Lumpur Convention Centre (KLCC)**. The [conference](https://asia.siggraph.org/2026/) runs from **1–4 December 2026**. Visit the [course website](https://ryantaoliu.github.io/Vector3DP/) for the agenda, teaching materials and presenter information.

<details>
<summary>View the course workflow diagram (click image to enlarge)</summary>

[![Course workflow and overview](docs/assets/readme/workflow-overview.jpg)](docs/assets/readme/workflow-overview.jpg)

*Course workflow and overview. Click the image to view the full-resolution diagram.*

</details>

<a id="manual-installation"></a>

## Manual/source installation (fallback)

<details>
<summary>Expand: existing Conda, ZIP/clone and launch steps</summary>

**1. Already have Anaconda or Miniforge? Skip installing Conda and reuse it.**
Otherwise, use the [Miniforge instructions](INSTALLERS.md#step-1-install-miniforge-once).
On Windows, [manual setup with automatic Python download](https://github.com/RyanTaoLiu/Vector3DP/blob/main/WINDOWS_PORTABLE_STEPS.md) is also
available without an existing Git, Python or Conda installation.

**2. Get the application files: ZIP or clone.**

Choose one method. **Already have the application files? Skip downloading and use that folder.**

| Method | Do this |
|---|---|
| Source ZIP — all platforms | [Download the main source ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip), or select **main > Code > Download ZIP** in the interface repository. Extract it. |
| Git clone | Already have Git? Use it; otherwise [install Git](https://git-scm.com/downloads). Run the command below in the folder where you keep source code. |

The same source ZIP or clone is used on Windows, macOS and Linux. Setup selects
the matching environment and accelerators. Already have a complete folder from
a release file named `application.zip`? Use it and skip downloading again.

```text
git clone --depth 1 --single-branch --branch main https://github.com/RyanTaoLiu/Vector3DP.git
```

Use the application folder containing `setup.py` and `launch.py`. A GitHub ZIP
adds an outer `Vector3DP-main` folder; open that inner application folder.
A clone creates `Vector3DP` under the current folder. Use its actual path
in the commands below. Keep existing projects and other installations intact.

**3. Create the application environment.** Open **Anaconda Prompt / Miniforge Prompt**
on Windows, or your Conda-enabled **Terminal** on Mac/Linux. Run `conda activate base`,
then change to the application folder you downloaded or cloned.

For example, use `cd /d "%USERPROFILE%\Vector3DP"` in Windows Command Prompt,
or `cd "$HOME/Vector3DP"` on Mac/Linux. Replace that path if your files are elsewhere.

```text
python setup.py --device auto
```

Already set up this folder's runtime? Use `python setup.py --check-only --device auto`
instead. Wait for **Setup passed**. Setup creates a separate application environment
and installs/checks its dependencies and native accelerators automatically. If it
fails, stop and keep the existing files and error output.

**4. Launch.** After setup passes, run:

```text
python launch.py --installed-runtime
```

On later visits, activate `base`, change to the same application folder and run
only the launch command. Skip downloading and setup after a successful installation.
See [manual setup details](INSTALLERS.md#manual-installation-optional) and
[simple Windows steps](https://github.com/RyanTaoLiu/Vector3DP/blob/main/WINDOWS_INSTALL.md#manual-setup). Keep the application/runtime at their original paths.

To select CPU explicitly during first setup, use `python setup.py --device cpu`. Close the application before checking or repairing its environment.

</details>

## Supported platforms

| Platform | Computation | Requirements |
|---|---|---|
| Windows x86-64 | NVIDIA CUDA when usable; otherwise CPU | A working desktop/OpenGL driver. Bundled native support helpers are included. |
| Linux x86-64 | NVIDIA CUDA when usable; otherwise CPU | glibc 2.35 or newer, such as Ubuntu 22.04/24.04, plus the desktop libraries listed in [INSTALL.md](INSTALL.md). Bundled native support helpers are included. |
| macOS 14+, Apple Silicon | CPU | Apple's Command Line Tools when requested during setup. |
| macOS 14+, Intel | CPU | Apple's Command Line Tools when requested during setup; uses its own dependency profile. |

GPU computation is optional. Windows/Linux CUDA execution requires a compatible NVIDIA driver. A working graphics driver is also needed for the interactive viewport.

## Documentation

| Resource | Contents |
|---|---|
| [Offline user guide](docs/index.html) | Getting started, interface operations, algorithms and parameters. |
| [Included test models](TEST_MODELS.md) | Example geometry, FEA inputs and suggested first workflows. |
| [Field recipes](README_PRESETS.md) | Field-generation presets and workflow settings. |
| [Course slicing guide](COURSE_SLICING.md) | Model/support slicing and teaching workflows. |
| [Surface-field toolpaths](SURFACE_FIELD_TOOLPATHS.md) | Surface-field workflows and their available operations. |
| [Export guide](GENERAL_EXPORTS.md) | Cartesian G-code, toolpath point formats and export settings. |
| [Machine profiles](machine_profiles/README.md) | Printer-specific profiles and settings. |
| [Course companion](course_reporting/web/instructions.html) | Browser-based exercises and teaching materials. |
| [Course reporting](course_reporting/README.md) | Local result reports, saved-field comparison and command-line tools. |

## Project structure

<details>
<summary>View the project directories</summary>

```text
Vector3DP/
├── launch.py                       # Launch the desktop application
├── setup.py                        # Create or check the application runtime
├── MultiAxisPrinting-dev/          # GUI, FEA, visualization and workflow adapters
│   ├── src/                        # Application source
│   ├── resources/                  # Icons, logos and interface resources
│   └── data/mesh/                  # Included example meshes and FEA inputs
├── MultiAxisFieldGenerator/        # Five-axis neural scalar-field generation
├── ThreeAxisCollisionGenerator/    # Fixed-axis field generation and collision checks
├── CurvedSupportGenerator/         # Curved support trees, geometry and layers
├── external_projected_pipeline/    # Toolpaths, supporting heights and bare export
├── standalone_bambu_layer_slicer/  # Bambu G-code assembly and 3MF packaging
├── machine_profiles/               # Printer/export profiles
├── installation/                   # Platform profiles, dependency locks and native helpers
├── course_reporting/               # Course pages, exercises and comparison/report tools
├── docs/                           # Offline user guide and algorithm reference
├── third_party/                    # Third-party licence texts and notices
├── MAP_BACKEND_LOCK.json            # Pinned backend source inventory and hashes
├── README.md                       # English overview
└── README.zh-CN.md                  # Chinese overview
```

Setup creates the local Python environment under `.runtime/`. Open **File → Run reports…** to locate generated jobs and reports; choose save destinations for projects and final exports.

</details>

## Team and contact

Vector3DP is part of the work of the **Digital Manufacturing Lab (DML), School of Engineering, The University of Manchester, United Kingdom**. The lab is led by **Prof. Charlie C. L. Wang** and works on computational design, digital manufacturing, robotics and geometric computing.

| Enquiries | Contact | Contact details |
|---|---|---|
| Project questions, feedback and collaboration | [Neelotpal Dutta](https://github.com/neelotpal-d)<br>[Tao Liu](https://ryantaoliu.github.io/) | [neelotpal.dutta@manchester.ac.uk](mailto:neelotpal.dutta@manchester.ac.uk) · [GitHub](https://github.com/neelotpal-d)<br>[tao.liu@manchester.ac.uk](mailto:tao.liu@manchester.ac.uk) |
| DML research enquiries | Prof. Charlie C. L. Wang | [changling.wang@manchester.ac.uk](mailto:changling.wang@manchester.ac.uk) |

- **University:** [The University of Manchester](https://www.manchester.ac.uk/)
- **Lab:** [Digital Manufacturing Lab](https://digitalmanufacturing.uk/) · [Team](https://digitalmanufacturing.uk/team/)
- **Bug reports and feature requests:** [GitHub Issues](https://github.com/RyanTaoLiu/Vector3DP/issues)

For a bug report, include your operating system, CPU/GPU, setup or launch output, and a small input or set of steps that reproduces the issue.

## Acknowledgements and licensing

Vector3DP brings together the existing MultiAxisPrinting interface and FEA implementation with numerical backend components from [MAP](https://github.com/neelotpal-d/MAP). Credits and component notices are recorded in [AUTHORS.md](AUTHORS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

See [LICENSE](LICENSE) for the repository licence and [LICENSE_STATUS.md](LICENSE_STATUS.md) for additional source and component licensing information. Third-party components retain their accompanying terms.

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
