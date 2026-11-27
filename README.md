# MultiAxisPrinting — combined cross-platform interface

<!-- BEGIN INTERFACE INSTALLERS -->
**Installer packages:** [Windows and macOS](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-preview-2026-11-27-r2) · [Linux](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-linux-preview-2026-11-27).
See [Install and launch](#install-and-launch) below.
<!-- END INTERFACE INSTALLERS -->

Cross-platform interface for FEA, slicing, support generation, toolpaths and
export, using MAP backend algorithms. Use the installation packages below for
initial setup.

## Install and launch

### Recommended: use the installation packages

Choose the installer for your operating system from the table below.

| Platform | Package | Install and launch |
|---|---|---|
| Windows x86-64 | [MultiAxisPrinting-Setup-Windows.exe](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27-r2/MultiAxisPrinting-Setup-Windows.exe) | Open the EXE, choose **Install / Check**, then **Launch interface**. Use the installed shortcut on later launches. |
| macOS 14+, Apple Silicon or Intel | [MultiAxisPrinting-Setup-macOS.zip](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27-r2/MultiAxisPrinting-Setup-macOS.zip) | Extract the complete ZIP and open **Install MultiAxisPrinting.app**. Follow the prompts, then open **MultiAxisPrinting.app** in your user Applications folder. |
| Linux x86-64 | [MultiAxisPrinting-Setup-Linux.sh](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-linux-preview-2026-11-27/MultiAxisPrinting-Setup-Linux.sh) | Run `bash MultiAxisPrinting-Setup-Linux.sh` in Terminal, then open **MultiAxisPrinting** from the application menu. |

**Windows, macOS and Linux installers:** setup creates a dedicated Miniforge/Python
environment and installs the pinned dependencies. You do not need to install
Conda/Python separately or activate an environment manually. Mac setup may request
Apple Command Line Tools. Windows/Linux use verified prebuilt native accelerators
and select usable NVIDIA CUDA with CPU fallback; Mac profiles use CPU.

Linux download: [installer and installation notes](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-linux-preview-2026-11-27).
Run `bash "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"` using the path to
your downloaded file. See [Linux setup details](INSTALLERS.md#linux-installer).

First setup downloads the exact tested backend from the public
[MAP release](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27-r2),
checks its hashes and keeps it locally. Normal launch does not download code.
Read the [package installation notes](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/INSTALLERS.md)
for prerequisites and offline backend installation. These are development releases. See the
[Windows/Mac verification notes](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27-r2/VERIFICATION.json) and [Linux verification notes](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-linux-preview-2026-11-27/VERIFICATION.json) for tested scope and fresh-install limits. For blocked downloads,
read **DOWNLOAD_SECURITY.md** inside the extracted application package.

### Downloads, installed files and later launches

The setup packages include the interface, starter models and local documentation.
Setup obtains the locked MAP backends from MAP Releases and pinned dependencies
from conda-forge/PyPI and the official PyTorch wheel indexes. All three platform installers
also install Miniforge; the manual/source fallback uses an existing manager.

| Platform | Default installed application root | Launch again |
|---|---|---|
| Windows bootstrap | `%LOCALAPPDATA%\MultiAxisPrinting\versions\<release-id>\` | **MultiAxisPrinting** Desktop/Start-menu shortcut; its Properties show the exact source root. |
| macOS bootstrap | `~/.local/share/multiaxisprinting/versions/<release-id>/` | `~/Applications/MultiAxisPrinting.app`; `current-app.txt` in the installation base identifies the active source root. |
| Linux bootstrap | `~/.local/share/multiaxisprinting/versions/<release-id>/` (or the selected/XDG base) | **MultiAxisPrinting** application-menu entry; `current-app.txt` identifies the active root. |
| Manual/source ZIP | The folder where you extracted `application.zip` | From that folder, `python launch.py --installed-runtime`. |

Windows can use the destination selected in setup; Linux accepts `--destination`.
Mac/Linux setup can use a custom `MULTIAXIS_INSTALL_DIR`. Python lives in the application root's `.runtime/`;
`.runtime/selection.json` records the active interpreter. Starter models are in
`MultiAxisPrinting-dev/data/mesh/`. Use **File → Run reports…** for generated
results/logs; project saves and final exports use the destination you choose.

See [download sources, folder locations and launch instructions](INSTALLERS.md)
for each component, Finder/File Explorer navigation, caches, setup/launch logs
and manual/offline installation.

### Manual/source installation (fallback)

Use these steps only if you choose the source ZIP instead of an automatic installer. The shared source ZIP includes all four platform profiles.

**1. Install Miniforge once.** Download the installer for your OS/CPU from the
[official Miniforge page](https://github.com/conda-forge/miniforge#install).
On Windows, open **Miniforge Prompt** after installation. On Mac/Linux, complete
the shell-initialization prompt, then open a new Terminal. If Conda already works,
use that installation. [Miniforge installation steps for each OS](INSTALLERS.md#step-1-install-miniforge-once).

**2. Download and extract the application.** From the
[shared manual source download](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-linux-preview-2026-11-27/application.zip),
download the file named **application.zip**. Extract it to `%USERPROFILE%\MultiAxisPrinting`
on Windows, or `~/MultiAxisPrinting` on Mac/Linux. The extracted folder must
contain `setup.py` and `launch.py`. If you choose another folder, use its path
in the commands below.

**3. Create the application environment and launch.** Run the block for your OS:

Windows — in **Miniforge Prompt**:

```cmd
conda activate base
cd /d "%USERPROFILE%\MultiAxisPrinting"
python setup.py --device auto
python launch.py --installed-runtime
```

Linux or macOS — in **Terminal**:

```bash
conda activate base
cd "$HOME/MultiAxisPrinting"
python setup.py --device auto
python launch.py --installed-runtime
```

**`setup.py` creates the application environment for you.** It installs the
profile's Python 3.10, pinned dependencies and matching MAP backends, then checks
the installation. Application dependencies go into this folder's `.runtime/`,
separately from Conda's `base` environment. Windows/Linux select usable CUDA
or CPU fallback; Mac profiles use CPU. Continue to launch after setup reports
**Setup passed**. Platform prerequisites are listed in the package's `INSTALL.md`.

**4. Launch on later visits.** Open the same terminal, activate `base`, change
to the same application folder, and run only:

```text
python launch.py --installed-runtime
```

You do not need to repeat setup. The launcher uses the recorded application
environment. See the [manual setup guide](INSTALLERS.md#manual-installation-optional)
for explicit Conda activation, installation checks and common setup messages. Close the interface before running setup, checks or repair.


## Bundled MAP tools

Backend algorithms are provided by [MAP](https://github.com/neelotpal-d/MAP).
Published download-based installers obtain a pinned, hash-verified backend
from MAP during setup; full development checkouts can use their included source.
`MAP_BUNDLE.json` records the snapshot and source hashes, and the release package
includes `MAP_BACKEND_LOCK.json` for the exact downloaded backend.

| Directory | Purpose |
|---|---|
| `MultiAxisPrinting-dev/` | GUI, FEA, visualization, project handling and adapters |
| `MultiAxisFieldGenerator/` | Five-axis neural scalar-field optimization |
| `ThreeAxisCollisionGenerator/` | Fixed-axis field optimization and collision checks |
| `CurvedSupportGenerator/` | Support fields, trees, solids and layers |
| `external_projected_pipeline/` | Toolpaths, supporting heights and bare export |
| `standalone_bambu_layer_slicer/` | Bambu program assembly and 3MF packaging |
| `installation/` | Shared installer, locked profiles and checks |
| `docs/` | Offline user wiki, also available from Help in the GUI |

Preserve the existing GUI/FEA authorship and third-party notices. Backend source
updates should be developed in MAP and synchronized here as a reviewed snapshot.
See [AUTHORS.md](AUTHORS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Use and scope

- [Test models](TEST_MODELS.md): eight supplied inputs, including the remeshed cube.
- [Offline user guide](docs/index.html), [field recipes](README_PRESETS.md),
  [course slicing](COURSE_SLICING.md), [surface paths](SURFACE_FIELD_TOOLPATHS.md),
  and [exports](GENERAL_EXPORTS.md).
- `python test_runner.py preflight` checks the source/runtime installation;
  `python test_runner.py checks` runs the bounded acceptance checks.
- Experimental or unresolved toolpath workflows retain their export guards.
  Sampled collision checks do not certify continuous motion or physical printing.

Generated jobs, checkpoints, environments, caches and experiment reports are excluded. Required printer reference/template inputs and
the bundled test models are retained. Licensing placeholders inherited from the
source are recorded in LICENSE_STATUS.md; no new blanket licence is assigned.

## Course instructions (offline)

Open **Help → Course Instructions** in the desktop interface, or double-click the launcher for your platform: `open_course_windows.cmd`, `open_course_macos.command`, or `open_course_linux.sh`. You can also open `course_reporting/web/instructions.html` directly in any browser. Keep the complete extracted folder together so screenshots and lessons are available. No Python setup, web server, login, or submission is needed to read the guide.

## Course reports

Use **File → Export Course Result…** to generate a local comparison report and submission ZIP from your current scene. Select a participant ID, assigned exercise, field, optional layers/toolpaths, and the contribution for each stage. The exporter keeps the starter project and saves a participant working copy. Open the generated `index.html`, or load `result.course.json` on the course website. See [course_reporting/README.md](course_reporting/README.md) for CLI and instructor collection.

## Course materials and saved-field comparison

[Course instructions](course_reporting/web/instructions.html) start with the model-only
half A-bracket and a planar field, then compare Fertility and FEA field objectives.
The [classified file catalogue](course_reporting/web/supplied-files/index.html)
provides individual inputs/results and the [all-files release download](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/course-materials-2026-11-27).
The FEA loading section retains an explicit instructor placeholder.

In this source version, **Help → Course Instructions** and **Tools → Compare saved
scalar fields…** use an app-owned local service. The comparison uses common FEA
cells, accepts rigid pose changes and rejects mesh/scale mismatches. It reports
stress-to-layer-plane angles; it does not run collision checks or predict strength.
Use the matching updated source for these controls. Existing installer artifacts
retain their recorded versions; changing course notes does not rebuild installers.
See [course scope and commands](course_reporting/README.md).
