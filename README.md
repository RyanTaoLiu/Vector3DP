# Vector3DP

<!-- BEGIN INTERFACE INSTALLERS -->
**Installer packages:** [Windows](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01) · [macOS](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01) · [Linux](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01).
See [Install and launch](#install-and-launch) below.
<!-- END INTERFACE INSTALLERS -->

Vector3DP is the primary repository for the cross-platform interface for FEA, slicing, support generation, toolpaths and
export, using MAP backend algorithms. Use the installation packages below for
initial setup. The installed application and existing installer filenames use the MultiAxisPrinting name.

## Install and launch

### Recommended: use the installation packages

Choose the installer for your operating system from the table below.

**Installer blocked by a security warning?** Open the instructions before running setup: [Windows / SmartScreen](DOWNLOAD_SECURITY.md#windows) · [macOS / Gatekeeper](DOWNLOAD_SECURITY.md#macos) · [Linux / permissions and launcher prompts](DOWNLOAD_SECURITY.md#linux). Each section includes exact steps and official references.

| Platform | Package | Install and launch | Security help |
|---|---|---|---|
| Windows x86-64 | [MultiAxisPrinting-Setup-Windows.exe](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Windows.exe) (recommended) · [Manual setup](https://github.com/RyanTaoLiu/Vector3DP/blob/main/WINDOWS_INSTALL.md#manual-setup) | Open the EXE, choose **Install / Check**, then **Launch interface**. Use the installed shortcut on later launches. | [Installer blocked?](DOWNLOAD_SECURITY.md#windows) |
| macOS 14+, Apple Silicon or Intel | [MultiAxisPrinting-Setup-macOS.zip](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-macOS.zip) | Extract the entire ZIP. Use the `.app` wrapper or the Terminal `.command` entry point; see the Mac setup note below. | [Installer blocked?](DOWNLOAD_SECURITY.md#macos) |
| Linux x86-64 | [MultiAxisPrinting-Setup-Linux.sh](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Linux.sh) | Run `bash MultiAxisPrinting-Setup-Linux.sh` in Terminal, then open **MultiAxisPrinting** from the application menu. | [Installer blocked?](DOWNLOAD_SECURITY.md#linux) |

**Mac installer: two entry points, the same setup.** **Install MultiAxisPrinting.app** is a clickable wrapper that opens Terminal. **Install MultiAxisPrinting.command** runs the same installer through Bash. Both install the same code, dependencies and destination. If Finder reports **“The file can’t be found”** for the `.app`, open Terminal, type `bash` followed by a space, drag **Install MultiAxisPrinting.command** into Terminal, and press Return. Keep the complete extracted folder together: the `.command` uses the installer and payload inside the `.app` bundle. After setup, launch **MultiAxisPrinting.app** from `~/Applications`; that is the installed application, not the installer.


Vector3DP source and release downloads are public.

Course notes can be refreshed independently; see the course-notes section below.

**Windows, macOS and Linux installers:** setup creates a dedicated Miniforge/Python
environment and installs the pinned dependencies. You do not need to install
Conda/Python separately or activate an environment manually. Mac setup may request
Apple Command Line Tools. Windows/Linux use verified prebuilt native accelerators
and select usable NVIDIA CUDA with CPU fallback; Mac profiles use CPU.

Linux download: [installer and installation notes](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01).
Run `bash "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"` using the path to
your downloaded file. See [Linux setup details](INSTALLERS.md#linux-installer).

First setup downloads the exact tested backend from the public
[MAP release](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27-r2),
checks its hashes and keeps it locally. Normal launch does not download code.
Read the [package installation notes](https://github.com/RyanTaoLiu/Vector3DP/blob/main/INSTALLERS.md)
for prerequisites and offline backend installation. These are development releases. See the
[Windows verification](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json) · [macOS verification](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json) and [Linux verification notes](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json) for tested scope and fresh-install limits. For blocked downloads or launch prompts, use the
[security help above](DOWNLOAD_SECURITY.md); it is available before installation.

The three installer downloads above now share the **1 December 2026** source refresh.
Downloading or installing an earlier release does not update it when `main` changes.
Existing Mac users affected by deleted-widget errors can use the [Mac UI updater](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Mac-UI-Fix-20261201.zip) without reinstalling dependencies.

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

**1. Already have Anaconda or Miniforge? Skip installing Conda and reuse it.**
Otherwise, use the [Miniforge instructions](INSTALLERS.md#step-1-install-miniforge-once).
On Windows, [manual setup with automatic Python download](https://github.com/RyanTaoLiu/Vector3DP/blob/main/WINDOWS_PORTABLE_STEPS.md) is also
available without an existing Git, Python or Conda installation.

**2. Get the application files: ZIP or clone.**

Choose one method. **Already have the application files? Skip downloading and use that folder.**

| Method | Do this |
|---|---|
| Source ZIP — all platforms | [Download the main source ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip), or select **main > Code > Download ZIP** in the interface repository. Extract it. |
| Git clone | Run the command below in the folder where you keep source code. |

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
the bundled test models are retained. See [LICENSE](LICENSE) for the existing
repository licence and [LICENSE_STATUS.md](LICENSE_STATUS.md) for component terms and notices.

## Current course notes: all platforms

**Course notes are shared across Windows, macOS and Linux.** The current notes, screenshots and exercise links are maintained in the [course source](https://github.com/RyanTaoLiu/Vector3DP/tree/main/course_reporting). For notes-only changes, [refresh the course reading copy](https://github.com/RyanTaoLiu/Vector3DP/blob/main/COURSE_NOTES.md) without reinstalling the application. Installer downloads retain the application and offline guide snapshot recorded for their release.

## Course instructions (offline)

Open **Help → Course Instructions** in the desktop interface, or use `open_course_windows.cmd`, `open_course_macos.command` or `open_course_linux.sh`. You can also open [the course guide](course_reporting/web/instructions.html) directly. Begin with the [supplied files grouped by exercise](course_reporting/web/supplied-files/index.html); see [saving and comparing results](course_reporting/README.md). Keep the complete extracted folder together. Reading the guide needs no Python setup, server, login or submission.

## Course reports

Use **File → Export Course Result…** to save a local comparison report and ZIP backup from your current scene. Choose the exercise and scene items, and record which stages you generated, loaded or refined. Keep the original working project and linked jobs for continued computation. Open the report HTML, or load `result.course.json` on the [Reports and plots page](course_reporting/web/index.html). No participant ID, account or submission is required. See [saving and comparing results](course_reporting/README.md).

## Course materials and saved-field comparison

[Course instructions](course_reporting/web/instructions.html) start with the model-only
half A-bracket and a planar field, then compare Fertility and FEA field objectives.
The [classified file catalogue](course_reporting/web/supplied-files/index.html)
provides individual inputs/results and the [all-files release download](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/course-materials-2026-11-27).

In this source version, **Help → Course Instructions** and **Tools → Compare saved
scalar fields…** use an app-owned local service. The comparison uses common FEA
cells, accepts rigid pose changes and rejects mesh/scale mismatches. It reports
stress-to-layer-plane angles; it does not run collision checks or predict strength.
Use the matching updated source for these controls. Existing installer artifacts
retain their recorded versions; changing course notes does not rebuild installers.
See [course scope and commands](course_reporting/README.md).
