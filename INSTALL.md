# Install the interface on Windows, Linux or macOS


This is one shared **source package**, including the offline Wiki. It is not a
prebuilt Windows executable or signed macOS app. Install dependencies on each
computer; do not copy a `.runtime` directory from another machine.

## Supported installation profiles

| Computer | Profile | Computation |
|---|---|---|
| Windows x86-64 | `win-64` | NVIDIA CUDA when usable; otherwise CPU |
| Linux x86-64, glibc 2.35+, e.g. Ubuntu 22.04/24.04 | `linux-64` | NVIDIA CUDA when usable; otherwise CPU |
| macOS 14+, Apple Silicon | `osx-arm64` | CPU |
| macOS 14+, Intel | `osx-64` | CPU, with the separately pinned legacy Torch/NumPy versions |

Windows ARM, Linux ARM, Alpine/musl and older macOS are not included profiles.
The interface needs a working desktop/OpenGL driver. CPU fallback concerns
numerical computation; it cannot replace a missing display or graphics driver.

Native Linux and Apple Silicon return logs now verify dependency/numerical checks,
and the user has launched the GUI on both. The combined archive has fresh Windows
checks; newer menu/logging changes are not retroactively labelled native passes.
Intel Mac remains unverified natively. See the scope notes in [README.md](README.md#use-and-scope).

## What to download

1. **Miniforge**, matching your actual operating system and architecture:
   [official download page](https://conda-forge.org/download/) and
   [official installation instructions](https://github.com/conda-forge/miniforge).
   Existing working Miniconda/Conda/Mamba installations can also be used. On
   Apple Silicon choose arm64, not an Intel installation running under Rosetta.
2. Optional **NVIDIA driver** on Windows/Linux if you want GPU computation:
   [official NVIDIA drivers](https://www.nvidia.com/en-us/drivers/).
   Linux users can use their distribution's NVIDIA driver package. The package
   installs the pinned PyTorch CUDA runtime; a separate CUDA Toolkit is not
   needed for these prebuilt PyTorch wheels or the CPU C++ accelerators.
3. A local **C++ compiler** for optional support-query accelerators:
   [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
   on Windows; `build-essential` on Ubuntu; Apple's command-line developer tools
   on macOS. If unavailable, `--skip-native` accepts the slower exact fallbacks.
   Apple Silicon still needs the compiler to build the required docking binding.

The installer downloads Python, Qt/PyQt, PyQtAds, PyVista/VTK, PyMeshLab, Torch,
NumPy/SciPy, libigl, TetGen, potpourri3d and the remaining dependencies from
the included Conda/pip locks. Do not replace them with an unpinned `pip install`
list. The profiles separate platform/ABI differences while keeping algorithm
source and numerical settings shared. See `installation/profiles.json`,
`installation/locks/` and their hash manifest for the exact versions.

## Windows

Follow [WINDOWS_INSTALL.md](WINDOWS_INSTALL.md) for the exact Miniforge and
Microsoft C++ installer choices, compiler verification and launch steps.

For a new Windows setup without compiling the optional support accelerators,
open **Miniforge Prompt**, change into the extracted package folder, then run:

```cmd
cd /d "C:\MultiAxisPrinting"
python setup.py --device auto --skip-native
python launch.py --installed-runtime
```

For compiled support accelerators, first install the **Desktop development
with C++** workload with **MSVC x64/x86 build tools** and a **Windows SDK**,
then omit `--skip-native`. The compiler is optional for launching this Windows
interface; NVIDIA CUDA/CPU selection is a separate choice. The full checklist
is in the Windows guide.

Equivalent wrappers: `setup_windows.cmd` and `launch_windows.cmd`.
`setup_windows_cuda.cmd` delegates to the same shared installer and accepts
`--device cpu`/`--dry-run`; it does not require CUDA. The legacy `.ps1` uses
PowerShell parameters such as `-Device cpu -DryRun`; do not mix that syntax
with the `.cmd`/Python CLI.

## Linux (Ubuntu)

Install Miniforge Linux x86-64 and initialize/activate its shell. Install desktop
libraries and a compiler using your system package manager. For Ubuntu 22.04:

```bash
sudo apt-get update
sudo apt-get install build-essential libgl1 libegl1 libopengl0 libglib2.0-0 libx11-6 libxext6 libxrender1 libsm6 libice6 libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0
```

For Ubuntu 24.04, use `libglib2.0-0t64` in place of `libglib2.0-0` in that command.
Other distributions need equivalent packages and glibc 2.35 or newer. This
source package is not an Alpine/musl build. The GUI needs a desktop session;
headless checks can run with the explicit `--headless` option.

```bash
cd "/your-folder/MultiAxisInterface"
python setup.py --device auto
python launch.py --installed-runtime
```

The wrappers `bash setup_linux.sh --device auto` and `bash launch_linux.sh`
also work and do not require ZIP-preserved executable permissions.

## macOS (Apple Silicon or Intel)

Install the native Miniforge architecture. Install Apple's developer tools:

```bash
xcode-select --install
```

Then, in the initialized Miniforge shell:

```bash
cd "/your-folder/MultiAxisInterface"
python setup.py --device auto
python launch.py --installed-runtime
```

If only `python3` is available, use it for both commands. Wrappers are
`bash setup_macos.sh` and `bash launch_macos.command`.

Both Mac profiles use **CPU**. CUDA is not available for these Mac targets;
Metal/MPS is a different backend and is not enabled for this pipeline's float64
and higher-order derivative workloads. Intel uses Torch 2.2.2/NumPy 1.26.4;
Apple Silicon uses the newer native profile. The Apple Silicon setup compiles
the pinned, hash-verified PyQtAds docking source because its required wheel is
unavailable. The Apple Silicon build and numerical loading passed on the returned M1 test. Intel Mac still needs native verification.

## CPU fallback, environment choice and recovery

`--device auto` probes real CUDA kernels, first/second derivatives and linear
solves in a child process. A failed CUDA installation/probe selects the CPU
profile. On launch, a failed or unavailable CUDA probe selects CPU and passes
that decision to Auto workers. Use `--device cpu` to force CPU. Explicit
`--device cuda` fails rather than silently ignoring your request.

Keep algorithm Device settings on **Auto**. Old projects explicitly set to
CUDA must be changed to Auto/CPU on a CPU machine. This is startup fallback,
not an automatic restart after a GPU runs out of memory during training.
The optional `profile_collision_coverage.py`/`profile_collision_training.py`
developer utilities are CUDA-specific; they are not required interface stages.

The default environment is `.runtime/<profile>`. There is no required Conda
environment name. To activate it manually, use its path:

```text
conda activate /absolute/path/to/package/.runtime/linux-64
python launch.py
```

Use `win-64`, `osx-arm64` or `osx-64` for the other profiles. On Windows quote
the drive-letter path. If you already have a complete compatible environment,
activate that environment and run `python launch.py` without `--installed-runtime`.

The installer refuses to overwrite an existing prefix. Use `--check-only` for
an installed prefix, or `--prefix /path/to/a/fresh/runtime` after an incomplete
attempt. A failed installation is never marked ready. Do not move installed
Conda environments; reuse the old runtime at its original path, or install a new environment after relocating source.

## Verify, then use

```text
python launch.py --installed-runtime --device cpu --check --headless --gui-smoke
```

For the fuller bounded acceptance suite, first activate the installed runtime:

```text
python installation/run_acceptance.py --output /path/to/a/new/acceptance-folder
```

Add `--skip-native` to that acceptance command if setup used the same option.
The tests create tiny synthetic outputs and do not operate a printer. On an
NVIDIA computer also run the launcher check with `--device cuda`. Finally,
launch the actual GUI and check the viewport, tool designer and project reopen.
Passing headless policy checks does not establish native viewport rendering.

Open `docs/index.html` for the offline Wiki. Use project bundle export to move
model/checkpoint/job assets between computers; linked paths alone do not copy
the data. Experimental surface-field and neural-support scope/export guards
remain in place. No machine-specific motion validation is implied by packaging.

## Official reference pages checked for these instructions

- [Miniforge](https://github.com/conda-forge/miniforge)
- [PyTorch installation selector](https://pytorch.org/get-started/locally/)
- [PyTorch 2.2 and Intel macOS support](https://pytorch.org/blog/pytorch2-2/)
- [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
- [NVIDIA drivers](https://www.nvidia.com/en-us/drivers/)
- [Apple Xcode tools](https://developer.apple.com/xcode/resources/)
- [Qt 5 Linux requirements](https://doc.qt.io/archives/qt-5.15/linux-requirements.html)
- [Ubuntu 22.04 GLib package](https://packages.ubuntu.com/jammy/libglib2.0-0)
- [Ubuntu 24.04 GLib package](https://packages.ubuntu.com/noble/libglib2.0-0t64)
