# Installation reference: Windows, Linux and macOS

For normal installation, use the [automatic installer guide](INSTALLERS.md).
All three platform installers provide Miniforge/Python and install the application's
dependencies. Manual Miniforge setup is only needed when choosing the source ZIP.

## Supported computers

| Computer | Application profile | Numerical device |
|---|---|---|
| Windows x86-64 | `win-64` | NVIDIA CUDA when usable; otherwise CPU |
| Linux x86-64 with glibc 2.35+, such as Ubuntu 22.04/24.04 | `linux-64` | NVIDIA CUDA when usable; otherwise CPU |
| macOS 14+, Apple Silicon | `osx-arm64` | CPU |
| macOS 14+, Intel | `osx-64` | CPU, with its separate pinned package versions |

Windows ARM, Linux ARM, Alpine/musl and older macOS are not included profiles.
The GUI requires a working desktop/OpenGL driver. CUDA support for computation
does not determine whether a remote desktop has hardware-accelerated graphics.
Mac profiles do not enable CUDA or Metal/MPS for this pipeline.

## Compilers and drivers

| Route | What you need |
|---|---|
| Default Windows or Linux release installation | Included, verified C++ support-query binaries; no MSVC or Linux C++ compiler is needed. |
| Default Mac installation | Apple's Command Line Tools when requested. Mac setup builds the support-query helpers if no matching binary is bundled; Apple Silicon also builds its docking binding. |
| Rebuild native helpers from source | A compiler for that OS/CPU. This is an advanced route, not the default installation. |
| NVIDIA computation on Windows/Linux | A compatible installed NVIDIA driver. Setup installs the pinned PyTorch CUDA runtime, not a GPU driver. A separate CUDA Toolkit is unnecessary for these wheels and CPU support-query helpers. |

The Miniforge used by the automatic installers is separate from any system or
existing user installation. The application runtime is also separate from the
Miniforge manager. Setup does not change system Python or shell configuration.

## Linux desktop libraries

On an ordinary desktop these may already be installed. If Qt/OpenGL reports a
missing system library, ask the administrator to install the equivalent packages.
The Linux installer does not run a system package manager. For Ubuntu 22.04:

```bash
sudo apt-get update
sudo apt-get install libgl1 libegl1 libopengl0 libglib2.0-0 libx11-6 libxext6 libxrender1 libsm6 libice6 libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0
```

On Ubuntu 24.04 use `libglib2.0-0t64` instead of `libglib2.0-0`. A compiler package
such as `build-essential` is needed only for an explicit source rebuild, not for
the release's prebuilt support accelerators.

If a remote session uses a software OpenGL renderer, the viewport may be slow
even while CUDA training works. CPU numerical fallback does not repair a missing
display or graphics driver. Headless checks are separate from actual GUI rendering.

## Manual setup and environments

Follow the [numbered manual setup](INSTALLERS.md#manual-installation-optional).
Use the interface repository's shared **main** source ZIP or a **main** clone
on any supported operating system. An existing complete release-ZIP folder also works. Use the folder containing `setup.py` and `launch.py`; it must
include the matching native assets and dependency locks. Reuse existing Conda.
For a first installation, run setup:

```text
python setup.py --device auto
```

After **Setup passed**, launch:

```text
python launch.py --installed-runtime
```

`setup.py` creates the Python 3.10 application environment. Its default prefix is
`.runtime/<profile>/`. An automatic installer instead uses a versioned application
root and a unique `.runtime/<profile>-<attempt>/` prefix. In both cases,
`.runtime/selection.json` records the interpreter actually selected. It is a path-based
environment; do not assume a name such as `windows-cuda` can be activated.

For an existing source installation, check it without repeating installation:

```text
python setup.py --check-only
python launch.py --installed-runtime --check --headless --gui-smoke
```

The second command checks Qt without an interactive display; it does not verify
actual viewport rendering. For a custom `--prefix`, pass that same prefix to
`setup.py --check-only`. Keep the environment at its original path.

## Device choice

`--device auto` probes CUDA kernels, derivatives and linear solves. If CUDA cannot
be installed or used, Auto selects CPU. `--device cpu` forces CPU; explicit
`--device cuda` fails if CUDA is unavailable. Keep algorithm Device settings on
**Auto** when moving projects between GPU and CPU computers. An explicit CUDA
setting in a saved job must be changed on a CPU-only machine. Startup fallback
does not restart a training run automatically after a GPU runs out of memory.

## Optional native source builds

Use a fresh manual runtime prefix if an environment already exists:

```text
python setup.py --device auto --native-mode build --prefix .runtime/source-build
```

Windows source builds require Microsoft C++ Build Tools, the **Desktop development
with C++** workload and a Windows SDK. Linux source builds need an appropriate C++
compiler. Mac source builds need Apple's Command Line Tools. To explicitly use
the slower exact array fallbacks, manual setup supports `--skip-native`; this is
not needed merely because a Windows/Linux compiler is absent.

## Dependencies, downloads and verification

`installation/profiles.json`, `installation/locks/` and their hash manifest pin
the Python/native packages. `MAP_BACKEND_LOCK.json` pins backend source. Normal
launch does not fetch code or install dependencies. Read
[backend/offline-source instructions](MAP_BACKEND_DOWNLOAD.md) and
[download prompts](DOWNLOAD_SECURITY.md) when applicable.

Each installer release supplies `VERIFICATION.json` and `BUILD_REPORT.json`.
They distinguish package/fixture/native checks from fresh dependency installation,
actual GUI rendering and physical printing. Use those records for the version
you downloaded; successful compilation is not a fresh-machine installation test.

Official references: [Miniforge](https://github.com/conda-forge/miniforge#install),
[NVIDIA drivers](https://www.nvidia.com/en-us/drivers/),
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/),
[Apple developer tools](https://developer.apple.com/xcode/resources/),
[Qt Linux requirements](https://doc.qt.io/archives/qt-5.15/linux-requirements.html),
[Ubuntu 22.04 GLib](https://packages.ubuntu.com/jammy/libglib2.0-0),
[Ubuntu 24.04 GLib](https://packages.ubuntu.com/noble/libglib2.0-0t64).
