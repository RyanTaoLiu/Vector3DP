# Platform installation notes

Start with [INSTALLERS.md](INSTALLERS.md) for download, setup and relaunch steps.
Use [INSTALL.md](INSTALL.md) for system libraries and manual/source-build options.

| Platform | Automatic setup | Numerical computation | Extra tools |
|---|---|---|---|
| Windows x86-64 | EXE creates its own manager/runtime and shortcuts | CUDA when usable, otherwise CPU | No MSVC needed for the release's prebuilt accelerators |
| Linux x86-64, glibc 2.35+ | `.sh` provides Miniforge/runtime and application-menu entries | CUDA when usable, otherwise CPU | Bash, flock, core utilities, curl or wget; desktop libraries/driver |
| macOS 14+, Apple Silicon | Complete setup ZIP provides manager/runtime and user Applications launchers | CPU | Apple Command Line Tools when requested for native/docking builds |
| macOS 14+, Intel | Same setup ZIP selects the Intel profile | CPU | Apple Command Line Tools when requested for native builds |

The package selects a platform-specific dependency profile. Do not copy an
installed Conda runtime between computers, operating systems or source paths.
Use a project bundle when transferring project assets; linked project paths do
not copy data by themselves. Runtime selection is recorded in `.runtime/selection.json`.

CUDA affects numerical workers, not the graphics renderer used by a remote
desktop. A software OpenGL session may render slowly even when CUDA is available.
Mac profiles use CPU; MPS is not enabled for this pipeline.

For verification scope, read `VERIFICATION.json` and `BUILD_REPORT.json` from
the specific installer release. Policy/fixture checks, native numerical checks,
fresh dependency installation, actual GUI rendering and physical printing are
different checks; a package build does not establish all of them.
