# Windows installation and launch

## Recommended: automatic installer

1. Download [MultiAxisPrinting-Setup-Windows.exe](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27-r2/MultiAxisPrinting-Setup-Windows.exe).
2. Open it and keep the default per-user destination, or choose a writable folder.
3. Leave automatic CUDA/CPU selection enabled, or select **CPU only**.
4. Select **Install / Check** and wait for **Setup passed**.
5. Select **Launch interface**. On later visits, use the **MultiAxisPrinting**
   Desktop or Start-menu shortcut. **MultiAxisPrinting Instructions** opens the guide.

This route installs its own Miniforge/Python environment. It includes verified
support-query C++ binaries, so **MSVC, a separate CUDA Toolkit and manual Conda
activation are not required**. A GPU driver must already be installed if CUDA
computation is wanted. See [download prompts](DOWNLOAD_SECURITY.md) if Windows
blocks the downloaded file.

## Manual/source fallback

Use the [numbered manual setup](INSTALLERS.md#manual-installation-optional), including
its named source ZIP. Install Miniforge Windows x86-64 once, then open
**Miniforge Prompt** from Start. For an application extracted to your user folder:

```cmd
conda activate base
cd /d "%USERPROFILE%\MultiAxisPrinting"
python setup.py --device auto
python launch.py --installed-runtime
```

Use your actual extracted path. Setup creates `.runtime\win-64\`, installs the
pinned packages and verifies its prebuilt accelerators. It does not install the
application's dependencies into `base`. On later visits activate `base`, change
to the same folder and run only the launch command.

For deliberate application-environment activation after setup:

```cmd
cd /d "%USERPROFILE%\MultiAxisPrinting"
conda activate ".\.runtime\win-64"
python launch.py
```

The environment is identified by a path, not a required Conda name. For a custom
prefix, use the interpreter/environment path recorded in `.runtime\selection.json`.

## Find installed files and repair

The automatic installer's default base is `%LOCALAPPDATA%\MultiAxisPrinting`.
Versioned source is under `versions\<release-id>\`. Shortcut **Properties** shows
the exact `--launch` root and **Start in** folder; do not select a version by date.
Starter models are in `MultiAxisPrinting-dev\data\mesh\`. Use **File → Run reports…**
inside the interface for run outputs. Project saves and final exports use your
selected destination.

Automatic setup logs are `setup-*.log` in the installation base; launch errors
are in the selected version's `.runtime\launch.log`. To repair that version,
open the same installer, keep its destination, select **Repair using a fresh
runtime**, then **Install / Check**. Earlier runtime attempts are retained.
For a new release, install it as its own version and retain saved projects and
their referenced data. See [updating](UPDATE_INTERFACE.md).

## Optional: compile the native helpers yourself

This is unnecessary for the normal Windows release. For an explicit source build,
install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/),
select **Desktop development with C++**, and keep the x64/x86 MSVC compiler and a
recommended Windows SDK. The full Visual Studio IDE is unnecessary. From the
application folder use a fresh prefix:

```cmd
python setup.py --device auto --native-mode build --prefix ".runtime\win-64-source-build"
```

To check the compiler itself, run `cl` in **x64 Native Tools Command Prompt**.
This is separate from CUDA selection. `--skip-native` is an explicit slower
fallback for manual setup, not the standard route for machines without MSVC.
