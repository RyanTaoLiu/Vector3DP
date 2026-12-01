# Windows CUDA or CPU selection

Use the [Windows installer](WINDOWS_INSTALL.md) for normal setup. It installs
Miniforge and the application dependencies automatically, includes verified native
accelerators and does not require MSVC or a separately installed CUDA Toolkit.

- Leave **CPU only** unchecked for automatic NVIDIA CUDA detection with CPU fallback.
- Select **CPU only** to install/use the CPU profile.
- Setup does not install a GPU driver; use an existing compatible NVIDIA driver.

For a **first manual setup**, follow [manual setup](INSTALLERS.md#manual-installation-optional)
and choose the device during its setup step. For automatic selection:

```cmd
python setup.py --device auto
```

Use `--device cpu` to force CPU. Use `--device cuda` only when CUDA is required:
an unavailable GPU/runtime then produces an error instead of silently falling back.
After setup reports success, launch with `python launch.py --installed-runtime`.
Already set up the application? Skip the first-time setup command. Use
`python setup.py --check-only --device auto` to verify the default runtime, or
launch with the recorded runtime. For a custom prefix, pass its original `--prefix`
with `--check-only`.
Keep algorithm Device controls on **Auto** for portable projects.

The manual runtime is normally `.runtime\win-64\`; automatic installers use a
version-specific attempt folder. `.runtime\selection.json` records the actual
interpreter. No environment named `windows-cuda` needs to be created or activated.

Source wrappers `setup_windows.cmd` and `setup_windows_cuda.cmd` delegate to the
shared installer. Prefer the Python commands above; the older PowerShell wrapper
has different `-Device` / `-Prefix` syntax. Use the package's pinned
`installation/profiles.json` and locks rather than an older `environment.yml`.
