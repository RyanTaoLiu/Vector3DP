# Windows installation, CUDA or CPU

Follow [WINDOWS_INSTALL.md](WINDOWS_INSTALL.md) for the explicit Miniforge, MSVC
workload and SDK installation steps. Use the shared installer and profiles
described in [INSTALL.md](INSTALL.md).
Install Windows x86-64 Miniforge and optionally Microsoft C++ Build Tools.

```cmd
python setup.py --device auto
python launch.py --installed-runtime
```

Without native build tools use `python setup.py --device auto --skip-native`.
Force CPU with `--device cpu`. A requested `--device cuda` must pass the GPU
probe; Auto falls back to CPU. No particular Conda name is required:
`conda activate "C:\your-package\.runtime\win-64"` activates the default prefix.

setup_windows.cmd and setup_windows_cuda.cmd both delegate to setup.py and use
its --device/--prefix/--dry-run argument syntax. The legacy standalone PowerShell
script retains named -Device/-Prefix/-DryRun flags and rejects unknown arguments.
The former unconditional-CUDA installer is not used in this package.

The canonical reproducible dependencies are installation/profiles.json and its
hash-locked files; the older environment.yml remains a historical combined
Windows specification. Use the shared installer for this distribution.
