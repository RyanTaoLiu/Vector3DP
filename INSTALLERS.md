# Install MultiAxisPrinting

Download the [installation packages](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-preview-2026-11-27-r2).

| Platform | Package | Start |
|---|---|---|
| Windows x86-64 | `MultiAxisPrinting-Setup-Windows.exe` | Open setup, select **Install / Check**, then **Launch interface**. |
| macOS 14+, Apple Silicon or Intel | `MultiAxisPrinting-Setup-macOS.zip` | Extract the entire ZIP and open **Install MultiAxisPrinting.app**. After setup, open **MultiAxisPrinting.app** in your user Applications folder. |
| Linux x86-64 | `application.zip` | Extract into a new folder and follow **INSTALL.md** inside it. |

Windows/macOS setup creates a dedicated Miniforge/Python environment and installs
the pinned dependencies. Mac setup may request Apple Command Line Tools.
Windows/Linux use NVIDIA CUDA when available, with CPU fallback; Mac profiles use CPU.

## MAP backends

Setup installs the exact [MAP backend release](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27-r2)
specified by `MAP_BACKEND_LOCK.json`. It verifies the archive and every member
before installing the component folders. Normal launch and check-only use the
installed files without a download. Source files that differ from the lock are
preserved; install into a new folder rather than overwriting custom changes.

For offline backend installation, download the matching MAP ZIP and run this
from the extracted interface folder before normal setup:

```text
python map_backend.py --archive /path/to/MAP-backends-2026-11-27-r2.zip
```

## Manual/source installation (fallback)

Extract `application.zip` from the same release. Open a native-architecture
Miniforge/Conda terminal there and follow its `INSTALL.md` and dependency profiles:

```text
python setup.py --device auto
python launch.py --installed-runtime
```

Use `application.zip` and its locked backend ZIP for the matching source version.
Check downloaded files against `SHA256SUMS.txt`. Read `DOWNLOAD_SECURITY.md` in
the package for operating-system download prompts, and `VERIFICATION.json` for
validation coverage and platform limitations.

Backend algorithms and integration: [MAP](https://github.com/neelotpal-d/MAP).
GUI and existing FEA: [MultiAxisPrinting](https://github.com/RyanTaoLiu/MultiAxisPrinting/tree/dev2).
See the included authorship, third-party notices and licence information.
