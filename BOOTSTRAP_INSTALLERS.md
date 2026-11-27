# Installer packages and reproducible builds

For installation, launch, files and repair, use [INSTALLERS.md](INSTALLERS.md).
It covers the Windows EXE, macOS setup ZIP and automatic Linux `.sh` installer.
All install a dedicated manager/runtime; manual Miniforge setup is unnecessary
for those routes. Download prompts are described in [DOWNLOAD_SECURITY.md](DOWNLOAD_SECURITY.md).

## Match source to the release

Each release includes the `application.zip` used by its installer. The ZIP's
`SOURCE_MANIFEST.json` hashes its complete source inventory; `MAP_BACKEND_LOCK.json`
identifies its separate backend archive. Use that named ZIP when reproducing a
release. A GitHub tag-source ZIP or a developer checkout can contain different files.

The builder validates source inventory and bundled native binary/source hashes
before packaging. Linux builds also require the matching setup CLI. An incompatible
source checkout is rejected rather than silently packaged as a working installer.

## Build a Linux installer

Extract the matching release's `application.zip`, then run its included builder:

```text
python installation/bootstrap/build_installers.py --linux --no-windows --no-macos --source-archive /absolute/path/to/application.zip --output /absolute/path/to/new-build
```

Run the command from the extracted application folder. Choose a fresh output folder.
The generated `.sh` embeds the application ZIP, pins official Miniforge and
verifies both downloads and source before installation. `--linux` is opt-in;
existing Windows/Mac build targets remain separate.

## Build Windows or Mac packages

From a matching extracted source package:

```text
python installation/bootstrap/build_installers.py --no-macos --source-archive /absolute/path/to/application.zip --output /absolute/path/to/new-windows-build
python installation/bootstrap/build_installers.py --no-windows --source-archive /absolute/path/to/application.zip --output /absolute/path/to/new-mac-build
```

Windows compilation must run on Windows with the .NET Framework C# compiler, or
an explicit supported `--csc` path. The package builder verifies the Windows
accelerator assets; participants installing the resulting EXE do not need MSVC.
Mac ZIP packaging is separate from native Mac execution/signing/notarization.
The builder without `--source-archive` uses committed `HEAD`; working-tree edits
are not included automatically.

For native asset development, use the matching package's
`installation/build_windows_native.py` or `installation/build_native_assets.py`
on the actual target OS/CPU. Keep Intel and Apple Silicon assets distinct.
Source rebuild tools need that platform's compiler; normal Windows/Linux release
installation uses verified prebuilt assets instead.

## Build and test records

`BUILD_REPORT.json`, `release.json`, `SHA256SUMS.txt` and `VERIFICATION.json`
record source identity, hashes and validation scope. A Windows compilation,
Mac ZIP integrity pass or Linux shell/payload check is not a complete fresh-machine
installation or a physical print test. `--no-exe-self-test` records executable
testing as not performed; it must not be reported as a successful EXE launch.

Miniforge URLs and SHA256 values are pinned in
`installation/bootstrap/downloads.json`; dependency versions come from
`installation/profiles.json` and its locks. Setup does not fetch changing code
from a branch, alter system Python, install GPU drivers or delete earlier runtimes.
