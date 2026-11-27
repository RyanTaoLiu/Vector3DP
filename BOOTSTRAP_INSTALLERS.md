# Download installers for the course

These bootstrap packages carry a reviewed source snapshot of the interface, test models
and offline course pages. They download a dedicated Miniforge environment and run the existing
hash-locked dependency installer. Participants do not need an existing Python,
Miniforge, terminal configuration or MSVC installation on Windows.

Download the development prerelease from [GitHub Releases](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-preview-2026-11-27-r2).
The **MAP backend algorithms and integration** originate from
[neelotpal-d/MAP](https://github.com/neelotpal-d/MAP); the **GUI and existing FEA**
retain their [MultiAxisPrinting authorship](AUTHORS.md). The Windows setup screen
has explicit source links; macOS setup prints them before confirmation. Both
install the tested backend snapshot from a fixed MAP release when needed.
`MAP_BACKEND_LOCK.json` pins its ZIP SHA256, size and complete source inventory;
changed existing source is preserved and blocks replacement. Setup caches the
verified backend; normal launch and check-only do not download code. `SOURCE_ATTRIBUTION.txt` accompanies the
release/Mac package. See [backend delivery and offline installation](MAP_BACKEND_DOWNLOAD.md).
Use `application.zip` plus its locked MAP backend ZIP for the exact installed
source, and `SHA256SUMS.txt` to check the frontend downloads. GitHub's automatic
tag-source archives can differ from these reviewed snapshots.

## Windows

Before opening a downloaded installer, read [Download security prompts](DOWNLOAD_SECURITY.md).
For a trusted SmartScreen unrecognized-app warning, use **More info → Run anyway**
when offered. Report named antivirus detections rather than assuming a false positive.

1. Open `MultiAxisPrinting-Setup-Windows.exe`.
2. Keep the suggested per-user installation folder, or choose a writable folder.
3. Select **CPU only** for the smaller CPU installation, or leave it unchecked
   for automatic NVIDIA CUDA detection with CPU fallback.
4. Click **Install / Check**, review the installation prompt and continue.
5. Keep the setup window open while dependencies download and checks run.
6. After setup passes, click **Launch interface**. Desktop and Start-menu
   shortcuts open the interface and the offline course instructions later.

Setup does not install or change a GPU driver. Windows now installs two verified
prebuilt C++ support-query accelerators by default. Participants need no MSVC
compiler or separate CUDA Toolkit. Binary hashes, matching C++ source hashes,
Windows x64 format, serial/parallel support queries and exact cache reuse are
checked before activation. Failed native verification prevents a ready marker;
the slower exact fallback is an explicit `--skip-native` source/helper option.
The OpenMP runtime comes from the pinned Conda environment, not a compiler install.
Successful runtime selection is recorded only after the shared installer checks
pass. **Repair using a fresh runtime** retains earlier runtime attempts.

Default application data: `%LOCALAPPDATA%\MultiAxisPrinting`. Each source release
gets a separate `versions` folder. Logs are named `setup-*.log` beside that
folder. Launch errors are recorded in the installed version's `.runtime/launch.log`.

## macOS

If Apple cannot verify the download, click **Done**, then use **System Settings →
Privacy & Security → Open Anyway** for that file. For the trusted `.command`
alternative, type `bash` and a space in Terminal, drag the script in, and press
Return. Keep the complete extracted ZIP together. See [the full steps](DOWNLOAD_SECURITY.md).

1. Extract the complete `MultiAxisPrinting-Setup-macOS.zip`.
2. Open `Install MultiAxisPrinting.app`. It opens a progress session in Terminal.
   The accompanying `.command` file runs the same setup.
3. Press Return to confirm installation.
4. On Intel and Apple Silicon, if Apple Command Line Tools are missing, setup opens
   Apple's installer to build the support-query accelerators. Apple Silicon also
   compiles the pinned docking binding.
   Complete Apple's prompts and then return to setup.
5. After checks pass, open **MultiAxisPrinting.app** in your user Applications
   folder. **MultiAxisPrinting Instructions.app** opens the local course guide.

Apple Silicon and Intel Macs use their separate pinned CPU profiles. macOS 14+
is required. The bootstrap reopens itself with native Apple Silicon architecture
if it was initially started under Rosetta. Existing system Python and shell
configuration are preserved. Default data and logs are under
`~/.local/share/multiaxisprinting`; app shortcuts are under `~/Applications`.

Both Mac architectures now enable the C++ BVH and exact point cache by default.
Setup uses matching prebuilt assets when bundled, otherwise stages a local build
and runs the same numerical checks before activation. The Mac build uses the
pinned Conda OpenMP runtime when supported; a reported serial C++ build is the
fallback if that compiler cannot build with OpenMP. Layer processes can still
run concurrently. `--skip-native` explicitly opts into slower array fallbacks.

### Linux installer

Download [MultiAxisPrinting-Setup-Linux.sh](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-linux-preview-2026-11-27/MultiAxisPrinting-Setup-Linux.sh), open Terminal, and run:

```bash
bash "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"
```

Use the actual downloaded file path if different. Press Return to install.
No existing Python, Miniforge or Conda installation is needed. Setup checks its
embedded application, downloads and verifies Miniforge, then creates the pinned
application environment and checks CUDA/CPU and native accelerators.

After **Setup passed**, open **MultiAxisPrinting** from the application menu.
**MultiAxisPrinting Instructions** opens the local course guide. You can also
run `bash "<application-root>/Launch MultiAxisPrinting.sh"` from Terminal.
The installer prints the exact source, launch and log paths.

Default installation base: `${XDG_DATA_HOME:-~/.local/share}/multiaxisprinting`
(normally `~/.local/share/multiaxisprinting`). `current-app.txt` there records
the active version under `versions/`. Menu entries are in
`${XDG_DATA_HOME:-~/.local/share}/applications`; this does not create a Desktop icon.

Requires Linux x86-64, glibc 2.35+ (for example Ubuntu 22.04+), Bash, `flock`
(util-linux), standard core utilities, and `curl` or `wget`. The GUI needs a
working desktop/OpenGL driver and the system libraries listed in `INSTALL.md`.
The installer uses verified prebuilt support-query accelerators and does not
install system packages or GPU drivers.

<details>
<summary>Linux installer options and repair</summary>

```bash
bash MultiAxisPrinting-Setup-Linux.sh --device cpu
bash MultiAxisPrinting-Setup-Linux.sh --destination "$HOME/Applications/MultiAxisPrinting"
bash MultiAxisPrinting-Setup-Linux.sh --headless --no-shortcuts
bash MultiAxisPrinting-Setup-Linux.sh --fresh
bash MultiAxisPrinting-Setup-Linux.sh --plan
bash MultiAxisPrinting-Setup-Linux.sh --verify-payload
```

`--headless` performs installation/checks without prompts and uses offscreen Qt
checks. `--fresh` retains earlier runtime attempts and creates a new one. A repeated
normal setup checks/reuses the recorded runtime. `--plan` and `--verify-payload`
do not install anything. Installation logs are `setup-*.log` in the base folder;
launcher output is `<application-root>/.runtime/launch.log`.

</details>

## Current validation limits

These are development installers. They are not code-signed/notarized releases.
The Windows C# installer compiles, and automated tests cover platform selection,
runtime containment, download metadata, failure/repair behavior and app-shortcut
generation. The build verifies the complete source manifest and the Mac ZIP.

Read each release's `BUILD_REPORT.json` for executable self-test and payload
verification results. The Windows accelerator assets have native numerical and
compiler-free installation tests; that is separate from a complete fresh
Windows dependency download/install, which remains unverified. Native macOS
bootstrap installation, Finder app launch, Apple tool-install prompts and
signing/notarization also require Mac testing. Do not treat compilation or a
download-free self-test as a successful clean-machine installation.
Linux's prebuilt and source-build routes have native checks on Ubuntu 22.04;
the new Mac OpenMP/default-install route has contract tests, not a fresh native
Mac pass. Earlier returned Apple Silicon logs verify the prior serial build.

## Build from source

On the build machine, prepare the Windows DLL assets with MSVC once:

```cmd
python installation\build_windows_native.py --work C:\builds\native-assets-unique
```

On Linux or a Mac build machine use `python installation/build_native_assets.py
--work <fresh-staging-folder>`. It builds only that native OS/CPU's assets and
runs the real probe before writing the distributable files. Mac Intel and Apple
Silicon builds remain distinct. Every bundled platform's source/binary hashes
and PE/ELF/Mach-O architecture are checked by the installer-package builder.

Then commit the intended source/assets and update `SOURCE_MANIFEST.json`, and run:

```cmd
python installation\bootstrap\build_installers.py --output C:\builds\MultiAxisPrinting
```

The builder uses committed `HEAD`, so unsaved interface settings or other
working-copy edits cannot leak into the default payload. An explicit reviewed
`--source-archive snapshot.zip` is also supported: every file must be hashed by
the archive's source manifest and the build report labels it as a verified
snapshot rather than a commit. No working-tree commit is made automatically.
The Windows build refuses missing, stale or damaged prebuilt accelerators.
It validates every source hash,
embeds the payload in the Windows executable and includes it in the Mac setup
ZIP. It uses the Windows .NET Framework C# compiler; no PyInstaller or additional
Python packaging dependencies are needed. Use `--no-windows` to build only the
Mac ZIP, or `--no-macos` for Windows only. `--no-exe-self-test` is available for restricted build
hosts and explicitly records that executable testing was not performed.

The Windows executable supports `--self-test` (checks embedded payload and path
handling without downloads), `--extract-only <folder>` (extracts source without
installation), and `--headless --destination <folder> --device cpu --no-shortcuts`
for a clean test installation. Run those tests on an approved Windows test
machine before distribution to participants.

## Download provenance

Miniforge version and SHA-256 hashes are pinned in
`installation/bootstrap/downloads.json`, using the official
[conda-forge release](https://github.com/conda-forge/miniforge/releases/tag/26.9.4-2).
Each bootstrap checks the downloaded installer before executing it. Application
dependencies continue to use `installation/profiles.json` and its existing
Conda/pip locks. The frontend payload is bundled; setup obtains its MAP backend from the
fixed release specified by the included lock.

For a reproducible Linux build, extract **application.zip** from the Linux release and run its included builder with `python installation/bootstrap/build_installers.py --linux --no-windows --no-macos --source-archive <path-to-application.zip> --output <new-output-folder>`. The generated `.sh` embeds and verifies that complete source archive. Linux payloads must include the matching setup CLI; incompatible source checkouts are rejected before an installer is generated.
