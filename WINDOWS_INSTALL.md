# Windows setup

Choose one method:

1. **EXE installer — recommended:** download, install and launch.
2. **Manual setup:** use your existing source files and Conda, or download what is missing.

Both methods install and check the native accelerators automatically.

<a id="recommended-automatic-installer"></a>
## EXE installer (recommended)

1. [Download the Windows installer](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Windows.exe). Sign in to GitHub with repository access if needed.
2. Open it and choose **Install / Check**. Wait for **Setup passed**.
3. Choose **Launch interface**.
4. Open **Help > Course Instructions**.

Already installed? Skip installation and use the existing **MultiAxisPrinting** shortcut.
If Windows blocks the file, see [help with download warnings](DOWNLOAD_SECURITY.md).

<a id="alternative-setup-when-the-windows-exe-cannot-be-used"></a>
<a id="manualsource-fallback"></a>
## Manual setup

**1. Get the application files. Already have them? Skip downloading.**

Choose one source:

| Method | Do this |
|---|---|
| Source ZIP — all platforms | [Download the dev2 source ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip), or select **main > Code > Download ZIP** in the interface repository. Extract it. |
| Git clone | Run the command below if Git is available. Otherwise choose a ZIP. |

The same source ZIP or clone is used on Windows, macOS and Linux. Setup selects
the matching environment and accelerators. Already have a complete folder from
a release file named `application.zip`? Use it and skip downloading again.

```text
git clone --depth 1 --single-branch --branch main https://github.com/RyanTaoLiu/Vector3DP.git
```

Use the folder containing **setup.py**, **launch.py** and **MultiAxisPrinting-dev/**.
A GitHub ZIP normally adds an outer `Vector3DP-main` folder: open that
inner application folder. Sign into GitHub if requested. Keep existing projects
and other installations in their own folders.

**2. Have Anaconda or Miniforge already? Skip installing Python/Conda.**

- **Yes:** open **Anaconda Prompt** or **Miniforge Prompt** and continue below.
- **No:** follow [manual setup with automatic Python download](https://github.com/RyanTaoLiu/Vector3DP/blob/main/WINDOWS_PORTABLE_STEPS.md).
  Use the application folder from step 1; skip that guide's application download
  and extraction steps. Git is not needed when using a ZIP.

**3. Set up the application environment. Already set up this folder? Check it instead.**

In the Conda prompt, use your actual application path:

```cmd
conda activate base
cd /d "C:\path\to\MultiAxisPrinting"
```

For a first setup, run:

```cmd
python setup.py --device auto
```

If this folder already has its application runtime, use this instead:

```cmd
python setup.py --check-only --device auto
```

Wait for **Setup passed**. Setup reuses your Conda installation to create a
separate application environment; it does not put application packages into `base`.
If setup or checking fails, stop and keep the error output and existing files.

**4. Launch. If this copy is already open, skip launching it again.**

```cmd
python launch.py --installed-runtime
```

Open **Help > Course Instructions**. On later visits, open the same Conda prompt,
activate `base`, change to the same folder and run only the launch command.
Skip downloads and setup after a successful installation.

For course notes only, use [course-note updates](COURSE_NOTES.md).

<details>
<summary>Troubleshooting and other options: PowerShell, custom environments, repair and native builds</summary>

The checks above assume the default runtime created by this recipe. If you used
a custom runtime prefix, pass that original `--prefix` with `--check-only`.
Use `--device cpu` for deliberate CPU use. Keep the application and its runtime
at their original paths. The source ZIP and clone use the same setup entry point
as the application ZIP; use the **main** source rather than an unrelated branch.

For blocked downloads, checksums and Windows messages, see
[download/security help](DOWNLOAD_SECURITY.md). Keep organization protections enabled.

## Download and set up from PowerShell with Git

Use these steps instead of the application EXE. Do each step once; skip the
work only when the check below confirms it is already done. These commands
use the default runtime for this source installation.

**1. Open PowerShell and choose your paths.**

```powershell
$condaPython = "$env:LOCALAPPDATA\anaconda3\python.exe"
$appFolder = Join-Path $env:USERPROFILE "MultiAxisPrinting-SourceTest"
```

Use the Python inside your existing 64-bit Anaconda/Miniforge installation.
If it is elsewhere, change `$condaPython`. If MultiAxisPrinting was already
downloaded using this recipe, set `$appFolder` to that same folder.

**2. Check Git. If a version is printed, skip installing Git.**

```powershell
git --version
```

If Git is missing, obtain it through your approved software route, reopen
PowerShell and repeat steps 1 and 2. Git is already available on the current
course-development Windows PC.

**3. Check Conda. If a version is printed, skip installing Conda.**

```powershell
& $condaPython -m conda --version
```

If that path does not exist, first point `$condaPython` at another existing
Conda installation. If no Conda installation exists, follow the
[manual prerequisites](INSTALLERS.md#manual-installation-optional) or your
organization's approved software route, then repeat steps 1 and 3. An ordinary
system Python alone does not provide the required environment manager.

**4. Download the application source. If already downloaded, skip the clone.**

```powershell
if (-not (Test-Path -LiteralPath $appFolder)) {
    git clone --depth 1 --single-branch --branch main https://github.com/RyanTaoLiu/Vector3DP.git "$appFolder"
    if ($LASTEXITCODE -ne 0) { throw "Download failed. Stop and resolve the Git error." }
}
if (-not (Test-Path -LiteralPath (Join-Path $appFolder "setup.py")) -or
    -not (Test-Path -LiteralPath (Join-Path $appFolder "launch.py"))) {
    throw "This is not a complete application folder. Keep it and choose a new destination."
}
Set-Location -LiteralPath $appFolder
```

Git may ask you to sign in to GitHub; your account needs repository access.
Reuse only your intended MultiAxisPrinting source folder. An existing folder
alone does not prove that a download completed. Keep projects, local source edits
and other versions in their existing folders; the commands do not replace them.

**5. Set up the environment. If one exists, check it instead of reinstalling.**

```powershell
if (Test-Path -LiteralPath ".runtime\win-64") {
    & $condaPython setup.py --check-only --device auto
} else {
    & $condaPython setup.py --device auto
}
if ($LASTEXITCODE -ne 0) { throw "Setup or verification failed. Keep the error output and stop here." }
```

Wait for **Setup passed**. A new setup downloads pinned Python/dependencies,
installs the supplied native helpers, selects CUDA or CPU and records the
interpreter. An existing runtime is checked rather than reinstalling its
dependencies. If a check fails, keep the existing files and report the error;
do not delete the runtime or repeatedly install over it. For a custom runtime
prefix, use its original `--prefix` with `--check-only` rather than this default
prefix check. Use `--device cpu` instead of `--device auto` for deliberate CPU use.

**6. Launch the interface. Skip this if this application copy is already open.**

```powershell
& $condaPython launch.py --installed-runtime
```

**7. Open the course.** In the interface choose **Help > Course Instructions**.
The clone contains the current **main** course pages, screenshots and supplied
files. Later course-note updates follow the [course-note guide](COURSE_NOTES.md).

On later visits, do step 1, change to `$appFolder`, and run step 6. Skip the
download and setup steps after a successful setup; keep the folder/runtime at
their original paths.

These steps use existing Git and Conda; they do not silently install prerequisites,
a GPU driver or change Windows security policies. On managed computers,
components blocked by policy still need IT approval. For the ZIP route, continue below.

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

</details>
