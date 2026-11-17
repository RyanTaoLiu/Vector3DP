# Windows: install and launch the interface

Use these steps on a new Windows x86-64 computer. If the interface already
launches using a working environment, reuse that environment; these prerequisites
do not need to be installed again for the course update.

## 1. Extract the complete application

Right-click the application ZIP, choose **Extract All**, and extract it into a
writable folder. Open the folder containing `setup.py`, `launch.py` and
`launch_windows.cmd`. Keep the folders inside it together.

The examples below use `C:\MultiAxisPrinting`. Replace that path with the
folder you actually extracted. Do not run setup from inside the ZIP viewer.

## 2. Install Miniforge

1. Open the [official Miniforge download page](https://conda-forge.org/download/).
2. Download the **Windows x86-64** installer (`Miniforge3-Windows-x86_64.exe`).
3. Run it and complete the installation. A per-user installation is suitable.
4. Open **Miniforge Prompt** from the Windows Start menu.
5. Check that these commands print version numbers:

```cmd
conda --version
python --version
```

Use Miniforge Prompt for application setup. With Miniforge's default Windows
installation, a normal Command Prompt or PowerShell window may not find Conda.
You do not need to change the system PATH for these instructions.

## 3. Choose whether to install the C++ build tools

The Windows interface can run without a C++ compiler. The compiler builds two
optional support-query accelerators. Skipping their compilation uses the
existing exact fallbacks, which can be slower for support processing. This
choice is separate from whether PyTorch uses NVIDIA CUDA or CPU.

### Quick start: launch without MSVC

In **Miniforge Prompt**, run:

```cmd
cd /d "C:\MultiAxisPrinting"
python setup.py --device auto --skip-native
```

Wait for setup to finish successfully, then continue to step 4. A separate
CUDA Toolkit is not required for the bundled prebuilt PyTorch wheels.

### Full installation: include the compiled support accelerators

1. Open [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
   and click **Download Build Tools**.
2. Run the downloaded installer. It opens **Visual Studio Installer**.
3. In **Workloads**, select **Desktop development with C++**.
4. In the **Installation details** panel, make sure these are selected:

   | Component | What to select |
   |---|---|
   | MSVC compiler | Stable **MSVC C++ x64/x86 build tools**. The exact label depends on the installer version; a Visual Studio 2022 installer calls these **MSVC v143 – VS 2022 C++ x64/x86 build tools**. |
   | Windows SDK | A recommended **Windows 10 SDK** or **Windows 11 SDK**. Keep the workload's recommended SDK selected. |

5. Keep the other workload defaults and click **Install**. For an existing
   Visual Studio installation, use **Modify** to add the same workload/components.
6. Wait until installation completes. Restart Windows if the installer requests it.
7. Reopen **Miniforge Prompt** and run:

```cmd
cd /d "C:\MultiAxisPrinting"
python setup.py --device auto
```

The standalone Build Tools installer is sufficient; the full Visual Studio IDE
is not required. The Visual C++ Redistributable alone does not include `cl.exe`,
the compiler used to build these accelerators.

To verify the compiler separately, open **x64 Native Tools Command Prompt** or
**Developer Command Prompt for Visual Studio** from the Start menu and run
`cl`. A Microsoft compiler version banner confirms the compiler is available;
a following “no source files” message is expected when no file was supplied.
`cl` being unavailable in an ordinary Miniforge Prompt alone does not prove
the tools are missing: application setup also attempts to find the installed
Build Tools automatically.

## 4. Launch the desktop interface

After setup reports success, run from the same extracted application folder:

```cmd
python launch.py --installed-runtime
```

On later visits, double-click **launch_windows.cmd**. Keep the installed runtime
at its original location. Launching the interface does not require repeating
setup each time.

## 5. Open the course instructions

In the interface, choose **Help → Course Instructions**. Alternatively,
double-click **open_course_windows.cmd** in the extracted application folder.
Reading the course guide requires no application setup, login, or submission.

## If something fails

| Message or symptom | Next step |
|---|---|
| `conda` or `python` is not recognized | Open **Miniforge Prompt** from Start, then change into the extracted application folder. |
| `setup.py` cannot be found | Open the folder that actually contains `setup.py`; extracted ZIPs can have an extra outer folder. |
| MSVC/compiler/Windows SDK error | Complete step 3's C++ workload and SDK checklist, or use the quick-start route with `--skip-native`. |
| Runtime destination already exists after a failed setup | Do not delete a working environment. Choose a fresh destination, for example `python setup.py --device auto --skip-native --prefix ".runtime\win-64-fallback"`. The launcher uses the runtime recorded by a successful setup. |
| Setup completed but the application closes | Launch from Miniforge Prompt using the command in step 4 so the error remains visible. Keep the complete terminal message for troubleshooting. |

## Official references

- [Miniforge Windows installation and shell behavior](https://github.com/conda-forge/miniforge)
- [Microsoft: install C++ Build Tools](https://learn.microsoft.com/en-us/cpp/overview/acquire-msvc)
- [Microsoft: workload, SDK and compiler verification](https://code.visualstudio.com/docs/cpp/config-msvc)

These are setup instructions. A fresh Windows/MSVC installation was not
performed while editing this guide.
