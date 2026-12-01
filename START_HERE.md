# Start here

1. Choose your [Windows, macOS or Linux installer](INSTALLERS.md). If it is blocked, open [Windows](DOWNLOAD_SECURITY.md#windows), [macOS](DOWNLOAD_SECURITY.md#macos) or [Linux security/permission help](DOWNLOAD_SECURITY.md#linux) before setup.
2. Complete setup, then use the application shortcut/menu entry described there.
3. In the interface, open **Help → Course Instructions** for the exercises or
   **Help → Interface wiki** for algorithm documentation.

**Mac installer: two entry points, the same setup.** **Install MultiAxisPrinting.app** is a clickable wrapper that opens Terminal. **Install MultiAxisPrinting.command** runs the same installer through Bash. Both install the same code, dependencies and destination. If Finder reports **“The file can’t be found”** for the `.app`, open Terminal, type `bash` followed by a space, drag **Install MultiAxisPrinting.command** into Terminal, and press Return. Keep the complete extracted folder together: the `.command` uses the installer and payload inside the `.app` bundle. After setup, launch **MultiAxisPrinting.app** from `~/Applications`; that is the installed application, not the installer.

The automatic installers provide Miniforge/Python, pinned dependencies and the
matching backend source. No existing Python/Conda environment is needed.
Windows/Linux releases include native support-query binaries; Mac setup may
request Apple's Command Line Tools. GPU computation is optional.

For manual installation, follow the [four numbered steps](INSTALLERS.md#manual-installation-optional).
Use the interface repository's shared **main** source ZIP or a **main** clone
on any supported operating system. An existing complete release-ZIP folder also works. Already have that folder and Conda? Reuse them and skip the
download/manager installation. `setup.py` creates the environment; normal
launch after setup is `python launch.py --installed-runtime` from that same folder.
Do not repeat installation for every launch.

Starter models are under `MultiAxisPrinting-dev/data/mesh/` inside the selected
application version. Read [TEST_MODELS.md](TEST_MODELS.md) before selecting inputs.
The remeshed cube is a small initial test. Run outputs and reports are accessible
through **File → Run reports…**; project saves and final exports use your chosen
destination.

See [installation folders and logs](INSTALLERS.md#installation-folders),
[platform requirements](INSTALL.md), [download prompts](DOWNLOAD_SECURITY.md)
and [updating an existing installation](UPDATE_INTERFACE.md) as needed.
An installed CPU runtime still needs a working desktop/OpenGL driver for the GUI.
