# Start here

1. Choose your [Windows, macOS or Linux installer](INSTALLERS.md).
2. Complete setup, then use the application shortcut/menu entry described there.
3. In the interface, open **Help → Course Instructions** for the exercises or
   **Help → Interface wiki** for algorithm documentation.

The automatic installers provide Miniforge/Python, pinned dependencies and the
matching backend source. No existing Python/Conda environment is needed.
Windows/Linux releases include native support-query binaries; Mac setup may
request Apple's Command Line Tools. GPU computation is optional.

For manual installation, follow the [four numbered steps](INSTALLERS.md#manual-installation-optional).
Use the named source ZIP linked there. `setup.py` creates the environment; normal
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
