# Update the Mac tester's current installation

Use the **existing-install update ZIP**, not the first-time download installer.
This update reuses the Python environment already running the application.

If Apple blocks the downloaded command file, click **Done**, then use **System
Settings → Privacy & Security → Open Anyway** for the trusted updater. You can
also run it with `bash` as shown below. See [Download security prompts](DOWNLOAD_SECURITY.md).

1. Close MultiAxisPrinting.
2. Extract `MultiAxisPrinting-Mac-Existing-Install-Update-20261118.zip`.
3. Copy **UPDATE_EXISTING_INSTALLATION.command** into the existing application
   folder, directly beside **launch.py**.
4. Double-click the command file and press Return to confirm.
5. Wait for **Update verified**, then use the same launcher as before.

The update includes the current interface changes, course instructions and
report exporter. Open **Help → Course Instructions** to read the guide locally.
The same update package targets the known Intel Mac and Apple Silicon test
distributions; the installed dependency profiles must match the tested profiles.

Projects, saved settings, installed runtimes and compiled native libraries are
preserved. There are no dependency downloads or environment reinstallations.
All source changes are preflighted, backed up and verified. Unrecognized local
source edits stop the update before application files are changed.

To run a preview from Terminal in the application folder:

```sh
bash UPDATE_EXISTING_INSTALLATION.command --check
```

Apply it with:

```sh
bash UPDATE_EXISTING_INSTALLATION.command
```

To restore the previous application files from the most recent update backup:

```sh
bash UPDATE_EXISTING_INSTALLATION.command --rollback latest
```

Backups are under `.map_patch_backups/course-<revision>/`. Rollback also stops
if application files were edited after the update, so those changes are not
silently overwritten. Old model aliases and extra files are retained.

The updater can use the package's `.runtime/*/bin/python` or an active Python
3.10+. For another working environment, set `MAP_UPDATE_PYTHON` to its Python
executable before running the command.

Automated checks exercise the actual old package layouts and rollback behavior.
The tester still needs to confirm native Mac launch and rendering. Installer and
updater work remains local until the owner requests publication.
