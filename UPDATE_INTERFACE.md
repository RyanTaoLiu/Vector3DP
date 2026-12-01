# Updating an existing installation

For **course notes and screenshots only**, follow [course-note updates](COURSE_NOTES.md). The current course source is shared by Windows, macOS and Linux; refreshing the notes does not require reinstalling the application. Installed offline guides remain snapshots until you refresh your reading copy.

## Install a newer application release

1. Save the project and close the interface.
2. Download the installer for your OS from [INSTALLERS.md](INSTALLERS.md).
3. Install it as its own version or choose a new writable installation base.
4. Open the new version through its shortcut/menu entry. Keep the earlier
   application folders and runtime until saved projects and linked data are checked.

Application updates do not move saved projects or copy their referenced job data
automatically. For transfer to another computer, export a project bundle rather
than relying on links to old folders. Keep original model inputs, checkpoints,
prints and reports. Do not move an installed Conda environment to a new path.

## Repair the same installer version

| Platform | Repair route |
|---|---|
| Windows | Reopen that version's EXE, keep the original destination, select **Repair using a fresh runtime**, then **Install / Check**. Earlier runtime attempts remain. |
| Linux | Run the same `.sh` installer with `--fresh` and the same destination. Earlier runtime attempts remain. |
| Mac | Re-run the complete extracted setup to check/reuse its runtime. For an isolated fresh attempt, choose a new base using the command below. |
| Manual source (ZIP or clone) | Use `python setup.py --check-only` to check the existing default prefix. For an incomplete installation, use a fresh application folder or an explicit fresh `--prefix`. |

Mac fresh attempt, using the actual extracted command-file path:

```bash
MULTIAXIS_INSTALL_DIR="$HOME/.local/share/multiaxisprinting-repair" bash "/path/to/extracted/Install MultiAxisPrinting.command"
```

Linux fresh runtime, using the same base as the earlier installation:

```bash
bash "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh" --fresh
```

Add the earlier `--destination` or `MULTIAXIS_INSTALL_DIR` value if a custom base
was used. Mac's setup script has no `--fresh` command-line option; do not pass the
Linux flag to it. Review [logs and installation locations](INSTALLERS.md#installation-folders)
when identifying a version.

## Older appearance-only updater

`update_interface.py`, `UPDATE_INTERFACE.command` and `UPDATE_INTERFACE.cmd`
are a fixed, versioned appearance/icon patch. They are **not a general updater**
and do not download future application releases, backends or course materials.
Use them only with the matching maintenance update's instructions. They preserve
backups under `.map_patch_backups/interface-appearance-20261118/` and reject
unexpected source changes.

For that patch only, close the app and place its matching files beside `launch.py`.
With Python available, inspect its proposed changes without applying them:

```text
python update_interface.py --package . --check
```

Keep the patch's complete output if it refuses the installation; use the normal
new-release/repair route instead of editing its guards. Read
[download prompts](DOWNLOAD_SECURITY.md) when an OS blocks a downloaded file.
