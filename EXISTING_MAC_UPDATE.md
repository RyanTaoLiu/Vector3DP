# Update an existing Mac installation

For the November 27 installer, close the app and download the [Mac UI fix ZIP](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Mac-UI-Fix-20261201.zip).
Extract it and open **Update MultiAxisPrinting.app**. Wait for **Update verified**,
then use the same installed application shortcut.

This targeted maintenance update fixes callbacks to deleted parameter widgets
and improves installer self-check progress/timeout diagnostics. It does not
replace models, projects, settings, dependency profiles or compiled accelerators.
Full current course assets and other source updates are included in the new
[cross-platform installer release](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01).

If the updater cannot locate your installation, open Terminal and run:

```sh
MAP_UPDATE_ROOT="/actual/application/folder" bash UPDATE_MAC_UI_FIX.command --check
MAP_UPDATE_ROOT="/actual/application/folder" bash UPDATE_MAC_UI_FIX.command
```

The application folder contains `launch.py`. For the standard installation,
`~/.local/share/multiaxisprinting/current-app.txt` records its location.
Rollback uses the same command with `--rollback latest`.
Unknown local edits or changed dependency profiles stop before writes. Existing
source files are backed up in `.map_patch_backups/`; all user data is retained.

For a security prompt, follow [macOS download help](DOWNLOAD_SECURITY.md#macos).
Do not disable Gatekeeper. Native Mac retesting is still required; a Python/UI
fix is not a certificate for every possible native crash.
