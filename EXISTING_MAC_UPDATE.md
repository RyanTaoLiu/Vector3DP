# Mac launch help and existing-installation update

## Installer will not open: try Bash first

Before repair or an update patch, try the installer’s Terminal entry point:

1. Extract the complete Mac installer ZIP and keep its files together.
2. Open Terminal, type `bash` followed by a space, drag **Install MultiAxisPrinting.command** into it, then press Return.
3. After **Setup passed**, launch the installed **MultiAxisPrinting.app** from `~/Applications`.

The command and installer `.app` run the same setup. The command needs files inside the `.app` bundle, so keep the full extracted folder together. For a security alert, follow [macOS download help](DOWNLOAD_SECURITY.md#macos).

## Installed November 27 app shows deleted-widget errors

If the installed application needs this specific UI fix, close it and download the [Mac UI fix ZIP](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Mac-UI-Fix-20261201.zip). Extract the complete ZIP.

**Use its Bash entry point first:** open Terminal, type `bash` and a space, drag **UPDATE_MAC_UI_FIX.command** into it, and press Return. Wait for **Update verified**, then reopen the installed application. **Update MultiAxisPrinting.app** is an optional wrapper for the same command.

This update targets the November 27 package. It updates two Python files and integrity metadata while retaining the environment, settings, models and projects. New installations can use the [current cross-platform installer](https://github.com/RyanTaoLiu/Vector3DP/releases/tag/interface-course-2026-12-01).

To preview or apply from the extracted updater folder:

```sh
bash UPDATE_MAC_UI_FIX.command --check
bash UPDATE_MAC_UI_FIX.command
```

For a custom application folder:

```sh
MAP_UPDATE_ROOT="/actual/application/folder" bash UPDATE_MAC_UI_FIX.command --check
MAP_UPDATE_ROOT="/actual/application/folder" bash UPDATE_MAC_UI_FIX.command
```

The application folder contains `launch.py`. A standard installation records its location in `~/.local/share/multiaxisprinting/current-app.txt`. Rollback uses `bash UPDATE_MAC_UI_FIX.command --rollback latest`. Unknown local edits or changed dependency profiles stop before writes; backups are kept in `.map_patch_backups/`.

For the recorded software checks and native Mac limits, see the [release verification](https://github.com/RyanTaoLiu/Vector3DP/releases/download/interface-course-2026-12-01/VERIFICATION.json).
