# Updating an existing interface

Maintenance update: 18 November 2026, revision 4.

Close the interface. Copy these four files into the installation folder, beside `launch.py`:

- `update_interface.py`
- `UPDATE_INTERFACE.command`
- `UPDATE_INTERFACE.cmd`
- `UPDATE_INTERFACE.md`

On **Mac**, double-click `UPDATE_INTERFACE.command`. On **Windows**, double-click `UPDATE_INTERFACE.cmd`. Restart using your usual launcher once the update completes.

If macOS does not run the command file, open Terminal in the installation folder and run:

```sh
bash UPDATE_INTERFACE.command
```

On Linux, use that same command, or run the Python script directly:

```sh
python3 update_interface.py --package .
```

The update uses the existing Python 3.10+ installation and works offline. It applies the consistent light theme and fixes the mesh tree's Solid / Mesh / Points icons, tooltips and click targets. Generated objects show their result type and source, such as "Support layers · A bracket half scale", with numbered labels where needed. Full processing names remain on hover. The column can be resized and long text is shortened in the middle. Geometry, numerical algorithms, stored mesh names, saved projects and environments remain unchanged. This update supports the original package and earlier icon/name updates.

Revision 4 also makes **Saved-field support repair** visible in the paired toolpath dialog. Turning it off uses triangle-mesh lifting and disables field-backed hole repairs. If no saved field/model is linked, planning uses mesh lifting; conflicting projections are still rejected. Linked files that are missing or invalid raise an error rather than silently disabling repair. Existing defaults are retained. This checkbox does not change layer-gap refinement. Field-repair reports include lifting-axis displacement, an initial normalized field-error estimate and elapsed repair time. A native-distance setup issue with float32 model meshes is corrected by converting query arrays to the required types. This does not refine layer meshes or alter their coordinates.

Original changed files are saved below `.map_patch_backups/interface-appearance-20261118/`. All component updates are validated before anything is changed; unexpected local source changes are refused. To check without changing files:

```sh
python3 update_interface.py --check
```

This is a versioned maintenance update, not a downloader for future releases. A fresh checkout of `dev2` already contains these fixes. Native Mac/Linux rendering still needs tester confirmation.
