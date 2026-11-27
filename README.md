# MultiAxisPrinting — combined cross-platform interface

<!-- BEGIN INTERFACE INSTALLERS -->
## Interface installers — MAP backend downloads

[Download Windows, macOS and Linux/source packages](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-preview-2026-11-27-map) · [Installation notes](INSTALLERS.md)

First-time setup installs the exact tested backend directly from the public
[MAP release](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27),
verifies its ZIP and every source file, and caches it locally. Later launches
and check-only use the local source without a network download.

**Backend algorithms and integration:** [neelotpal-d/MAP](https://github.com/neelotpal-d/MAP).
The GUI, existing FEA and third-party components retain their authorship/notices.
The frontend source is **application.zip**; its **MAP_BACKEND_LOCK.json** pins the
separate backend source. Automatic tag-source archives may differ. This remains
a development prerelease for manual final installation checks.
<!-- END INTERFACE INSTALLERS -->

GUI, existing FEA functionality and bundled MAP backends. The application source
is under `MultiAxisPrinting-dev/`; the launchers and five backend folders must
remain siblings at the repository root. Run the application from this root.

## Install and launch

**Windows first-time setup:** [step-by-step Windows guide](WINDOWS_INSTALL.md),
including the Miniforge download, C++ workload checkboxes and a route without MSVC.

See [INSTALL.md](INSTALL.md) for Windows x86-64, Linux x86-64 and macOS Apple
Silicon/Intel prerequisites and locked installation profiles.

```text
python setup.py --device auto
python launch.py --installed-runtime
```

Or activate an existing complete compatible environment and run `python launch.py`.
Do not move an installed Conda environment between folders or operating systems.
See [START_HERE.md](START_HERE.md) for the short guide. Backend maintenance
revisions and exact bundled source hashes are recorded in `MAP_BUNDLE.json`.

## Bundled MAP tools

Backend algorithms are provided by [MAP](https://github.com/neelotpal-d/MAP).
This repository includes the tested source
snapshot directly; MAP is not a separately downloaded runtime dependency yet.
`MAP_BUNDLE.json` identifies the snapshot and exact backend file hashes.

| Directory | Purpose |
|---|---|
| `MultiAxisPrinting-dev/` | GUI, FEA, visualization, project handling and adapters |
| `MultiAxisFieldGenerator/` | Five-axis neural scalar-field optimization |
| `ThreeAxisCollisionGenerator/` | Fixed-axis field optimization and collision checks |
| `CurvedSupportGenerator/` | Support fields, trees, solids and layers |
| `external_projected_pipeline/` | Toolpaths, supporting heights and bare export |
| `standalone_bambu_layer_slicer/` | Bambu program assembly and 3MF packaging |
| `installation/` | Shared installer, locked profiles and checks |
| `docs/` | Offline user wiki, also available from Help in the GUI |

Preserve the existing GUI/FEA authorship and third-party notices. Backend source
updates should be developed in MAP and synchronized here as a reviewed snapshot.
See [AUTHORS.md](AUTHORS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Use and scope

- [Test models](TEST_MODELS.md): eight supplied inputs, including the remeshed cube.
- [Offline user guide](docs/index.html), [field recipes](README_PRESETS.md),
  [course slicing](COURSE_SLICING.md), [surface paths](SURFACE_FIELD_TOOLPATHS.md),
  and [exports](GENERAL_EXPORTS.md).
- `python test_runner.py preflight` checks the source/runtime installation;
  `python test_runner.py checks` runs the bounded acceptance checks.
- Experimental or unresolved toolpath workflows retain their export guards.
  Sampled collision checks do not certify continuous motion or physical printing.

Generated jobs, checkpoints, environments, caches, collaboration handovers and
experiment reports are excluded. Required printer reference/template inputs and
the bundled test models are retained. Licensing placeholders inherited from the
source are recorded in LICENSE_STATUS.md; no new blanket licence is assigned.

## Course instructions (offline)

Open **Help → Course Instructions** in the desktop interface, or double-click the launcher for your platform: `open_course_windows.cmd`, `open_course_macos.command`, or `open_course_linux.sh`. You can also open `course_reporting/web/instructions.html` directly in any browser. Keep the complete extracted folder together so screenshots and lessons are available. No Python setup, web server, login, or submission is needed to read the guide.

## Course reports

Use **File → Export Course Result…** to generate a local comparison report and submission ZIP from your current scene. Select a participant ID, assigned exercise, field, optional layers/toolpaths, and the contribution for each stage. The exporter keeps the starter project and saves a participant working copy. Open the generated `index.html`, or load `result.course.json` on the course website. See [course_reporting/README.md](course_reporting/README.md) for CLI and instructor collection.
