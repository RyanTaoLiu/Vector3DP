# Backend downloads and offline source

The [automatic installers](INSTALLERS.md) include the interface, starter models,
local documentation, dependency locks and platform native assets. During setup
they obtain the exact backend ZIP specified by the included `MAP_BACKEND_LOCK.json`
from [MAP Releases](https://github.com/neelotpal-d/MAP/releases).

The lock pins the URL, size, SHA256 and complete source-file inventory. After
verification, the source is installed into the five component folders beside
`launch.py`: `MultiAxisFieldGenerator`, `ThreeAxisCollisionGenerator`,
`CurvedSupportGenerator`, `external_projected_pipeline` and
`standalone_bambu_layer_slicer`. Normal launch does not download code; repeated
setup reuses valid installed files or verified cached archives. No training or
user model/project upload is part of setup.

## Supply backend source from a local ZIP

This is a **manual installation option**, not a promise of a fully offline
Python/dependency installation. First complete the Miniforge and extraction
steps in the [manual guide](INSTALLERS.md#manual-installation-optional).
Download the exact MAP ZIP named by that application's lock. From the extracted
application folder, run:

```text
python setup.py --device auto --backend-archive /absolute/path/to/MAP-backends-2026-11-27-r2.zip
python launch.py --installed-runtime
```

Use your local ZIP's real path. On Windows, quote a drive-letter path containing
spaces. The Python/native packages still need network access unless they are
available in the appropriate local caches. The automatic EXE/Mac/Linux bootstrap
does not expose a `--backend-archive` option; use this source route for that case.

For source-only installation after Python is available, `python map_backend.py
--archive PATH` performs the same locked backend verification. `--check-only`
does not download/install missing source and cannot be combined with setup's
`--backend-archive` option.

## Recovery and file locations

An interrupted backend installation can reuse already verified files. A source
hash mismatch preserves the existing files and stops setup; choose a new
application folder rather than overwriting custom source. Caches, staging and
receipts are under `<application-root>/.runtime/map-backend/`. They are separate
from user models, projects and final prints.

For exact installed source, use the named `application.zip` and matching backend
ZIP from the release. Automatic GitHub tag-source archives can contain different
files. Retain included authorship and third-party notices.
