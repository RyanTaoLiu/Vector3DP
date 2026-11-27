# MAP-backed interface installers — 27 November 2026

Download Windows **MultiAxisPrinting-Setup-Windows.exe**, macOS Intel/Apple Silicon
**MultiAxisPrinting-Setup-macOS.zip**, or the Linux/shared-source **application.zip**.
Windows: open setup, Install / Check, Launch interface. Mac: extract the entire
ZIP and open Install MultiAxisPrinting.app. Linux/source: follow INSTALL.md.

## Actual backend installation from MAP

First setup downloads the exact [MAP backend release](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27)
directly from **neelotpal-d/MAP**. This public backend needs no GitHub account or
embedded token. It is 3,299,771 bytes. The installer pins its SHA256, size and
382-file inventory, verifies the archive and every file, and installs the normal
five component folders. Modified existing source is preserved and blocks replacement.

Later launches/check-only do not download code. Valid installed source/cache is
reused; no main/latest code is fetched. For offline backend installation, use
the exact ZIP named by MAP_BACKEND_LOCK.json with `python map_backend.py --archive PATH`.
Then run setup normally. Actual network downloads count toward the MAP release
asset's downloads, separately from page views/clones; cache reuse creates no download.

GUI, models, offline wiki/course guide, pinned dependencies and native assets
remain in this interface package. The interface repository is private: GitHub
downloads require repository access, but installers received directly work without
a GitHub login. Backend algorithms/integration: [MAP](https://github.com/neelotpal-d/MAP).
GUI/existing FEA and third-party source retain their original authorship/notices.

## Source and verification

`application.zip` plus its pinned MAP ZIP form the exact installed source.
GitHub's automatic tag-source ZIPs may differ from these reviewed snapshots.
Frontend snapshot `20261127-snapshot-e7bf8fab3890`, SHA256 `e7bf8fab389050754d005fdbabb54884f15f945052961d45792ceb35c1daae46`.
The 380 backend code/reference files match the preceding tested package byte for byte.
Three concurrent course-guide edits were left untouched; this release retains
the already-verified guide version rather than including those in-progress edits.

Actual anonymous backend downloads and offline reuse passed on Windows and Linux.
Windows: 87 installer tests, 86 passed/1 symlink privilege skip; 47 UI/report tests
passed; compiler-free native/Qt/dependency smoke passed using the existing runtime.
Linux: 17 targeted native tests passed, including symlink safety and process locking.
No fresh Miniforge/dependency installation, native Mac installation, training,
full pipeline or physical printing was run. Windows installer compilation and
Mac archive/manifest checks passed; EXE startup retains the known build-host limit.
Read VERIFICATION.json, SHA256SUMS.txt and SOURCE_ATTRIBUTION.txt for evidence.
The previous bundled prerelease remains available unchanged as a fallback.


Release downloads: https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-preview-2026-11-27-map

Backend delivery details are included in application.zip as MAP_BACKEND_DOWNLOAD.md.
