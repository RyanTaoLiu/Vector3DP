# Interface installer prerelease — 27 November 2026

The [release page](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-preview-2026-11-27) contains the installers, exact bundled source,
SHA256SUMS.txt, attribution and verification notes.

| System | Download and start |
|---|---|
| Windows x86-64 | [MultiAxisPrinting-Setup-Windows.exe](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27/MultiAxisPrinting-Setup-Windows.exe); open it, choose **Install / Check**, then **Launch interface**. |
| macOS 14+, Apple Silicon or Intel | [MultiAxisPrinting-Setup-macOS.zip](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27/MultiAxisPrinting-Setup-macOS.zip); extract the entire ZIP and open **Install MultiAxisPrinting.app**. |
| Linux x86-64 / shared source | [application.zip](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27/application.zip); extract into a fresh folder and follow its **INSTALL.md**. |

Windows and Linux support NVIDIA CUDA with CPU fallback. Mac profiles use CPU.
Windows/macOS setup downloads a private Miniforge and pinned dependencies.
Default Windows/Linux support accelerators have verified prebuilt binaries;
Mac setup may request Apple's command-line tools and build native components.
Read the bundled installation and development-download security instructions.
Existing projects and earlier installation attempts are retained.

## Source and credit

- Backend algorithms and integration: [MAP](https://github.com/neelotpal-d/MAP).
- GUI and existing FEA: [MultiAxisPrinting dev2](https://github.com/RyanTaoLiu/MultiAxisPrinting/tree/dev2).
- The installed AUTHORS.md, THIRD_PARTY_NOTICES.md and LICENSE_STATUS.md retain
  upstream ownership and terms. No new blanket licence is assigned.
- The tested backend is bundled. Setup does not fetch changing code from main
  and does not automatically visit the source links.

## Exact source and verification

Download **application.zip** for the reviewed working-tree snapshot with source
manifests and maintenance patches. The release tag identifies a repository
coordination commit; GitHub's automatic tag-source archives can differ.
Use SHA256SUMS.txt to verify the three primary artifacts.

This attribution-only rebuild passed 69 installer tests and a compiler-free
Windows native/Qt/dependency smoke check. All algorithm files and test assets
are byte-identical to the preceding payload with 211 final-run tests passed.
The installer compiles and archive manifests/CRCs pass. Automated EXE startup
on the preceding build was denied by the build host; fresh installation and
native Mac/Linux installation are not claimed verified. No physical print or
new full pipeline was run. See [VERIFICATION.json](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27/VERIFICATION.json)
and [READ_ME_FIRST.txt](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-preview-2026-11-27/READ_ME_FIRST.txt) for the exact scope.
