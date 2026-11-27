Native CPU support accelerators
===============================
Default setup uses source-matched prebuilt assets for its OS/CPU when present.
Otherwise it stages a local C++ build, probes it, and only then activates it.
No CUDA is required. The default dependency profiles supply the OpenMP runtime.

Bundled: Windows x64 (.dll), Linux x64/glibc 2.35+ (.so).
Mac Intel and Apple Silicon: default local build with Apple Command Line Tools.
The Mac bootstrap prompts for those tools on either architecture when missing.
It tries the pinned Conda libomp; if compilation with OpenMP fails, it reports
that and builds serial C++ helpers. Separate layer processes still run in parallel.
No untested Mac binaries are supplied or labelled as natively validated.

To prepare binaries on their matching OS/CPU build machine:
  python installation/build_native_assets.py --work <fresh-staging-directory>
This compiles, runs the real numerical probe, and writes that platform's assets.
Windows also retains installation/build_windows_native.py as its existing entry.
Do not copy a library from another OS or CPU architecture.

Installation verifies hashes, current C++ source hashes and PE/ELF/Mach-O
architecture, then tests actual loading, support-boundary values, thread
agreement and exact point-cache reuse before replacing active libraries.
It records .runtime/native-install.json; bootstrap readiness requires a passed
receipt for the current platform. --skip-native remains an explicit slower
fallback; --native-mode build forces a verified local build.
