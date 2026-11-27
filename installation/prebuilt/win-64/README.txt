Windows x64 support-query accelerators

support_union_bvh.dll: bounding-volume search for exact rounded/tapered support
geometry queries and conservative face-candidate pruning.
exact_point_cache.dll: exact float64-coordinate memoization and duplicate-query
batching, preserving query order and avoiding repeated geometry evaluations.

Built from the included C++ sources with MSVC /O2 /MT /openmp. No CUDA is used.
The OpenMP dependency comes from the pinned Conda vc14_runtime package.
Source/binary hashes and the target architecture are recorded in manifest.json.
Setup probes actual serial/parallel queries and exact-coordinate cache reuse
before copying these libraries into the active native_build directories.

Rebuild on the Windows build machine with:
python installation/build_windows_native.py --work <fresh-build-folder>

Participants use the normal installer and need no compiler. Failed verification
stops accelerated setup. --skip-native is an explicit slower fallback option.
