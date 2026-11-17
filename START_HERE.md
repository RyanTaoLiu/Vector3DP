# Start here

Work from the repository root containing `launch.py`. Keep
`MultiAxisPrinting-dev/` and all five backend directories beside it.
The source supports Windows x86-64, Linux x86-64 and macOS Apple Silicon/Intel;
see INSTALL.md for prerequisites and current platform limits.

For a new Windows runtime, first follow [WINDOWS_INSTALL.md](WINDOWS_INSTALL.md).
It includes the exact C++ workload/components and an installation route without
MSVC using `--skip-native`.

For a new runtime:

```text
python setup.py --device auto
python launch.py --installed-runtime
```

Linux also provides `bash setup_linux.sh`; macOS provides `bash setup_macos.sh`;
Windows provides `setup_windows.cmd`. The pinned profiles, installation code,
CPU/CUDA selection and numerical execution are unchanged from the supplied ZIP.

For an existing complete native environment, activate it and run:

```text
python launch.py --device auto
```

Or call its Python by absolute path from this repository. Reuse the runtime at
its original location; do not move a Conda environment. Mac uses CPU, not MPS.
CPU fallback does not replace a working desktop/OpenGL driver.

`python test_runner.py preflight` checks the installation. `checks` runs bounded
acceptance tests; `gui` opens the interface. Use `--runtime-python` with an
absolute native Python path when reusing an external runtime. Tests and GUI use
can create local logs and output folders; these are excluded from Git.

Open `docs/index.html` or Help → Interface wiki for instructions. Test models
are in `MultiAxisPrinting-dev/data/mesh/`; read TEST_MODELS.md first. Start with
the remeshed cube, using Preserve surface facets off when testing refinement.
