# Calibrate CPU workers

Open **Algorithm → Inspection → Performance → Calibrate worker settings**.
No model selection is required. Run on AC power, with other heavy jobs closed,
using the environment and disk where normal jobs will run.

1. Start with **Quick** and a maximum of **8 processes**. Two logical CPUs are
   left available by default; where available-memory information is reported,
   the candidates also have a conservative RAM guard. Optional `psutil` supplies
   RAM, background-CPU and battery readings; unavailable readings are stored as null.
2. The tool prepares an isolated batch, warms optional native builds, then times
   each candidate twice in fresh processes. Preparation and each individual trial
   have a timeout. Cancel through the algorithm dialog to stop its process family.
3. Inspect the median times, repeat variability and warnings. **Open detailed
   report** shows every comparison. A smaller configuration within 5% of the
   fastest stable result is preferred. Repeats varying by more than 20%, failed
   configurations or disagreeing numerical outputs cannot recommend settings.
4. **Apply to future dialogs** changes only worker controls in this project's
   saved algorithm settings. It preserves inputs, geometry, slicing and printing
   parameters. Running jobs and already-open dialogs are unchanged. Save the
   project to retain the settings. Nothing is applied automatically.

**Thorough** increases the batch from 24 to 64 scalar levels. Both modes can take
several minutes. Each trial includes startup, native initialization and file I/O,
so this is more useful than choosing the largest CPU count. Reports include machine
information, source fingerprints, per-trial logs and numerical output signatures.
The benchmark never reads or overwrites existing jobs. Its synthetic results are
marked calibration-only, with machine export disabled. Geometry/path trial folders
are removed unless **Keep benchmark geometry/path files** is enabled; reports and
logs are retained under the chosen report folder. The prepared fixture is retained.

| Measured work | Settings offered |
|---|---|
| Production support layer extraction and adaptive trimming | Layer processes and VTK/SDF/native threads per process in Generate compatible model + support layers |
| Complete projected model/support planning and height calculation | Layer processes and advanced Native threads per process in both toolpath dialogs |
| Production routing signed-distance queries | Routing native threads in Create Curved Support Tree |

The routing test measures the query kernel, **not the complete routing search or
merging algorithm**. Windows keeps the production VTK serial safety policy, so its
routing recommendation is one thread. The exact support BVH has an independent
thread budget and is still compared with one and two native threads on Windows.
Where the optional accelerator is unavailable, the report names the exact-array
fallback instead. No new approximate geometry algorithm is used.

These are starting settings for this machine and workload, not a guarantee of the
best setting for every model. Small batches often favor fewer processes; large
models may favor more. Neural/GPU training, neural support-field optimization,
experimental Surface-field planning and their batch sizes are outside this test.
Explicit saved Surface-field toolpath settings are left unchanged by Apply.
Filesystem caches are not flushed, and optional native-library compilation is
warmed before the timed trials. Repeat calibration after moving to a different
machine, environment or drive; do not copy another machine's recommendation blindly.

From the combined package root, the equivalent command is:

```sh
python external_projected_pipeline/calibration.py calibration_runs/machine_01 --maximum-processes 8 --reserve-cpus 2 --repeats 2
```

Use a new output directory for each run. The selected Python must contain the
existing toolpath and support dependencies. `report.html` can be opened directly
without the interface; `report.json` preserves the full measurements.
