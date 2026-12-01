# Update the course notes without reinstalling

The course notes, screenshots and exercise links are the same for Windows,
macOS and Linux. They are maintained in the
[current interface source](https://github.com/RyanTaoLiu/Vector3DP/tree/main/course_reporting).
Notes-only changes are published there independently of installer releases.

## Read the latest notes on any platform

1. [Download the current source ZIP](https://github.com/RyanTaoLiu/Vector3DP/archive/refs/heads/main.zip)
   from the **main** branch. You can also use **Code > Download ZIP** on that branch.
2. Extract it into a separate course-reading folder. Keep the extracted folder
   together so its images and relative links resolve. You do not need to run
   `setup.py`, install Python or reinstall the application to read these pages.
3. Open `course_reporting/web/instructions.html` in your browser. GitHub's HTML
   file view shows source; open the extracted file to use the rendered guide.
4. Follow the classified supplied-files page linked from the guide. Download the
   chosen input or saved result and import it into your installed interface.
   Keep personal projects and their linked data in their existing working folders.

If you already maintain a separate Git checkout for reading the course, update
that checkout's **main** source instead of downloading another ZIP. Preserve any
local edits. For later notes revisions, refresh this reading copy; no new
installer is needed. A source ZIP includes application and example files as well
as the notes, so it is larger than the changed HTML/JS/images alone.

## Installed guide and application features

**Help > Course Instructions** and the installed instructions shortcuts open
the guide bundled in that application folder. They do not automatically fetch
new notes from GitHub. Use the separate reading copy above for current notes.

Reading the guide works offline. Saved-field VTU comparison needs the matching
application's local service; use **Tools > Compare saved scalar fields...** in
an interface version providing that feature. The separate reading copy alone
does not start that service or add application controls.

An exercise that needs newer interface or backend code needs the corresponding
tested application source/release. Updating notes alone does not update Python
code, solvers or dependencies. See [application updates](UPDATE_INTERFACE.md)
for code changes. A newer notes revision does not by itself require rebuilding
the Windows, macOS or Linux installers.

## Example inputs in older installations

Use the [classified supplied-files page](course_reporting/web/supplied-files/index.html)
for every exercise input, including the
[embossed-shape mesh](course_reporting/web/lesson-assets/emnbossed_Shape_z_up.vtp.zip) (or the same mesh as an [OBJ copy](course_reporting/web/lesson-assets/emnbossed_Shape_z_up.obj.zip))
and [stressed T-bracket](course_reporting/web/lesson-assets/T_bracket_z_up_stress.vtu.zip).
Extract the mesh ZIP and import the file from any working folder. The mesh can
be supplied separately from the application; an older installed snapshot may
omit it. The 3MF preview is a saved printer program and cannot replace the
source mesh for the interpolation exercise.
