// Per-user download installer. Build with the Windows .NET Framework compiler.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

internal static class Setup
{
    static readonly JavaScriptSerializer Json = new JavaScriptSerializer();
    static readonly Dictionary<string, object> Release = ReadObject(ResourceText("release.json"));
    static readonly object LogLock = new object();
    static string LogFile;
    static Action<string> Notify;
    [DllImport("kernel32.dll")] static extern IntPtr GetConsoleWindow();
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr window, int command);

    static Dictionary<string, object> ReadObject(string text) { return Json.Deserialize<Dictionary<string, object>>(text); }
    static Stream Resource(string name)
    {
        Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
        if (stream == null) throw new InvalidDataException("Missing setup resource: " + name);
        return stream;
    }
    static string ResourceText(string name) { using (var reader = new StreamReader(Resource(name), Encoding.UTF8)) return reader.ReadToEnd(); }
    static string Hash(Stream stream) { using (var sha = SHA256.Create()) return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant(); }
    static string FileHash(string path) { using (var stream = File.OpenRead(path)) return Hash(stream); }
    static string Value(Dictionary<string, object> data, string key) { return Convert.ToString(data[key]); }
    static string DefaultBase { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MultiAxisPrinting"); } }
    static string AppRoot(string basePath) { return Path.Combine(Path.GetFullPath(basePath), "versions", Value(Release, "release_id")); }

    // Windows CreateProcess quoting, including trailing backslashes and quotes.
    internal static string Quote(string value)
    {
        var result = new StringBuilder("\""); int slashes = 0;
        foreach (char c in value)
        {
            if (c == '\\') { slashes++; continue; }
            if (c == '"') result.Append('\\', slashes * 2 + 1).Append(c);
            else result.Append('\\', slashes).Append(c);
            slashes = 0;
        }
        return result.Append('\\', slashes * 2).Append('"').ToString();
    }
    static string Arguments(params string[] values) { return String.Join(" ", Array.ConvertAll(values, Quote)); }
    static string SafePath(string root, string relative)
    {
        if (Path.IsPathRooted(relative) || relative.Contains(":")) throw new InvalidDataException("Unsafe archive path.");
        string prefix = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
        string path = Path.GetFullPath(Path.Combine(root, relative.Replace('/', Path.DirectorySeparatorChar)));
        if (!path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Archive path escapes the application folder.");
        return path;
    }
    static void Log(string message)
    {
        lock (LogLock)
        {
            if (LogFile != null) File.AppendAllText(LogFile, message + Environment.NewLine, Encoding.UTF8);
            Console.WriteLine(message);
        }
        if (Notify != null) Notify(message);
    }
    static void CheckWindows()
    {
        string arch = Environment.GetEnvironmentVariable("PROCESSOR_ARCHITEW6432") ?? Environment.GetEnvironmentVariable("PROCESSOR_ARCHITECTURE") ?? "";
        if (!Environment.Is64BitOperatingSystem || arch.IndexOf("ARM", StringComparison.OrdinalIgnoreCase) >= 0)
            throw new PlatformNotSupportedException("This setup is for Windows x86-64. Windows ARM is not a supported application profile.");
    }
    static int Run(string executable, string arguments, string workingDirectory)
    {
        var start = new ProcessStartInfo(executable, arguments) { WorkingDirectory = workingDirectory,
            UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (string key in new[] { "PYTHONHOME", "PYTHONPATH", "MULTIAXIS_PYTHON", "MULTIAXIS_WORKER_PYTHON", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "CONDA_PREFIX", "CONDA_DEFAULT_ENV" })
            start.EnvironmentVariables.Remove(key);
        start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        using (var child = new Process { StartInfo = start })
        {
            child.OutputDataReceived += (sender, e) => { if (e.Data != null) Log(e.Data); };
            child.ErrorDataReceived += (sender, e) => { if (e.Data != null) Log(e.Data); };
            child.Start(); child.BeginOutputReadLine(); child.BeginErrorReadLine(); child.WaitForExit(); child.WaitForExit();
            return child.ExitCode;
        }
    }
    static void VerifyPayload()
    {
        using (var stream = Resource("application.zip"))
            if (Hash(stream) != Value(Release, "source_sha256")) throw new InvalidDataException("The bundled application failed its checksum check.");
        using (var zip = new ZipArchive(Resource("application.zip"), ZipArchiveMode.Read))
        {
            var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase); long total = 0;
            foreach (var entry in zip.Entries)
            {
                // Validate names without letting a long host TEMP folder trigger
                // legacy .NET path limits. This root is never created or written.
                SafePath(Path.Combine(Path.GetPathRoot(Environment.SystemDirectory), "MAP-payload-check"), entry.FullName);
                if (!names.Add(entry.FullName)) throw new InvalidDataException("Duplicate archive file.");
                total += entry.Length;
                if (total > 2L * 1024 * 1024 * 1024 || entry.Length > 512L * 1024 * 1024) throw new InvalidDataException("Unexpected payload size.");
            }
            if (!names.Contains("setup.py") || !names.Contains("installation/bootstrap/install_runtime.py") || !names.Contains("course_reporting/web/instructions.html"))
                throw new InvalidDataException("The application bundle is incomplete.");
            foreach (string native in new[] { "installation/prebuilt_native.py", "installation/prebuilt/win-64/manifest.json", "installation/prebuilt/win-64/v3_ordered/support_union_bvh.dll", "installation/prebuilt/win-64/point_cache_v1/exact_point_cache.dll" })
                if (!names.Contains(native)) throw new InvalidDataException("A required prebuilt accelerator asset is missing: " + native);
        }
    }
    static void Extract(string root)
    {
        VerifyPayload();
        string receipt = Path.Combine(root, ".bootstrap-source.json");
        if (File.Exists(receipt))
        {
            if (Value(ReadObject(File.ReadAllText(receipt)), "source_sha256") != Value(Release, "source_sha256"))
                throw new InvalidDataException("An unrelated application occupies the selected version folder.");
            Log("Using the previously extracted application."); return;
        }
        Directory.CreateDirectory(root);
        Log("Extracting the interface, models and offline course instructions.");
        using (var zip = new ZipArchive(Resource("application.zip"), ZipArchiveMode.Read))
        {
            foreach (var entry in zip.Entries)
            {
                if (entry.FullName.EndsWith("/")) continue;
                string target = SafePath(root, entry.FullName); Directory.CreateDirectory(Path.GetDirectoryName(target));
                if (File.Exists(target))
                {
                    using (var stream = entry.Open())
                        if (Hash(stream) != FileHash(target)) throw new IOException("A local file differs from the bundled source: " + target + ". Select a different installation folder.");
                    continue;
                }
                using (var source = entry.Open()) using (var output = new FileStream(target, FileMode.CreateNew)) source.CopyTo(output);
            }
        }
        File.WriteAllText(receipt, Json.Serialize(Release), Encoding.UTF8);
    }
    static Dictionary<string, object> DownloadSpec()
    {
        var downloads = (Dictionary<string, object>)Release["downloads"];
        var platforms = (Dictionary<string, object>)downloads["platforms"];
        return (Dictionary<string, object>)platforms["win-64"];
    }
    static string EnsureManager(string basePath)
    {
        string receipt = Path.Combine(basePath, "manager.json");
        if (File.Exists(receipt))
        {
            string relative = Value(ReadObject(File.ReadAllText(receipt)), "python_relative");
            string python = SafePath(basePath, relative);
            if (File.Exists(python) && Run(python, Arguments("-I", "-m", "conda", "--version"), basePath) == 0)
                return python;
        }
        var spec = DownloadSpec(); string expected = Value(spec, "sha256"), url = Value(spec, "url");
        if (!url.StartsWith("https://github.com/conda-forge/miniforge/releases/download/", StringComparison.Ordinal))
            throw new InvalidDataException("Unexpected Miniforge download location.");
        string cache = Path.Combine(basePath, "downloads"); Directory.CreateDirectory(cache);
        string installer = Path.Combine(cache, "Miniforge3-" + expected.Substring(0, 12) + ".exe");
        if (!File.Exists(installer) || FileHash(installer) != expected)
        {
            string partial = installer + "." + Guid.NewGuid().ToString("N") + ".part";
            Log("Downloading the official Miniforge bootstrap. The pinned application environment follows.");
            using (var client = new WebClient())
            {
                client.Headers.Add("User-Agent", "MultiAxisPrinting-Setup/1"); client.DownloadFile(url, partial);
            }
            if (FileHash(partial) != expected) throw new InvalidDataException("Miniforge SHA-256 verification failed. Nothing was executed.");
            if (File.Exists(installer)) throw new InvalidDataException("An existing cached Miniforge installer has a different hash. Select a new installation folder.");
            File.Move(partial, installer);
        }
        string version = Value((Dictionary<string, object>)Release["downloads"], "miniforge_version");
        string manager = Path.Combine(basePath, "managers", "miniforge-" + version + "-" + Guid.NewGuid().ToString("N").Substring(0, 8));
        Directory.CreateDirectory(Path.GetDirectoryName(manager));
        Log("Installing a private Miniforge environment. System Python and PATH remain unchanged.");
        // NSIS requires /D to be last and takes the remainder as the destination.
        string arguments = "/InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=" + manager;
        int status = Run(installer, arguments, basePath);
        if (status != 0) throw new InvalidOperationException("Miniforge setup returned " + status + ". See the setup log.");
        string result = Path.Combine(manager, "python.exe");
        if (!File.Exists(result) || Run(result, Arguments("-I", "-m", "conda", "--version"), basePath) != 0)
            throw new InvalidOperationException("Miniforge did not produce a working Python/Conda installation.");
        File.WriteAllText(receipt, Json.Serialize(new { python_relative = result.Substring(Path.GetFullPath(basePath).Length).TrimStart('\\', '/') }), Encoding.UTF8);
        return result;
    }
    static void Shortcut(string path, string target, string arguments, string workingDirectory)
    {
        Type type = Type.GetTypeFromProgID("WScript.Shell");
        if (type == null) throw new InvalidOperationException("Windows shortcut service is unavailable.");
        object shell = Activator.CreateInstance(type), link = null;
        try
        {
            link = type.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[] { path });
            Type linkType = link.GetType();
            linkType.InvokeMember("TargetPath", BindingFlags.SetProperty, null, link, new object[] { target });
            linkType.InvokeMember("Arguments", BindingFlags.SetProperty, null, link, new object[] { arguments });
            linkType.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, link, new object[] { workingDirectory });
            linkType.InvokeMember("Save", BindingFlags.InvokeMethod, null, link, null);
        }
        finally { if (link != null) Marshal.ReleaseComObject(link); Marshal.ReleaseComObject(shell); }
    }
    static string Install(string basePath, string device, bool fresh, bool shortcuts)
    {
        CheckWindows(); basePath = Path.GetFullPath(basePath); Directory.CreateDirectory(basePath);
        LogFile = Path.Combine(basePath, "setup-" + DateTime.UtcNow.ToString("yyyyMMddTHHmmss") + ".log");
        string mutexName;
        using (var stream = new MemoryStream(Encoding.UTF8.GetBytes(basePath.ToLowerInvariant()))) mutexName = "Local\\MultiAxisPrintingSetup-" + Hash(stream).Substring(0, 24);
        using (var mutex = new Mutex(false, mutexName))
        {
            bool held;
            try { held = mutex.WaitOne(0); } catch (AbandonedMutexException) { held = true; }
            if (!held) throw new IOException("Another MultiAxisPrinting setup is already running in this folder.");
            try
            {
                Log("MultiAxisPrinting setup: " + Value(Release, "release_id"));
                Log("MAP backend algorithms and integration: https://github.com/neelotpal-d/MAP");
                Log("GUI and existing FEA source: https://github.com/RyanTaoLiu/MultiAxisPrinting/tree/dev2");
                string root = AppRoot(basePath); Extract(root); string manager = EnsureManager(basePath);
                string command = Arguments("-I", "-B", Path.Combine(root, "installation", "bootstrap", "install_runtime.py"), "--app-root", root, "--device", device);
                if (fresh) command += " --fresh";
                if (Run(manager, command, root) != 0) throw new InvalidOperationException("Application setup failed. Existing runtimes were retained. See " + LogFile);
                string state = Path.Combine(root, ".runtime", "bootstrap-result.json");
                var result = ReadObject(File.ReadAllText(state));
                if (!Convert.ToBoolean(result["ready"])) throw new InvalidOperationException("The application was not marked ready.");
                string installedExe = Path.Combine(basePath, "MultiAxisPrinting.exe");
                string current = Assembly.GetExecutingAssembly().Location;
                if (!String.Equals(Path.GetFullPath(current), Path.GetFullPath(installedExe), StringComparison.OrdinalIgnoreCase)) File.Copy(current, installedExe, true);
                if (shortcuts)
                {
                    string programs = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "MultiAxisPrinting"); Directory.CreateDirectory(programs);
                    foreach (string folder in new[] { programs, Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory) })
                    {
                        Shortcut(Path.Combine(folder, "MultiAxisPrinting.lnk"), installedExe, Arguments("--launch", root), root);
                        Shortcut(Path.Combine(folder, "MultiAxisPrinting Instructions.lnk"), Path.Combine(root, "course_reporting", "web", "instructions.html"), "", root);
                    }
                }
                Log("Setup complete. Use the MultiAxisPrinting shortcut to launch, or open the offline instructions shortcut."); return root;
            }
            finally { mutex.ReleaseMutex(); }
        }
    }
    static int Launch(string root)
    {
        root = Path.GetFullPath(root); string recordPath = Path.Combine(root, ".runtime", "selection.json");
        var record = ReadObject(File.ReadAllText(recordPath));
        if (Value(record, "platform") != "win-64") throw new InvalidDataException("The saved runtime is not a Windows profile.");
        string python = SafePath(root, Value(record, "python"));
        LogFile = Path.Combine(root, ".runtime", "launch.log");
        int status = Run(python, Arguments("-I", "-B", Path.Combine(root, "launch.py"), "--installed-runtime"), root);
        if (status != 0) MessageBox.Show("The application could not finish launching. See " + LogFile, "MultiAxisPrinting", MessageBoxButtons.OK, MessageBoxIcon.Error);
        return status;
    }
    static string Option(string[] args, string name, string fallback)
    {
        int index = Array.IndexOf(args, name); if (index < 0) return fallback;
        if (index + 1 >= args.Length) throw new ArgumentException("Missing value for " + name);
        return args[index + 1];
    }
    [STAThread]
    static int Main(string[] args)
    {
        ServicePointManager.SecurityProtocol = (SecurityProtocolType)3072;
        try
        {
            if (Array.IndexOf(args, "--self-test") >= 0)
            {
                VerifyPayload();
                if (Quote("a b\\") != "\"a b\\\\\"") throw new Exception("Argument quoting check failed.");
                bool refused = false; try { SafePath(Path.GetTempPath(), "../escape"); } catch (InvalidDataException) { refused = true; }
                if (!refused) throw new Exception("Archive containment check failed.");
                Console.WriteLine(Json.Serialize(new { status = "passed", release = Release, prebuilt_accelerator_assets = "present", mode = "no-download/no-install self-test" })); return 0;
            }
            if (Array.IndexOf(args, "--extract-only") >= 0)
            { string root = Option(args, "--extract-only", null); Extract(root); Console.WriteLine(root); return 0; }
            if (Array.IndexOf(args, "--launch") >= 0) { ShowWindow(GetConsoleWindow(), 0); return Launch(Option(args, "--launch", null)); }
            if (Array.IndexOf(args, "--headless") >= 0)
            { Install(Option(args, "--destination", DefaultBase), Option(args, "--device", "auto"), Array.IndexOf(args, "--fresh") >= 0, Array.IndexOf(args, "--no-shortcuts") < 0); return 0; }
            ShowWindow(GetConsoleWindow(), 0); Application.EnableVisualStyles(); Application.SetCompatibleTextRenderingDefault(false);
            var window = new Form { Text = "Install MultiAxisPrinting", Size = new Size(850, 650), MinimumSize = new Size(700, 550), StartPosition = FormStartPosition.CenterScreen };
            var layout = new TableLayoutPanel { Dock = DockStyle.Fill, Padding = new Padding(18), ColumnCount = 1, RowCount = 9 };
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize)); layout.RowStyles.Add(new RowStyle(SizeType.AutoSize)); layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize)); layout.RowStyles.Add(new RowStyle(SizeType.AutoSize)); layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize)); layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 25)); layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            window.Controls.Add(layout);
            layout.Controls.Add(new Label { AutoSize = true, Text = "Interface, Python environment and offline course instructions", Font = new Font(SystemFonts.DefaultFont.FontFamily, 15), Margin = new Padding(0, 0, 0, 12) });
            layout.Controls.Add(new Label { AutoSize = true, MaximumSize = new Size(780, 0), Text = "Setup downloads pinned dependencies and the tested MAP backend release when required, then installs verified prebuilt C++ support accelerators. It installs only for your Windows account. Existing Python installations are preserved. MSVC and a separate CUDA Toolkit are not needed. Leave this window open until the checks finish.", Margin = new Padding(0, 0, 0, 12) });
            var sources = new FlowLayoutPanel { AutoSize = true, FlowDirection = FlowDirection.TopDown, WrapContents = false, Dock = DockStyle.Top, Margin = new Padding(0, 0, 0, 10) };
            var backendSource = new LinkLabel { AutoSize = true, Text = "MAP backend algorithms and integration - source on GitHub" };
            backendSource.LinkClicked += (sender, e) => Process.Start(new ProcessStartInfo("https://github.com/neelotpal-d/MAP") { UseShellExecute = true });
            var guiSource = new LinkLabel { AutoSize = true, Text = "GUI and existing FEA - MultiAxisPrinting source on GitHub" };
            guiSource.LinkClicked += (sender, e) => Process.Start(new ProcessStartInfo("https://github.com/RyanTaoLiu/MultiAxisPrinting/tree/dev2") { UseShellExecute = true });
            sources.Controls.AddRange(new Control[] { backendSource, guiSource }); layout.Controls.Add(sources);
            var destination = new TextBox { Text = DefaultBase, Dock = DockStyle.Top, Margin = new Padding(0, 0, 0, 10) }; layout.Controls.Add(destination);
            var cpu = new CheckBox { AutoSize = true, Text = "CPU only (smaller download); otherwise detect NVIDIA CUDA automatically" }; layout.Controls.Add(cpu);
            var fresh = new CheckBox { AutoSize = true, Text = "Repair using a fresh runtime (retains the previous runtime)" }; layout.Controls.Add(fresh);
            var buttons = new FlowLayoutPanel { AutoSize = true, Dock = DockStyle.Fill };
            var install = new Button { Text = "Install / Check", AutoSize = true }; var launch = new Button { Text = "Launch interface", AutoSize = true, Enabled = false };
            var guide = new Button { Text = "Open instructions", AutoSize = true, Enabled = false }; buttons.Controls.AddRange(new Control[] { install, launch, guide }); layout.Controls.Add(buttons);
            var progress = new ProgressBar { Dock = DockStyle.Top, Style = ProgressBarStyle.Blocks }; layout.Controls.Add(progress);
            var output = new TextBox { Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Both, WordWrap = false, Dock = DockStyle.Fill }; layout.Controls.Add(output);
            bool running = false; string installedRoot = null;
            Notify = message => { if (!window.IsDisposed) window.BeginInvoke((Action)(() => { output.AppendText(message + Environment.NewLine); })); };
            window.FormClosing += (sender, e) => { if (running) { e.Cancel = true; MessageBox.Show("Setup is still running. Wait for it to finish; details are recorded in the setup log."); } };
            install.Click += (sender, e) =>
            {
                string selected = destination.Text; bool cpuOnly = cpu.Checked, repair = fresh.Checked;
                if (MessageBox.Show("Install a private Miniforge/Python environment and download the application's pinned dependencies into:\n\n" + selected + "\n\nContinue?", "Install MultiAxisPrinting", MessageBoxButtons.OKCancel, MessageBoxIcon.Information) != DialogResult.OK) return;
                running = true; install.Enabled = false; launch.Enabled = false; destination.Enabled = false; cpu.Enabled = false; fresh.Enabled = false; progress.Style = ProgressBarStyle.Marquee;
                Task.Factory.StartNew(() =>
                {
                    string error = null;
                    try { installedRoot = Install(selected, cpuOnly ? "cpu" : "auto", repair, true); }
                    catch (Exception failure) { error = failure.Message; Log("SETUP FAILED: " + error); }
                    window.BeginInvoke((Action)(() =>
                    {
                        running = false; install.Enabled = true; destination.Enabled = true; cpu.Enabled = true; fresh.Enabled = true; progress.Style = ProgressBarStyle.Blocks;
                        launch.Enabled = error == null; guide.Enabled = installedRoot != null;
                        if (error != null) MessageBox.Show(error, "Setup did not finish", MessageBoxButtons.OK, MessageBoxIcon.Error);
                        else { progress.Value = 100; MessageBox.Show("Setup passed. Use Launch interface or the new desktop shortcuts.", "MultiAxisPrinting ready"); }
                    }));
                });
            };
            launch.Click += (sender, e) => Process.Start(new ProcessStartInfo(Assembly.GetExecutingAssembly().Location, Arguments("--launch", installedRoot)) { UseShellExecute = false, CreateNoWindow = true });
            guide.Click += (sender, e) => Process.Start(new ProcessStartInfo(Path.Combine(installedRoot, "course_reporting", "web", "instructions.html")) { UseShellExecute = true });
            Application.Run(window); return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.ToString());
            if (args.Length == 0 || Array.IndexOf(args, "--launch") >= 0) MessageBox.Show(error.Message, "MultiAxisPrinting setup", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
