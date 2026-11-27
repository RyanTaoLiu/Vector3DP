# Opening a downloaded installer

Use the project's published installer and compare its SHA256 with the
`SHA256SUMS.txt` in the same release. These development packages may be unsigned
or lack established download reputation. Follow the instructions for the exact
message; a reputation warning and a named malware detection are different.

## Windows

For a trusted **Windows protected your PC / unrecognized app** SmartScreen warning,
**More info → Run anyway** may be available. If organisational policy or Smart App
Control blocks execution without that option, ask the administrator. A named
Defender/antivirus detection should be reported with its detection name, filename
and checksum rather than treated as a routine reputation prompt.

To inspect a downloaded file's SHA256, open PowerShell:

```powershell
Get-FileHash -Algorithm SHA256 "$env:USERPROFILE\Downloads\MultiAxisPrinting-Setup-Windows.exe"
```

[Microsoft's SmartScreen guidance](https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation).

## macOS

For a trusted unidentified-developer/notarization warning, first attempt to open
the app, then use **System Settings → Privacy & Security → Open Anyway** for that
named file when available. Keep the complete extracted Mac ZIP together.
The supplied **Install MultiAxisPrinting.command** is the Terminal alternative:

```bash
bash "/path/to/extracted/Install MultiAxisPrinting.command"
```

Replace that example with the actual command-file path, or type `bash` and a space
in Terminal, drag the command file into Terminal, then press Return.
For the downloaded ZIP's hash:

```bash
shasum -a 256 "$HOME/Downloads/MultiAxisPrinting-Setup-macOS.zip"
```

[Apple's instructions for opening apps](https://support.apple.com/en-us/102445).

## Linux

The `.sh` installer is run through Bash and does not require an executable-bit
change. Check its hash, then run the downloaded file:

```bash
sha256sum "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"
bash "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"
```

Compare the hash with the Linux release's `SHA256SUMS.txt`. Use the actual download
path if different. The installer also verifies its embedded source and Miniforge
download. It does not use sudo or install system packages.

Keep system security checks enabled; these installation steps do not require
disabling Gatekeeper/SmartScreen, changing SSH/network settings or adding broad
antivirus exclusions.
