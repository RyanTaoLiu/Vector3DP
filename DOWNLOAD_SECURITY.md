# Installer blocked? Security and permission help

Choose your system: [Windows / SmartScreen](#windows) · [macOS / Gatekeeper](#macos) · [Linux / permissions and launcher prompts](#linux).

Use the [published installer downloads](INSTALLERS.md) and compare the file's SHA256 with `SHA256SUMS.txt` in the **same release**. These development packages may be unsigned or lack download reputation. Match the exact message below; an unrecognized publisher warning does not establish a malware detection.

## Windows

**“Windows protected your PC” or “unrecognized app”:** after confirming the download source and checksum, select **More info → Run anyway**, if offered. If there is no Run anyway option, Smart App Control or an organisation's policy may block it; ask the administrator. Keep those protections enabled.

**A named Defender/antivirus threat, failed virus scan, or a mismatched checksum:** stop and report the exact message, detection name, filename and checksum. Do not use the reputation-warning steps to override a malware detection or add an antivirus exclusion.

To check the downloaded EXE, open PowerShell and use its actual path:

```powershell
Get-FileHash -Algorithm SHA256 "$env:USERPROFILE\Downloads\MultiAxisPrinting-Setup-Windows.exe"
```

Official reference: [Microsoft — SmartScreen reputation and policy restrictions](https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation).

## macOS

**Installer entry points:** the `.app` opens Terminal; the sibling `.command` runs the same installer through Bash. If Finder reports **“The file can’t be found”** for the `.app`, use the [Terminal steps in the Mac installation guide](https://github.com/RyanTaoLiu/Vector3DP/blob/main/INSTALLERS.md#macos). Keep the whole extracted folder together: the `.command` uses files inside the `.app` bundle.

**“Apple could not verify”, “developer cannot be verified” or an unidentified-developer/notarization warning:** confirm the source and ZIP checksum, extract the entire ZIP, and try opening **Install MultiAxisPrinting.app** once. Then open **System Settings → Privacy & Security**, scroll to **Security**, and choose **Open Anyway** for that named app when offered. Confirm **Open** in the follow-up prompt. An organisation may restrict this option; ask its administrator if unavailable.

**“Will damage your computer”, a malware detection, “app is damaged”, or a mismatched checksum:** stop and report the exact message and downloaded file. A damaged-app alert can indicate modification or corruption; do not remove quarantine attributes or disable Gatekeeper to force it to run.

To check the original downloaded ZIP, open Terminal:

```bash
shasum -a 256 "$HOME/Downloads/MultiAxisPrinting-Setup-macOS.zip"
```

Keep the extracted ZIP contents together. If double-clicking a trusted `.command` file opens a text editor, the supplied command is also a Terminal entry point: type `bash` followed by a space, drag **Install MultiAxisPrinting.command** into Terminal, and press Return. This is an alternative launcher, not a remedy for a malware or damaged-app alert.

Official reference: [Apple — Open apps safely on your Mac](https://support.apple.com/en-gb/102445).

## Linux

**Double-click opens the `.sh` as text, or direct execution says “Permission denied”:** run the verified installer through Bash. No executable-bit change is needed for this route:

```bash
sha256sum "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"
bash "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"
```

Compare the first command's output with the Linux release's `SHA256SUMS.txt` before running the second. Replace the example with the actual downloaded file path. The installer also verifies its embedded source and Miniforge download. It does not use sudo or install system packages.

**A desktop shortcut is labelled untrusted:** use the installed application-menu entry, or run `bash "/actual/application-root/Launch MultiAxisPrinting.sh"` from Terminal. The installer prints the application root. Desktop trust prompts vary with the Linux desktop; only approve a launcher you have inspected and obtained from your own verified installation.

**Permission is still denied, security policy blocks execution, a checksum fails, or an actual malware alert appears:** stop and report the exact message and file path. On a managed computer, ask its administrator. Do not use `sudo`, blanket `chmod` changes, antivirus exclusions, or disabled security policies as a workaround. A dependency/self-check failure is a different setup problem: retain the setup log shown by the installer.

Official reference: [GNU Bash — invoking a shell script from a file](https://www.gnu.org/software/bash/manual/html_node/Invoking-Bash.html). Linux desktop launch prompts are desktop-specific rather than one common Gatekeeper/SmartScreen dialog.

## What to send if still blocked

Send the operating system/version, exact installer filename, its SHA256, and the full alert text or screenshot. If setup started, include its setup log; see [installation folders and logs](INSTALLERS.md#installation-folders). Keep security checks enabled. Installation does not require global security changes or broad exclusions.
