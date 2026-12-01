"""Build a small, offline, hash-guarded update for the November 27 Mac package."""
from pathlib import Path
import base64, hashlib, io, json, plistlib, zipfile

FILES={
 'MultiAxisPrinting-dev/src/utils/fieldDialogPresentation.py':'946fd73f27df0ba9a3c406018d9c47d7aef0ca94fa8fb5391bbf54c95b79a158',
 'check_environment.py':'3a3162d5c2b34ef7dd60973d626303ce8b4e825ca93ca37b00486ca30cbb9f4e',
}
NAME='MultiAxisPrinting-Mac-UI-Fix-20261201.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()

def build(root, output, revision):
 root,output=Path(root),Path(output)
 dependencies={p.relative_to(root).as_posix():sha(p.read_bytes()) for p in [root/'installation/profiles.json',root/'installation/locks_manifest.json',*sorted((root/'installation/locks').glob('*.txt'))]}
 rows=[dict(path=n,sha256=sha((root/n).read_bytes()),accepted_previous_sha256=sorted({old,sha((root/n).read_bytes())}),executable=False) for n,old in FILES.items()]
 manifest=dict(format='multiaxis-existing-install-update',version=1,target_commit=revision,
  baseline_packages=['20261127-snapshot-cea4c9e0216b'],files=rows,dependency_hashes=dependencies,
  target_manifest=json.loads((root/'SOURCE_MANIFEST.json').read_bytes()))
 packed=io.BytesIO()
 with zipfile.ZipFile(packed,'w',zipfile.ZIP_DEFLATED) as z:
  z.writestr('update.json',json.dumps(manifest,indent=2))
  for n in FILES:z.writestr('files/'+n,(root/n).read_bytes())
 payload=packed.getvalue()
 helper=(root/'installation/updates/apply_existing_update.py').read_text(encoding='utf8')
 old="if __name__ == '__main__': raise SystemExit(main())";assert helper.count(old)==1
 helper='import sys\nupdate_args=["--package",sys.argv[1],"--command-file",sys.argv[2],*sys.argv[3:]]\n'+helper.replace(old,"if __name__ == '__main__': raise SystemExit(main(update_args))")
 header='''#!/bin/bash
set -u
# PAYLOAD_SHA256=@SHA@
base="$HOME/.local/share/multiaxisprinting"
root="${MAP_UPDATE_ROOT:-}"
if [[ -z "$root" && -f "$base/current-app.txt" ]]; then root="$(cat "$base/current-app.txt")"; fi
if [[ -z "$root" && -f "$base/versions/20261127-snapshot-cea4c9e0216b/launch.py" ]]; then root="$base/versions/20261127-snapshot-cea4c9e0216b"; fi
if [[ ! -f "$root/launch.py" ]]; then
 echo 'Installation not found. Set MAP_UPDATE_ROOT to the application folder containing launch.py.'
 exit 1
fi
if [[ -t 0 && "$#" == 0 ]]; then
 echo "Close MultiAxisPrinting. Updating: $root"
 read -r -p 'Press Return to continue, or Ctrl+C to cancel. ' unused
fi
status=1
for candidate in "${MAP_UPDATE_PYTHON:-}" "$root"/.runtime/*/bin/python python3; do
 [[ -n "$candidate" ]] || continue
 if "$candidate" -I -B -c 'import sys;sys.exit(sys.version_info < (3,10))' >/dev/null 2>&1; then
  "$candidate" -I -B - "$root" "$0" "$@" <<'PY_MAC_UI_FIX'
@HELPER@
PY_MAC_UI_FIX
  status=$?
  break
 fi
done
if [[ -t 0 ]]; then read -r -p 'Press Return to close. ' unused; fi
exit "$status"
'''.replace('@SHA@',sha(payload)).replace('@HELPER@',helper)
 command=header.encode()+b'\n__MULTIAXIS_UPDATE_PAYLOAD__\n'+base64.encodebytes(payload)
 launcher='''#!/bin/bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
exec /usr/bin/osascript - "$here/../Resources/UPDATE_MAC_UI_FIX.command" <<'APPLESCRIPT'
on run argv
 tell application "Terminal"
  activate
  do script "/bin/bash " & quoted form of (item 1 of argv)
 end tell
end run
APPLESCRIPT
'''
 readme='Close MultiAxisPrinting and extract the complete ZIP.\nUse Bash first: open Terminal, type bash and a space, drag\nUPDATE_MAC_UI_FIX.command into it and press Return.\nUpdate MultiAxisPrinting.app is an optional wrapper for the same command.\nWait for Update verified. Restart with your existing application shortcut.\nThis targets the November 27 package and changes two Python files plus integrity metadata.\nNo dependencies, native libraries, settings, models or projects are replaced.\nIt fixes callbacks to deleted parameter widgets and adds bounded cold-start self-check diagnostics.\nUnknown local edits or dependency profiles stop before writes. Native Mac retesting remains required.\nFor Terminal: bash UPDATE_MAC_UI_FIX.command --check\nApply: bash UPDATE_MAC_UI_FIX.command\nRollback: bash UPDATE_MAC_UI_FIX.command --rollback latest\nFor a custom folder: MAP_UPDATE_ROOT="/actual/app/folder" bash UPDATE_MAC_UI_FIX.command\nSecurity help: https://github.com/RyanTaoLiu/Vector3DP/blob/main/DOWNLOAD_SECURITY.md#macos\nKeep Gatekeeper enabled. Local usernames/paths may appear in diagnostic logs.\n'
 output.mkdir(parents=True,exist_ok=True)
 dest=output/NAME
 def member(z,n,b,executable=False):
  info=zipfile.ZipInfo(n,(2026,12,1,0,0,0));info.create_system=3;info.external_attr=(0o100755 if executable else 0o100644)<<16;info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,b)
 with zipfile.ZipFile(dest,'x') as z:
  member(z,'UPDATE_MAC_UI_FIX.command',command,True)
  member(z,'READ_ME_FIRST.txt',readme.encode())
  pre='Update MultiAxisPrinting.app/Contents/'
  member(z,pre+'Resources/UPDATE_MAC_UI_FIX.command',command,True)
  member(z,pre+'MacOS/Update',launcher.encode(),True)
  member(z,pre+'Info.plist',plistlib.dumps(dict(CFBundleName='Update MultiAxisPrinting',CFBundleIdentifier='org.multiaxisprinting.uifix',CFBundleExecutable='Update',CFBundlePackageType='APPL',CFBundleVersion='20261201',LSMinimumSystemVersion='14.0')))
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 return dict(path=str(dest),sha256=sha(dest.read_bytes()),bytes=dest.stat().st_size,changed_files=list(FILES),native_macos_execution='not_run')
