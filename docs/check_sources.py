from pathlib import Path
import json,hashlib,sys
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
expected=json.loads(Path(__file__).with_name('source_fingerprints.json').read_text())
changed=[p for p,h in expected.items() if not (root/p).is_file() or hashlib.sha256((root/p).read_bytes()).hexdigest()!=h]
print(json.dumps(dict(checked=len(expected),changed_or_missing=changed),indent=2))
sys.exit(bool(changed))
