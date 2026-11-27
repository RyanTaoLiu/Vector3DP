#!/usr/bin/env bash
root="$(cd -- "$(dirname -- "$0")" && pwd)" || exit 1
status=1
found=0
for candidate in "${MAP_UPDATE_PYTHON:-}" "$root/.runtime/osx-arm64/bin/python" "$root/.runtime/osx-64/bin/python" "$root/.runtime/linux-64/bin/python" python3 python; do
    [[ -n "$candidate" ]] || continue
    if "$candidate" -c 'import sys;sys.exit(sys.version_info < (3,10))' >/dev/null 2>&1; then
        found=1
        "$candidate" "$root/update_interface.py" --package "$root" "$@"
        status=$?
        break
    fi
done
if [[ "$found" == 0 ]]; then
    printf '%s\n' 'Python 3.10+ was not found. Use the Python that normally launches this interface.'
fi
if [[ -t 0 ]]; then read -r -p 'Press Return to close...' _; fi
exit "$status"
