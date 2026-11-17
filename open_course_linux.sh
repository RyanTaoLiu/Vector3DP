#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
xdg-open "$root/course_reporting/web/instructions.html"
