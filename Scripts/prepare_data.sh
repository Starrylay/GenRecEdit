#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

category="${1:-${CATEGORY:-Cell_Phones_and_Accessories}}"
if [[ $# -gt 0 ]]; then
  shift
fi

python prepare_edit_data.py --category="$category" "$@"
