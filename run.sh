#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source tools/maru_env.sh
exec "$MARU" $FILES tests/support.l "$@"
