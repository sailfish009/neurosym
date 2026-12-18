#!/usr/bin/env bash
# External Maru runtime dependency for transformer_v0.0001.
MARU_ROOT="${MARU_ROOT:-/research/maru_v0.0005}"
MARU_ROOT="$(cd "$MARU_ROOT" && pwd)"
MARU_RUNTIME="${MARU_RUNTIME:-$MARU_ROOT/runtime/maru-socket}"
export MARU_ROOT MARU_RUNTIME
MARU="$MARU_RUNTIME"
export MARU
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILES=""
while IFS= read -r p; do [ -n "$p" ] && FILES+="$MARU_ROOT/$p "; done < "$MARU_ROOT/channel.lst"
while IFS= read -r p; do [ -n "$p" ] && FILES+="$ROOT/$p "; done < "$ROOT/channel.lst"
