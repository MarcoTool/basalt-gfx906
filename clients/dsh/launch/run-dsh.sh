#!/usr/bin/env bash
# Example launcher: starts imgproxy if it is not listening yet, preloads the undici timeout shim, then runs dsh.
# Usage: IMGPROXY_UPSTREAM=http://SERVER:4000 IMGPROXY_STORE_URL=http://SERVER:8081/img/ ./run-dsh.sh <dsh args>
set -e
HERE=$(cd "$(dirname "$0")/.." && pwd)
LISTEN=${IMGPROXY_LISTEN:-127.0.0.1:8082}
PORT=${LISTEN##*:}; HOST=${LISTEN%:*}
case "$HOST" in ""|0.0.0.0|"[::]"|"::") HOST=127.0.0.1 ;; esac   # a wildcard listener answers on loopback
HOST=${HOST#[}; HOST=${HOST%]}
if ! (exec 3<>"/dev/tcp/$HOST/$PORT") 2>/dev/null; then
    if [ -z "$IMGPROXY_UPSTREAM" ] || [ -z "$IMGPROXY_STORE_URL" ]; then
        echo "run-dsh: set IMGPROXY_UPSTREAM and IMGPROXY_STORE_URL (imgproxy is not running on port $PORT)" >&2
        exit 1
    fi
    LOG=${IMGPROXY_LOG:-${TMPDIR:-/tmp}/imgproxy.log}
    python3 -I "$HERE/imgproxy/imgproxy.py" >>"$LOG" 2>&1 &
    sleep 1
fi
# Quoted so that a checkout path containing spaces survives NODE_OPTIONS splitting.
export NODE_OPTIONS="${NODE_OPTIONS:+$NODE_OPTIONS }--import=\"$HERE/dsh/undici-timeout.mjs\""
exec dsh "$@"
