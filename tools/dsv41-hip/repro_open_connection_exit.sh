#!/bin/sh
# repro_open_connection_exit.sh -- the open-connection shutdown path, unit level (no ROCm needed).
#
# serve.zig's emergency exit with replies still open used to be std.process.exit(0) for every
# engine. A raw-exit HIP engine must not run libc finalizers while its worker threads may still
# be active (the served boxes' core dumps: __hip_module_dtor / hsa_queue_destroy against a thread
# in hipStreamSynchronize / hipMemcpyHtoDAsync). The fix routes that path through
# leave.exitWithOpenConnections(code, raw_exit): _exit for raw-exit engines, std.process.exit for
# everyone else.
#
# This script builds tf-dsv41-exit-check and runs its two held-atexit modes:
#   --held-raw   a held atexit handler, then exitWithOpenConnections(3, true): exits 3 at once.
#   --held-libc  a held atexit handler, then exitWithOpenConnections(3, false): libc exit runs
#                the handler, which never returns, so a timeout kills it (124).
# The second mode is the pre-fix path: it shows why a raw-exit engine cannot use libc exit.
#
#   ./repro_open_connection_exit.sh [ZIG]
#
# ZIG defaults to $ZIG or zig on PATH. Exit 0 when both modes behave.
set -eu
ulimit -c 0  # the held-atexit cases fork and kill; don't leave coredump records

zig=${1:-${ZIG:-zig}}
command -v "$zig" >/dev/null 2>&1 || { echo "no zig (pass its path as the argument)"; exit 2; }
dir=$(mktemp -d "${TMPDIR:-/tmp}/open-conn-exit.XXXXXX")
trap 'rm -rf "$dir"' EXIT
root=$(cd "$(dirname "$0")/../.." && pwd)

# a trivial DSO for the LIB argument (the check opens and closes it)
printf 'int tf_ds_exit_check_dummy;\n' > "$dir/dummy.c"
cc -shared -fPIC -o "$dir/libdummy.so" "$dir/dummy.c"

# the check only needs the leave module and libc
"$zig" build-exe --dep leave \
    -Mroot="$root/zig/tests/dsv41_hip/exit_check.zig" \
    -Mleave="$root/zig/src/server/leave.zig" \
    -lc -femit-bin="$dir/exit_check"

raw=0
timeout 10 "$dir/exit_check" "$dir/libdummy.so" --held-raw >"$dir/raw.out" 2>&1 || raw=$?
libc=0
timeout 3 "$dir/exit_check" "$dir/libdummy.so" --held-libc >"$dir/libc.out" 2>&1 || libc=$?

echo "--held-raw  : exit $raw   (3 = _exit skipped the held handler)"
echo "--held-libc : exit $libc  (124 = timeout: libc exit ran the handler, which never returns)"
if [ "$raw" = 3 ] && [ "$libc" = 124 ]; then
    echo "PASS: the raw-exit path skips a held atexit handler; the libc path (the pre-fix behavior) does not."
else
    echo "FAIL: expected raw=3 and libc=124."
    exit 1
fi

cat <<'EOF'

Server-level check (Strix Halo twins; needs the model and HIP, not run here):
  1. Start rank 0 and rank 1 (serve-rank0.sh / serve-rank1.sh) with a model.
  2. Open a raw TCP connection to the port and send a partial request, so it stays open.
  3. Send SIGTERM to rank 0.
  4. Before the fix: the process hangs or faults in libc exit (HIP finalizers run against
     active engine threads; see the core dumps in the handoff). After: it exits 0 at once
     through _exit. Check the process is gone within a few seconds and no new core dump
     appears on either host.
EOF
