#!/bin/sh
# repro_rtld_nodelete.sh -- demonstrate the failure mode driver.zig's RTLD_NODELETE pin prevents.
#
# libamdhip64 registers process-wide atexit handlers. Driver.close() dlcloses it
# (std.DynLib.close). At process exit libc runs those handlers; if the DSO was
# unmapped, a handler that calls back into the runtime jumps into unmapped
# memory (SIGSEGV), unless another loaded object (hipBLAS) kept it resident.
#
# This reproducer needs no ROCm. It mirrors driver.zig's two-handle sequence:
# open with RTLD_LAZY, optionally pin with RTLD_LAZY | RTLD_NODELETE + dlclose(pin),
# then dlclose(h) before normal process exit.
#
#   ./repro_rtld_nodelete.sh           both cases; exit 0 only when plain faults (139) and NODELETE exits 0
#   ./repro_rtld_nodelete.sh --keep    keep the build directory
set -eu
ulimit -c 0  # the plain-dlclose case intentionally SIGSEGVs; don't leave a coredump record

keep=0
[ "${1:-}" = "--keep" ] && keep=1
dir=$(mktemp -d "${TMPDIR:-/tmp}/rtld-nodelete.XXXXXX")
[ "$keep" = 1 ] && echo "build dir: $dir"
trap '[ "$keep" = 1 ] || rm -rf "$dir"' EXIT

cat > "$dir/held.c" <<'EOF'
/* The DSO whose code the atexit handler calls into during normal exit. */
#include <stdio.h>
void work(void) { puts("HANDLER_RAN"); fflush(stdout); }
EOF

cat > "$dir/repro.c" <<'EOF'
/* Mirrors driver.zig's two-handle open + NODELETE pin + dlclose sequence. */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
static void (*work)(void);
static void handler(void) { work(); }
int main(int argc, char **argv) {
    int nodelete = argc > 2 && argv[1][0] == 'N';
    const char *path = argv[argc - 1];
    void *h = dlopen(path, RTLD_LAZY);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    work = (void (*)(void))dlsym(h, "work");
    if (!work) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 2; }
    atexit(handler);          /* process-wide; dlclose does NOT remove it */
    if (nodelete) {
        void *pin = dlopen(path, RTLD_LAZY | RTLD_NODELETE);
        if (!pin) { fprintf(stderr, "dlopen(NODELETE): %s\n", dlerror()); return 2; }
        dlclose(pin);
    }
    dlclose(h);               /* unmaps the DSO unless pinned with NODELETE */
    return 0;                 /* normal libc exit: atexit handlers run here */
}
EOF

cc -shared -fPIC -o "$dir/libheld.so" "$dir/held.c"
cc -o "$dir/repro" "$dir/repro.c" -ldl

plain=0
"$dir/repro" "$dir/libheld.so" >"$dir/plain.out" 2>&1 || plain=$?
nodelete=0
"$dir/repro" NODELETE "$dir/libheld.so" >"$dir/nodelete.out" 2>&1 || nodelete=$?
ran=0
grep -qx "HANDLER_RAN" "$dir/nodelete.out" && ran=1

echo "plain dlclose : exit $plain   (139 = SIGSEGV: the handler called into unmapped memory)"
echo "RTLD_NODELETE : exit $nodelete (0 = normal exit after handler ran; marker=$ran)"
if [ "$plain" = 139 ] && [ "$nodelete" = 0 ] && [ "$ran" = 1 ]; then
    echo "REPRODUCED: dlclose unmaps the DSO and the atexit handler faults; RTLD_NODELETE keeps it mapped through normal exit."
    exit 0
elif [ "$nodelete" = 0 ] && [ "$ran" = 1 ]; then
    echo "NOT REPRODUCED on this glibc (plain exit $plain): plain dlclose did not unmap/fault."
    exit 3
else
    echo "UNEXPECTED: NODELETE exit=$nodelete marker=$ran; check compiler and dlopen path."
    exit 1
fi
