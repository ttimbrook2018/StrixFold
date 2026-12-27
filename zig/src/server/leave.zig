//! The server's exit without libc exit(), for an engine whose runtime cannot run its finalisers after the close.
const std = @import("std");

extern "c" fn fflush(stream: ?*anyopaque) c_int;

/// Ends the process with `code` and no exit handlers; C stdio is flushed first, as exit() would have flushed it.
pub fn leave(code: u8) noreturn {
    _ = fflush(null);
    std.c._exit(code);
}

/// Ends a server with replies still open, without freeing what they read.
/// A raw-exit engine must not run libc finalizers while its worker threads may still be active.
pub fn exitWithOpenConnections(code: u8, raw_exit: bool) noreturn {
    if (raw_exit) leave(code);
    std.process.exit(code);
}

extern "c" fn atexit(f: *const fn () callconv(.c) void) c_int;

fn holdForever() callconv(.c) void {
    while (true) {
        const ts: std.c.timespec = .{ .sec = 60, .nsec = 0 };
        _ = std.c.nanosleep(&ts, null);
    }
}

fn rawOpenExit() noreturn {
    exitWithOpenConnections(3, true);
}

fn libcOpenExit() noreturn {
    exitWithOpenConnections(3, false);
}

/// `exit_fn`'s status in a forked child whose atexit handler never returns; null: alive after `wait_ms` (killed).
fn statusUnderHeldFini(comptime exit_fn: fn () noreturn, wait_ms: u32) !?u8 {
    const pid = std.c.fork();
    if (pid < 0) return error.ForkFailed;
    if (pid == 0) {
        if (atexit(holdForever) != 0) std.c._exit(100);
        exit_fn();
    }
    var waited: u32 = 0;
    while (waited < wait_ms) : (waited += 10) {
        var st: c_int = 0;
        const r = std.c.waitpid(pid, &st, std.c.W.NOHANG);
        if (r == pid) {
            const s: u32 = @bitCast(st);
            if (!std.c.W.IFEXITED(s)) return error.ChildSignalled;
            return std.c.W.EXITSTATUS(s);
        }
        const ts: std.c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&ts, null);
    }
    _ = std.c.kill(pid, std.c.SIG.KILL);
    var st: c_int = 0;
    _ = std.c.waitpid(pid, &st, 0);
    return null;
}

test "open-connection raw exit skips a held atexit handler" {
    try std.testing.expectEqual(@as(?u8, 3), try statusUnderHeldFini(rawOpenExit, 5000));
}

test "open-connection libc exit keeps its existing semantics" {
    try std.testing.expectEqual(@as(?u8, null), try statusUnderHeldFini(libcOpenExit, 300));
}
