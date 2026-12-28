//! The server's exit without libc exit(), for an engine whose runtime cannot run its finalisers after the close.
const std = @import("std");

extern "c" fn fflush(stream: ?*anyopaque) c_int;
extern "c" fn alarm(seconds: c_uint) c_uint;
extern "c" var stdout: ?*anyopaque;
extern "c" fn flockfile(stream: ?*anyopaque) void;

/// Seconds the C stdio flush may take before SIGALRM ends the process instead.
pub const flush_backstop_s: c_uint = 2;

/// Ends the process with `code` and no exit handlers; C stdio is flushed first under a SIGALRM backstop.
pub fn leave(code: u8) noreturn {
    var mask = std.posix.sigemptyset();
    std.posix.sigaddset(&mask, .ALRM);
    std.posix.sigprocmask(std.posix.SIG.UNBLOCK, &mask, null);
    const dfl: std.posix.Sigaction = .{ .handler = .{ .handler = std.posix.SIG.DFL }, .mask = std.posix.sigemptyset(), .flags = 0 };
    std.posix.sigaction(.ALRM, &dfl, null);
    _ = alarm(flush_backstop_s);
    _ = fflush(null);
    std.c._exit(code);
}

/// Ends a server with replies open without freeing them; raw exit skips libc finalizers while workers may be active.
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
pub fn statusUnderHeldFini(comptime exit_fn: fn () noreturn, wait_ms: u32) !?u8 {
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

fn holdStdout(locked: *std.atomic.Value(bool)) void {
    flockfile(stdout);
    locked.store(true, .release);
    while (true) {
        const ts: std.c.timespec = .{ .sec = 60, .nsec = 0 };
        _ = std.c.nanosleep(&ts, null);
    }
}

fn signalUnderHeldStdio(wait_ms: u32) !?u32 {
    const pid = std.c.fork();
    if (pid < 0) return error.ForkFailed;
    if (pid == 0) {
        var locked = std.atomic.Value(bool).init(false);
        _ = std.Thread.spawn(.{}, holdStdout, .{&locked}) catch std.c._exit(100);
        while (!locked.load(.acquire)) std.Thread.yield() catch {};
        leave(3);
    }
    var waited: u32 = 0;
    while (waited < wait_ms) : (waited += 10) {
        var st: c_int = 0;
        if (std.c.waitpid(pid, &st, std.c.W.NOHANG) == pid) {
            const s: u32 = @bitCast(st);
            if (!std.c.W.IFSIGNALED(s)) return error.ChildExited;
            return @intFromEnum(std.c.W.TERMSIG(s));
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

test "raw exit still ends the process when another thread holds a stdio lock during fflush" {
    const wait_ms: u32 = (flush_backstop_s + 3) * 1000;
    try std.testing.expectEqual(@as(?u32, @intFromEnum(std.c.SIG.ALRM)), try signalUnderHeldStdio(wait_ms));
}
