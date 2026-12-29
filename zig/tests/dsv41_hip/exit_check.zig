//! tf-dsv41-exit-check LIB [MODE]: open+close LIB then leave 3. MODE: none|--return|--held-raw|--held-libc.
const std = @import("std");
const leave = @import("leave");

const status: u8 = 3;

extern "c" fn atexit(f: *const fn () callconv(.c) void) c_int;

/// An exit handler that never returns, as libamdhip64's finalizers do while engine threads are active.
fn holdForever() callconv(.c) void {
    while (true) {
        const ts: std.c.timespec = .{ .sec = 60, .nsec = 0 };
        _ = std.c.nanosleep(&ts, null);
    }
}

pub fn main(init: std.process.Init) !u8 {
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    const mode: []const u8 = if (argv.len == 3) argv[2] else "";
    const held_raw = std.mem.eql(u8, mode, "--held-raw");
    const held_libc = std.mem.eql(u8, mode, "--held-libc");
    if (argv.len < 2 or argv.len > 3 or
        (argv.len == 3 and !std.mem.eql(u8, mode, "--return") and !held_raw and !held_libc))
    {
        std.debug.print("usage: tf-dsv41-exit-check LIB [--return|--held-raw|--held-libc]\n", .{});
        return 2;
    }
    var lib = std.DynLib.open(argv[1]) catch |e| {
        std.debug.print("tf-dsv41-exit-check: cannot open {s} ({s})\n", .{ argv[1], @errorName(e) });
        return 2;
    };
    lib.close();
    // C stdio, which a pipe buffers until exit(): leave() has to flush it
    _ = std.c.printf("exit-check: the library was opened and closed; leaving with %d\n", @as(c_int, status));
    if (held_raw or held_libc) {
        std.debug.print("exit-check: held atexit handler installed; exitWithOpenConnections(3, {s})\n", .{if (held_raw) "true" else "false"});
        if (atexit(holdForever) != 0) return 2;
        leave.exitWithOpenConnections(status, held_raw);
    }
    if (argv.len == 3) return status;
    leave.leave(status);
}
