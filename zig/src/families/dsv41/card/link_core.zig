//! The ranks' second connection, for a round's messages and a prompt chunk's. Its tests need no GPU module.
const std = @import("std");

// CABLES: a core at each end limits a message, so with ip2 each goes in two halves, one a cable, by its own threads.

// HALVES: the receiver whose half comes second raises the flag; the first one's count orders its bytes before that.

// PORTS: cable k (0, 1) has port + 2k from rank 0 to 1 and port + 2k + 1 back. A state's message uses cable 0 alone.

// THREADS: asleep in a futex between rounds; in one, a sender spins on the slab's flag and a receiver on its socket.

// LIMITS: a flag or first byte, wait_ns + progress_ns (a GPU's wait ends first, naming the cause); then progress_ns.

const slab = @import("slab.zig");
const fill_slab = @import("fill_slab.zig");
const opening = @import("link_open.zig");
const chunk = @import("link_chunk.zig");
const c = std.c;
const linux = std.os.linux;

pub const Hello = opening.Hello;
pub const Accepted = opening.Accepted;
pub const listen = opening.listen;
pub const accept = opening.accept;

extern "c" fn sendmsg(fd: c.fd_t, msg: *const linux.msghdr, flags: u32) isize;
extern "c" fn recvmsg(fd: c.fd_t, msg: *linux.msghdr, flags: u32) isize;

/// (coll.Error's members)
pub const Error = error{ CollectiveFailed, PeerLost, Timeout, Mismatch, Aborted };

pub const max_cables = 2;

pub const Options = struct {
    rank: u32,
    ip: [4]u8,
    ip2: ?[4]u8 = null,
    port: u16, // the first of two a cable
    /// for the whole opening
    open_s: u32 = 60,
    progress_ns: u64,
    /// sender, receiver; the second cable's
    cpus: [2 * max_cables]?u16 = @splat(null),
    /// The build and its settings as space-separated key=value pairs; both ranks' must be equal.
    identity: []const u8 = "",
    /// Waits give their core away: for tests with more threads than cores. A round's own waits must not.
    share: bool = false,
};

pub fn monotonicNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Cable k's bytes of a message of `len`, its parts taken as one run of bytes.
pub fn half(len: usize, cables: usize, k: usize) struct { lo: usize, hi: usize } {
    if (cables == 1) return .{ .lo = 0, .hi = len };
    const cut = @min(len, std.mem.alignForward(usize, len / 2, 64));
    return if (k == 0) .{ .lo = 0, .hi = cut } else .{ .lo = cut, .hi = len };
}

/// What is left of a header or a message's parts.
const Bytes = struct {
    v: [3]std.posix.iovec = undefined,
    n: usize = 0,
    at: usize = 0,

    fn add(b: *Bytes, s: []u8) void {
        if (s.len == 0) return;
        b.v[b.n] = .{ .base = s.ptr, .len = s.len };
        b.n += 1;
    }

    fn message(b: *Bytes) linux.msghdr {
        return .{ .name = null, .namelen = 0, .iov = b.v[b.at..].ptr, .iovlen = @intCast(b.n - b.at), .control = null, .controllen = 0, .flags = 0 };
    }

    fn moved(b: *Bytes, bytes: usize) void {
        var k = bytes;
        while (k > 0) {
            const v = &b.v[b.at];
            const m = @min(k, v.len);
            v.base += m;
            v.len -= m;
            k -= m;
            if (v.len == 0) b.at += 1;
        }
    }

    fn done(b: *const Bytes) bool {
        return b.at == b.n;
    }
};

/// A wait's clock: it starts at the first turn that found nothing.
const Wait = struct { t0: u64 = 0, turns: u32 = 0 };

pub const Core = struct {
    gpa: std.mem.Allocator,
    /// the rounds' slab
    rounds: slab.Slab,
    /// the chunks', from attach on
    chunks: ?slab.Slab = null,
    /// the one of the work in hand; the host changes it, only while no thread runs
    mem: slab.Slab,
    o: Options,
    /// for what the other side may still have to work for
    late_ns: u64,
    cables: usize = 0,
    out: [max_cables]c.fd_t = undefined,
    in: [max_cables]c.fd_t = undefined,
    /// sender and receiver a cable
    threads: [2 * max_cables]std.Thread = undefined,
    /// what the threads run: written by begin and beginChunk before `turn` moves
    work: chunk.Work = undefined,
    /// halves of each message that have come
    halves: [chunk.max_messages]std.atomic.Value(u32) = undefined,
    /// futex: moves when there is something to do (a round, a chunk, or the end)
    turn: std.atomic.Value(u32) = .init(0),
    /// futex: threads still in the round or chunk
    running: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    /// the sockets are shut down: set before they are, so an end of stream after it is this side's own doing
    down: std.atomic.Value(bool) = .init(false),
    /// a thread has taken it on itself to write the link's fault
    gave_up: std.atomic.Value(bool) = .init(false),
    begun: u64 = 0,
    /// begin() to each thread's first look at the last round; read after finish
    woke_ns: [2 * max_cables]u64 = @splat(0),

    /// Both ranks, after mem.init: the sockets, each cable's hellos compared, the threads, the peer's word.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, mem: slab.Slab, o: Options) !*Core {
        for (o.cpus) |cpu| if (cpu) |n| if (n >= @bitSizeOf(linux.cpu_set_t)) return error.BadSetting;
        if (o.rank > 1 or o.port > std.math.maxInt(u16) - 3 or o.progress_ns == 0) return error.BadSetting;
        const end_ns = monotonicNs() + @as(u64, o.open_s) * std.time.ns_per_s;
        const ips = [max_cables][4]u8{ o.ip, o.ip2 orelse undefined };
        const n: usize = if (o.ip2 == null) 1 else 2;
        const l = try gpa.create(Core);
        errdefer gpa.destroy(l);
        l.* = .{ .gpa = gpa, .rounds = mem, .mem = mem, .o = o, .late_ns = mem.at(slab.Head, slab.head_off).wait_ns + o.progress_ns };
        l.o.identity = "";
        var ears: [2 * max_cables]c.fd_t = undefined;
        var open_ears: usize = 0;
        defer for (ears[0..open_ears]) |fd| {
            _ = c.close(fd);
        };
        if (o.rank == 0) for (0..n) |k| {
            try listen(ips[k], o.port + @as(u16, @intCast(2 * k)), ears[2 * k ..][0..2]);
            open_ears += 2;
        };
        errdefer l.closeSockets();
        for (0..n) |k| {
            var s: [2]c.fd_t = undefined;
            for (0..2) |i| {
                errdefer if (i == 1) {
                    _ = c.close(s[0]);
                };
                s[i] = if (o.rank == 0) try accept(ears[2 * k + i], end_ns) else try opening.connect(io, ips[k], o.port + @as(u16, @intCast(2 * k + i)), end_ns);
                opening.tune(s[i]);
            }
            l.out[k] = s[o.rank];
            l.in[k] = s[1 - o.rank];
            l.cables = k + 1;
            try l.greet(k, n, o.identity, end_ns);
        }
        var made: usize = 0;
        errdefer {
            l.end();
            for (l.threads[0..made]) |t| t.join();
        }
        while (made < 2 * n) : (made += 1) l.threads[made] = try std.Thread.spawn(.{}, loop, .{ l, made });
        // (last: until here either rank may still refuse, which the other then sees as an end of stream)
        const mine: Accepted = .{ .rank = o.rank };
        var theirs: Accepted = undefined;
        try l.exchange(0, std.mem.asBytes(&mine), std.mem.asBytes(&theirs), end_ns);
        if (!std.meta.eql(theirs, Accepted{ .rank = 1 - o.rank })) {
            std.log.warn("dsv41: card link refused: rank {d} sent no acceptance after its hellos", .{1 - o.rank});
            return error.Mismatch;
        }
        return l;
    }

    fn closeSockets(l: *Core) void {
        for (0..l.cables) |k| {
            _ = c.close(l.out[k]);
            _ = c.close(l.in[k]);
        }
    }

    fn greet(l: *Core, k: usize, cables: usize, identity: []const u8, end_ns: u64) !void {
        const head = l.mem.at(slab.Head, slab.head_off);
        var mine: Hello = .{ .rank = l.o.rank };
        mine.len = @intCast((try std.fmt.bufPrint(&mine.text, "cables={d} cable={d} slab={d} slab_bytes={d} layout={x:0>16} wait_ns={d} progress_ns={d} {s}", .{ cables, k + 1, head.version, head.bytes, opening.layoutHash(), head.wait_ns, l.o.progress_ns, identity })).len);
        var theirs: Hello = undefined;
        try l.exchange(k, std.mem.asBytes(&mine), std.mem.asBytes(&theirs), end_ns);
        if (theirs.magic != slab.magic or theirs.version != opening.hello_version or theirs.rank != 1 - l.o.rank or theirs.len > theirs.text.len) {
            std.log.warn("dsv41: card link refused: what answered on cable {d} is not rank {d} of this build (magic {x}, version {d}, rank {d})", .{ k + 1, 1 - l.o.rank, theirs.magic, theirs.version, theirs.rank });
            return error.Mismatch;
        }
        if (!opening.sameText(l.o.rank, mine.text[0..mine.len], theirs.text[0..theirs.len])) return error.Mismatch;
    }

    /// Opening: sends `mine` and reads `theirs` on cable k before `end_ns`. A refused open sets no slab fault.
    pub fn exchange(l: *Core, k: usize, mine: []const u8, theirs: []u8, end_ns: u64) !void {
        var out: Bytes = .{};
        out.add(@constCast(mine)); // (only read)
        var in: Bytes = .{};
        in.add(theirs);
        while (!out.done() or !in.done()) {
            const sent = if (out.done()) Step.idle else sendSome(l.out[k], &out);
            const got = if (in.done()) Step.idle else recvSome(l.in[k], &in);
            if (sent == .closed or got == .closed) {
                std.log.warn("dsv41: card link: rank {d} closed cable {d} in the handshake", .{ 1 - l.o.rank, k + 1 });
                return error.PeerLost;
            }
            if (sent == .failed or got == .failed) return error.CollectiveFailed;
            if (sent == .moved or got == .moved) continue;
            if (monotonicNs() >= end_ns) {
                std.log.warn("dsv41: card link: rank {d} did not finish the handshake on cable {d} within {d} s", .{ 1 - l.o.rank, k + 1, l.o.open_s });
                return error.Timeout;
            }
            sleepNs(100 * std.time.ns_per_us);
        }
    }

    // ---- the host thread's calls ----

    pub fn begin(l: *Core, d: *const slab.Desc) Error!void {
        try l.idle(l.rounds);
        l.start(.{ .round = d.* });
    }

    pub fn finish(l: *Core) Error!void {
        l.wait();
        return l.status();
    }

    /// Both ranks, no round in flight: `mem` is the prompt chunks' slab, initialised. Compares the two within open_s.
    pub fn attach(l: *Core, mem: slab.Slab) !void {
        const head = mem.at(slab.Head, slab.head_off);
        if (l.chunks != null or head.magic != fill_slab.magic or head.rank != l.o.rank or mem.mem.len != fill_slab.bytesOf(l.o.rank)) return error.BadSetting;
        try l.idle(l.rounds);
        try chunk.agree(l, head.wait_ns, monotonicNs() + @as(u64, l.o.open_s) * std.time.ns_per_s);
        l.chunks = mem;
    }

    /// After Fill.publish(x), in the place of a round.
    pub fn beginChunk(l: *Core, x: *const fill_slab.Chunk) Error!void {
        const mem = l.chunks.?;
        std.debug.assert(x.epoch == mem.desc().epoch and x.parts >= 1 and x.parts <= fill_slab.max_parts);
        try l.idle(mem);
        l.start(.{ .chunk = x.* });
    }

    /// After it no thread touches the chunks' slab or the sockets; rounds, push and pull are as before.
    pub fn finishChunk(l: *Core) Error!void {
        l.wait();
        defer l.use(l.rounds);
        return l.status();
    }

    fn use(l: *Core, mem: slab.Slab) void {
        std.debug.assert(l.running.load(.acquire) == 0);
        l.mem = mem;
        l.late_ns = mem.at(slab.Head, slab.head_off).wait_ns + l.o.progress_ns;
    }

    fn idle(l: *Core, mem: slab.Slab) Error!void {
        l.use(mem);
        return l.status();
    }

    fn start(l: *Core, work: chunk.Work) void {
        l.work = work;
        l.begun = monotonicNs();
        for (&l.halves) |*h| h.store(0, .monotonic);
        l.running.store(@intCast(2 * l.cables), .monotonic);
        _ = l.turn.fetchAdd(1, .release);
        futexWake(&l.turn);
    }

    /// Bounded, since every wait in the threads is.
    fn wait(l: *Core) void {
        var turns: u32 = 0;
        while (true) {
            const n = l.running.load(.acquire);
            if (n == 0) break;
            turns +|= 1;
            if (turns > 2000) futexWait(&l.running, n) else std.atomic.spinLoopHint();
        }
    }

    pub fn push(l: *Core, site: slab.Site, bytes: []const u8) Error!void {
        std.debug.assert(l.running.load(.acquire) == 0 and site.kind == .state);
        try l.idle(l.rounds);
        var parts: Bytes = .{};
        parts.add(@constCast(bytes)); // (only read)
        return l.send(0, site, l.mem.desc().epoch, &parts, bytes.len);
    }

    pub fn pull(l: *Core, site: slab.Site, out: []u8) Error!void {
        std.debug.assert(l.running.load(.acquire) == 0 and site.kind == .state);
        try l.idle(l.rounds);
        var parts: Bytes = .{};
        parts.add(out);
        return l.receive(0, site, l.mem.desc().epoch, &parts, out.len, null);
    }

    /// Host thread: a failure found while the threads sleep ends the connection too. The peer sees it at its next use.
    pub fn abort(l: *Core) void {
        _ = l.giveUp(0, .stopped, .{ .kind = @fromBackingInt(0) });
    }

    pub fn close(l: *Core) void {
        if (l.running.load(.acquire) != 0) _ = l.giveUp(0, .closed, .{ .kind = @fromBackingInt(0) });
        l.end();
        for (l.threads[0 .. 2 * l.cables]) |t| t.join();
        l.closeSockets();
        l.gpa.destroy(l);
    }

    fn end(l: *Core) void {
        l.stop.store(true, .release);
        l.hangUp();
        _ = l.turn.fetchAdd(1, .release);
        futexWake(&l.turn);
    }

    fn status(l: *Core) Error!void {
        if (l.mem.fault(.link)) |f| return switch (f.why) {
            .peer => error.PeerLost,
            .timeout => error.Timeout,
            .mismatch => error.Mismatch,
            .closed => error.Aborted,
            else => error.CollectiveFailed,
        };
        if (l.down.load(.acquire) or l.mem.failed()) return error.CollectiveFailed;
    }

    // ---- the threads ----

    /// Thread n: cable n / 2's sender (even) or receiver.
    fn loop(l: *Core, n: usize) void {
        const k = n / 2;
        if (l.o.cpus[n]) |cpu| {
            var set: linux.cpu_set_t = @splat(0);
            set[cpu / @bitSizeOf(usize)] = @as(usize, 1) << @intCast(cpu % @bitSizeOf(usize));
            linux.sched_setaffinity(0, &set) catch std.log.warn("dsv41: card link: cable {d}'s {s} may not run on core {d}: not pinned", .{ k + 1, if (n % 2 == 0) "sender" else "receiver", cpu });
        }
        var seen: u32 = 0;
        while (true) {
            while (l.turn.load(.acquire) == seen) futexWait(&l.turn, seen);
            seen = l.turn.load(.acquire);
            if (l.stop.load(.acquire)) return;
            l.woke_ns[n] = monotonicNs() - l.begun;
            (if (n % 2 == 0) l.sendAll(k) else l.receiveAll(k)) catch {}; // (the fault is in the slab, finish returns it)
            if (l.running.fetchSub(1, .acq_rel) == 1) futexWake(&l.running);
        }
    }

    fn sendAll(l: *Core, k: usize) Error!void {
        const epoch = l.work.epoch();
        var i: usize = 0;
        while (l.work.message(l.o.rank, i)) |m| : (i += 1) {
            var w: Wait = .{};
            while (!l.mem.isUp(m.flag, epoch)) try l.turnOver(k, &w, 1024, l.late_ns, m.site);
            const h = half(m.len(), l.cables, k);
            var bytes = l.bytesOf(&m, h.lo, h.hi);
            try l.send(k, m.site, epoch, &bytes, h.hi - h.lo);
        }
    }

    fn receiveAll(l: *Core, k: usize) Error!void {
        const epoch = l.work.epoch();
        var i: usize = 0;
        while (l.work.message(1 - l.o.rank, i)) |m| : (i += 1) {
            const h = half(m.len(), l.cables, k);
            var bytes = l.bytesOf(&m, h.lo, h.hi);
            try l.receive(k, m.site, epoch, &bytes, h.hi - h.lo, &l.halves[i]);
            if (l.halves[i].fetchAdd(1, .acq_rel) + 1 == l.cables) l.mem.raise(m.flag, epoch);
        }
    }

    /// Bytes [lo, hi) of a message's parts, taken as one run.
    fn bytesOf(l: *Core, m: *const slab.Message, lo: usize, hi: usize) Bytes {
        var b: Bytes = .{};
        var at: usize = 0;
        for (m.parts[0..m.n]) |p| {
            const from = std.math.clamp(lo, at, at + p.len) - at;
            const to = std.math.clamp(hi, at, at + p.len) - at;
            b.add(l.mem.span(.{ .off = p.off + from, .len = to - from }));
            at += p.len;
        }
        return b;
    }

    fn send(l: *Core, k: usize, site: slab.Site, epoch: u32, parts: *Bytes, len: usize) Error!void {
        var wire: slab.Wire = .{ .site = @bitCast(site), .epoch = epoch, .len = @intCast(len) };
        // one call for the header and the parts: one burst on the wire
        var v: [4]std.posix.iovec = undefined;
        v[0] = .{ .base = std.mem.asBytes(&wire), .len = @sizeOf(slab.Wire) };
        @memcpy(v[1..][0..parts.n], parts.v[0..parts.n]);
        // a peer that has not begun the round or chunk reads nothing: what may go out before that has the longer limit
        const waits = chunk.early(site);
        var limit = if (waits or site.kind == .state or site.kind == .engram or (site.kind == .x and site.step == 0)) l.late_ns else l.o.progress_ns;
        var head: usize = @sizeOf(slab.Wire);
        var w: Wait = .{};
        while (head > 0 or !parts.done()) {
            var m = parts.message();
            if (head > 0) {
                v[0] = .{ .base = std.mem.asBytes(&wire)[@sizeOf(slab.Wire) - head ..].ptr, .len = head };
                m.iov = &v;
                m.iovlen = @intCast(1 + parts.n);
            }
            const r = sendmsg(l.out[k], &m, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
            switch (step(r, false)) {
                .moved => {
                    const n: usize = @intCast(r);
                    const of_head = @min(head, n);
                    head -= of_head;
                    parts.moved(n - of_head);
                    if (!waits) limit = l.o.progress_ns;
                    w = .{};
                },
                .idle => try l.turnOver(k, &w, 64, limit, site),
                .closed => return l.fail(k, .peer, site),
                .failed => return l.fail(k, .driver, site),
            }
        }
    }

    /// `other`: raised from 0 once the message's other half has come.
    fn receive(l: *Core, k: usize, site: slab.Site, epoch: u32, parts: *Bytes, len: usize, other: ?*std.atomic.Value(u32)) Error!void {
        const want: slab.Wire = .{ .site = @bitCast(site), .epoch = epoch, .len = @intCast(len) };
        var wire: slab.Wire = undefined;
        var head: Bytes = .{};
        head.add(std.mem.asBytes(&wire));
        try l.fill(k, &head, l.late_ns, site, other);
        if (!std.meta.eql(wire, want)) {
            const got: slab.Site = @bitCast(wire.site);
            if (l.giveUp(k, .mismatch, site)) std.log.warn("dsv41: card link: rank {d} cable {d} expected kind {d} group {d} layer {d} of round or chunk {d}, {d} bytes; the peer sent kind {d} group {d} layer {d} of round or chunk {d}, {d} bytes (magic {x})", .{
                l.o.rank, k + 1, @backingInt(site.kind), site.group, site.step, epoch, len, @backingInt(got.kind), got.group, got.step, wire.epoch, wire.len, wire.magic,
            });
            return error.CollectiveFailed;
        }
        return l.fill(k, parts, l.o.progress_ns, site, null);
    }

    /// Reads all of `b`; `first_ns` for its first byte, or progress_ns from when `other` is seen up.
    fn fill(l: *Core, k: usize, b: *Bytes, first_ns: u64, site: slab.Site, other: ?*std.atomic.Value(u32)) Error!void {
        var limit = first_ns;
        var follows = other;
        var w: Wait = .{};
        while (!b.done()) switch (recvSome(l.in[k], b)) {
            .moved => {
                limit = l.o.progress_ns;
                w = .{};
                follows = null;
            },
            .idle => {
                if (follows) |x| if (x.load(.monotonic) != 0) {
                    limit = l.o.progress_ns;
                    w = .{};
                    follows = null;
                };
                try l.turnOver(k, &w, 64, limit, site);
            },
            .closed => return l.fail(k, .peer, site),
            .failed => return l.fail(k, .driver, site),
        };
    }

    /// One turn of a wait that found nothing; every `every` turns it looks at the faults and the clock.
    fn turnOver(l: *Core, k: usize, w: *Wait, comptime every: u32, limit_ns: u64, site: slab.Site) Error!void {
        if (w.turns % every == 0) {
            if (l.down.load(.acquire)) return error.Aborted;
            // another writer gave up: its line has the cause, the link's what it waited for; the peer must hear of it
            if (l.mem.failed()) return l.fail(k, .stopped, site);
            const now = monotonicNs();
            if (w.t0 == 0) w.t0 = now;
            if (now - w.t0 > limit_ns) return l.fail(k, .timeout, site);
        }
        w.turns +%= 1;
        if (l.o.share) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
    }

    fn fail(l: *Core, k: usize, why: slab.Why, site: slab.Site) Error {
        _ = l.giveUp(k, why, site);
        return error.CollectiveFailed;
    }

    /// The link's fault, by the first thread here, and the end of all sockets. True: this call wrote it and may log it.
    pub fn giveUp(l: *Core, k: usize, cause: slab.Why, site: slab.Site) bool {
        if (l.gave_up.swap(true, .acq_rel)) return false;
        if (l.mem.fault(.link) != null) {
            l.hangUp();
            return false;
        }
        // a socket that ends after another writer's fault is not the cause
        const why = if ((cause == .peer or cause == .driver) and l.mem.failed()) .stopped else cause;
        const at = chunk.atOf(site);
        l.mem.fail(.link, .{ .why = why, .at = at, .group = site.group, .step = site.step });
        l.hangUp(); // (before the line: a full log pipe must not keep the peer waiting)
        if (why != .closed and why != .stopped) std.log.warn("dsv41: card link: rank {d} gave up on cable {d}: {s}, at {s}, group {d}, step {d}", .{ l.o.rank, k + 1, @tagName(why), fill_slab.atName(at), site.group, site.step });
        return true;
    }

    pub fn hangUp(l: *Core) void {
        if (l.down.swap(true, .acq_rel)) return;
        for (0..l.cables) |k| for ([_]c.fd_t{ l.out[k], l.in[k] }) |fd| {
            _ = c.shutdown(fd, linux.SHUT.RDWR);
        };
    }
};

const Step = enum { moved, idle, closed, failed };

fn step(r: isize, reading: bool) Step {
    if (r > 0) return .moved;
    if (r == 0) return if (reading) .closed else .idle;
    return switch (c.errno(r)) {
        .AGAIN, .INTR => .idle,
        .PIPE, .CONNRESET, .TIMEDOUT => .closed,
        else => .failed,
    };
}

fn sendSome(fd: c.fd_t, b: *Bytes) Step {
    const m = b.message();
    const r = sendmsg(fd, &m, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
    if (r > 0) b.moved(@intCast(r));
    return step(r, false);
}

fn recvSome(fd: c.fd_t, b: *Bytes) Step {
    var m = b.message();
    const r = recvmsg(fd, &m, linux.MSG.DONTWAIT);
    if (r > 0) b.moved(@intCast(r));
    return step(r, true);
}

fn futexWait(v: *const std.atomic.Value(u32), old: u32) void {
    _ = linux.futex_4arg(v, .{ .cmd = .WAIT, .private = true }, old, null);
}

fn futexWake(v: *const std.atomic.Value(u32)) void {
    _ = linux.futex_3arg(v, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
}

pub fn sleepNs(ns: u64) void {
    var ts: c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = c.nanosleep(&ts, null);
}
