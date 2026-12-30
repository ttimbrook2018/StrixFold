//! JSON parsing and validation helpers for the loop adapter manifest.
const std = @import("std");

pub fn jsonString(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const value = obj.get(key) orelse return error.LoopJson;
    return if (value == .string) value.string else error.LoopJson;
}

pub fn jsonU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    return jsonU32Value(obj.get(key) orelse return error.LoopJson);
}

pub fn jsonU32Value(value: std.json.Value) !u32 {
    return switch (value) {
        .integer => |v| std.math.cast(u32, v) orelse error.LoopJson,
        else => error.LoopJson,
    };
}

pub fn jsonNumber(obj: std.json.ObjectMap, key: []const u8) !f64 {
    return switch (obj.get(key) orelse return error.LoopJson) {
        .float => |v| v,
        .integer => |v| @floatFromInt(v),
        else => error.LoopJson,
    };
}

pub fn jsonU32s(arena: std.mem.Allocator, value: std.json.Value) ![]const u32 {
    if (value != .array) return error.LoopJson;
    const out = try arena.alloc(u32, value.array.items.len);
    for (value.array.items, out) |item, *dst| dst.* = try jsonU32Value(item);
    return out;
}

pub fn jsonSha(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const value = try jsonString(obj, key);
    if (!isSha(value)) return error.LoopSha;
    return value;
}

pub fn isSha(value: []const u8) bool {
    if (value.len != 64) return false;
    for (value) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

pub fn checkUniqueTopKeys(arena: std.mem.Allocator, bytes: []const u8) !void {
    var scanner = std.json.Scanner.initCompleteInput(arena, bytes);
    defer scanner.deinit();
    var seen = std.StringHashMap(void).init(arena);
    defer seen.deinit();
    var depth: usize = 0;
    while (true) {
        const token = scanner.nextAlloc(arena, .alloc_if_needed) catch return error.LoopJson;
        switch (token) {
            .object_begin, .array_begin => depth += 1,
            .object_end, .array_end => {
                if (depth == 0) return error.LoopJson;
                depth -= 1;
            },
            .string, .allocated_string => |text| {
                if (depth == 1 and scanner.string_is_object_key) {
                    const found = try seen.getOrPut(text);
                    if (found.found_existing) return error.LoopDuplicateJson;
                }
            },
            .end_of_document => break,
            else => {},
        }
    }
}
