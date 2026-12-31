"""What the card kernels' tests share: libcuda through ctypes (buffers, modules, launches, streams, events), the kernels' C structs read from
their headers, nvcc with the kernels' own flags, the weights extract.py wrote. No torch.
Environment: TF_CARD_WEIGHTS (extract.py's output), TF_CARD_OUT (build products; a folder under the system's temporary one by default),
TF_CARD_SM (the architecture to build for: by default the newest of 86 and 89 the card runs. 86 on a later card runs an RTX 3080's code),
TF_CARD_LOCK (a file to lock around the tests that time a wait or fault on purpose, if several programs share the card)."""
import contextlib, ctypes as C, fcntl, json, os, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CARD = ROOT / "zig/kernels/cuda/dsv41_card"
SLAB = ROOT / "zig/kernels/dsv41_card_slab.h"
OUT = Path(os.environ.get("TF_CARD_OUT") or Path(tempfile.gettempdir()) / f"dsv41-card-{os.getuid()}")
NVCC = ["nvcc", "-O3", "--fmad=false", "--ftz=false", "-std=c++20"]                 # zig/build/cuda.zig's card_flags

_l = C.CDLL("libcuda.so.1")
VP, U64, SZ = C.c_void_p, C.c_uint64, C.c_size_t
_l.cuMemFree_v2.argtypes = [U64]


def ck(e, w=""):
    if e:
        s = C.c_char_p()
        _l.cuGetErrorName(e, C.byref(s))
        raise RuntimeError(f"CUDA {s.value} ({e}) in {w}")


ck(_l.cuInit(0))
_dev, _ctx = C.c_int(), VP()
ck(_l.cuDeviceGet(C.byref(_dev), 0))
ck(_l.cuDevicePrimaryCtxRetain(C.byref(_ctx), _dev))
ck(_l.cuCtxSetCurrent(_ctx))


def attr(a):
    v = C.c_int()
    ck(_l.cuDeviceGetAttribute(C.byref(v), a, _dev))
    return v.value


SMS = attr(16)
CC = attr(75) * 10 + attr(76)                                                       # the card's compute capability
RUNS = tuple(a for a in (86, 89, 120) if (CC // 10 == 8 and a in (86, 89) and a <= CC) or (CC // 10 == 12 and a == 120))  # the built architectures whose code it runs
SM = tuple(int(x) for x in os.environ["TF_CARD_SM"].split(",")) if os.environ.get("TF_CARD_SM") else RUNS[-1:]
if not SM or set(SM) - set(RUNS):
    names = lambda v: " and ".join(f"sm_{a}" for a in v) or "none of the kernels' builds"
    sys.exit(f"this card has compute capability {CC / 10} and runs {names(RUNS)}" + (f", but TF_CARD_SM asks for {names(SM)}" if SM else ""))
STREAM = VP()
ck(_l.cuStreamCreate(C.byref(STREAM), 0))
sync = lambda: ck(_l.cuCtxSynchronize(), "sync")
total = 0


class Buf:
    """Device memory filled with the byte `fill` (None: as it comes) or holding `data`; freed with the object."""
    def __init__(s, n, data=None, fill=0):
        global total
        s.n = int(max(n, 16))
        p = U64()
        ck(_l.cuMemAlloc_v2(C.byref(p), SZ(s.n)), "alloc")
        s.p = p.value
        total += s.n
        if data is not None:
            s.up(data)
        elif fill is not None:
            s.fill(fill)

    @classmethod
    def of(cls, a):
        a = np.ascontiguousarray(a)
        b = cls(a.nbytes, fill=None)
        b.up(a)
        return b

    def up(s, a, at=0):
        a = np.ascontiguousarray(a)
        assert at + a.nbytes <= s.n, (at, a.nbytes, s.n)
        ck(_l.cuMemcpyHtoD_v2(U64(s.p + at), a.ctypes.data_as(VP), SZ(a.nbytes)), "up")

    def down(s, shape, dt, at=0):
        """The bytes at `at` once everything launched so far has ended."""
        o = np.empty(shape, dt)
        sync()
        assert at + o.nbytes <= s.n, (at, o.nbytes, s.n)
        ck(_l.cuMemcpyDtoH_v2(o.ctypes.data_as(VP), U64(s.p + at), SZ(o.nbytes)), "down")
        return o

    def fill(s, b):
        ck(_l.cuMemsetD8_v2(U64(s.p), C.c_ubyte(b), SZ(s.n)), "fill")

    def free(s):
        global total
        if s.p:
            ck(_l.cuMemFree_v2(s.p), "free")
            total -= s.n
            s.p = 0

    def __del__(s):
        with contextlib.suppress(Exception):                                    # (after a fault, or at exit)
            sync()
            s.free()


of = Buf.of


class Sparse:
    """An address range of `size` bytes with 2 MiB of memory at each of the offsets, nothing elsewhere."""
    P = 1 << 21

    class Loc(C.Structure):
        _fields_ = [("type", C.c_int), ("id", C.c_int)]

    class Prop(C.Structure):
        pass

    class Access(C.Structure):
        pass

    Prop._fields_ = [("type", C.c_int), ("handles", C.c_int), ("loc", Loc), ("win32", VP), ("flags", U64)]
    Access._fields_ = [("loc", Loc), ("flags", C.c_int)]

    def __init__(s, size, offsets):
        s.size, s.at, dev, p = size, [], s.Loc(1, _dev.value), U64()
        ck(_l.cuMemAddressReserve(C.byref(p), SZ(size), SZ(0), U64(0), U64(0)), "reserve")
        s.p = p.value
        for o in offsets:
            h = U64()
            ck(_l.cuMemCreate(C.byref(h), SZ(s.P), C.byref(s.Prop(1, 0, dev, None, 0)), U64(0)), "create")
            ck(_l.cuMemMap(U64(s.p + o), SZ(s.P), SZ(0), h, U64(0)), "map")
            ck(_l.cuMemRelease(h), "release")
            ck(_l.cuMemSetAccess(U64(s.p + o), SZ(s.P), C.byref(s.Access(dev, 3)), SZ(1)), "access")
            s.at.append(o)

    def put(s, o, a):
        ck(_l.cuMemcpyHtoD_v2(U64(s.p + o), a.ctypes.data_as(VP), SZ(a.nbytes)), "up")

    def get(s, o, n):
        a = np.empty(n, np.uint8)
        sync()
        ck(_l.cuMemcpyDtoH_v2(a.ctypes.data_as(VP), U64(s.p + o), SZ(n)), "down")
        return a

    def __del__(s):
        sync()
        for o in s.at:
            _l.cuMemUnmap(U64(s.p + o), SZ(s.P))
        _l.cuMemAddressFree(U64(s.p), SZ(s.size))


class Host:
    """Pinned host memory the card sees at the same address."""
    def __init__(s, n):
        p = VP()
        ck(_l.cuMemHostAlloc(C.byref(p), SZ(n), 2), "host")
        s.p = p.value
        s.a = np.ctypeslib.as_array(C.cast(p, C.POINTER(C.c_uint8)), (n,))
        s.a[:] = 0


class Module:
    def __init__(s, path):
        s.path, s.f, s.h = str(path), {}, VP()
        ck(_l.cuModuleLoad(C.byref(s.h), s.path.encode()), s.path)

    def fn(s, name):
        if name not in s.f:
            f = VP()
            ck(_l.cuModuleGetFunction(C.byref(f), s.h, name.encode()), f"{s.path}: {name}")
            s.f[name] = f
        return s.f[name]

    def has(s, name):
        return _l.cuModuleGetFunction(C.byref(VP()), s.h, name.encode()) == 0


launches = 0


def launch(f, grid, block, args, shared=0, name="", stream=None):
    """args: ctypes values, structs, ints (64-bit addresses) or floats. stream: another than STREAM."""
    global launches
    launches += 1
    v = [U64(a) if isinstance(a, int) else C.c_float(a) if isinstance(a, float) else a for a in args]
    pp = (VP * len(v))(*[C.cast(C.pointer(a), VP) for a in v])
    g = tuple(grid) + (1,) * (3 - len(grid))
    b = tuple(block) + (1,) * (3 - len(block)) if isinstance(block, tuple) else (block, 1, 1)
    if shared:
        ck(_l.cuFuncSetAttribute(f, 8, C.c_int(shared)), "shared " + name)
    ck(_l.cuLaunchKernel(f, *(C.c_uint(int(x)) for x in g + b), C.c_uint(shared), stream or STREAM, pp, None), f"launch {name} {g} {b}")


class Event:
    def __init__(s):
        s.h = VP()
        ck(_l.cuEventCreate(C.byref(s.h), 0))

    def record(s, stream=None):
        ck(_l.cuEventRecord(s.h, stream or STREAM))

    def hold(s, stream):
        """What `stream` is given from now on waits for what was recorded."""
        ck(_l.cuStreamWaitEvent(stream, s.h, 0), "wait")

    def us_since(s, a):
        v = C.c_float()
        ck(_l.cuEventElapsedTime_v2(C.byref(v), a.h, s.h) if hasattr(_l, "cuEventElapsedTime_v2") else _l.cuEventElapsedTime(C.byref(v), a.h, s.h), "elapsed")
        return v.value * 1e3


def stream():
    h = VP()
    ck(_l.cuStreamCreate(C.byref(h), 0), "stream")
    return h


CT = {"uint64_t": U64, "int64_t": C.c_int64, "int32_t": C.c_int32, "uint32_t": C.c_uint32, "float": C.c_float,
      "uint16_t": C.c_uint16, "int16_t": C.c_int16, "uint8_t": C.c_uint8, "int8_t": C.c_int8, "double": C.c_double, "int": C.c_int}


def structs(*headers):
    """{name: ctypes.Structure} of every `typedef struct { .. } name;` in the headers (the layout follows the header)."""
    out, defs = {}, {}
    for h in headers:
        t = re.sub(r"/\*.*?\*/|//[^\n]*", "", open(h).read(), flags=re.S)
        defs.update({k: int(v) for k, v in re.findall(r"#define\s+(\w+)\s+(\d+)\s*$", t, re.M)})
        for body, name in re.findall(r"typedef struct\s*\{([^{}]*)\}\s*(\w+);", t):
            fs = []
            for d in filter(None, (x.strip() for x in body.split(";"))):
                ty, rest = d.split(None, 1)
                base = CT.get(ty) or out[ty]
                for v in rest.split(","):
                    m = re.match(r"\s*(\w+)\s*(?:\[(\w+)\])?$", v)
                    n = m.group(2)
                    fs.append((m.group(1), base * (int(n) if n.isdigit() else defs[n]) if n else base))
            out[name] = type(name, (C.Structure,), {"_fields_": fs})
    return out


def nvcc(src, out, sms=SM, flags=()):
    """`src` into OUT / `out`, by the suffix a cubin (one of `sms`) or a fatbin of all of them, with the kernels' flags; its path."""
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / out
    gen = [a for sm in sms for a in ("-gencode", f"arch=compute_{sm},code=sm_{sm}")]
    subprocess.run([*NVCC, *flags, "-cubin" if out.suffix == ".cubin" else "-fatbin", *gen, f"-I{CARD}", str(src), "-o", str(out)], check=True)
    return out


def variant(name, edits):
    """The kernels' folder copied to OUT / `name` with each (old, new) made in the one place that has it: a build broken on purpose."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    text = {f.name: f.read_text() for f in CARD.iterdir() if f.suffix in (".cu", ".cuh", ".h")}
    for old, new in edits:
        at = [f for f, t in text.items() if old in t]
        assert len(at) == 1 and text[at[0]].count(old) == 1, (name, old, at)
        text[at[0]] = text[at[0]].replace(old, new)
    for f, t in text.items():
        (d / f).write_text(re.sub(r'#include "((?:\.\./)+)', lambda m: f'#include "{(CARD / m[1]).resolve()}/', t))
    return d


@contextlib.contextmanager
def alone():
    """The lock of TF_CARD_LOCK, if it is set."""
    p = os.environ.get("TF_CARD_LOCK")
    if not p:
        yield
        return
    with open(p, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


class Weights:
    """extract.py's tensors of one rank. w(key): the array, bf16 as its uint16 bits; key: the cache's, or its name before the first |."""
    DT = {"bfloat16": np.uint16, "int16": np.int16, "float16": np.float16, "float32": np.float32}

    def __init__(s, rank=0):
        d = os.environ.get("TF_CARD_WEIGHTS")
        if not d:
            raise FileNotFoundError("TF_CARD_WEIGHTS is not set: the folder extract.py wrote")
        s.ix = {k: v for k, *v in json.loads((Path(d) / f"rank{rank}.json").read_text())}
        s.m = np.memmap(Path(d) / f"rank{rank}.bin", np.uint8, "r")

    def __call__(s, key):
        dt, shape, off, n = s.ix[key if key in s.ix else next(k for k in s.ix if k.split("|")[0] == key)]
        return np.frombuffer(s.m[off:off + n].tobytes(), s.DT[dt]).reshape(shape)


if __name__ == "__main__":                                                          # run.sh asks which code the card's tests are to run
    print(*SM)
