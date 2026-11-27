"""Energy counters of Apple Silicon, read through IOReport (no root needed).

IOReport is the interface that powermetrics itself reads. The "Energy Model"
group exposes cumulative energy counters for the CPU clusters, the GPU, the
neural engine and the memory. Two samples give the energy spent in between.
"""
import ctypes
import ctypes.util

_cf = _ior = None
_UTF8 = 0x08000100


def _load():
    global _cf, _ior
    if _ior is not None:
        return
    _cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    _ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")
    vp, i64, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
    sig = {
        (_cf, "CFStringCreateWithCString"): (vp, [vp, ctypes.c_char_p, ctypes.c_uint32]),
        (_cf, "CFStringGetCString"): (ctypes.c_bool, [vp, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]),
        (_cf, "CFDictionaryGetValue"): (vp, [vp, vp]),
        (_cf, "CFDictionaryCreateMutableCopy"): (vp, [vp, ctypes.c_long, vp]),
        (_cf, "CFArrayGetCount"): (ctypes.c_long, [vp]),
        (_cf, "CFArrayGetValueAtIndex"): (vp, [vp, ctypes.c_long]),
        (_cf, "CFRelease"): (None, [vp]),
        (_ior, "IOReportCopyChannelsInGroup"): (vp, [vp, vp, u64, u64, u64]),
        (_ior, "IOReportCreateSubscription"): (vp, [vp, vp, ctypes.POINTER(vp), u64, vp]),
        (_ior, "IOReportCreateSamples"): (vp, [vp, vp, vp]),
        (_ior, "IOReportCreateSamplesDelta"): (vp, [vp, vp, vp]),
        (_ior, "IOReportChannelGetChannelName"): (vp, [vp]),
        (_ior, "IOReportChannelGetUnitLabel"): (vp, [vp]),
        (_ior, "IOReportSimpleGetIntegerValue"): (i64, [vp, ctypes.c_int32]),
    }
    for (lib, name), (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args


def _cfstr(s):
    return _cf.CFStringCreateWithCString(None, s.encode(), _UTF8)


def _pystr(ref):
    if not ref:
        return ""
    buf = ctypes.create_string_buffer(256)
    return buf.value.decode() if _cf.CFStringGetCString(ref, buf, 256, _UTF8) else ""


_UNIT = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}
_PARTS = {"CPU Energy": "cpu", "GPU Energy": "gpu"}


class EnergyCounters:
    """sample() returns an opaque snapshot; joules(a, b) the energy between two."""

    def __init__(self):
        _load()
        group = _cfstr("Energy Model")
        chans = _ior.IOReportCopyChannelsInGroup(group, None, 0, 0, 0)
        if not chans:
            raise RuntimeError("no Energy Model channels")
        self._chans = _cf.CFDictionaryCreateMutableCopy(None, 0, chans)
        sub = ctypes.c_void_p()
        self._sub = _ior.IOReportCreateSubscription(None, self._chans, ctypes.byref(sub), 0, None)
        if not self._sub:
            raise RuntimeError("IOReport subscription refused")
        self._key = _cfstr("IOReportChannels")
        a = self.sample()
        if not self.joules(a, self.sample())["parts"]:
            raise RuntimeError("no usable energy channels")

    def sample(self):
        return _ior.IOReportCreateSamples(self._sub, self._chans, None)

    def joules(self, a, b):
        delta = _ior.IOReportCreateSamplesDelta(a, b, None)
        arr = _cf.CFDictionaryGetValue(delta, self._key)
        parts = {}
        for k in range(_cf.CFArrayGetCount(arr)):
            ch = _cf.CFArrayGetValueAtIndex(arr, k)
            name = _pystr(_ior.IOReportChannelGetChannelName(ch))
            part = _PARTS.get(name) or ("ane" if name.startswith("ANE") else "dram" if name.startswith("DRAM")
                                        else "gpu_sram" if name.startswith("GPU SRAM") else None)
            if not part:
                continue
            unit = _UNIT.get(_pystr(_ior.IOReportChannelGetUnitLabel(ch)).strip())
            if unit is None:
                continue
            parts[part] = parts.get(part, 0.0) + _ior.IOReportSimpleGetIntegerValue(ch, 0) * unit
        _cf.CFRelease(delta)
        return {"total": sum(parts.values()), "parts": parts}


if __name__ == "__main__":
    import time
    ec = EnergyCounters()
    for _ in range(3):
        a = ec.sample()
        time.sleep(1)
        j = ec.joules(a, ec.sample())
        print("%.2f W" % j["total"], {k: round(v, 2) for k, v in j["parts"].items()})
