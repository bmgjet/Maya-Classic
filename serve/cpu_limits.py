"""serve/cpu_limits.py - an AMD Ryzen CPU's own limits, read and set through the ryzen_smu driver (Settings > CPU
limits' controls): the SMU thermal limit - the ceiling where the CPU starts holding itself back, applied at boot by
/usr/local/sbin/set-ryzen-thermal-limit - and the PBO Curve Optimizer offsets, per core, exactly as ruv.py sets them.
Linux and AMD Ryzen only, and only with the ryzen_smu driver loaded; everywhere else the answer is empty for the
page to say so.  The writes are the driver's sysfs protocol (smu_args plus a command register), the same bytes the
boot scripts send; a thermal limit has no readable register, so the page shows the boot default and what this server
last set.  Nothing here raises for a machine that cannot answer."""
from __future__ import annotations

import glob
import os
import struct
import time

DRV = "/sys/kernel/ryzen_smu_drv"
SMU_TIMEOUT_S = 10.0        # (an SMU command that has not confirmed by then is a failure: the sliders are human-paced)

THERMAL_CMD = 0x56          # (set-ryzen-thermal-limit's command on rsmu_cmd, the temperature in its first argument)
CURVE_READ, CURVE_SET, CURVE_RESET = 0x48, 0x35, 0x36   # (ruv.py's curve-optimizer commands on mp1_smu_cmd)
THERMAL_MIN_C, THERMAL_MAX_C = 50, 95     # (the 5800X3D's own ceiling is 95 °C; a floor of 50 keeps the CPU usable)
THERMAL_DEFAULT_C = 78      # (what set-ryzen-thermal-limit applies at boot)
CURVE_MIN = -30             # (ruv.py: negative only - the undervolt - and the hardware clamps at -30)
_session_thermal: int | None = None     # (what this server set this run: the SMU has no readable register for it)


def _loaded():
    return os.path.isfile(DRV + "/version")


def _read32(path):
    try:
        with open(path, "rb") as f:
            d = f.read(4)
    except OSError:
        return 0
    return struct.unpack("<I", d)[0] if len(d) == 4 else 0


def _write32(path, value):
    try:
        with open(path, "wb") as f:
            f.write(struct.pack("<I", value))
            return True
    except OSError:
        return False


def _write_args(values):
    try:
        with open(DRV + "/smu_args", "wb") as f:
            return f.write(struct.pack("<IIIIII", *values)) == 24
    except OSError:
        return False


def _read_args():
    try:
        with open(DRV + "/smu_args", "rb") as f:
            d = f.read(24)
    except OSError:
        return ()
    return struct.unpack("<IIIIII", d) if len(d) == 24 else ()


def _smu_command(op, arg1):
    """One MP1 SMU command, ruv.py's protocol: wait for the SMU to be idle, write the six arguments, write the op,
    wait for its status to be 1, read the response arguments back.  An OSError is the page's error."""
    deadline = time.monotonic() + SMU_TIMEOUT_S
    v = _read32(DRV + "/mp1_smu_cmd")
    while v == 0:
        if time.monotonic() > deadline:
            raise OSError("the SMU is busy")
        time.sleep(0.2)
        v = _read32(DRV + "/mp1_smu_cmd")
    if not _write_args((arg1, 0, 0, 0, 0, 0)):
        raise OSError("the SMU arguments could not be written")
    if not _write32(DRV + "/mp1_smu_cmd", op):
        raise OSError(f"the SMU command {op:#x} could not be written")
    v = _read32(DRV + "/mp1_smu_cmd")
    while v == 0:
        if time.monotonic() > deadline:
            raise OSError("the SMU command timed out")
        time.sleep(0.2)
        v = _read32(DRV + "/mp1_smu_cmd")
    if v != 1:
        raise OSError(f"the SMU command {op:#x} failed (status {v:#x})")
    return _read_args()


def _core_id(core):
    """ruv.py's core numbering in an SMU argument: the 8th core's bit lives above the low three."""
    return ((core & 8) << 5 | core & 7) << 20


def cores():
    """The physical core count: the unique SMT sibling lists, or half the logical CPUs when the topology is unread."""
    try:
        names = set()
        for f in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"):
            try:
                with open(f, encoding="utf-8") as fh:
                    names.add(fh.read().strip())
            except OSError:
                continue
        if names:
            return len(names)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 8) // 2)


def get_core_offset(core):
    """A core's current Curve Optimizer offset (ruv.py's read: SMU 0x48, sign-extended)."""
    args = _smu_command(CURVE_READ, _core_id(core))
    v = args[0] if args else 0
    return v - 2**32 if v > 2**31 else v


def set_core_offset(core, value):
    """Set a core's Curve Optimizer offset (ruv.py's write: SMU 0x35; an undervolt is negative, clamped at -30)."""
    _smu_command(CURVE_SET, _core_id(core) | (value & 0xFFFF))


def _set_thermal(celsius):
    """The boot script's protocol: the temperature in the first SMU argument, then 0x56 on rsmu_cmd, status 1."""
    try:
        with open(DRV + "/smu_args", "wb", buffering=0) as f:
            if f.write(struct.pack("<I", int(celsius)) + b"\x00" * 20) != 24:
                raise OSError("the SMU arguments could not be written")
        with open(DRV + "/rsmu_cmd", "wb", buffering=0) as f:
            f.write(bytes([THERMAL_CMD]))
        with open(DRV + "/rsmu_cmd", "rb", buffering=0) as f:
            d = f.read(4)
    except OSError as e:
        raise OSError(f"the thermal limit could not be written: {e}") from None
    status = struct.unpack("<I", d)[0] if len(d) == 4 else 0
    if status != 1:
        raise OSError(f"the SMU did not confirm the thermal limit (status {status:#x})")


def _cpu_name():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def limits():
    """What Settings > CPU limits needs: {"cpu", "cores", "smu": bool, "thermal": {...} or None, "curve": {...} or
    None}.  The thermal limit has no readable register: "configured_c" is what this server set this run (None until
    then) and "default_c" is what the boot service applies.  The curve offsets are read live from the SMU."""
    out = {"cpu": _cpu_name(), "cores": cores(), "smu": _loaded(), "thermal": None, "curve": None}
    if not out["smu"]:
        return out
    out["thermal"] = {"configured_c": _session_thermal, "default_c": THERMAL_DEFAULT_C,
                      "min_c": THERMAL_MIN_C, "max_c": THERMAL_MAX_C}
    try:
        out["curve"] = {"offsets": [get_core_offset(c) for c in range(out["cores"])], "min": CURVE_MIN, "max": 0}
    except OSError:
        out["curve"] = None
    return out


def apply(req):
    """POST /api/cpu/limits' body: {"thermal_limit_c"?: c, "curve_offset"?: v, "curve_reset"?: true}.  Each limit
    given is set and the answer is the fresh limits() for the page to re-sync its sliders with.  An out-of-range
    value or a refused set is a ValueError (the page's 400)."""
    global _session_thermal
    if not isinstance(req, dict):
        raise ValueError("a JSON object was expected")
    if not _loaded():
        raise ValueError("the ryzen_smu driver is not loaded: these limits are AMD Ryzen's, on Linux")
    if req.get("thermal_limit_c") is not None:
        try:
            c = int(round(float(req["thermal_limit_c"])))
        except (TypeError, ValueError):
            raise ValueError("the thermal limit must be a number of °C") from None
        if not THERMAL_MIN_C <= c <= THERMAL_MAX_C:
            raise ValueError(f"the thermal limit must be between {THERMAL_MIN_C} and {THERMAL_MAX_C} °C")
        _set_thermal(c)
        _session_thermal = c
    if req.get("curve_offset") is not None:
        try:
            v = int(req["curve_offset"])
        except (TypeError, ValueError):
            raise ValueError("the curve offset must be a number") from None
        if not CURVE_MIN <= v <= 0:
            raise ValueError(f"the curve offset must be between {CURVE_MIN} and 0 (an undervolt)")
        for c in range(cores()):
            set_core_offset(c, v)
    if req.get("curve_reset"):
        _smu_command(CURVE_RESET, 0)
    return limits()