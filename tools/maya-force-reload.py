#!/usr/bin/env python3
"""maya-force-reload.py - the Models page's Force reload, done outside the server it replaces.

Close Maya completely - its systemd services are stopped so nothing starts it again, every Maya process is
killed, and the GPU's memory is verified free - then start the chosen config fresh and report each step to
/tmp/maya-force-reload-status.json, which the server that comes up serves at /api/reload-status: the page
sees how far it got and why a load failed, instead of silence.

    python3 tools/maya-force-reload.py --config /root/project-maya/maya-x.json [--port 8080]
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/project-maya")
STATUS = Path("/tmp/maya-force-reload-status.json")
UNITS = ("maya-ds4-1214.service", "maya-ds4.service", "maya-ds4-1214-ablate.service")
PATTERNS = ("maya.py --config", "serve/server.py", "build/maya-")
READY_S = 1500          # (25 minutes: a big model's first load, plus the engine's own measuring)
VRAM_FREE_MIB = 1500


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def write_state(state, **extra):
    d = {"state": state, "time": time.time(), "iso": time.strftime("%Y-%m-%d %H:%M:%S")}
    d.update(extra)
    try:
        tmp = STATUS.with_name(STATUS.name + ".tmp")
        tmp.write_text(json.dumps(d), encoding="utf-8")
        os.replace(tmp, STATUS)
    except OSError:
        pass


def gpu_used_mib():
    r = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null")
    try:
        return int(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return -1


def tail_from(path: Path, offset: int, limit: int = 200_000):
    try:
        with open(path, "rb") as f:
            f.seek(max(offset, 0))
            data = f.read(limit)
        return data.decode(errors="replace")
    except OSError:
        return ""


def last_error(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in reversed(lines):
        if re.search(r"out of memory|error|failed|Traceback|exception|not loadable|cannot", l, re.I):
            return l[:300]
    return lines[-1][:300] if lines else ""


def main():
    if "--config" not in sys.argv:
        print(__doc__)
        return 2
    cfg_path = Path(sys.argv[sys.argv.index("--config") + 1]).resolve()
    port = sys.argv[sys.argv.index("--port") + 1] if "--port" in sys.argv else "8080"
    # (one reload at a time: a second helper would kill the first's new stack)
    others = sh("pgrep -f maya-force-reload.py | grep -v $$ || true").stdout.strip()
    if others and not cfg_path.exists():
        write_state("failed", error="a force reload is already running")
        return 1
    if not cfg_path.is_file():
        write_state("failed", error=f"the config {cfg_path} is not there")
        return 1
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    log = Path(cfg.get("log") or (ROOT / f"maya-{cfg_path.stem}.log"))
    backend = cfg.get("backend", "cuda")
    time.sleep(2)                       # (the page's answer goes out before Maya closes)
    write_state("closing", file=str(cfg_path), name=cfg_path.name)

    for u in UNITS:                     # (stopped: Restart=always must not bring the default model back)
        sh(f"systemctl stop {u} >/dev/null 2>&1 || true")

    for pat in PATTERNS:                # (TERM, then KILL what is left)
        sh(f"pkill -TERM -f '{pat}' >/dev/null 2>&1 || true")
    time.sleep(6)
    for pat in PATTERNS:
        sh(f"pkill -KILL -f '{pat}' >/dev/null 2>&1 || true")

    deadline = time.time() + 150
    used = gpu_used_mib()
    while time.time() < deadline and not (0 <= used < VRAM_FREE_MIB):
        time.sleep(2)
        used = gpu_used_mib()
    write_state("starting", file=str(cfg_path), name=cfg_path.name, gpu_free_mib=used)

    offset = log.stat().st_size if log.is_file() else 0
    with open(log, "ab") as out:
        subprocess.Popen([str(ROOT / ".venv/bin/python"), str(ROOT / "maya.py"), "--yes",
                          "--backend", backend, "--port", port, "--config", str(cfg_path)],
                         cwd=str(ROOT), stdout=out, stderr=out, start_new_session=True)

    deadline = time.time() + READY_S
    while time.time() < deadline:
        time.sleep(5)
        text = tail_from(log, offset)
        if "ready: http" in text:
            write_state("ready", file=str(cfg_path), name=cfg_path.name, port=port)
            return 0
        alive = sh(f"pgrep -f 'maya.py.*{re.escape(cfg_path.name)}' >/dev/null && echo up || echo gone").stdout.strip()
        if alive == "gone":
            write_state("failed", file=str(cfg_path), name=cfg_path.name,
                        error=last_error(text) or "maya.py ended before the model was ready", log=str(log))
            return 1
        if re.search(r"uncaught exception|Traceback \(most recent call last\)", text):
            time.sleep(10)              # (the server's own note may still be coming)
            text = tail_from(log, offset)
            if "ready: http" not in text:
                write_state("failed", file=str(cfg_path), name=cfg_path.name,
                            error=last_error(text) or "the server ended before the model was ready", log=str(log))
                return 1
    write_state("failed", file=str(cfg_path), name=cfg_path.name,
                error=f"the model was not ready within {READY_S // 60} minutes", log=str(log))
    return 1


if __name__ == "__main__":
    sys.exit(main())