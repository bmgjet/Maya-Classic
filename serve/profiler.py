"""serve/profiler.py - reading and exporting the expert profiler's statistics file.

The engine (maya-ds4, with MAYA_DS4_PROFILER=1 at start or a PROFILE-SET line while serving) records its
routing as it infers: per trunk layer and expert - the model's original indices - activation counts split
by phase (prompt prefill vs token generation), router-weight sums/max/min, the last activation's time,
and the run's token/request totals. It persists them to <pack>/expert-stats.bin (periodically, at the
request ends and at the shutdowns) and reads them back at a start, so a profile accumulates over days
and weeks across restarts. This module only reads that file and formats it for the server's
/api/profiler/* endpoints and the page's exports - it writes nothing (enabling, disabling and clearing
are engine commands), and it stores no prompts, responses or conversation content.

File format (little-endian, as x86 stores it): magic "MAYAXP01", u32 version(1), u32 n_layers,
u32 n_experts, u32 k_exp, u32 enabled, u64 started_at, updated_at, total_tokens, prefill_tokens,
gen_tokens, requests, u32 n_mtp_excluded (the drafter's layers, never counted), u32 pack_len + the
pack path, then n_layers x n_experts records in [layer][expert] order: u64 activations, u64
prefill_activations, u64 gen_activations, f64 weight_sum, f64 weight_max, f64 weight_min, u64
last_activated (epoch seconds; 0: never).
"""
from __future__ import annotations

import struct
import time
from datetime import datetime, timezone
from pathlib import Path

MAGIC = b"MAYAXP01"
FORMAT_VERSION = 1
_HDR = struct.Struct("<5I6Q2I")      # after the 8-byte magic: version/layers/experts/k_exp/enabled, the six u64
                                     # counters (started, updated, tokens, prefill, generation, requests), nmtp, pack_len
_REC = struct.Struct("<3Q3dQ")      # one expert's record: 56 bytes
_FIELDS = "QQQdddQ"


def stats_path(pack) -> Path:
    """The engine's statistics file inside a pack's directory (one per model: never two models' numbers)."""
    return Path(str(pack)) / "expert-stats.bin"


def _iso(ts) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(path):
    """The statistics file as a dict, or None: no file, a stranger's format, or another model's layout."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if len(data) < 8 + _HDR.size or data[:8] != MAGIC:
        return None
    ver, nl, ne, kexp, on, started, updated, toks, pref, gen, reqs, nmtp, plen = _HDR.unpack_from(data, 8)
    if ver != FORMAT_VERSION or nl == 0 or ne == 0 or plen > 4096 or len(data) < 8 + _HDR.size + plen:
        return None
    pack = data[8 + _HDR.size:8 + _HDR.size + plen].decode("utf-8", "replace")
    off = 8 + _HDR.size + plen
    n_rec = nl * ne
    if len(data) < off + n_rec * _REC.size:
        return None
    vals = struct.unpack("<" + _FIELDS * n_rec, data[off:off + n_rec * _REC.size])
    return {
        "version": ver, "n_layers": nl, "n_experts": ne, "k_exp": kexp, "enabled": bool(on),
        "started_at": started, "updated_at": updated, "total_tokens": toks,
        "prefill_tokens": pref, "gen_tokens": gen, "requests": reqs, "n_mtp_excluded": nmtp,
        "pack": pack,
        "acts": vals[0::7], "prefills": vals[1::7], "gens": vals[2::7],
        "wsums": vals[3::7], "wmaxs": vals[4::7], "wmins": vals[5::7], "lasts": vals[6::7],
    }


def _pack_of(svc):
    """The running engine's pack directory (where its expert-stats.bin lives), or None."""
    eng = getattr(svc, "engine", None)
    return getattr(eng, "model_path", None) if eng is not None else None


def load(svc):
    """(parsed or None, pack path or None) for the server's models."""
    pack = _pack_of(svc)
    if not pack:
        return None, None
    return parse(stats_path(pack)), pack


def dashboard(p, rare_pct: float = 1.0) -> dict:
    """The page's numbers: totals and how many experts never or rarely fire (frequency under rare_pct %)."""
    nl, ne, toks = p["n_layers"], p["n_experts"], p["total_tokens"]
    cut = rare_pct / 100.0
    never = rare = 0
    for i in range(nl * ne):
        a = p["acts"][i]
        if a == 0:
            never += 1
        elif toks and a / toks < cut:
            rare += 1
    total = nl * ne
    return {
        "exists": True, "enabled": p["enabled"],
        "n_layers": nl, "n_experts": ne, "k_exp": p["k_exp"], "total_experts": total,
        "total_tokens": toks, "prefill_tokens": p["prefill_tokens"], "gen_tokens": p["gen_tokens"],
        "requests": p["requests"], "n_mtp_excluded": p["n_mtp_excluded"],
        "started_at": p["started_at"], "updated_at": p["updated_at"],
        "started_iso": _iso(p["started_at"]), "updated_iso": _iso(p["updated_at"]),
        "never_used": never, "rarely_used": rare,
        "never_pct": round(100.0 * never / total, 2) if total else 0.0,
        "rare_pct_threshold": rare_pct,
    }


def heatmap(p) -> dict:
    """The full grid as flat arrays in [layer * n_experts + expert] order, for the page's canvas."""
    return {
        "n_layers": p["n_layers"], "n_experts": p["n_experts"], "k_exp": p["k_exp"],
        "total_tokens": p["total_tokens"], "prefill_tokens": p["prefill_tokens"],
        "gen_tokens": p["gen_tokens"], "enabled": p["enabled"],
        "updated_at": p["updated_at"], "updated_iso": _iso(p["updated_at"]),
        "acts": list(p["acts"]), "prefills": list(p["prefills"]), "gens": list(p["gens"]),
        "wsums": [round(w, 6) for w in p["wsums"]], "wmaxs": [round(w, 6) for w in p["wmaxs"]],
        "wmins": [round(w, 6) for w in p["wmins"]], "lasts": list(p["lasts"]),
    }


def expert_detail(p, layer: int, expert: int):
    if not (0 <= layer < p["n_layers"]) or not (0 <= expert < p["n_experts"]):
        return None
    i = layer * p["n_experts"] + expert
    act = p["acts"][i]
    toks = p["total_tokens"]
    return {
        "layer": layer, "expert": expert,
        "activations": act, "prefill_activations": p["prefills"][i], "generation_activations": p["gens"][i],
        "activation_frequency": round(act / toks, 7) if toks else 0.0,
        "router_weight_sum": round(p["wsums"][i], 6),
        "router_weight_average": round(p["wsums"][i] / act, 6) if act else 0.0,
        "router_weight_max": round(p["wmaxs"][i], 6), "router_weight_min": round(p["wmins"][i], 6),
        "last_activated_at": _iso(p["lasts"][i]),
    }


def export_json(p, model_name: str = "") -> dict:
    """The complete accumulated profile for external pruning tools: every expert including the ones that
    never fired, original layer and expert indices exactly as the model has them, so the numbers map
    straight back onto the GGUF tensors."""
    nl, ne, toks = p["n_layers"], p["n_experts"], p["total_tokens"]
    experts = []
    for layer in range(nl):
        base = layer * ne
        for e in range(ne):
            i = base + e
            act = p["acts"][i]
            experts.append({
                "layer": layer, "expert": e,
                "activations": act, "prefill_activations": p["prefills"][i],
                "generation_activations": p["gens"][i],
                "activation_frequency": round(act / toks, 7) if toks else 0.0,
                "router_weight_sum": round(p["wsums"][i], 6),
                "router_weight_average": round(p["wsums"][i] / act, 6) if act else 0.0,
                "router_weight_max": round(p["wmaxs"][i], 6),
                "router_weight_min": round(p["wmins"][i], 6),
                "last_activated_at": _iso(p["lasts"][i]),
            })
    return {
        "format_version": FORMAT_VERSION,
        "model": {
            "name": model_name,
            "architecture": model_name,
            "fingerprint": p["pack"],
            "moe_layers": nl, "experts_per_layer": ne, "experts_per_token": p["k_exp"],
            "drafter_layers_excluded": p["n_mtp_excluded"],
        },
        "profile": {
            "started_at": _iso(p["started_at"]), "updated_at": _iso(p["updated_at"]),
            "total_requests": p["requests"], "total_tokens": toks,
            "prefill_tokens": p["prefill_tokens"], "generation_tokens": p["gen_tokens"],
            "enabled": p["enabled"],
        },
        "experts": experts,
    }


def export_csv(p, model_name: str = "") -> str:
    """One row per expert, clearly named columns - the same numbers as the JSON export."""
    nl, ne, toks = p["n_layers"], p["n_experts"], p["total_tokens"]
    out = ["layer,expert,activations,prefill_activations,generation_activations,activation_frequency,"
           "router_weight_sum,router_weight_average,router_weight_max,router_weight_min,"
           "last_activated_at,model"]
    for layer in range(nl):
        base = layer * ne
        for e in range(ne):
            i = base + e
            act = p["acts"][i]
            out.append(f"{layer},{e},{act},{p['prefills'][i]},{p['gens'][i]},"
                       f"{(act / toks) if toks else 0.0:.7f},{p['wsums'][i]:.6f},"
                       f"{(p['wsums'][i] / act) if act else 0.0:.6f},{p['wmaxs'][i]:.6f},"
                       f"{p['wmins'][i]:.6f},{_iso(p['lasts'][i]) or ''},{model_name}")
    return "\n".join(out) + "\n"


def http_get(svc, path: str, query: dict):
    """(code, kind, payload) for the page's GETs: kind "json" -> _json(code, payload);
    kind "file" -> (filename, text, content_type) for an attachment download."""
    import json as _json_mod
    p, pack = load(svc)
    if path == "/api/profiler/status":
        eng = getattr(svc, "engine", None)
        running = eng is not None and getattr(eng, "proc", None) is not None and eng.proc.poll() is None
        out = {"exists": p is not None, "engine_running": running, "pack": pack, "now": int(time.time())}
        if p:
            out.update(dashboard(p, float((query.get("rare") or ["1.0"])[0])))
            out["model"] = getattr(svc, "model", "") or ""
        return 200, "json", out
    if p is None:
        return 404, "json", {"error": {"type": "invalid_request_error",
                                       "message": "no expert profile data yet (the engine saves it once profiling "
                                                  "is on and something has run)"}}
    if path == "/api/profiler/stats":
        try:
            rare = float((query.get("rare") or ["1.0"])[0])
        except ValueError:
            rare = 1.0
        rare = min(max(rare, 0.0), 100.0)
        out = dashboard(p, rare)
        out["model"] = getattr(svc, "model", "") or ""
        return 200, "json", out
    if path == "/api/profiler/heatmap":
        return 200, "json", heatmap(p)
    if path.startswith("/api/profiler/expert"):
        try:
            layer = int((query.get("layer") or ["-1"])[0])
            expert = int((query.get("expert") or ["-1"])[0])
        except ValueError:
            return 400, "json", {"error": {"type": "invalid_request_error", "message": "layer and expert are numbers"}}
        d = expert_detail(p, layer, expert)
        if d is None:
            return 404, "json", {"error": {"type": "invalid_request_error", "message": "no such layer/expert"}}
        return 200, "json", d
    if path == "/api/profiler/export":
        fmt = (query.get("format") or ["json"])[0].lower()
        name = getattr(svc, "model", "") or "model"
        stamp = _iso(p["updated_at"]) or "profile"
        if fmt == "csv":
            return 200, "file", (f"expert-profile-{name}-{stamp}.csv", export_csv(p, name), "text/csv")
        return 200, "file", (f"expert-profile-{name}-{stamp}.json",
                             _json_mod.dumps(export_json(p, name), ensure_ascii=False), "application/json")
    return 404, "json", {"error": {"type": "invalid_request_error", "message": "not found"}}