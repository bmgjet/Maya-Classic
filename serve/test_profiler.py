"""serve/test_profiler.py - the Expert Profiler's server half: the statistics file the engine writes
(<pack>/expert-stats.bin), what serve/profiler.py reads back out of it, and the two exports. No engine,
no model, no GPU: every file here is synthetic, in the format serve/profiler.py's docstring documents."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import profiler as P  # noqa: E402

# One record per expert in [layer][expert] order: (activations, prefill, gen, weight_sum, weight_max,
# weight_min, last).  Geometry 2 layers x 3 experts, 500 tokens, k_exp=2.  At the default rare_pct=1.0
# (cut = 500*0.01 = 5) expert 5 (1 act) is rare; at 5% (cut 25) experts 1 and 5 are; at 10% (cut 50)
# expert 3 joins.
ROWS = [(500, 200, 300, 250.0, 0.9, 0.1, 1500), (5, 0, 5, 2.5, 0.8, 0.2, 1600), (0, 0, 0, 0.0, 0.0, 0.0, 0),
        (30, 30, 0, 15.0, 0.7, 0.3, 1700), (464, 0, 464, 232.0, 0.95, 0.05, 1800), (1, 1, 0, 0.5, 0.4, 0.4, 1900)]
PACK = "/fake/packs/DeepSeek-V4.1-Flash-1214-GGUF/UD-Q2_K_XL/maya-ds4"


def _build(path, rows=None, nl=2, ne=3, kexp=2, toks=500, pref=200, gen=300, reqs=3, nmtp=4,
           pack=PACK, started=1000, updated=2000, on=1, version=1):
    rows = ROWS if rows is None else rows
    body = P.MAGIC + P._HDR.pack(version, nl, ne, kexp, on, started, updated, toks, pref, gen, reqs,
                                 nmtp, len(pack)) + pack.encode("utf-8")
    for row in rows:
        body += P._REC.pack(*row)
    Path(path).write_bytes(body)
    return str(path)


class _Eng:
    def __init__(self, pack):
        self.model_path = pack
        self.proc = None


class _Svc:
    def __init__(self, pack):
        self.engine = _Eng(pack)
        self.model = "DeepSeek-V4.1-Flash-1214"


class TestParse(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = P.parse(_build(Path(d) / "expert-stats.bin"))
        self.assertIsNotNone(p)
        self.assertEqual((p["version"], p["n_layers"], p["n_experts"], p["k_exp"], p["enabled"]),
                         (1, 2, 3, 2, True))
        self.assertEqual((p["total_tokens"], p["prefill_tokens"], p["gen_tokens"], p["requests"]),
                         (500, 200, 300, 3))
        self.assertEqual((p["started_at"], p["updated_at"], p["n_mtp_excluded"]), (1000, 2000, 4))
        self.assertEqual(p["pack"], PACK)
        self.assertEqual(list(p["acts"]), [500, 5, 0, 30, 464, 1])
        self.assertEqual(list(p["prefills"]), [200, 0, 0, 30, 0, 1])
        self.assertEqual(list(p["gens"]), [300, 5, 0, 0, 464, 0])
        self.assertAlmostEqual(p["wsums"][0], 250.0)
        self.assertAlmostEqual(p["wmaxs"][4], 0.95)
        self.assertAlmostEqual(p["wmins"][1], 0.2)
        self.assertEqual(list(p["lasts"]), [1500, 1600, 0, 1700, 1800, 1900])

    def test_missing_file(self):
        self.assertIsNone(P.parse("/nonexistent/expert-stats.bin"))

    def test_stranger_format(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "expert-stats.bin"
            _build(f)
            data = bytearray(f.read_bytes())
            data[:8] = b"MAYAXX02"
            f.write_bytes(bytes(data))
            self.assertIsNone(P.parse(f))

    def test_wrong_version(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(P.parse(_build(Path(d) / "expert-stats.bin", version=2)))

    def test_zero_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "expert-stats.bin"
            _build(f, rows=[], nl=0, ne=0)
            self.assertIsNone(P.parse(f))

    def test_truncated_header(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "expert-stats.bin"
            _build(f)
            f.write_bytes(f.read_bytes()[:20])
            self.assertIsNone(P.parse(f))

    def test_truncated_records(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "expert-stats.bin"
            _build(f)
            f.write_bytes(f.read_bytes()[:-10])
            self.assertIsNone(P.parse(f))

    def test_absurd_pack_len(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "expert-stats.bin"
            body = P.MAGIC + P._HDR.pack(1, 2, 3, 2, 1, 1000, 2000, 500, 200, 300, 3, 4, 9999) + b"x" * 9999
            f.write_bytes(body)
            self.assertIsNone(P.parse(f))

    def test_stats_path(self):
        self.assertEqual(P.stats_path(PACK), Path(PACK) / "expert-stats.bin")


class TestDashboard(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.p = P.parse(_build(Path(self._d.name) / "expert-stats.bin"))

    def tearDown(self):
        self._d.cleanup()

    def test_counts(self):
        out = P.dashboard(self.p)
        self.assertTrue(out["exists"])
        self.assertEqual((out["n_layers"], out["n_experts"], out["k_exp"], out["total_experts"]),
                         (2, 3, 2, 6))
        self.assertEqual((out["total_tokens"], out["prefill_tokens"], out["gen_tokens"], out["requests"]),
                         (500, 200, 300, 3))
        self.assertEqual(out["never_used"], 1)
        self.assertEqual(out["rarely_used"], 1)          # only the 1-activation expert under 1%
        self.assertEqual(out["never_pct"], 16.67)
        self.assertEqual(out["n_mtp_excluded"], 4)
        self.assertEqual(out["started_iso"], "1970-01-01T00:16:40Z")

    def test_threshold_moves_the_count(self):
        self.assertEqual(P.dashboard(self.p, 5.0)["rarely_used"], 2)
        self.assertEqual(P.dashboard(self.p, 10.0)["rarely_used"], 3)


class TestHeatmap(unittest.TestCase):
    def test_flat_arrays(self):
        with tempfile.TemporaryDirectory() as d:
            p = P.parse(_build(Path(d) / "expert-stats.bin"))
        out = P.heatmap(p)
        self.assertEqual((out["n_layers"], out["n_experts"]), (2, 3))
        self.assertEqual(out["acts"], [500, 5, 0, 30, 464, 1])
        self.assertTrue(all(isinstance(x, list) for x in (out["acts"], out["prefills"], out["gens"],
                                                          out["wsums"], out["wmaxs"], out["wmins"], out["lasts"])))
        self.assertAlmostEqual(out["wsums"][0], 250.0)


class TestExpertDetail(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.p = P.parse(_build(Path(self._d.name) / "expert-stats.bin"))

    def tearDown(self):
        self._d.cleanup()

    def test_values(self):
        out = P.expert_detail(self.p, 0, 0)
        self.assertEqual((out["layer"], out["expert"], out["activations"]), (0, 0, 500))
        self.assertEqual(out["activation_frequency"], 1.0)
        self.assertEqual(out["router_weight_average"], 0.5)
        self.assertEqual(out["router_weight_max"], 0.9)
        self.assertEqual(out["last_activated_at"], "1970-01-01T00:25:00Z")

    def test_never_fired_expert(self):
        out = P.expert_detail(self.p, 0, 2)
        self.assertEqual(out["activations"], 0)
        self.assertEqual(out["activation_frequency"], 0.0)
        self.assertEqual(out["router_weight_average"], 0.0)
        self.assertIsNone(out["last_activated_at"])

    def test_out_of_range(self):
        self.assertIsNone(P.expert_detail(self.p, 2, 0))
        self.assertIsNone(P.expert_detail(self.p, 0, 3))
        self.assertIsNone(P.expert_detail(self.p, -1, 0))


class TestExports(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.p = P.parse(_build(Path(self._d.name) / "expert-stats.bin"))

    def tearDown(self):
        self._d.cleanup()

    def test_json(self):
        out = P.export_json(self.p, "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(out["format_version"], 1)
        self.assertEqual(out["model"]["name"], "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(out["model"]["fingerprint"], PACK)
        self.assertEqual((out["model"]["moe_layers"], out["model"]["experts_per_layer"],
                          out["model"]["experts_per_token"], out["model"]["drafter_layers_excluded"]),
                         (2, 3, 2, 4))
        self.assertEqual(out["profile"]["total_tokens"], 500)
        self.assertEqual(len(out["experts"]), 6)                    # every expert, the never-fired ones too
        self.assertEqual(out["experts"][2]["activations"], 0)
        self.assertEqual((out["experts"][5]["layer"], out["experts"][5]["expert"]), (1, 2))
        self.assertEqual(json.loads(json.dumps(out))["experts"][0]["layer"], 0)

    def test_csv(self):
        text = P.export_csv(self.p, "DeepSeek-V4.1-Flash-1214")
        lines = text.strip().split("\n")
        self.assertEqual(len(lines), 7)                             # header + 6 experts
        self.assertTrue(lines[0].startswith("layer,expert,activations,"))
        self.assertEqual(len(lines[0].split(",")), 12)
        self.assertTrue(lines[3].startswith("0,2,0,0,0,"))          # layer 0 expert 2: the never-fired one
        self.assertTrue(lines[6].startswith("1,2,1,1,0,"))          # layer 1 expert 2: fired once, in prefill
        self.assertTrue(text.endswith("\n"))


class TestHttpGet(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.pack = str(Path(self._d.name) / "pack")
        Path(self.pack).mkdir()
        self.svc = _Svc(self.pack)

    def tearDown(self):
        self._d.cleanup()

    def _with_data(self):
        _build(Path(self.pack) / "expert-stats.bin")

    def test_status_without_data(self):
        code, kind, out = P.http_get(self.svc, "/api/profiler/status", {})
        self.assertEqual((code, kind), (200, "json"))
        self.assertFalse(out["exists"])
        self.assertFalse(out["engine_running"])

    def test_status_with_data(self):
        self._with_data()
        code, _, out = P.http_get(self.svc, "/api/profiler/status", {})
        self.assertEqual(code, 200)
        self.assertTrue(out["exists"])
        self.assertEqual(out["never_used"], 1)
        self.assertEqual(out["model"], "DeepSeek-V4.1-Flash-1214")

    def test_data_endpoints_404_without_data(self):
        for path in ("/api/profiler/stats", "/api/profiler/heatmap", "/api/profiler/expert",
                     "/api/profiler/export"):
            code, kind, out = P.http_get(self.svc, path, {})
            self.assertEqual((code, kind), (404, "json"), path)
            self.assertIn("error", out)

    def test_expert_bad_args(self):
        self._with_data()
        code, _, _ = P.http_get(self.svc, "/api/profiler/expert", {"layer": ["abc"]})
        self.assertEqual(code, 400)
        code, _, _ = P.http_get(self.svc, "/api/profiler/expert", {"layer": ["9"], "expert": ["0"]})
        self.assertEqual(code, 404)

    def test_export_json(self):
        self._with_data()
        code, kind, payload = P.http_get(self.svc, "/api/profiler/export", {"format": ["json"]})
        self.assertEqual((code, kind), (200, "file"))
        name, text, ctype = payload
        self.assertTrue(name.startswith("expert-profile-") and name.endswith(".json"))
        self.assertEqual(ctype, "application/json")
        self.assertEqual(json.loads(text)["model"]["moe_layers"], 2)

    def test_export_csv(self):
        self._with_data()
        code, kind, payload = P.http_get(self.svc, "/api/profiler/export", {"format": ["csv"]})
        self.assertEqual((code, kind), (200, "file"))
        name, text, ctype = payload
        self.assertTrue(name.endswith(".csv"))
        self.assertEqual(ctype, "text/csv")
        self.assertEqual(len(text.strip().split("\n")), 7)

    def test_unknown_path(self):
        self._with_data()
        code, kind, out = P.http_get(self.svc, "/api/profiler/nope", {})
        self.assertEqual((code, kind), (404, "json"))


if __name__ == "__main__":
    unittest.main()