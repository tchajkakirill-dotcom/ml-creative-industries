"""Тесты alpha-демонстратора.

Запуск из папки zadanie-13-alpha:  python -m unittest discover -s tests -v
Нужна только стандартная библиотека и соседняя папка zadanie-12-knowledge-hitl (модуль берётся оттуда).
"""
import contextlib
import copy
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from alpha import client  # noqa: E402
from alpha.record_demo import Server, free_port  # noqa: E402
from alpha.server import MODULE, AlphaRanker, alpha_config, outcome_of  # noqa: E402

TASK11 = os.path.join(HERE, "..", "zadanie-11-module")


def eazy():
    with open(os.path.join(MODULE, "examples", "tracks_example.csv"), encoding="utf-8") as f:
        return [{k: v for k, v in r.items() if k != "track_id"} for r in csv.DictReader(f)]


def extra():
    with open(os.path.join(MODULE, "examples", "extra_rows.json"), encoding="utf-8") as f:
        return json.load(f)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cfg = alpha_config(runtime=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def rank(self, ranker, tracks, source="in_dataset"):
        status, body = ranker.rank({"features_source": source, "tracks": tracks})
        self.assertEqual(status, 200, body)
        return body


class TestOutcomes(Base):
    def test_each_state_has_its_own_outcome(self):
        r = AlphaRanker(self.cfg)
        self.assertEqual(self.rank(r, eazy())["outcome"], "ranked")
        self.assertEqual(self.rank(r, extra()["kipelov"][:1])["outcome"], "no_ranking")
        noise = self.rank(r, extra()["white_noise"])
        self.assertEqual(noise["outcome"], "no_matches")
        self.assertNotIn("не оценено строк", noise["outcome_message"])
        bad = copy.deepcopy(eazy()[:1])
        bad[0]["tempo"] = "быстро"
        self.assertEqual(self.rank(r, bad)["outcome"], "invalid_input")
        status, body = r.rank({"features_source": "in_dataset", "tracks": []})
        self.assertEqual((status, body["error"]), (400, "empty_tracks"))
        self.assertNotIn("outcome", body)

    def test_unknown_genre_gets_no_hit_label(self):
        rows = copy.deepcopy(extra()["kipelov"])
        for t in rows:
            t["track_genre"] = "rap"
        body = self.rank(AlphaRanker(self.cfg), rows)
        # две строки с одинаковым нераспознанным жанром сравниваются между собой, но метки хита нет
        self.assertEqual(body["outcome"], "ranked")
        self.assertTrue(all(c["potential_hit"] is None for c in body["results"]))
        self.assertEqual(outcome_of({"status": "ok", "results": [{"rank_in_genre": None}]}), "no_ranking")

    def test_partial_says_how_many_rows_were_not_rated(self):
        rows = eazy()
        rows[1]["tempo"] = "быстро"
        body = self.rank(AlphaRanker(self.cfg), rows)
        self.assertEqual((body["status"], body["outcome"]), ("partial", "ranked"))
        self.assertIn("не оценено строк: 1", body["outcome_message"])

    def test_normal_mode_is_hidden_not_no_ranking(self):
        body = self.rank(AlphaRanker(dict(self.cfg, mode="normal")), eazy())
        self.assertEqual(body["outcome"], "hidden")
        self.assertTrue(all(c["score"] is None for c in body["results"]))

    def test_outcome_is_also_in_updated_result(self):
        r = AlphaRanker(self.cfg)
        body = self.rank(r, extra()["kipelov"])
        status, resp, _ = r.feedback({"request_id": body["request_id"], "row_id": 1, "actor": "musician",
                                      "action": "correct", "field": "record_type", "proposed_value": "не музыка"})
        self.assertEqual(status, 200)
        self.assertEqual(resp["updated_result"]["outcome"], "no_ranking")


class TestFallback(Base):
    def test_simulated_failure_keeps_useful_action(self):
        r = AlphaRanker(self.cfg, simulate_failure=True)
        self.assertEqual(r.health()["status"], "fallback")
        body = self.rank(r, eazy())
        self.assertEqual((body["status"], body["outcome"]), ("fallback", "fallback"))
        self.assertTrue(all(c["score"] is None and c["rank_in_genre"] is None for c in body["results"]))
        self.assertTrue(all(c["genre_hit_rate"] is not None for c in body["results"]))
        status, resp, event = r.feedback({"request_id": body["request_id"], "row_id": 4, "actor": "musician",
                                          "action": "select"})
        self.assertEqual((status, resp["status"]), (200, "recorded"))
        self.assertIsNotNone(event)

    def test_real_missing_model_file_goes_to_fallback(self):
        r = AlphaRanker(dict(self.cfg, model_file=os.path.join(self.tmp, "нет_такого.json")))
        h = r.health()
        self.assertEqual(h["status"], "fallback")
        self.assertIn("не читается", " ".join(h["alpha"]["model_files_sha256"].values()))
        self.assertEqual(self.rank(r, eazy())["outcome"], "fallback")

    def test_flag_does_not_touch_files(self):
        before = [sha(os.path.join(MODULE, p)) for p in ("model/model.json", "model/genre_rates.json")]
        AlphaRanker(self.cfg, simulate_failure=True)
        after = [sha(os.path.join(MODULE, p)) for p in ("model/model.json", "model/genre_rates.json")]
        self.assertEqual(before, after)
        self.assertEqual(AlphaRanker(self.cfg).health()["status"], "ready")


class TestSameModule(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir(TASK11), "нет папки задания 11")
    def test_model_is_the_one_from_task_11(self):
        for p in ("model/model.json", "model/genre_rates.json"):
            self.assertEqual(sha(os.path.join(MODULE, p)), sha(os.path.join(TASK11, p)), p)


class TestServerProcess(unittest.TestCase):
    def test_server_starts_and_stops_as_separate_process(self):
        tmp = tempfile.mkdtemp()
        try:
            srv = Server(free_port(), tmp, simulate=True)
            try:
                with urllib.request.urlopen(srv.base + "/health", timeout=5) as r:
                    h = json.loads(r.read().decode("utf-8"))
                self.assertEqual(h["status"], "fallback")
                self.assertTrue(h["alpha"]["simulate_failure"])
                self.assertIn("слушаю", srv.banner[2])
            finally:
                srv.stop()
            self.assertIsNotNone(srv.proc.returncode)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_busy_port_is_reported(self):
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            with self.assertRaises(RuntimeError):
                Server(sock.getsockname()[1], tempfile.gettempdir())

    def test_console_client_rank_select_status(self):
        tmp = tempfile.mkdtemp()
        port = free_port()
        srv = Server(port, tmp)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = client.main(["--port", str(port), "rank",
                                    os.path.join(MODULE, "examples", "tracks_example.csv"), "--source", "in_dataset"])
            text = out.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("outcome ranked", text)
            request_id = text.split()[1]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(client.main(["--port", str(port), "select", request_id, "4"]), 0)
            event_id = out.getvalue().split()[-1]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(client.main(["--port", str(port), "status", event_id]), 0)
            self.assertTrue(out.getvalue().startswith("recorded"))
        finally:
            srv.stop()
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
