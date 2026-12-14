"""Меры из риск-реестра, которые есть в коде, и проверка, что ограничения воспроизводятся.

Запуск из папки zadanie-14-model-card:  python -m unittest discover -s tests -v
Номер риска стоит в имени теста (test_rk3_...), чтобы из risk_register.md можно было найти проверку.
Нужна только стандартная библиотека.
"""
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-13-alpha"))

import check_limitations  # noqa: E402
from alpha.record_demo import Server, free_port  # noqa: E402
from alpha.server import MODULE, AlphaRanker, alpha_config  # noqa: E402
from ranker.core import load_config, resolve  # noqa: E402

TRACKS, _ = check_limitations.load_cases()
with open(os.path.join(MODULE, "examples", "extra_rows.json"), encoding="utf-8") as f:
    EXTRA = json.load(f)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cfg = alpha_config(runtime=self.tmp)
        self.ranker = AlphaRanker(self.cfg)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def rank(self, rows, source="in_dataset", ranker=None, **extra):
        status, body = (ranker or self.ranker).rank({"features_source": source, "tracks": rows, **extra})
        self.assertEqual(status, 200, body)
        return body

    def fb(self, body, row_id, action, actor="musician", **extra):
        return self.ranker.feedback({"request_id": body["request_id"], "row_id": row_id, "actor": actor,
                                     "action": action, **extra})


class TestModelRisks(Base):
    def test_rk1_pilot_answers_say_order_is_experimental(self):
        inputs = [TRACKS["linkin"], TRACKS["gulabi"], TRACKS["lund"] + TRACKS["linkin"],
                  [dict(TRACKS["lund"][0], track_genre="phonk")], TRACKS["trolls"] + TRACKS["skit"]]
        for rows in inputs:
            body = self.rank(rows)
            self.assertEqual(body["mode"], "pilot")
            self.assertIn("Экспериментально", body["notice"])
            self.assertIn("53,6 %", body["notice"])

    def test_rk1_normal_mode_shows_no_order_while_thresholds_are_not_met(self):
        body = self.rank(TRACKS["linkin"], ranker=AlphaRanker(dict(self.cfg, mode="normal")))
        self.assertEqual(body["outcome"], "hidden")
        self.assertTrue(all(c["score"] is None and c["rank_in_genre"] is None for c in body["results"]))

    def test_rk2_score_is_explained_as_not_a_probability(self):
        self.assertIn("а не вероятность успеха", self.rank(TRACKS["gulabi"])["notice"])

    def test_rk12_missing_model_file_gives_fallback_without_order(self):
        broken = AlphaRanker(dict(self.cfg, model_file=os.path.join(self.tmp, "нет.json")))
        body = self.rank(TRACKS["linkin"], ranker=broken)
        self.assertEqual(body["outcome"], "fallback")
        self.assertTrue(all(c["rank_in_genre"] is None for c in body["results"]))

    def test_rk12_changed_weights_are_not_used(self):
        with open(resolve(self.cfg["model_file"]), encoding="utf-8") as f:
            model = json.load(f)
        model["weights"]["coef"][0] += 0.5  # контрольную сумму не трогаю, как при порче или подмене
        path = os.path.join(self.tmp, "model.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(model, f)
        broken = AlphaRanker(dict(self.cfg, model_file=path))
        self.assertEqual(broken.health()["status"], "fallback")
        self.assertEqual(self.rank(TRACKS["linkin"], ranker=broken)["outcome"], "fallback")


class TestInputRisks(Base):
    def test_rk3_noise_is_refused_before_the_model(self):
        body = self.rank(EXTRA["white_noise"])
        self.assertEqual((body["outcome"], body["rejected"][0]["reason"]), ("no_matches", "not_music"))

    def test_rk3_musician_can_take_a_missed_speech_record_out(self):
        body = self.rank(TRACKS["trolls"], overrides=[{"row_id": 1, "record_type": "не музыка"}])
        self.assertEqual(body["results"], [])
        self.assertEqual(body["rejected"][0]["decided_by"], "user")

    def test_rk4_false_refusal_can_be_disputed_and_waits_for_data_engineer(self):
        body = self.rank([dict(TRACKS["rain"][0], track_genre="ambient")])
        self.assertEqual(body["outcome"], "no_matches")
        status, resp, event = self.fb(body, 1, "escalate", reason="record_type_doubt")
        self.assertEqual((status, resp["status"], event["action"]), (200, "pending_review", "escalate"))
        again = self.rank([dict(TRACKS["rain"][0], track_genre="ambient")])
        self.assertEqual(again["outcome"], "no_matches")  # правило само не меняется, ждёт решения

    def test_rk5_request_without_features_source_is_refused(self):
        status, body = self.ranker.rank({"tracks": TRACKS["linkin"]})
        self.assertEqual((status, body["error"]), (400, "features_source_required"))

    def test_rk5_features_from_other_tool_are_flagged(self):
        body = self.rank(TRACKS["linkin"], source="other_tool")
        self.assertIn("features_scale_unknown", [w["code"] for w in body["warnings"]])

    def test_rk5_value_outside_train_range_is_refused(self):
        body = self.rank([dict(TRACKS["lund"][0], energy=75)])
        self.assertEqual(body["outcome"], "invalid_input")

    def test_rk7_unknown_genre_gets_no_hit_label(self):
        body = self.rank([dict(TRACKS["lund"][0], track_genre="phonk")])
        self.assertIsNone(body["results"][0]["potential_hit"])
        self.assertIn("unknown_genre", [w["code"] for w in body["warnings"]])

    def test_rk11_more_than_500_tracks_is_refused(self):
        status, body = self.ranker.rank({"features_source": "in_dataset", "tracks": TRACKS["lund"][:1] * 501})
        self.assertEqual((status, body["error"]), (400, "too_many_tracks"))


class TestKnowledgeRisks(Base):
    def test_rk13_correction_does_not_change_lexicon_or_model(self):
        watched = [resolve(self.cfg[k]) for k in ("model_file", "fallback_file", "lexicon_file")]
        before = [sha(p) for p in watched]
        body = self.rank([dict(TRACKS["lund"][0], track_genre="хип-хоп")])
        status, resp, _ = self.fb(body, 1, "correct", field="track_genre", proposed_value="hip-hop")
        self.assertEqual((status, resp["status"]), (200, "pending_review"))
        self.assertFalse(resp["model_updated"] or resp["knowledge_updated"])
        self.assertEqual([sha(p) for p in watched], before)

    def test_rk10_data_engineer_cannot_act_through_the_api(self):
        body = self.rank(TRACKS["linkin"])
        status, resp, event = self.fb(body, 1, "select", actor="data_engineer")
        self.assertEqual((status, resp["error"], event), (403, "role_not_allowed", None))


class TestServiceRisks(unittest.TestCase):
    def test_rk9_rk10_config_host_is_loopback(self):
        self.assertEqual(load_config()["host"], "127.0.0.1")
        self.assertEqual(alpha_config()["host"], "127.0.0.1")

    def test_rk9_rk10_running_server_is_not_reachable_by_network_address(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # UDP connect ничего не отправляет, только выбирает свой адрес
            own = s.getsockname()[0]
        if own.startswith("127."):
            self.skipTest("у компьютера нет сетевого адреса, проверять нечем")
        tmp = tempfile.mkdtemp()
        srv = Server(free_port(), tmp)
        try:
            with urllib.request.urlopen(srv.base + "/health", timeout=5) as r:
                self.assertEqual(r.status, 200)
            with self.assertRaises(OSError):
                socket.create_connection((own, srv.port), timeout=2).close()
        finally:
            srv.stop()
            shutil.rmtree(tmp, ignore_errors=True)

    def test_rk9_rk11_journals_without_artist_and_body_limit(self):
        tmp = tempfile.mkdtemp()
        srv = Server(free_port(), tmp)
        try:
            def call(path, payload=None, raw=None):
                data = raw if raw is not None else json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(srv.base + path, data=data,
                                             headers={"Content-Type": "application/json"}, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read())

            st, body = call("/rank", {"features_source": "in_dataset", "tracks": TRACKS["linkin"]})
            self.assertEqual(st, 200)
            first = body["results"][0]["row_id"]
            self.assertEqual(call("/feedback", {"request_id": body["request_id"], "row_id": first,
                                                "actor": "musician", "action": "select"})[0], 200)
            self.assertEqual(call("/feedback", {"request_id": body["request_id"], "row_id": first,
                                                "actor": "musician", "action": "correct", "field": "track_genre",
                                                "proposed_value": "rock"})[0], 200)
            self.assertEqual(call("/rank", raw=b" " * 1_000_001)[0], 413)
            files = {}
            for name in os.listdir(tmp):
                with open(os.path.join(tmp, name), encoding="utf-8") as f:
                    files[name] = f.read()
            self.assertIn("requests.jsonl", files)
            self.assertIn("events.jsonl", files)
            for name, text in files.items():
                self.assertNotIn("Linkin Park", text, name)
            self.assertNotIn("IN MY REMAINS", files["requests.jsonl"])
            self.assertNotIn("The Catalyst", files["requests.jsonl"])
            select = json.loads(files["events.jsonl"].splitlines()[0])
            self.assertEqual(select["action"], "select")
            self.assertIsNone(select["track"])
        finally:
            srv.stop()
            shutil.rmtree(tmp, ignore_errors=True)


class TestLimitationsAreReproducible(unittest.TestCase):
    def test_saved_examples_match_a_fresh_run(self):
        with open(check_limitations.OUT, encoding="utf-8") as f:
            saved = json.load(f)
        fresh = check_limitations.build()
        self.assertEqual(fresh, saved)
        self.assertTrue(all(c["confirmed"] for c in fresh["cases"]))


if __name__ == "__main__":
    unittest.main()
