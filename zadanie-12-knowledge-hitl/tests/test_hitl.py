"""Тесты задания 12: слой знаний, правки музыканта, решения дата-инженера.

Запуск из папки zadanie-12-knowledge-hitl:  python -m unittest discover -s tests -v
Нужна только стандартная библиотека. Тест про синоним songwriter читает исходный набор задания 6, если его нет
(в git он не лежит), тест пропускается.
"""
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from ranker import review  # noqa: E402
from ranker.core import Ranker, load_config, normalize_genre, read_jsonl  # noqa: E402
from ranker.server import make_handler  # noqa: E402

RAW = os.path.join(HERE, "..", "zadanie-6-annotation", "data", "dataset.csv")
HAS_PANDAS = importlib.util.find_spec("pandas") is not None


def load(name):
    with open(os.path.join(HERE, "examples", name), encoding="utf-8") as f:
        return json.load(f)


HITL = load("hitl_tracks.json")
EXTRA = load("extra_rows.json")


def tracks(rows, genre=None):
    out = copy.deepcopy(rows)
    for r in out:
        r.pop("track_id", None)
        if genre is not None:
            r["track_genre"] = genre
    return out


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cfg = load_config()
        for k in ("log_file", "events_file", "decisions_file"):
            self.cfg[k] = os.path.join(self.tmp, os.path.basename(self.cfg[k]))
        self.ranker = Ranker(self.cfg)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def rank(self, rows, source="in_dataset", **extra):
        status, body = self.ranker.rank({"features_source": source, "tracks": rows, **extra})
        self.assertEqual(status, 200, body)
        return body

    def fb(self, body, row_id, action, **extra):
        payload = {"request_id": body["request_id"], "row_id": row_id, "actor": "musician", "action": action, **extra}
        return self.ranker.feedback(payload)

    def card(self, body, row_id):
        return next(c for c in body["results"] if c["row_id"] == row_id)


class TestLexicon(Base):
    def test_lexicon_matches_model_genres(self):
        lex = self.ranker.lexicon
        self.assertEqual(set(lex["canonical"]), set(self.ranker.model["weights"]["genres"]))
        self.assertEqual(len(lex["canonical"]), 113)
        for alias, genre in lex["aliases"].items():
            self.assertIn(genre, lex["canonical"])
            self.assertEqual(normalize_genre(alias), alias)

    def test_spelling_variants(self):
        for typed, genre in [("Heavy Metal", "heavy-metal"), ("  HIP   hop ", "hip-hop"), ("R&B", "r-n-b"),
                             ("drum and bass", "drum-and-bass"), ("dnb", "drum-and-bass"), ("hip-hop", "hip-hop"),
                             ("songwriter", "singer-songwriter")]:
            self.assertEqual(self.ranker.resolve_genre(typed)[0], genre, typed)

    def test_no_russian_names_in_1_0(self):
        self.assertEqual(self.ranker.resolve_genre("хип-хоп")[:2], (None, "none"))
        self.assertEqual(self.ranker.resolve_genre("rap")[:2], (None, "none"))

    @unittest.skipUnless(os.path.exists(RAW), "нет исходного набора задания 6")
    def test_songwriter_is_the_same_tracks(self):
        ids = {"songwriter": set(), "singer-songwriter": set()}
        with open(RAW, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["track_genre"] in ids:
                    ids[row["track_genre"]].add(row["track_id"])
        self.assertEqual(len(ids["songwriter"]), 1000)
        self.assertEqual(ids["songwriter"], ids["singer-songwriter"])

    @unittest.skipUnless(os.path.exists(RAW) and HAS_PANDAS, "нет исходного набора задания 6 или pandas")
    def test_rules_match_originals(self):
        """Копия правила 1.2 в ranker/rules.py отвечает так же, как оригинал из задания 6, на всём исходном файле."""
        import pandas as pd
        from ranker import rules
        sys.path.insert(0, os.path.join(HERE, "..", "zadanie-6-annotation"))
        import record_type as original
        raw = pd.read_csv(RAW).dropna(subset=["track_name", "artists", "album_name"])
        cols = ["track_name", "album_name", "artists", "track_genre", "speechiness"]
        mismatch = sum(1 for r in raw[cols].itertuples(index=False)
                       if rules.record_type(*r) != original.record_type_v1_2(*r))
        self.assertGreater(len(raw), 100000)
        self.assertEqual(mismatch, 0)

    def test_broken_lexicon_is_reported_not_hidden(self):
        bad = os.path.join(self.tmp, "lex.json")
        lex = load(os.path.join("..", "knowledge", "genre_lexicon_1.0.json"))
        lex["aliases"]["metall"] = "metallica"
        with open(bad, "w", encoding="utf-8") as f:
            json.dump(lex, f)
        r = Ranker(dict(self.cfg, lexicon_file=bad))
        self.assertIsNone(r.lexicon)
        body = r.rank({"features_source": "in_dataset", "tracks": tracks(EXTRA["kipelov"], "Heavy Metal")})[1]
        self.assertIn("lexicon_unavailable", [w["code"] for w in body["warnings"]])
        self.assertTrue(all(c["genre_source"] == "none" for c in body["results"]))


class TestCards(Base):
    def test_sources_and_versions_are_visible(self):
        body = self.rank(tracks(EXTRA["kipelov"], "Heavy Metal"))
        self.assertEqual(body["knowledge"]["genre_lexicon"]["version"], "1.0")
        self.assertEqual(body["knowledge"]["record_type_rule"]["version"], "1.2")
        c = body["results"][0]
        self.assertEqual((c["genre_input"], c["genre_used"], c["genre_source"]), ("Heavy Metal", "heavy-metal",
                                                                                  "lexicon"))
        self.assertIn("словарь жанров 1.0", c["sources"]["genre"])
        self.assertEqual(c["record_type_source"], "rule")
        self.assertEqual(c["assumptions"], [])

    def test_unknown_genre_is_not_hidden(self):
        body = self.rank(tracks(HITL["drake"], "rap"))
        self.assertIn("unknown_genre", [w["code"] for w in body["warnings"]])
        for c in body["results"]:
            self.assertIsNone(c["genre_used"])
            self.assertIsNone(c["potential_hit"])
            self.assertTrue(c["assumptions"])
            self.assertIn("suggestions", c)
        self.assertEqual(body["counts"]["based_on_assumptions"], 5)

    def test_features_from_other_tool_is_an_assumption(self):
        body = self.rank(tracks(EXTRA["kipelov"][:1]), source="other_tool")
        self.assertIn("шкалах Spotify", body["results"][0]["assumptions"][0])

    def test_override_changes_result(self):
        before = self.rank(tracks(HITL["drake"], "rap"))
        after = self.rank(tracks(HITL["drake"], "rap"), overrides=[{"row_id": 1, "track_genre": "hip-hop"}])
        b, a = self.card(before, 1), self.card(after, 1)
        self.assertNotEqual(b["score"], a["score"])
        self.assertIsNone(b["potential_hit"])
        self.assertIsNotNone(a["potential_hit"])
        self.assertEqual((a["genre_used"], a["genre_source"]), ("hip-hop", "user"))
        self.assertIn("user_corrections", [w["code"] for w in after["warnings"]])

    def test_override_values_are_checked(self):
        for ov in ([{"row_id": 1, "track_genre": "rap"}], [{"row_id": 9, "track_genre": "pop"}],
                   [{"row_id": 1, "record_type": "ремикс"}], [{"row_id": 1, "comment": "x", "record_type": "версия"}],
                   [{"row_id": 1, "record_type": "песня", "version_of_row": 2}],
                   [{"row_id": 1, "track_genre": "pop"}, {"row_id": 1, "track_genre": "rock"}], "pop"):
            status, body = self.ranker.rank({"features_source": "in_dataset", "tracks": tracks(HITL["drake"]),
                                             "overrides": ov})
            self.assertEqual((status, body["error"]), (400, "invalid_override"), ov)

    def test_user_not_music_removes_row(self):
        body = self.rank(tracks(HITL["kato"]), overrides=[{"row_id": 1, "record_type": "не музыка"}])
        self.assertEqual(body["rejected"][0]["decided_by"], "user")
        self.assertNotIn(1, [c["row_id"] for c in body["results"]])

    def test_user_version_of_row_takes_track_out_of_ranking(self):
        rows = tracks(HITL["kato"])
        lofi = 1 + [r["track_name"] for r in rows].index("Pokémon Theme Lofi")
        theme = 1 + [r["track_name"] for r in rows].index("Pokémon Theme")
        body = self.rank(rows, overrides=[{"row_id": lofi, "record_type": "версия", "version_of_row": theme}])
        c = self.card(body, lofi)
        self.assertEqual((c["version_of_row"], c["rank_in_genre"], c["record_type_source"]), (theme, None, "user"))


class TestFeedback(Base):
    def test_select_and_reject_are_recorded_only(self):
        body = self.rank(tracks(EXTRA["kipelov"], "Heavy Metal"))
        for action in ("select", "reject"):
            status, resp, event = self.fb(body, 1, action)
            self.assertEqual((status, resp["status"], resp["updated_result"]), (200, "recorded", None))
            self.assertFalse(resp["model_updated"])
            self.assertIsNone(event["track"])

    def test_correct_recalculates_own_result_and_waits_for_review(self):
        body = self.rank(tracks(HITL["drake"], "rap"))
        status, resp, event = self.fb(body, 1, "correct", field="track_genre", proposed_value="Hip Hop",
                                      scope="same_genre_input")
        self.assertEqual((status, resp["status"]), (200, "pending_review"))
        self.assertEqual(resp["proposed_value"], "hip-hop")
        self.assertEqual(resp["rows_affected"], [1, 2, 3, 4, 5])
        self.assertFalse(resp["model_updated"] or resp["knowledge_updated"])
        upd = resp["updated_result"]
        self.assertEqual((upd["request_id"], upd["revision"]), (body["request_id"], 1))
        self.assertTrue(all(c["genre_source"] == "user" for c in upd["results"]))
        self.assertEqual(event["track"]["genre_input"], "rap")

    def test_correct_not_music_brings_row_back(self):
        body = self.rank(tracks(EXTRA["white_noise"]))
        self.assertEqual(body["status"], "rejected")
        status, resp, _ = self.fb(body, 1, "correct", field="record_type", proposed_value="песня")
        self.assertEqual(status, 200)
        self.assertEqual(resp["updated_result"]["results"][0]["record_type_source"], "user")

    def test_escalate_needs_reason_code(self):
        body = self.rank(tracks(EXTRA["white_noise"]))
        self.assertEqual(self.fb(body, 1, "escalate")[0], 400)
        status, resp, event = self.fb(body, 1, "escalate", reason="record_type_doubt")
        self.assertEqual((status, resp["status"]), (200, "pending_review"))
        self.assertEqual(event["track"]["rejected"], "not_music")

    def test_refusals(self):
        body = self.rank(tracks(HITL["drake"], "rap") + [{"track_name": "x"}])
        cases = [
            (dict(action="correct", field="track_genre", proposed_value="rap"), 1, 400, "invalid_correction"),
            (dict(action="select"), 6, 400, "row_not_ranked"),
            (dict(action="correct", field="record_type", proposed_value="песня"), 6, 400, "row_not_ranked"),
            (dict(action="correct", field="record_type", proposed_value="песня"), 1, 400, "invalid_correction"),
            (dict(action="select", comment="личное"), 1, 400, "unknown_field"),
            (dict(action="select", reason="score_doubt"), 1, 400, "invalid_field"),
            (dict(action="like"), 1, 400, "invalid_action"),
            (dict(action="select"), 99, 400, "unknown_row"),
        ]
        for extra, row, code, error in cases:
            status, resp, event = self.fb(body, row, **extra)
            self.assertEqual((status, resp["error"]), (code, error), extra)
            self.assertIsNone(event)
        status, resp, _ = self.ranker.feedback({"request_id": body["request_id"], "row_id": 1,
                                                "actor": "data_engineer", "action": "select"})
        self.assertEqual((status, resp["error"]), (403, "role_not_allowed"))
        status, resp, _ = self.ranker.feedback({"request_id": "ffff", "row_id": 1, "actor": "musician",
                                                "action": "select"})
        self.assertEqual((status, resp["error"]), (404, "unknown_request"))

    def test_wrong_types_get_400(self):
        body = self.rank(tracks(EXTRA["kipelov"], "Heavy Metal"))
        for extra in ({"actor": ["musician"]}, {"actor": {}}, {"action": []}, {"action": {"a": 1}},
                      {"action": "escalate", "reason": {}}, {"action": "escalate", "reason": ["x"]},
                      {"action": "correct", "field": [], "proposed_value": "pop"},
                      {"action": "correct", "field": "record_type", "proposed_value": ["версия"]},
                      {"action": "correct", "field": "track_genre", "proposed_value": {"g": 1}},
                      {"action": "correct", "field": "track_genre", "proposed_value": "pop", "scope": []},
                      {"action": "correct", "field": "record_type", "proposed_value": "версия",
                       "version_of_row": "2"}):
            payload = {"request_id": body["request_id"], "row_id": 1, "actor": "musician", "action": "select",
                       **extra}
            status, resp, event = self.ranker.feedback(payload)
            self.assertEqual(status, 400, extra)
            self.assertIsNone(event)

    def test_memory_forgets_old_requests(self):
        r = Ranker(dict(self.cfg, request_memory=2))
        first = r.rank({"features_source": "in_dataset", "tracks": tracks(HITL["kato"])})[1]
        for _ in range(2):
            r.rank({"features_source": "in_dataset", "tracks": tracks(HITL["kato"])})
        status = r.feedback({"request_id": first["request_id"], "row_id": 1, "actor": "musician",
                             "action": "select"})[0]
        self.assertEqual(status, 404)

    def test_snapshot_has_no_artist(self):
        body = self.rank(tracks(HITL["dababy"], "хип-хоп"))
        _, _, event = self.fb(body, 1, "correct", field="track_genre", proposed_value="hip-hop")
        self.assertNotIn("DaBaby", json.dumps(event, ensure_ascii=False))
        self.assertNotIn("artists", event["track"])


class TestReview(Base):
    def run_review(self, *argv):
        return review.run(list(argv), cfg=self.cfg, out=io.StringIO())

    def events(self):
        return read_jsonl(self.cfg["events_file"])

    def record(self, result):
        status, resp, event = result
        self.assertEqual(status, 200, resp)
        review.append_jsonl(self.cfg["events_file"], event)
        return event

    def test_accept_alias_builds_new_lexicon_version_only(self):
        body = self.rank(tracks(HITL["dababy"], "хип-хоп"))
        ev = self.record(self.fb(body, 1, "correct", field="track_genre", proposed_value="hip-hop"))
        d = self.run_review("decide", ev["event_id"], "accept", "--role", "data_engineer", "--reason",
                            "то же название жанра по-русски")
        self.assertEqual((d["goes_to"], d["change"]), ("lexicon", {"alias": "хип-хоп", "genre": "hip-hop"}))
        active = os.path.join(HERE, "knowledge", "genre_lexicon_1.0.json")
        before = sha(active)
        out = os.path.join(self.tmp, "lex_1.1.json")
        lex = self.run_review("build-lexicon", "--out", out)
        self.assertEqual(sha(active), before)
        self.assertEqual((lex["version"], lex["aliases"]["хип-хоп"]), ("1.1", "hip-hop"))
        self.assertEqual(lex["changes"][0]["event_id"], ev["event_id"])
        r11 = Ranker(dict(self.cfg, lexicon_file=out))
        self.assertEqual(r11.resolve_genre("Хип-Хоп")[:2], ("hip-hop", "lexicon"))
        with self.assertRaises(review.ReviewError):
            self.run_review("build-lexicon", "--out", out)

    def test_declined_alias_does_not_go_anywhere(self):
        body = self.rank(tracks(HITL["drake"], "rap"))
        ev = self.record(self.fb(body, 1, "correct", field="track_genre", proposed_value="hip-hop"))
        d = self.run_review("decide", ev["event_id"], "decline", "--role", "data_engineer", "--reason",
                            "рэп — манера исполнения, не жанр")
        self.assertIsNone(d["goes_to"])
        with self.assertRaises(review.ReviewError):
            self.run_review("build-lexicon", "--out", os.path.join(self.tmp, "x.json"))

    def test_record_type_goes_to_rule_queue_not_rule(self):
        rows = tracks(HITL["kato"])
        lofi = 1 + [r["track_name"] for r in rows].index("Pokémon Theme Lofi")
        body = self.rank(rows)
        ev = self.record(self.fb(body, lofi, "correct", field="record_type", proposed_value="версия"))
        d = self.run_review("decide", ev["event_id"], "accept", "--role", "data_engineer", "--reason",
                            "Lofi-переработка темы, по инструкции версия")
        self.assertEqual(d["goes_to"], "rule")
        q = self.run_review("queue")
        self.assertEqual(len(q["rule"]), 1)
        again = self.rank(rows)
        self.assertEqual(self.card(again, lofi)["record_type"], "песня")  # правило не поменялось само

    def test_recognized_genre_and_escalation_go_to_queue(self):
        body = self.rank(tracks(EXTRA["kipelov"], "Heavy Metal"))
        genre = self.record(self.fb(body, 1, "correct", field="track_genre", proposed_value="metal"))
        esc = self.record(self.fb(body, 2, "escalate", reason="features_doubt"))
        d1 = self.run_review("decide", genre["event_id"], "accept", "--role", "data_engineer", "--reason",
                             "по альбому и звучанию это скорее metal")
        d2 = self.run_review("decide", esc["event_id"], "accept", "--role", "data_engineer", "--reason",
                             "признаки надо перепроверить в Spotify")
        self.assertEqual((d1["goes_to"], d1["change"]["from"], d1["change"]["to"]), ("data", "heavy-metal", "metal"))
        self.assertEqual(d2["goes_to"], "check")
        q = self.run_review("queue")
        self.assertEqual((len(q["data"]), len(q["check"]), len(q["rule"])), (1, 1, 0))

    def test_garbage_alias_cannot_be_accepted(self):
        body = self.rank(tracks(HITL["kato"], "123"))
        ev = self.record(self.fb(body, 1, "correct", field="track_genre", proposed_value="anime"))
        with self.assertRaises(review.ReviewError):
            self.run_review("decide", ev["event_id"], "accept", "--role", "data_engineer", "--reason",
                            "пусть будет синонимом")

    def test_only_data_engineer_decides_once_with_reason(self):
        body = self.rank(tracks(EXTRA["white_noise"]))
        ev = self.record(self.fb(body, 1, "escalate", reason="record_type_doubt"))
        sel = self.record(self.fb(self.rank(tracks(HITL["kato"])), 1, "select"))
        with self.assertRaises(review.ReviewError) as e:
            self.run_review("decide", ev["event_id"], "accept", "--role", "musician", "--reason", "сам себе принял")
        self.assertEqual(e.exception.code, 3)
        with self.assertRaises(review.ReviewError):
            self.run_review("decide", ev["event_id"], "accept", "--role", "data_engineer", "--reason", "ок")
        with self.assertRaises(review.ReviewError):
            self.run_review("decide", sel["event_id"], "accept", "--role", "data_engineer", "--reason",
                            "выбор не требует решения")
        self.run_review("decide", ev["event_id"], "decline", "--role", "data_engineer", "--reason",
                        "правило сработало верно, это шум")
        with self.assertRaises(review.ReviewError):
            self.run_review("decide", ev["event_id"], "accept", "--role", "data_engineer", "--reason",
                            "передумал через минуту")


class TestServer(Base):
    def setUp(self):
        super().setUp()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.ranker))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        super().tearDown()

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_http_flow_writes_events_and_keeps_files(self):
        watched = [os.path.join(HERE, p) for p in ("model/model.json", "model/genre_rates.json",
                                                   "knowledge/genre_lexicon_1.0.json")]
        before = [sha(p) for p in watched]
        status, k = self.call("GET", "/knowledge")
        self.assertEqual((status, len(k["genres"])), (200, 113))
        status, body = self.call("POST", "/rank", {"features_source": "in_dataset",
                                                   "tracks": tracks(HITL["drake"], "rap")})
        self.assertEqual(status, 200)
        status, resp = self.call("POST", "/feedback", {"request_id": body["request_id"], "row_id": 1,
                                                       "actor": "musician", "action": "correct",
                                                       "field": "track_genre", "proposed_value": "hip-hop"})
        self.assertEqual((status, resp["status"]), (200, "pending_review"))
        status, resp = self.call("POST", "/feedback", {"request_id": body["request_id"], "row_id": 1,
                                                       "actor": "data_engineer", "action": "select"})
        self.assertEqual(status, 403)
        self.assertEqual(self.call("POST", "/knowledge", {})[0], 405)
        events = read_jsonl(self.cfg["events_file"])
        self.assertEqual([e["action"] for e in events], ["correct"])  # отказы в журнал событий не пишутся
        event_id = events[0]["event_id"]
        status, st = self.call("GET", f"/events/{event_id}")
        self.assertEqual((status, st["status"], st["decision"]), (200, "pending_review", None))
        self.assertNotIn("track", st)
        review.run(["decide", event_id, "decline", "--role", "data_engineer", "--reason", "рэп — не жанр модели"],
                   cfg=self.cfg, out=io.StringIO())
        status, st = self.call("GET", f"/events/{event_id}")
        self.assertEqual((status, st["status"], st["decision"]["reason"]), (200, "declined", "рэп — не жанр модели"))
        self.assertEqual(self.call("GET", "/events/ffff")[0], 404)
        self.assertEqual(self.call("GET", "/events/")[0], 400)
        self.assertEqual(self.call("GET", "/events/not-hex")[0], 400)
        status, resp = self.call("POST", "/feedback", {"request_id": body["request_id"], "row_id": 1,
                                                       "actor": ["musician"], "action": []})
        self.assertEqual(status, 400)
        self.assertEqual([sha(p) for p in watched], before)


if __name__ == "__main__":
    unittest.main()
