"""Тесты модуля. Запуск из папки задания:  python -m unittest discover -s tests -v

Основная часть работает на чистом Python. Три теста сверяют модуль с прошлыми заданиями:
- test_scores_match_task7_predictions — нужен файл прогнозов задания 7 (лежит в репозитории);
- test_rules_match_originals — нужны исходный файл набора (задание 6) и pandas;
- test_export_is_reproducible — нужны набор 1.1, pandas и scikit-learn.
Если чего-то нет, тест пропускается с пояснением, а не падает.
"""
import copy
import csv
import http.client
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from ranker import core, rules  # noqa: E402
from ranker.core import Ranker, load_config, resolve  # noqa: E402
from ranker.server import make_handler  # noqa: E402

REPO = os.path.dirname(HERE)
DATA_DIR = os.path.join(REPO, "zadanie-6-annotation", "data")
HAS_DATA = os.path.exists(os.path.join(DATA_DIR, "spotify_tracks_v1.1.csv"))
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
TASK7_PREDICTIONS = os.path.join(REPO, "zadanie-7-baseline", "results", "validation_predictions.csv")


def example_rows():
    with open(os.path.join(HERE, "examples", "tracks_example.csv"), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cfg = dict(load_config(), log_file=os.path.join(self.tmp, "log.jsonl"),
                        feedback_file=os.path.join(self.tmp, "fb.jsonl"))
        self.ranker = Ranker(self.cfg)
        self.rows = example_rows()
        self.one = self.rows[1]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def rank(self, tracks, source="in_dataset", ranker=None):
        return (ranker or self.ranker).rank({"features_source": source, "tracks": tracks}, request_id="test")

    def broken_copy(self, break_model=True, break_rates=False):
        d = os.path.join(self.tmp, "model")
        os.makedirs(d, exist_ok=True)
        shutil.copy(resolve(self.cfg["model_file"]), os.path.join(d, "model.json"))
        shutil.copy(resolve(self.cfg["fallback_file"]), os.path.join(d, "genre_rates.json"))
        if break_model:
            with open(os.path.join(d, "model.json"), encoding="utf-8") as f:
                m = json.load(f)
            m["weights"]["intercept"] += 1.0
            with open(os.path.join(d, "model.json"), "w", encoding="utf-8") as f:
                json.dump(m, f)
        if break_rates:
            with open(os.path.join(d, "genre_rates.json"), "w", encoding="utf-8") as f:
                f.write("не json")
        return dict(self.cfg, model_file=os.path.join(d, "model.json"),
                    fallback_file=os.path.join(d, "genre_rates.json"))


class TestModelFile(Base):
    def test_model_loads_and_hash_matches(self):
        self.assertIsNotNone(self.ranker.model, self.ranker.model_error)
        self.assertEqual(self.ranker.health()["status"], "ready")
        self.assertEqual(len(self.ranker.model["weights"]["genres"]), 113)

    @unittest.skipUnless(os.path.exists(TASK7_PREDICTIONS), "нет файла прогнозов задания 7 (нужен весь репозиторий)")
    def test_scores_match_task7_predictions(self):
        """Оценки модуля = оценки C3 из задания 7 (там они записаны с 4 знаками)."""
        with open(TASK7_PREDICTIONS, encoding="utf-8", newline="") as f:
            task7 = {r["track_id"]: float(r["score"]) for r in csv.DictReader(f)}
        status, body = self.rank(self.rows)
        self.assertEqual(status, 200)
        by_row = {r["row_id"]: r["score"] for r in body["results"]}
        for i, row in enumerate(self.rows, start=1):
            self.assertAlmostEqual(round(by_row[i], 4), task7[row["track_id"]], places=9, msg=row["track_name"])

    def test_export_check_file(self):
        with open(os.path.join(HERE, "results", "export_check.json"), encoding="utf-8") as f:
            chk = json.load(f)
        self.assertLessEqual(chk["max_abs_diff_vs_sklearn"], 1e-9)
        self.assertEqual(chk["max_abs_diff_vs_task7_rounded_4"], 0.0)
        self.assertEqual(chk["train_tracks"], 61015)  # только train набора 1.1, без validation и test
        self.assertAlmostEqual(self.ranker.model["threshold"], 0.3915, places=4)

    @unittest.skipUnless(HAS_DATA and HAS_PANDAS and HAS_SKLEARN, "нужны набор 1.1, pandas и scikit-learn")
    def test_export_is_reproducible(self):
        """Повторная выгрузка с нуля даёт те же веса и ту же таблицу резерва, что лежат в model/."""
        sys.path.insert(0, HERE)
        import export_model
        out = os.path.join(self.tmp, "export")
        export_model.run(model_dir=out, results_dir=out)
        for name, key in (("model.json", "weights_sha256"), ("genre_rates.json", "sha256")):
            with open(os.path.join(out, name), encoding="utf-8") as f:
                new = json.load(f)
            with open(os.path.join(HERE, "model", name), encoding="utf-8") as f:
                old = json.load(f)
            self.assertEqual(new[key], old[key], name)


class TestRulesCopy(unittest.TestCase):
    @unittest.skipUnless(HAS_DATA and HAS_PANDAS, "нужен исходный файл набора и pandas")
    def test_rules_match_originals(self):
        """Копия правила 1.2 и song_key в ranker/rules.py отвечает так же, как оригиналы из заданий 6 и 8."""
        import pandas as pd
        sys.path.insert(0, os.path.join(REPO, "zadanie-6-annotation"))
        sys.path.insert(0, os.path.join(REPO, "zadanie-8-metrics"))
        import metrics
        import record_type as original
        raw = pd.read_csv(os.path.join(DATA_DIR, "dataset.csv"))
        raw = raw.dropna(subset=["track_name", "artists", "album_name"])
        mismatch = 0
        for r in raw[["track_name", "album_name", "artists", "track_genre", "speechiness"]].itertuples(index=False):
            if rules.record_type(*r) != original.record_type_v1_2(*r):
                mismatch += 1
        self.assertEqual(mismatch, 0)
        names = raw["track_name"].tolist()
        self.assertEqual([rules.song_key(t) for t in names], [metrics.song_key(t) for t in names])


class TestRequestContract(Base):
    def assertError(self, payload, code, http_status=400):
        status, body = self.ranker.rank(payload)
        self.assertEqual((status, body.get("error")), (http_status, code))
        self.assertEqual(body["status"], "invalid_request")

    def test_request_errors(self):
        self.assertError([self.one], "object_required")
        self.assertError("строка", "object_required")
        self.assertError({"tracks": [self.one]}, "features_source_required")
        self.assertError({"features_source": "интернет", "tracks": [self.one]}, "features_source_invalid")
        self.assertError({"features_source": "in_dataset"}, "tracks_required")
        self.assertError({"features_source": "in_dataset", "tracks": self.one}, "tracks_must_be_list")
        self.assertError({"features_source": "in_dataset", "tracks": []}, "empty_tracks")
        self.assertError({"features_source": "in_dataset", "tracks": [self.one] * 501}, "too_many_tracks")

    def test_source_must_be_string(self):
        for source in (["in_dataset"], {"a": 1}, 1, True):
            self.assertError({"features_source": source, "tracks": [self.one]}, "features_source_invalid")

    def test_huge_numbers_do_not_crash(self):
        for value in (10 ** 400, -(10 ** 400), "1e999"):
            status, body = self.rank([dict(self.one, tempo=value)])
            self.assertEqual((status, body["status"]), (200, "rejected"), repr(value)[:20])
            self.assertEqual(body["rejected"][0]["errors"][0]["code"], "must_be_number")

    def test_out_of_range_message_shows_exact_bound(self):
        top = self.ranker.ranges["tempo"]["max"]
        body = self.rank([dict(self.one, tempo=str(top + 0.0001))])[1]
        msg = body["rejected"][0]["errors"][0]["message"]
        self.assertIn(repr(top + 0.0001), msg)
        self.assertIn(f"{top}]", msg)

    def test_500_tracks_is_allowed(self):
        status, body = self.rank([self.one] * 500)
        self.assertEqual(status, 200)
        self.assertEqual(body["counts"], {"received": 500, "accepted": 1, "rejected": 499})  # остальные — дубли

    def test_response_fields(self):
        status, body = self.rank(self.rows)
        self.assertEqual(status, 200)
        for k in ("request_id", "status", "mode", "config_version", "model", "counts", "results", "rejected",
                  "warnings", "notice", "human_decision_required"):
            self.assertIn(k, body)
        self.assertTrue(body["human_decision_required"])
        for r in body["results"]:
            for k in ("row_id", "track_name", "artists", "track_genre", "record_type", "genre_known", "score",
                      "potential_hit", "rank_in_genre", "version_of_row", "genre_hit_rate", "notes"):
                self.assertIn(k, r)
            self.assertTrue(0 < r["score"] < 1)
            self.assertEqual(r["potential_hit"], r["score"] >= self.ranker.model["threshold"])

    def test_number_formats_give_same_score(self):
        base = self.rank([self.one])[1]["results"][0]["score"]
        comma = {k: v.replace(".", ",") if k in ("danceability", "energy", "loudness", "tempo") else v
                 for k, v in self.one.items()}
        numbers = dict(self.one, danceability=float(self.one["danceability"]), key=int(self.one["key"]),
                       explicit=True)
        spaces = dict(self.one, tempo=f"  {self.one['tempo']} ", track_genre=" HARDCORE ")
        for variant in (comma, numbers, spaces):
            status, body = self.rank([variant])
            self.assertEqual(status, 200)
            self.assertEqual(body["results"][0]["score"], base)

    def test_bad_numbers_rejected(self):
        for value in ("NaN", "inf", "1_000", "1.2.3", "", True, [1], {"x": 1}, None):
            status, body = self.rank([dict(self.one, tempo=value)])
            self.assertEqual((status, body["status"]), (200, "rejected"), repr(value))
            codes = {e["code"] for e in body["rejected"][0]["errors"]}
            self.assertTrue(codes & {"must_be_number", "missing_field"}, repr(value))

    def test_range_and_integer_limits(self):
        r = self.ranker.ranges
        ok = dict(self.one, loudness=str(r["loudness"]["max"]), tempo=str(r["tempo"]["min"]))
        self.assertEqual(self.rank([ok])[1]["status"], "ok")  # границы train включены
        for field, value, code in (("loudness", "3.2", "out_of_range"), ("key", "12", "out_of_range"),
                                   ("mode", "0.5", "must_be_integer"), ("time_signature", "0", "out_of_range")):
            body = self.rank([dict(self.one, **{field: value})])[1]
            self.assertEqual(body["rejected"][0]["errors"][0]["code"], code, field)

    def test_text_limits(self):
        n = self.cfg["max_text_chars"]
        self.assertEqual(self.rank([dict(self.one, track_name="a" * n)])[1]["status"], "ok")
        body = self.rank([dict(self.one, track_name="a" * (n + 1))])[1]
        self.assertEqual(body["rejected"][0]["errors"][0]["code"], "text_too_long")
        body = self.rank([dict(self.one, artists="   ")])[1]
        self.assertEqual(body["rejected"][0]["errors"][0]["code"], "empty_text")
        no_album = dict(self.one)
        no_album.pop("album_name")
        self.assertEqual(self.rank([no_album])[1]["status"], "ok")  # альбом необязателен

    def test_not_music_rejected(self):
        noise = dict(self.one, artists="Rain Sounds", track_genre="sleep")
        status, body = self.rank([noise, self.rows[3]])
        self.assertEqual(body["status"], "partial")
        self.assertEqual(body["rejected"][0]["reason"], "not_music")


class TestRanking(Base):
    def test_order_versions_and_single_genre(self):
        body = self.rank(self.rows)[1]
        res = body["results"]
        hard = [r for r in res if r["track_genre"] == "hardcore" and r["rank_in_genre"] is not None]
        self.assertEqual([r["rank_in_genre"] for r in hard], list(range(1, len(hard) + 1)))
        self.assertEqual([r["score"] for r in hard], sorted((r["score"] for r in hard), reverse=True))
        remix = next(r for r in res if r["track_name"] == "Boyz-N-The-Hood - Remix")
        song = next(r for r in res if r["track_name"] == "Boyz-N-The-Hood")
        self.assertIsNone(remix["rank_in_genre"])
        self.assertEqual(remix["version_of_row"], song["row_id"])
        self.assertEqual(res.index(remix), res.index(song) + 1)  # ремикс сразу за своей песней
        funk = next(r for r in res if r["track_genre"] == "funk")
        self.assertIsNone(funk["rank_in_genre"])  # в жанре один трек

    def test_version_without_original_is_ranked(self):
        remix = next(r for r in self.rows if r["track_name"] == "Boyz-N-The-Hood - Remix")
        body = self.rank([remix, self.rows[1]])[1]
        self.assertEqual(sorted(r["rank_in_genre"] for r in body["results"]), [1, 2])

    def test_equal_scores_keep_input_order(self):
        twin = dict(self.one, track_name="Другое название")
        body = self.rank([twin, self.one])[1]
        self.assertEqual(body["results"][0]["score"], body["results"][1]["score"])
        self.assertEqual([r["row_id"] for r in body["results"]], [1, 2])

    def test_unknown_genre(self):
        body = self.rank([dict(self.one, track_genre="phonk")])[1]
        r = body["results"][0]
        self.assertFalse(r["genre_known"])
        self.assertIsNone(r["potential_hit"])
        self.assertIn("unknown_genre", [w["code"] for w in body["warnings"]])
        self.assertAlmostEqual(r["genre_hit_rate"], round(self.ranker.fallback["overall"], 4))

    def test_features_source_warning(self):
        for source, warned in (("in_dataset", False), ("spotify_table", False), ("other_tool", True),
                               ("unknown", True)):
            body = self.rank([self.one], source=source)[1]
            self.assertEqual("features_scale_unknown" in [w["code"] for w in body["warnings"]], warned, source)

    def test_normal_mode_hides_scores(self):
        ranker = Ranker(dict(self.cfg, mode="normal"))
        body = self.rank(self.rows, ranker=ranker)[1]
        self.assertEqual(body["status"], "ok")
        self.assertEqual([r["row_id"] for r in body["results"]], list(range(1, 8)))
        for r in body["results"]:
            self.assertIsNone(r["score"])
            self.assertIsNone(r["rank_in_genre"])
            self.assertIsNone(r["potential_hit"])
            self.assertIsNotNone(r["genre_hit_rate"])


class TestFallback(Base):
    def test_broken_model_goes_to_fallback(self):
        ranker = Ranker(self.broken_copy())
        self.assertIsNone(ranker.model)
        self.assertEqual(ranker.health()["status"], "fallback")
        status, body = self.rank(self.rows, ranker=ranker)
        self.assertEqual((status, body["status"]), (200, "fallback"))
        self.assertEqual(body["model"]["name"], "C1")
        self.assertTrue(all(r["score"] is None and r["rank_in_genre"] is None for r in body["results"]))
        # проверка ввода работает и без модели
        bad = self.rank([dict(self.one, loudness="9")], ranker=ranker)[1]
        self.assertEqual(bad["rejected"][0]["errors"][0]["code"], "out_of_range")

    def test_error_during_scoring_goes_to_fallback(self):
        ranker = Ranker(self.cfg)
        ranker.model = copy.deepcopy(ranker.model)
        ranker.model["weights"]["scale"][0] = 0.0  # деление на ноль при расчёте
        status, body = self.rank(self.rows, ranker=ranker)
        self.assertEqual(body["status"], "fallback")
        self.assertIn("ZeroDivisionError", body["model"]["reason"])

    def test_everything_broken_is_503(self):
        ranker = Ranker(self.broken_copy(break_rates=True))
        self.assertEqual(ranker.health()["status"], "error")
        status, body = self.rank(self.rows, ranker=ranker)
        self.assertEqual((status, body["error"]), (503, "service_unavailable"))
        # ошибка запроса всё равно 400, а не 503
        self.assertEqual(ranker.rank([1])[0], 400)

    def test_wrong_model_version_rejected(self):
        ranker = Ranker(dict(self.cfg, expected_model_version="2.0"))
        self.assertIsNone(ranker.model)
        self.assertIn("версия", ranker.model_error)

    def test_bad_config(self):
        path = os.path.join(self.tmp, "cfg.json")
        for change in ({"mode": "test"}, {"max_tracks": 0}, {"port": "8765"}):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(dict(self.cfg, **change), f)
            with self.assertRaises(ValueError):
                load_config(path)
        cfg = dict(self.cfg)
        cfg.pop("max_tracks")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        with self.assertRaises(ValueError):
            load_config(path)


class TestServer(Base):
    def setUp(self):
        super().setUp()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.ranker))
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        super().tearDown()

    def call(self, method, path, data=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        out = r.status, json.loads(r.read().decode("utf-8"))
        conn.close()
        return out

    def test_http_codes(self):
        ok = json.dumps({"features_source": "in_dataset", "tracks": self.rows}, ensure_ascii=False).encode()
        self.assertEqual(self.call("POST", "/rank", ok)[0], 200)
        self.assertEqual(self.call("POST", "/rank", b"{oops")[1]["error"], "invalid_json")
        self.assertEqual(self.call("POST", "/rank", "{}".encode("utf-16"))[1]["error"], "invalid_json")
        big = b"x" * (self.cfg["max_body_bytes"] + 1)
        status, body = self.call("POST", "/rank", big)
        self.assertEqual((status, body["error"]), (413, "body_too_large"))
        self.assertEqual(self.call("POST", "/other", ok)[0], 404)
        self.assertEqual(self.call("GET", "/rank")[0], 405)
        self.assertEqual(self.call("GET", "/health"), (200, self.ranker.health()))

    def test_hostile_inputs_get_json_errors(self):
        for data in (b"[" * 200_000 + b"]" * 200_000,
                     b'{"features_source": "in_dataset", "tracks": [{"tempo": ' + b"9" * 5000 + b"}]}", b""):
            status, body = self.call("POST", "/rank", data)
            self.assertEqual((status, body["error"]), (400, "invalid_json"), data[:20])
        body = json.dumps({"features_source": ["in_dataset"], "tracks": [self.one]}).encode()
        self.assertEqual(self.call("POST", "/rank", body)[1]["error"], "features_source_invalid")

    def test_methods_and_query(self):
        self.assertEqual(self.call("PUT", "/rank", b"{}")[0], 405)
        self.assertEqual(self.call("POST", "/health", b"{}")[0], 405)
        self.assertEqual(self.call("OPTIONS", "/rank")[0], 405)
        body = json.dumps({"features_source": "in_dataset", "tracks": [self.one]}).encode()
        self.assertEqual(self.call("POST", "/rank?debug=1", body)[1]["status"], "ok")

    def test_unexpected_error_is_500_json(self):
        def boom(payload, request_id=None):
            raise RuntimeError("проверка")
        self.ranker.rank = boom
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            status, body = self.call("POST", "/rank", b"{}")
        self.assertEqual((status, body["error"]), (500, "internal_error"))

    def test_log_has_no_names(self):
        tracks = self.rows + [dict(self.one, tempo="abc")]
        self.call("POST", "/rank", json.dumps({"features_source": "other_tool", "tracks": tracks}).encode())
        self.call("POST", "/rank", b"[1, 2]")
        with open(self.cfg["log_file"], encoding="utf-8") as f:
            text = f.read()
        lines = [json.loads(x) for x in text.splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["features_source"], "other_tool")
        self.assertEqual(lines[0]["rejected_reasons"], {"must_be_number": 1})
        self.assertEqual(lines[0]["counts"], {"received": 8, "accepted": 7, "rejected": 1})
        self.assertEqual(lines[1]["error"], "object_required")
        for r in self.rows:
            self.assertNotIn(r["track_name"], text)
            self.assertNotIn(r["artists"], text)

    def test_feedback(self):
        status, body = self.call("POST", "/feedback", json.dumps(
            {"request_id": "abc123", "row_id": 2, "chosen": True, "actual_popularity": 57}).encode())
        self.assertEqual((status, body["status"]), (200, "saved"))
        for bad in ({"request_id": "abc", "row_id": 0, "chosen": True}, {"request_id": "abc", "row_id": 1},
                    {"request_id": "ЯЯЯ", "row_id": 1, "chosen": False},
                    {"request_id": "abc", "row_id": 1, "chosen": True, "actual_popularity": 101}):
            self.assertEqual(self.call("POST", "/feedback", json.dumps(bad).encode())[1]["error"], "invalid_field")
        with open(self.cfg["feedback_file"], encoding="utf-8") as f:
            self.assertEqual(len(f.readlines()), 1)


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        p = subprocess.run([sys.executable, "-m", "ranker.cli", *args, "--no-log"], cwd=HERE,
                           capture_output=True, timeout=120)
        return p.returncode, p.stdout.decode("utf-8")

    def test_excel_csv_equals_plain_csv(self):
        code1, out1 = self.run_cli(os.path.join("examples", "tracks_example.csv"), "--source", "in_dataset")
        code2, out2 = self.run_cli(os.path.join("examples", "tracks_example_excel.csv"), "--source", "in_dataset")
        self.assertEqual((code1, code2), (0, 0))
        a, b = json.loads(out1), json.loads(out2)
        self.assertEqual([r["score"] for r in a["results"]], [r["score"] for r in b["results"]])
        self.assertEqual(a["status"], "ok")

    def test_cp1251_csv_and_missing_file(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "cp1251.csv")
            with open(os.path.join(HERE, "examples", "tracks_example_excel.csv"), encoding="utf-8") as f:
                text = f.read()
            with open(path, "w", encoding="cp1251", newline="") as f:
                f.write(text)
            code, out = self.run_cli(path, "--source", "in_dataset")
            _, ref = self.run_cli(os.path.join("examples", "tracks_example.csv"), "--source", "in_dataset")
            self.assertEqual(code, 0)
            self.assertEqual([r["score"] for r in json.loads(out)["results"]],
                             [r["score"] for r in json.loads(ref)["results"]])
            code, out = self.run_cli(os.path.join(tmp, "нет.csv"), "--source", "in_dataset")
            self.assertEqual((code, json.loads(out)["error"]), (1, "file_error"))
            binary = os.path.join(tmp, "bin.csv")
            with open(binary, "wb") as f:
                f.write(bytes([0x98, 0xff, 0x00, 0x81]) * 64)
            code, out = self.run_cli(binary, "--source", "in_dataset")
            self.assertEqual((code, json.loads(out)["error"]), (1, "invalid_csv"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_csv_needs_source(self):
        code, _ = self.run_cli(os.path.join("examples", "tracks_example.csv"))
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
