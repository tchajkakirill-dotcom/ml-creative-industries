"""Тесты минимальной системы задания 1.  Запуск из zadanie-1-plan:  python -m unittest discover -s tests"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import popularity
import predict

MODEL, META = popularity.load()


class TestPredict(unittest.TestCase):
    def test_two_features_are_enough(self):
        score = popularity.predict(MODEL, META, {"danceability": 0.7, "energy": 0.8})
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)

    def test_genre_changes_forecast(self):
        a = popularity.predict(MODEL, META, {"danceability": 0.7, "energy": 0.8, "track_genre": "pop"})
        b = popularity.predict(MODEL, META, {"danceability": 0.7, "energy": 0.8, "track_genre": "iranian"})
        self.assertNotAlmostEqual(a, b, places=1)

    def test_missing_required_feature(self):
        with self.assertRaises(ValueError):
            popularity.predict(MODEL, META, {"danceability": 0.7})

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            popularity.predict(MODEL, META, {"danceability": 1.7, "energy": 0.8})

    def test_not_finite_and_bad_explicit(self):
        for bad in ({"tempo": float("inf")}, {"loudness": float("nan")}, {"explicit": 5}, {"loudness": 30}):
            with self.assertRaises(ValueError):
                popularity.predict(MODEL, META, {"danceability": 0.7, "energy": 0.8, **bad})

    def test_unknown_genre(self):
        with self.assertRaises(ValueError):
            popularity.predict(MODEL, META, {"danceability": 0.7, "energy": 0.8, "track_genre": "шансон"})

    def test_model_beats_baseline(self):
        base, full = META["results"][0], META["results"][-1]
        self.assertLess(full["mae"], base["mae"] * 0.9)  # целевой уровень из плана: минимум на 10 %


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = predict.main(list(args))
        return code, buf.getvalue()

    def test_cli_ok(self):
        code, out = self.run_cli("--danceability", "0.7", "--energy", "0.8")
        self.assertEqual(code, 0)
        self.assertIn("Прогноз популярности", out)

    def test_cli_bad_value(self):
        code, out = self.run_cli("--danceability", "2", "--energy", "0.8")
        self.assertEqual(code, 2)
        self.assertIn("Ошибка ввода", out)


if __name__ == "__main__":
    unittest.main()
