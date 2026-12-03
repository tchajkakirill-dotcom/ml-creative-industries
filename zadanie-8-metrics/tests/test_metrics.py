"""Сверка кода метрики с ручным расчётом из manual_calculation.md.
Запуск из папки задания:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import metrics as m  # noqa: E402


def example():
    """Три исполнителя из manual_calculation.md."""
    rows = [
        ("Исполнитель 1", "Song", "rock", 70, 0.8),
        ("Исполнитель 1", "Night", "rock", 55, 0.4),
        ("Исполнитель 1", "Rain", "rock", 52, 0.6),
        ("Исполнитель 1", "Blue", "jazz", 20, 0.4),
        ("Исполнитель 1", "Song - Live", "jazz", 30, 0.1),
        ("Исполнитель 2", "One", "pop", 40, 0.9),
        ("Исполнитель 2", "Two", "pop", 41, 0.2),
        ("Исполнитель 3", "Up", "pop", 60, 0.3),
        ("Исполнитель 3", "Down", "pop", 10, 0.3),
    ]
    df = pd.DataFrame(rows, columns=["primary_artist", "track_name", "track_genre", "popularity", "score"])
    return df, df.pop("score").to_numpy()


class ManualExample(unittest.TestCase):
    def setUp(self):
        self.df, self.score = example()

    def test_song_key(self):
        self.assertEqual(m.song_key("Song - Live"), "song")
        self.assertEqual(m.song_key("Song (Remastered 2011)"), "song")
        self.assertEqual(m.song_key("Song [Remix]"), "song")
        self.assertEqual(m.song_key("Song-Bird"), "song-bird")  # дефис внутри названия — не пометка версии
        self.assertEqual(m.song_key("(Intro)"), "(intro)")       # ключ не бывает пустым

    def test_gap_exactly_10_counts_and_9_does_not(self):
        df = pd.DataFrame({"primary_artist": ["x"] * 3, "track_name": ["a", "b", "c"], "popularity": [50, 40, 41]})
        res = m.pairwise_accuracy(df, np.array([0.9, 0.1, 0.2]))
        self.assertEqual(res["пар"], 1)  # a–b: разница 10 — считается; a–c: 9 и b–c: 1 — нет

    def test_best_first(self):
        df = pd.DataFrame({"primary_artist": ["x"] * 3 + ["y"] * 2, "track_name": list("abcde"),
                           "popularity": [70, 65, 20, 30, 31]})
        # x: лучшие a и b (≥ 61), модель первым ставит b — угадано; y: разница 1, исполнитель не считается
        hit, rand, n = m.best_first(df, np.array([0.1, 0.9, 0.5, 0.3, 0.2]))
        self.assertEqual((hit, n), (1.0, 1))
        self.assertAlmostEqual(rand, 2 / 3)


    def test_artist_1(self):
        per = m.pairwise_by_artist(self.df, self.score).set_index("исполнитель")
        self.assertEqual(per.loc["Исполнитель 1", "пар"], 8)
        self.assertEqual(per.loc["Исполнитель 1", "угадано"], 6.5)
        self.assertAlmostEqual(per.loc["Исполнитель 1", "пти"], 0.8125)

    def test_artist_without_pairs_is_skipped(self):
        per = m.pairwise_by_artist(self.df, self.score)
        self.assertNotIn("Исполнитель 2", set(per["исполнитель"]))

    def test_equal_scores_give_half(self):
        per = m.pairwise_by_artist(self.df, self.score).set_index("исполнитель")
        self.assertEqual(per.loc["Исполнитель 3", "пти"], 0.5)

    def test_total(self):
        res = m.pairwise_accuracy(self.df, self.score)
        self.assertAlmostEqual(res["ПТИ"], 0.65625)
        self.assertAlmostEqual(res["ПТИ по парам"], 7 / 9)
        self.assertEqual(res["исполнителей"], 2)
        self.assertEqual(res["пар"], 9)

    def test_same_and_cross_genre(self):
        one = self.df["primary_artist"] == "Исполнитель 1"
        same = m.pairwise_accuracy(self.df[one], self.score[one.to_numpy()], pair_filter="same_genre")
        cross = m.pairwise_accuracy(self.df[one], self.score[one.to_numpy()], pair_filter="cross_genre")
        self.assertEqual(same["пар"], 3)
        self.assertAlmostEqual(same["ПТИ"], 2 / 3)
        self.assertEqual(cross["пар"], 5)
        self.assertAlmostEqual(cross["ПТИ"], 0.9)


class EdgeCases(unittest.TestCase):
    def setUp(self):
        self.df, _ = example()
        self.pop = self.df["popularity"].to_numpy(dtype=float)

    def test_perfect_order(self):
        self.assertEqual(m.pairwise_accuracy(self.df, self.pop)["ПТИ"], 1.0)

    def test_reverse_order(self):
        self.assertEqual(m.pairwise_accuracy(self.df, -self.pop)["ПТИ"], 0.0)

    def test_constant_score(self):
        self.assertEqual(m.pairwise_accuracy(self.df, np.zeros(len(self.df)))["ПТИ"], 0.5)

    def test_no_pairs_at_all(self):
        df = self.df[self.df["primary_artist"] == "Исполнитель 2"]
        res = m.pairwise_accuracy(df, np.array([0.9, 0.2]))
        self.assertTrue(np.isnan(res["ПТИ"]))
        self.assertEqual(res["исполнителей"], 0)

    def test_bootstrap_is_deterministic_and_contains_mean(self):
        rng = np.random.default_rng(0)
        per = pd.DataFrame({"исполнитель": [f"a{i}" for i in range(200)], "пти": rng.uniform(0, 1, 200)})
        first = m.bootstrap_mean_by_artist(per)
        self.assertEqual(first, m.bootstrap_mean_by_artist(per))
        self.assertLess(first[0], per["пти"].mean())
        self.assertGreater(first[1], per["пти"].mean())
        lo, hi = m.bootstrap_mean_by_artist(per, per)  # разница модели с самой собой
        self.assertEqual((lo, hi), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
