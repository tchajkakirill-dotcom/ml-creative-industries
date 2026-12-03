"""Проверки анализа на настоящих данных.  Запуск из папки задания:  python -m unittest discover -s tests -v
Двойной запуск анализа занимает около трёх минут."""
import filecmp
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis as a  # noqa: E402
import metrics as m  # noqa: E402

b = a.b


class OnValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.valid = b.load_data()
        cls.scores = b.classification_scores(cls.train, cls.valid)

    def test_test_split_is_not_used(self):
        self.assertEqual(set(self.valid["split"]), {"validation"})
        self.assertEqual(set(a.non_music_records()["split"]) - {"train", "validation"}, set())

    def test_genre_only_model_gives_half_inside_genre(self):
        # C1 даёт всем трекам жанра одну оценку, значит на парах одного жанра ПТИ ровно 0,5
        res = m.pairwise_accuracy(self.valid, self.scores[b.C1][1], pair_filter="same_genre")
        self.assertEqual(res["ПТИ"], 0.5)

    def test_pairs_do_not_depend_on_model(self):
        counts = {m.pairwise_accuracy(self.valid, s[1])["пар"] for s in self.scores.values()}
        self.assertEqual(len(counts), 1)

    def test_same_plus_cross_equals_all(self):
        s = self.scores[b.C3][1]
        n = [m.pairwise_accuracy(self.valid, s, pair_filter=f)["пар"] for f in (None, "same_genre", "cross_genre")]
        self.assertEqual(n[0], n[1] + n[2])

    def test_invalid_input_is_not_checked_by_baseline(self):
        # фиксирует найденную проблему: значение вне шкалы проходит молча (Т4 не выполнено)
        model = a.fit_c3(self.train)
        x = self.valid.head(1)[b.SETTINGS["audio_features"] + [b.SETTINGS["genre_feature"]]].copy()
        x["danceability"] = 5.0
        self.assertTrue(np.isfinite(model.predict_proba(x)).all())


class Repeat(unittest.TestCase):
    def test_repeat_run_gives_identical_files(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a.run(d1)
            a.run(d2)
            names = sorted(os.listdir(d1))
            self.assertIn("main_metric.csv", names)
            match, mismatch, errors = filecmp.cmpfiles(d1, d2, names, shallow=False)
            self.assertEqual(mismatch + errors, [])


if __name__ == "__main__":
    unittest.main()
