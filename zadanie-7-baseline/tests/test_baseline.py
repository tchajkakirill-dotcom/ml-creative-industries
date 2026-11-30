"""Проверки baseline.  Запуск из папки задания:  python -m unittest discover -s tests -v
Нужен набор 1.1 из задания 6 (при отсутствии baseline.py создаст его сам)."""
import filecmp
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import baseline as b  # noqa: E402


class Baseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.valid = b.load_data()

    def test_test_split_is_not_loaded(self):
        self.assertEqual(set(self.train["split"]), {"train"})
        self.assertEqual(set(self.valid["split"]), {"validation"})

    def test_no_primary_artist_overlap(self):
        self.assertEqual(set(self.train["primary_artist"]) & set(self.valid["primary_artist"]), set())

    def test_threshold_matches_train_prevalence(self):
        scores = b.classification_scores(self.train, self.valid)
        prevalence = self.train["hit"].mean()
        for name in (b.C2, b.C3):
            s_train = scores[name][0]
            share = (s_train >= b.train_threshold(s_train, prevalence)).mean()
            self.assertAlmostEqual(share, prevalence, places=3, msg=name)

    def test_constant_model_predicts_no_hits(self):
        self.assertTrue(np.isinf(b.train_threshold(np.zeros(10), 0.2)))

    def test_unknown_genre_gets_overall_rate(self):
        # аналог «неизвестного слова»: жанр, которого не было в train, получает общую долю хитов train
        unknown = self.valid.head(3).assign(track_genre="жанр, которого нет в train")
        scores, _ = b.genre_rate(self.train, "hit", unknown)
        self.assertTrue(np.allclose(scores, self.train["hit"].mean()))
        probs = b.classification_scores(self.train, unknown)[b.C3][1]
        self.assertTrue(np.all((probs > 0) & (probs < 1)))

    def test_no_forbidden_features(self):
        forbidden = {"popularity", "hit", "n_genres", "record_type", "artists", "primary_artist", "track_name",
                     "album_name", "split", "track_id", "Unnamed: 0"}
        used = set(b.SETTINGS["audio_features"]) | {b.SETTINGS["genre_feature"]}
        self.assertEqual(used & forbidden, set())

    def test_repeat_run_gives_identical_files(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            b.run(d1)
            b.run(d2)
            names = sorted(os.listdir(d1))
            self.assertIn("metrics.csv", names)
            match, mismatch, errors = filecmp.cmpfiles(d1, d2, names, shallow=False)
            self.assertEqual(mismatch + errors, [])


if __name__ == "__main__":
    unittest.main()
