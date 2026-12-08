"""Проверки эксперимента.  Запуск из папки задания:  python -m unittest discover -s tests -v
Toy — на маленьких придуманных данных; OnValidation — на настоящих данных, только baseline;
Reproducibility — два полных запуска эксперимента (около полутора минут)."""
import filecmp
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiment as e  # noqa: E402

b, m = e.b, e.m


def toy_frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in b.SETTINGS["audio_features"]})
    df["track_genre"] = np.array(["rock", "jazz", "pop"])[np.arange(n) % 3]
    return df


class Toy(unittest.TestCase):
    def test_interaction_is_scaled_feature_inside_its_genre(self):
        df = toy_frame()
        t = e.GenreInteractions(["energy", "tempo"], "track_genre").fit(df)
        x = t.transform(df).toarray()
        names = list(t.get_feature_names_out())
        z = (df["energy"] - df["energy"].mean()) / df["energy"].std(ddof=0)
        col = x[:, names.index("energy × rock")]
        rock = (df["track_genre"] == "rock").to_numpy()
        np.testing.assert_allclose(col[rock], z[rock])
        self.assertTrue((col[~rock] == 0).all())
        self.assertEqual(x.shape[1], 2 * 3)

    def test_unknown_genre_gives_zeros(self):
        df = toy_frame()
        t = e.GenreInteractions(["energy"], "track_genre").fit(df)
        new = df.head(2).assign(track_genre="жанр, которого нет в train")
        self.assertEqual(t.transform(new).nnz, 0)

    def test_only_interactions_are_added(self):
        df = toy_frame()
        pb = e.baseline_pipeline()[0].fit(df)
        pc = e.candidate_pipeline()[0].fit(df)
        xb, xc = pb.transform(df), pc.transform(df)
        xb = xb.toarray() if hasattr(xb, "toarray") else xb
        xc = xc.toarray() if hasattr(xc, "toarray") else xc
        n_base = len(b.SETTINGS["audio_features"]) + 3
        self.assertEqual(xb.shape[1], n_base)
        self.assertEqual(xc.shape[1], n_base + len(e.SETTINGS["interaction_features"]) * 3)
        np.testing.assert_array_equal(xc[:, :n_base], xb)

    def test_cross_artist_pairs_by_hand(self):
        # rock: A 50, A 30, B 10 -> пары разных исполнителей: A50–B10 (угадана), A30–B10 (нет); A50–A30 не считается
        # jazz: C 40, D 35 -> разница 5 < 10, пары нет
        df = pd.DataFrame({"track_genre": ["rock"] * 3 + ["jazz"] * 2, "primary_artist": ["A", "A", "B", "C", "D"],
                           "popularity": [50, 30, 10, 40, 35]})
        self.assertEqual(e.cross_artist_same_genre(df, [0.9, 0.1, 0.5, 0.3, 0.7]), (0.5, 2))

    def overall(self, gain=0.04, lo=0.01, pti_all=0.56, auc=0.79, prec=0.52):
        return pd.DataFrame([
            {"показатель": "ПТИ на парах одного жанра", e.CAND: 0.536 + gain, "разница": gain, "нижняя 2.5 %": lo},
            {"показатель": "ПТИ на всех парах", e.CAND: pti_all},
            {"показатель": "ROC-AUC", e.CAND: auc},
            {"показатель": "precision", e.CAND: prec}])

    def test_decision_rule(self):
        ok = {"сошлась": True}
        self.assertEqual(e.verdict(self.overall(), ok)[2], "включить")
        self.assertEqual(e.verdict(self.overall(gain=0.03), ok)[2], "включить")  # граница: «не меньше 0,03»
        self.assertEqual(e.verdict(self.overall(gain=0.029), ok)[2], "не включать")
        self.assertEqual(e.verdict(self.overall(lo=0.0), ok)[2], "не включать")
        self.assertEqual(e.verdict(self.overall(auc=0.781), ok)[2], "не включать")
        self.assertEqual(e.verdict(self.overall(prec=0.517), ok)[2], "не включать")
        self.assertEqual(e.verdict(self.overall(pti_all=0.54), ok)[2], "не включать")
        self.assertEqual(e.verdict(self.overall(), {"сошлась": False})[2], "проверить дополнительно")


class OnValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.valid = b.load_data()
        cls.pipe, cls.info = e.fit(e.baseline_pipeline(), cls.train)
        cls.s = e.scores_of(cls.pipe, cls.valid)

    def test_test_split_is_not_used(self):
        self.assertEqual(set(self.train["split"]), {"train"})
        self.assertEqual(set(self.valid["split"]), {"validation"})

    def test_baseline_reproduces_task7(self):
        prev = pd.read_csv(os.path.join(e.HERE, "..", "zadanie-7-baseline", "results", "validation_predictions.csv"))
        self.assertTrue((prev["track_id"].to_numpy() == self.valid["track_id"].to_numpy()).all())
        self.assertEqual(float(np.abs(np.round(self.s, 4) - prev["score"].to_numpy()).max()), 0.0)
        thr = b.train_threshold(e.scores_of(self.pipe, self.train), self.train["hit"].mean())
        self.assertAlmostEqual(thr, 0.3915, places=4)

    def test_pair_list_matches_metric(self):
        pairs = e.same_genre_pairs(self.valid, self.s, self.s)
        res = m.summarize(m.pairwise_by_artist(self.valid, self.s, pair_filter="same_genre"))
        self.assertEqual(len(pairs), res["пар"])
        self.assertAlmostEqual(pairs["baseline угадал"].sum() / len(pairs), res["ПТИ по парам"], places=10)


class Reproducibility(unittest.TestCase):
    def test_two_runs_give_identical_files(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            e.run(d1)
            e.run(d2)
            names = sorted(os.listdir(d1))
            _, mismatch, errors = filecmp.cmpfiles(d1, d2, names, shallow=False)
            self.assertEqual((mismatch, errors), ([], []))


if __name__ == "__main__":
    unittest.main()
