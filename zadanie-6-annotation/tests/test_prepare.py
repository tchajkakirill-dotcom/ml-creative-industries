"""Проверки подготовки данных.  Запуск из папки задания:  python -m unittest discover -s tests -v"""
import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import prepare_data as pdm  # noqa: E402
from record_type import record_type  # noqa: E402


def card(name, album="Album", artists="Artist", genre="pop", speech=0.05):
    return {"track_name": name, "album_name": album, "artists": artists, "track_genre": genre, "speechiness": speech}


def synthetic_raw(n=400, seed=0):
    """Небольшой искусственный raw-набор той же структуры, что и исходный файл."""
    rng = np.random.default_rng(seed)
    artists = [f"Artist {i}" for i in range(80)]
    df = pd.DataFrame({
        "Unnamed: 0": range(n),
        "track_id": [f"id{i:04d}" for i in range(n)],
        "artists": rng.choice(artists, n),
        "album_name": "Album",
        "track_name": [f"Song {i}" for i in range(n)],
        "popularity": rng.integers(0, 100, n),
        "duration_ms": rng.integers(60_000, 400_000, n),
        "explicit": rng.choice([True, False], n),
        "danceability": rng.random(n), "energy": rng.random(n), "key": rng.integers(0, 12, n),
        "loudness": rng.normal(-8, 3, n), "mode": rng.integers(0, 2, n), "speechiness": rng.random(n) * 0.3,
        "acousticness": rng.random(n), "instrumentalness": rng.random(n), "liveness": rng.random(n),
        "valence": rng.random(n), "tempo": rng.normal(120, 20, n), "time_signature": 4,
        "track_genre": rng.choice(["pop", "rock", "comedy"], n),
    })
    df.loc[5, "artists"] = None                      # нет обязательного поля
    df.loc[6, "tempo"] = 0                           # технически некорректное значение
    df = pd.concat([df, df.iloc[[10]]])              # полный дубликат
    extra = df.iloc[[20]].assign(track_genre="jazz", **{"Unnamed: 0": n + 1})
    df = pd.concat([df, extra])                      # тот же трек в другом жанре
    df.loc[df["track_id"] == "id0030", ["track_genre", "speechiness"]] = ["comedy", 0.9]  # стендап
    return df.reset_index(drop=True)


class RecordTypeRule(unittest.TestCase):
    """Пограничные примеры из инструкции 1.1 должны решаться так же, как в инструкции."""

    CASES_V1_1 = [
        (card("Hotel California - 2013 Remaster"), "песня"),
        (card("Canzoncina - Extended Version"), "песня"),
        (card("(Love Is Like A) Heat Wave - Single Version"), "песня"),
        (card("Song - Extended Mix"), "песня"),
        (card("Live Your Life - Radio Edit"), "песня"),
        (card("You're Gonna Live Forever in Me"), "песня"),
        (card("Terlalu Manis - Jualan Version"), "песня"),
        (card("Cold Heart - PNAU Remix"), "версия"),
        (card("Strike It - Honey Dijon Re-Edit"), "версия"),
        (card("Forever Young - Paul Says MERRY XMESS Bootleg"), "версия"),
        (card("Song - Club Mix"), "версия"),
        (card("Song - 2011 Remaster - Live"), "версия"),
        (card("Não Mando Em Mim - Ao Vivo"), "версия"),
        (card("Do Jeito Que a Vida Quer", album="Ao Vivo No Olimpo"), "версия"),
        (card("Reminiscent of Days - Orchestra Version"), "версия"),
        (card("new body rhumba (from the film White Noise)", album="new body rhumba (from the film White Noise)",
              genre="electronic"), "песня"),
        (card("Gentle Rain", album="Loopable", artists="Rain Sounds", genre="sleep"), "не музыка"),
        (card("Relax", album="Meeresrauschen zur Entspannung", genre="sleep"), "не музыка"),
        (card("Tennessee", genre="comedy", speech=0.04), "песня"),
        (card("Noodling", genre="comedy", speech=0.566), "не музыка"),
        (card("In Da Club", genre="hip-hop", speech=0.366), "песня"),
        (card("Mustard", genre="comedy", speech=0.95), "не музыка"),
    ]

    def test_border_cases_v1_1(self):
        for row, expected in self.CASES_V1_1:
            with self.subTest(track=row["track_name"]):
                self.assertEqual(record_type(row, "1.1"), expected)

    # Изменения версии 1.2: ошибки, найденные на контроле 1 и в аудите исключений
    CASES_V1_2 = [
        (card("Dan Ryan", album="Sound Signature Sounds", artists="Theo Parrish", genre="detroit-techno"), "песня"),
        (card("The Sound of Rain", album="The Sound of Rain", artists="BigRicePiano", genre="anime"), "песня"),
        (card("Daydream", album="Korsakoff Pres. Pink Noise", artists="Korsakoff", genre="happy"), "песня"),
        (card("Anthem", genre="electronic", speech=0.69), "песня"),
        (card("Brown Noise For Sleep 7", album="Brown Noise For Sleep", genre="sleep"), "не музыка"),
        (card("Forrest Rain", album="Soft Rain Sleep", artists="Rain Sounds", genre="sleep"), "не музыка"),
        (card("Les contes", genre="kids", speech=0.9), "не музыка"),
        (card("Boavista - Innellea's Arp Attachement", album="Boavista Remixes"), "версия"),
        (card("Bounce Ass - Original Mix", album="Dj Great Jersey Club Remix EP, Vol. 2"), "песня"),
        (card("Somebody To Love", album="Queen For Babies", genre="children"), "версия"),
        (card("Bingo Dog Song", album="Nursery Rhymes for Babies, Vol. 1", genre="kids"), "песня"),
        (card("Twinkle", album="Nursery Rhymes for Babies", genre="kids"), "песня"),
        (card("Hush", album="Lullabies for Babies", genre="children"), "песня"),
        (card("Clocks", album="Coldplay For Babies", genre="children"), "версия"),
        (card("Song - Original Soundtrack", album="Song (Ao Vivo)"), "версия"),
        (card("最後の恋人 (セルフカバー) - Remastered 2022"), "версия"),
    ]

    def test_border_cases_v1_2(self):
        for row, expected in self.CASES_V1_1 + self.CASES_V1_2:
            with self.subTest(track=row["track_name"]):
                self.assertEqual(record_type(row, "1.2"), expected)

    def test_version_1_0_is_kept_unchanged(self):
        # Старое правило сохраняется как есть, чтобы результат пилота можно было повторить
        self.assertEqual(record_type(card("Canzoncina - Extended Version"), "1.0"), "версия")
        self.assertEqual(record_type(card("Tennessee", genre="comedy", speech=0.04), "1.0"), "не музыка")


class Preparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = synthetic_raw()
        cls.data, cls.excluded, cls.log, cls.params = pdm.prepare(cls.raw)

    def test_cleaning_steps(self):
        steps = dict(self.log)
        self.assertEqual(steps["нет обязательных полей"], 1)
        self.assertEqual(steps["технически некорректные значения"], 1)
        self.assertEqual(steps["полный дубликат строки"], 1)
        self.assertEqual(steps["повтор track_id в другом жанре (объединён)"], 1)
        self.assertIn("id0030", set(self.excluded["track_id"]))
        self.assertTrue(self.data["track_id"].is_unique)

    def test_groups_do_not_overlap(self):
        for name, pairs in pdm.overlaps(self.data).items():
            for pair, n in pairs.items():
                self.assertEqual(n, 0, f"{name}: {pair}")

    def test_split_does_not_depend_on_excluded_rows(self):
        # Исключение части записей не должно перемещать остальных исполнителей между выборками
        dropped = self.raw[~self.raw["track_id"].isin(["id0100", "id0101", "id0102"])]
        data2, *_ = pdm.prepare(dropped)
        merged = self.data.merge(data2, on="track_id", suffixes=("", "_2"))
        self.assertTrue((merged["split"] == merged["split_2"]).all())

    def test_params_ignore_test(self):
        # Изменение признаков validation и test не меняет параметры предобработки
        changed = self.data.copy()
        mask = changed["split"] != "train"
        changed.loc[mask, pdm.NUMERIC_FEATURES] = changed.loc[mask, pdm.NUMERIC_FEATURES] * 100 + 7
        params2 = pdm.fit_params(changed[changed["split"] == "train"])
        self.assertEqual(json.dumps(self.params, sort_keys=True), json.dumps(params2, sort_keys=True))
        self.assertEqual(self.params["n_rows"], int((self.data["split"] == "train").sum()))

    def test_transform_uses_train_statistics(self):
        train = self.data[self.data["split"] == "train"]
        x = pdm.transform(train, self.params)
        self.assertTrue(np.allclose(x.mean(), 0, atol=1e-9))

    def test_no_proxy_or_target_in_features(self):
        self.assertEqual(set(pdm.FEATURES) & pdm.FORBIDDEN, set())

    def test_deterministic(self):
        data2, _, _, params2 = pdm.prepare(self.raw)
        pd.testing.assert_frame_equal(self.data, data2)
        self.assertEqual(self.params, params2)

    def test_target(self):
        self.assertTrue(((self.data["popularity"] >= pdm.HIT_THRESHOLD) == (self.data["hit"] == 1)).all())


class RealDataVersion(unittest.TestCase):
    """Если подготовка уже запускалась, результат должен совпадать с зафиксированной версией."""

    def test_output_matches_manifest(self):
        manifest_path = os.path.join(pdm.RESULTS, "dataset_version.json")
        if not (os.path.exists(pdm.OUT) and os.path.exists(manifest_path)):
            self.skipTest("сначала выполните python prepare_data.py")
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(pdm.sha256_file(pdm.OUT), manifest["output_sha256"])
        self.assertEqual(manifest["version"], pdm.DATASET_VERSION)


if __name__ == "__main__":
    unittest.main()
