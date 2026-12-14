"""Alpha-демонстратор: сервер модуля из заданий 11–12 плюс то, что нужно для показа одного сценария целиком.

Запуск из папки zadanie-13-alpha:
  python -m alpha.server                          обычный режим, http://127.0.0.1:8765
  python -m alpha.server --port 8766 --simulate-failure
                                                  основной путь (модель C3) отключён, работает резерв
Остановить: Ctrl+C.

Модуль не копируется: код, модель, словарь и правило берутся из ../zadanie-12-knowledge-hitl. Файлы модели и
резерва там те же, что в задании 11 (совпадают по sha256), а ядро — его продолжение из задания 12 со слоем знаний
и обратной связью. Здесь добавлено только:
  * поле outcome в ответе /rank: одно слово, по которому сразу видно, что произошло — порядок посчитан (ranked),
    сравнивать не с чем (no_ranking), подходящих треков нет (no_matches), все строки с ошибками (invalid_input),
    работает резерв (fallback) или порядок скрыт в обычном режиме (hidden). Так пустой список не выглядит как
    обычный ответ;
  * флаг --simulate-failure: модуль запускается так, будто модель не загрузилась. Файлы при этом не трогаются;
  * журналы пишутся в runtime/ этой папки, чтобы показ не смешивался с журналами задания 12.
Как ответ показывается человеку — в view.py, консольный клиент — client.py.
"""
import argparse
import hashlib
import os
import sys
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE = os.path.normpath(os.path.join(HERE, "..", "zadanie-12-knowledge-hitl"))
sys.path.insert(0, MODULE)

from ranker.core import Ranker, load_config, resolve  # noqa: E402
from ranker.server import make_handler  # noqa: E402

SIMULATED = "основной путь отключён флагом --simulate-failure (модель C3 считается недоступной)"

OUTCOMES = {
    "ranked": ("порядок посчитан моделью C3",
               "выберите трек и отправьте выбор через /feedback (action select)"),
    "no_ranking": ("треки проверены и оценены, но сравнить не с чем: в каждом жанре по одному треку или жанр "
                   "не распознан",
                   "добавьте другие треки того же жанра или исправьте жанр (/feedback, action correct)"),
    "no_matches": ("данные в порядке, но ни один трек не подошёл для оценки (например, запись без музыки), "
                   "причины в rejected",
                   "если правило ошиблось, оспорьте его через /feedback (correct или escalate)"),
    "invalid_input": ("ни одна строка не прошла проверку полей, оценивать нечего; ошибки по каждой строке в "
                      "rejected",
                      "исправьте значения в таблице и отправьте /rank заново"),
    "fallback": ("модель недоступна, работает резерв: порядка нет, показана доля хитов жанра по train",
                 "трек всё равно можно выбрать через /feedback; порядок появится, когда модель снова загрузится"),
    "hidden": ("обычный режим: модель не прошла пороги задания 8, поэтому оценки и порядок скрыты",
               "выберите трек сами, показаны проверка данных и доля хитов жанра"),
}


def model_files_sha256(cfg):
    """Контрольные суммы файлов модели и резерва; если файла нет, так и пишется (сервер от этого не падает)."""
    out = {}
    for key in ("model_file", "fallback_file"):
        path = resolve(cfg[key])
        try:
            with open(path, "rb") as f:
                out[cfg[key]] = hashlib.sha256(f.read()).hexdigest()
        except OSError as e:
            out[cfg[key]] = f"не читается: {type(e).__name__}"
    return out


class AlphaRanker(Ranker):
    """Тот же Ranker; поверх ответа добавляется outcome. Модель, словарь и правило не меняются."""

    def __init__(self, config, simulate_failure=False):
        super().__init__(config)
        self.simulate_failure = simulate_failure
        if simulate_failure:
            self.model, self.model_error = None, SIMULATED

    def _rank(self, tracks, source, overrides, request_id, revision):
        status, body = super()._rank(tracks, source, overrides, request_id, revision)
        if status == 200:
            body["outcome"] = outcome_of(body)
            body["outcome_message"], body["what_you_can_do"] = OUTCOMES[body["outcome"]]
            if body["outcome"] not in ("invalid_input", "no_matches") and body["rejected"]:
                body["outcome_message"] += f"; не оценено строк: {len(body['rejected'])}, причины в rejected"
        return status, body

    def health(self):
        h = super().health()
        h["alpha"] = {"simulate_failure": self.simulate_failure, "module": "zadanie-12-knowledge-hitl/ranker",
                      "model_files_sha256": model_files_sha256(self.config)}
        return h


def outcome_of(body):
    if body["status"] == "rejected":
        if all(r["reason"] == "not_music" for r in body["rejected"]):
            return "no_matches"
        return "invalid_input"
    if body["status"] == "fallback":
        return "fallback"
    if body.get("mode") == "normal":
        return "hidden"
    if any(c["rank_in_genre"] for c in body["results"]):
        return "ranked"
    return "no_ranking"


def alpha_config(port=None, runtime=None):
    """Конфигурация модуля задания 12, журналы — в runtime/ этой папки."""
    cfg = load_config(os.path.join(MODULE, "config.json"))
    runtime = os.path.abspath(runtime) if runtime else os.path.join(HERE, "runtime")
    for key in ("log_file", "events_file", "decisions_file"):
        cfg[key] = os.path.join(runtime, os.path.basename(cfg[key]))
    if port is not None:
        cfg["port"] = port
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description="Alpha-демонстратор: ранжирование треков музыканта")
    p.add_argument("--port", type=int, help="порт (по умолчанию 8765)")
    p.add_argument("--simulate-failure", action="store_true",
                   help="запустить так, будто модель не загрузилась (проверка резервного пути)")
    p.add_argument("--runtime", help="папка для журналов (по умолчанию runtime/); её задаёт record_demo")
    args = p.parse_args(argv)
    cfg = alpha_config(args.port, args.runtime)
    ranker = AlphaRanker(cfg, simulate_failure=args.simulate_failure)
    h = ranker.health()
    print(f"модель: {h['status']}" + (f" ({h['model_error']})" if h["model_error"] else ""), flush=True)
    print(f"словарь жанров: {h['genre_lexicon'] or h['lexicon_error']}", flush=True)
    httpd = ThreadingHTTPServer((cfg["host"], cfg["port"]), make_handler(ranker))
    print(f"слушаю http://{cfg['host']}:{cfg['port']}. Ctrl+C — стоп", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("остановлен", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
