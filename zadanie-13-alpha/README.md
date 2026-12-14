# Задание 13. Alpha-демонстратор

Alpha собирает в один сценарий всё, что было сделано раньше. Музыкант отправляет свои треки и получает порядок внутри жанра с источниками и предупреждениями. Дальше он выбирает трек для выпуска и получает подтверждение, что выбор сохранён. Если модель недоступна, он получает резервную выдачу и всё равно может выбрать трек.

Нового ML здесь нет. Модель та же, что в задании 11: файлы модели и резерва совпадают по sha256 (тест `test_model_is_the_one_from_task_11`). Ядро модуля — его продолжение из задания 12, со словарём жанров и обратной связью. Код, модель и словарь не копируются, alpha подключает папку [zadanie-12-knowledge-hitl](../zadanie-12-knowledge-hitl/) как есть. Своего в alpha немного:
* поле `outcome` в ответе `/rank`: посчитан ли порядок, сравнивать ли не с чем, нет ли подходящих треков, всё ли с ошибками, работает ли резерв, скрыт ли порядок в обычном режиме;
* флаг `--simulate-failure`, чтобы показать резервный путь;
* консольный клиент [alpha/client.py](alpha/client.py) и общий вывод карточек [alpha/view.py](alpha/view.py): музыкант видит таблицу, а не сырой JSON;
* запись показа настоящими HTTP-запросами.

Графического интерфейса нет. В задании 10 (ADR-01) я планировал Streamlit, но в задании 11 сделал модуль на `http.server` без сторонних пакетов, и для alpha оставил API с консольным клиентом. Это ограничение, оно записано в [limitations.md](limitations.md).

| Что сдаётся | Где |
|---|---|
| Alpha API | [alpha/server.py](alpha/server.py) (запуск `python -m alpha.server`), модуль — [../zadanie-12-knowledge-hitl/ranker/](../zadanie-12-knowledge-hitl/ranker/), клиент — [alpha/client.py](alpha/client.py) |
| Сценарий показа | [walkthrough.md](walkthrough.md) |
| Запись демонстрации | [results/walkthrough.cast](results/walkthrough.cast) (вывод скрипта показа с настоящими паузами, формат asciinema), [results/walkthrough.gif](results/walkthrough.gif), расшифровка [results/walkthrough.txt](results/walkthrough.txt), все запросы и ответы [results/walkthrough.json](results/walkthrough.json). Делает [alpha/record_demo.py](alpha/record_demo.py) |
| Инструкция запуска | [run_and_record.md](run_and_record.md) |
| Известные ограничения | [limitations.md](limitations.md) |
| Тесты | [tests/test_alpha.py](tests/test_alpha.py) |

## Какие компоненты соединены

```
 таблица треков + features_source
        |
        v
 проверка полей и диапазонов train 1.1 ............ задание 11 (ranker/core.py: check_row)
        |
        v
 словарь жанров 1.0 ................................ задание 12 (knowledge/genre_lexicon_1.0.json)
        |
        v
 правило «тип записи» 1.2: «не музыка», версии ...... задание 6 (ranker/rules.py)
        |
        v
 модель C3 1.0 (логистическая регрессия) ........... задание 7, выгружена в JSON в задании 11
        |   не загрузилась / --simulate-failure
        |-----------------------------------------> резерв C1: доля хитов жанра (задание 10)
        v
 карточки: место в жанре, источники, предположения, outcome ... задания 12–13
        |
        v
 музыкант выбирает трек: POST /feedback select -> журнал событий -> GET /events/<id> ... задание 12
```

## Как это соотносится с критериями приёмки

| Критерий | Чем подтверждается |
|---|---|
| Проверяется пользовательская ценность, а не только качество модели | сценарий заканчивается выбором трека и подтверждением `recorded` (шаги 3 и 3а), а не печатью чисел |
| Предусмотрен fallback | запуск с `--simulate-failure`: `outcome: fallback`, 7 карточек с долей хитов жанра, и выбор всё равно сохраняется (шаг 7) |
| Демонстрация воспроизводима | `python -m alpha.record_demo` сам поднимает и останавливает сервер и пишет протокол настоящих запросов. Прогнал ещё и в чистом окружении без сторонних пакетов, протокол тот же |
| Границы alpha названы явно | [limitations.md](limitations.md): пробный режим, шкалы Spotify, только localhost, нет аутентификации и интерфейса |

Показаны не только удачные случаи: в записи есть ошибка запроса (400), строка с неверными значениями (`invalid_input`), запись без музыки (`no_matches`), одиночный трек (`no_ranking`) и отказ модели (`fallback`).

## Быстрый старт

```powershell
cd zadanie-13-alpha
python -m unittest discover -s tests -v
python -m alpha.record_demo
python -m alpha.server --port 8765
python -m alpha.client rank ..\zadanie-12-knowledge-hitl\examples\tracks_example.csv --source in_dataset
```

Последняя команда — во втором окне, пока сервер работает. Подробно, с ручными запросами из PowerShell, — в [run_and_record.md](run_and_record.md).
