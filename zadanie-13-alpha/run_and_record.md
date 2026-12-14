# Запуск и запись

Нужен Python 3.12 (проверял на 3.12.10, Windows 11) и весь репозиторий: alpha берёт модуль, модель, словарь и примеры из соседней папки `zadanie-12-knowledge-hitl`. Сторонние пакеты для работы не нужны. Pillow нужен только для GIF, без него запись и расшифровка всё равно получаются. Все команды выполняются из папки `zadanie-13-alpha`.

## Проверка и запись

```powershell
cd zadanie-13-alpha
python -m unittest discover -s tests -v
python -m alpha.record_demo
```

Тесты заканчиваются строками `Ran 12 tests` и `OK`. Один тест сравнивает файлы модели с моделью задания 11. Если папки задания 11 нет, он пропускается, и тогда в конце будет `OK (skipped=1)`.

`record_demo` сам запускает сервер отдельным процессом (`python -m alpha.server --port 8765`) и отправляет ему запросы по сценарию из [walkthrough.md](walkthrough.md). Потом останавливает сервер, запускает второй с `--simulate-failure` на порту 8766, повторяет запрос, останавливает и его. Между шагами он делает паузу 8 секунд, чтобы запись можно было читать. Вся запись идёт около минуты (у меня 65 с). `--pause 0` прогоняет всё за пару секунд.

Что получается в `results/`:

* [walkthrough.txt](results/walkthrough.txt) — расшифровка, то же, что видно в терминале;
* [walkthrough.cast](results/walkthrough.cast) — вывод скрипта показа с настоящими паузами между строками, в формате asciinema v2. Проигрывается командой `asciinema play results/walkthrough.cast` или на сайте asciinema; читать её можно и как текст, каждая строка там — `[секунда, "o", "текст"]`;
* [walkthrough.gif](results/walkthrough.gif) — та же запись анимацией (делает [alpha/make_gif.py](alpha/make_gif.py) из .cast, ничего не дописывает);
* [walkthrough.json](results/walkthrough.json) — каждый запрос, код ответа, время ответа в мс и полный ответ сервера;
* [walkthrough_events.jsonl](results/walkthrough_events.jsonl) — журнал событий, который сервер записал во время показа: два выбора.

Журналы показа сервер ведёт во временной папке, рабочий `runtime/` не трогается. Если порт 8765 или 8766 занят (например, сервер уже запущен руками), скрипт пишет «запись не сделана» и ничего в `results/` не меняет. Тогда сервер надо остановить и запустить запись снова.

## Ручной показ

Окно 1:

```powershell
cd zadanie-13-alpha
python -m alpha.server --port 8765
```

Сервер пишет `модель: ready`, `словарь жанров: 1.0` и `слушаю http://127.0.0.1:8765`. Окно 2:

```powershell
cd zadanie-13-alpha
$tracks = Import-Csv ..\zadanie-12-knowledge-hitl\examples\tracks_example.csv | Select-Object * -ExcludeProperty track_id
$body = @{features_source='in_dataset'; tracks=@($tracks)} | ConvertTo-Json -Depth 5
$r = Invoke-RestMethod http://127.0.0.1:8765/rank -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$r.outcome
$r.results | Format-Table row_id, track_name, genre_used, genre_source, score, rank_in_genre
$sel = @{request_id=$r.request_id; row_id=$r.results[0].row_id; actor='musician'; action='select'} | ConvertTo-Json
$f = Invoke-RestMethod http://127.0.0.1:8765/feedback -Method Post -ContentType 'application/json' -Body $sel
$f.status
Invoke-RestMethod "http://127.0.0.1:8765/events/$($f.event_id)"
```

Должно вывестись `ranked`, таблица с первым местом у Switchez, `recorded` и событие со статусом `recorded`. В ручном режиме журналы пишутся в `runtime/` (в git не попадает).

То же короче, через консольный клиент:

```powershell
python -m alpha.client rank ..\zadanie-12-knowledge-hitl\examples\tracks_example.csv --source in_dataset
python -m alpha.client select <request_id> 4
python -m alpha.client status <event_id>
```

`rank` печатает номер запроса и таблицу карточек (с `--details` ещё и предположения), `select` — номер события, `status` — что с ним стало. Если сервер не запущен, клиент так и пишет и завершается с кодом 2.

Резервный режим:

```powershell
python -m alpha.server --port 8766 --simulate-failure
```

Сервер пишет `модель: fallback (основной путь отключён флагом --simulate-failure …)`, и те же запросы на порт 8766 дают `outcome: fallback`. Флаг файлы не трогает, следующий запуск без флага снова даёт `ready` (тест `test_flag_does_not_touch_files`).

С флагом модель сначала загружается, а потом обнуляется, поэтому список признаков и диапазоны проверки берутся из неё. При настоящей поломке, когда файла модели нет, они берутся из файла резерва. Списки признаков и диапазоны в этих двух файлах совпадают (я сверил), так что ввод проверяется одинаково. Настоящую поломку проверяет отдельный тест `test_real_missing_model_file_goes_to_fallback`: подсунул несуществующий путь к модели, `/health` отвечает `fallback`, а `/rank` — `outcome: fallback`.

## Чистый запуск

Перед сдачей я скопировал папки `zadanie-11-module`, `zadanie-12-knowledge-hitl` и `zadanie-13-alpha` в пустую папку, создал окружение `python -m venv --without-pip` (там нет ни pandas, ни Pillow) и выполнил в нём обе команды из раздела «Проверка и запись». Тесты: `Ran 12 tests`, `OK`. `record_demo --pause 0`: тот же протокол, что в `walkthrough.txt`, и строка «Pillow не установлен, walkthrough.gif не сделан». Данные задания 6 и сам набор для этого не нужны.
