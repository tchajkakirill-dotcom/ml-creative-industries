# Набор сложных входов

Таблицу пишет `run_cases.py`. Колонка «Ожидалось» задана в скрипте заранее, «Получилось» — код и статус из настоящего ответа сервера (или командной строки). Полные ответы лежат в [results/api_examples.json](results/api_examples.json) под тем же id.

В методичке среди сложных входов есть синоним и незнакомый язык. У меня на вход идут числа и жанр, поэтому вместо синонима я проверяю другую запись того же значения (запятая, регистр жанра, число строкой), а вместо языка незнакомый жанр.

| id | Вход | Ожидалось | Получилось | Совпало | Почему так |
|---|---|---|---|---|---|
| normal | 7 треков Eazy-E из validation, значения строками, как из CSV | 200, ok | 200, ok; принято 7 из 7 | да | Обычный сценарий: места внутри hardcore, ремикс сразу за оригиналом, у единственного трека funk места нет |
| numbers_json | та же строка It's On, числа JSON-числами, explicit = true | 200, ok | 200, ok; принято 1 из 1 | да | Строка «0.771» и число 0.771 — одно и то же, оценка должна совпасть с normal |
| decimal_comma | та же строка с десятичной запятой («0,771») | 200, ok | 200, ok; принято 1 из 1 | да | Вместо «известного синонима» из методички: другая запись того же значения, запятая меняется на точку |
| genre_case | жанр « HardCore » с пробелами и заглавными | 200, ok | 200, ok; принято 1 из 1 | да | Тоже другая запись того же жанра |
| cyrillic | 2 трека Кипелова (кириллица в названии и исполнителе) | 200, ok | 200, ok; принято 2 из 2 | да | Названия должны вернуться без порчи кодировки |
| unknown_genre | у It's On жанр заменён на phonk, которого нет среди 113 жанров train | 200, ok | 200, ok; принято 2 из 2; предупреждения: unknown_genre | да | Аналог «неизвестного языка»: оценка без жанровой части, метки «потенциальный хит» нет, предупреждение |
| source_unknown | features_source = unknown | 200, ok | 200, ok; принято 1 из 1; предупреждения: features_scale_unknown | да | Допущение Д1: если признаки не из Spotify, оценке верить нельзя, нужно предупредить |
| not_music | запись White Noise for Babies из исходного файла + обычный трек | 200, partial | 200, partial; принято 1 из 2; отказы: not_music | да | Белый шум не музыка, правило 1.2 из задания 6 его отсеивает |
| out_of_range | loudness = 5 дБ (в train максимум 3,156) | 200, partial | 200, partial; принято 1 из 2; отказы: out_of_range | да | Таких значений модель не видела, оценка была бы экстраполяцией |
| missing_field | нет столбца tempo | 200, partial | 200, partial; принято 1 из 2; отказы: missing_field | да | Без признака формулу не посчитать, подставлять среднее я не стал |
| empty_text | artists = «   » (одни пробелы) | 200, partial | 200, partial; принято 1 из 2; отказы: empty_text | да | Пустая строка после обрезки пробелов — ошибка поля, а не трек без исполнителя |
| bad_values | track_name = 42, key = 2.5, explicit = «maybe», energy = «abc», tempo = «NaN» | 200, partial | 200, partial; принято 1 из 2; отказы: must_be_bool, must_be_integer, must_be_number, must_be_string | да | Неверные типы: все ошибки строки сразу, чтобы не исправлять по одной |
| bool_as_number | danceability = true | 200, partial | 200, partial; принято 1 из 2; отказы: must_be_number | да | В Python true — это 1, но в числовом поле это явно ошибка ввода |
| huge_int | tempo = целое из 400 цифр | 200, partial | 200, partial; принято 1 из 2; отказы: must_be_number | да | Число не помещается во float: отклоняется эта строка, остальные оцениваются |
| text_300_ok | track_name ровно из 300 символов | 200, ok | 200, ok; принято 1 из 1 | да | Граница лимита включена |
| long_text | track_name из 301 символа | 200, partial | 200, partial; принято 1 из 2; отказы: text_too_long | да | На символ больше лимита |
| duplicates | одна и та же строка два раза + Switchez | 200, partial | 200, partial; принято 2 из 3; отказы: duplicate_row | да | Полный дубль — это один трек, иначе он сам с собой делил бы места |
| row_not_object | в списке треков число вместо объекта | 200, partial | 200, partial; принято 1 из 2; отказы: row_must_be_object | да | Ошибка одной строки не должна ронять весь запрос |
| all_rejected | обе строки с ошибками | 200, rejected | 200, rejected; принято 0 из 2; отказы: missing_field, not_music | да | Запрос правильный, но оценивать нечего: это статус, а не ошибка 400 |
| tracks_500_ok | ровно 500 треков | 200, partial | 200, partial; принято 2 из 500; отказы: duplicate_row | да | Граница лимита включена (почти все строки — дубли, поэтому partial) |
| too_many | 501 трек | 400, too_many_tracks | 400, too_many_tracks | да | Лимит 500 из конфигурации; у самого большого исполнителя в validation (Моцарт) 305 треков |
| empty_tracks | tracks = [] | 400, empty_tracks | 400, empty_tracks | да | Пустой список — ошибка запроса, а не «ничего не нашлось» |
| tracks_not_list | tracks — объект, а не список | 400, tracks_must_be_list | 400, tracks_must_be_list | да | Один трек тоже передаётся списком |
| no_tracks | нет поля tracks | 400, tracks_required | 400, tracks_required | да | Без треков отвечать не на что |
| empty_object | тело {} | 400, features_source_required | 400, features_source_required | да | Первым проверяется features_source |
| no_source | нет поля features_source | 400, features_source_required | 400, features_source_required | да | Вопрос «откуда признаки» обязателен, по нему проверяется Д1 |
| bad_source | features_source = «из головы» | 400, features_source_invalid | 400, features_source_invalid | да | Только четыре значения из контракта |
| source_is_list | features_source = ["in_dataset"] | 400, features_source_invalid | 400, features_source_invalid | да | Не строка, поэтому тоже 400, а не обрыв соединения |
| array_body | тело — массив треков без объекта | 400, object_required | 400, object_required | да | Нужен объект с features_source и tracks |
| number_body | тело — число 42 | 400, object_required | 400, object_required | да | То же |
| broken_json | тело — обрезанный JSON | 400, invalid_json | 400, invalid_json | да | Не разбирается |
| not_utf8 | тело в cp1251 | 400, invalid_json | 400, invalid_json | да | Кодировка только UTF-8 |
| empty_body | пустое тело | 400, invalid_json | 400, invalid_json | да | Нечего разбирать |
| huge_int_5000 | в JSON целое из 5000 цифр | 400, invalid_json | 400, invalid_json | да | Python не читает целые длиннее 4300 цифр, ответ должен быть 400 |
| deep_nesting | 200 000 вложенных скобок [[[...]]] | 400, invalid_json | 400, invalid_json | да | Слишком глубокая вложенность, ответ должен быть 400 |
| body_too_large | тело больше 1 000 000 байт | 413, body_too_large | 413, body_too_large | да | Лимит тела из конфигурации, разбирать такое тело я не начинаю |
| query_string | POST /rank?debug=1 | 200, ok | 200, ok; принято 1 из 1 | да | Параметры в адресе не используются и не мешают |
| unknown_path | POST /predict | 404, not_found | 404, not_found | да | Такого адреса нет |
| wrong_method | GET /rank | 405, method_not_allowed | 405, method_not_allowed | да | /rank только для POST |
| put_method | PUT /rank | 405, method_not_allowed | 405, method_not_allowed | да | То же для других методов |
| post_health | POST /health | 405, method_not_allowed | 405, method_not_allowed | да | /health только GET |
| health | GET /health | 200, ready | 200, ready | да | Модель загружена |
| feedback | музыкант выбрал трек из строки 4 ответа normal | 200, saved | 200, saved | да | Обратная связь из схемы задания 10 |
| feedback_bad | chosen = «да», row_id = 0 | 400, invalid_field | 400, invalid_field | да | Ошибки полей обратной связи |
| normal_mode | 7 треков Eazy-E, конфигурация mode = normal | 200, ok, оценки и порядок скрыты | 200, ok; принято 7 из 7; /health: 200, ready | да | Модель не прошла пороги задания 8, в обычном режиме порядок не показывается |
| fallback | 7 треков Eazy-E, в model.json изменён один коэффициент | 200, fallback, без оценок и порядка | 200, fallback; принято 7 из 7; /health: 200, fallback | да | Резервный путь C1 из задания 10: доля хитов жанра вместо прогноза |
| service_unavailable | то же, но испорчен ещё и genre_rates.json | 503, service_unavailable | 503, service_unavailable; /health: 503, error | да | Статус error из задания 10: работать не на чем |
| cli_excel_csv | examples/tracks_example_excel.csv («;» и запятая, UTF-8) | код 0, оценки как в normal | код 0, ok, оценки совпали | да | Вторая точка входа; так сохраняет «CSV UTF-8» в русском Excel |
| cli_cp1251_csv | тот же файл, пересохранённый в cp1251 | код 0, оценки как в normal | код 0, ok, оценки совпали | да | Обычный «CSV (разделитель — точка с запятой)» в русском Excel сохраняется в cp1251 |
| cli_missing_file | несуществующий файл | код 1, file_error | код 1, file_error | да | Понятная ошибка вместо трейсбэка |
| cli_binary_file | вместо CSV двоичный файл (байты, которых нет ни в UTF-8, ни в cp1251) | код 1, invalid_csv | код 1, invalid_csv | да | Понятная ошибка вместо трейсбэка |

Модуль ничего не генерирует и промпта у него нет, поэтому случаев с выдуманными фактами и конфликтующими инструкциями тут нет.
