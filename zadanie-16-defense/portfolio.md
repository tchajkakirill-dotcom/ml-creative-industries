# Портфолио: задания 1–15

Проект: подсказка музыканту, какой из его готовых треков продвигать первым, по аудиохарактеристикам (набор Spotify Tracks). Проект индивидуальный, автор — Чайка Кирилл Алексеевич, МИК21. Репозиторий открытый: https://github.com/tchajkakirill-dotcom/ml-creative-industries

Версии, на которых стоит alpha: набор 1.1, Data Card 1.2, правило «тип записи» 1.2, модель C3 1.0, словарь жанров 1.0, Model Card v1.1.

Таблица ссылается только на файлы, которые лежат в репозитории. Статус:
* **текущий** — на этом стоит alpha или им пользуются следующие работы;
* **исторический** — решение потом поменялось, файл оставлен, чтобы было видно, откуда пошло.

| № | Что подтверждает | Главный файл | Статус | Коммит |
|---|---|---|---|---|
| 1 | Проблема, цель, задачи, постановка ML-задачи | [project_plan.docx](../zadanie-1-plan/project_plan.docx), [README](../zadanie-1-plan/README.md), [app.py](../zadanie-1-plan/app.py) | исторический: в плане был прогноз popularity для всех треков и Streamlit, потом задача сузилась до порядка своих треков (задание 8), а интерфейс стал API (задание 11) | добавлен в репозиторий в задании 16 |
| 2 | Роли в продукте, индивидуальный план; проект делаю один, роли совмещаю | [teams_and_roles.docx](../zadanie-2-roles/teams_and_roles.docx) | текущий по ролям (на них ссылаются владельцы рисков в задании 14), исторический по срокам | добавлен в репозиторий в задании 16 |
| 3 | CRISP-DM целиком на учебном наборе Wine Quality | [wine_crispdm.ipynb](../zadanie-3-crispdm-wine/wine_crispdm.ipynb) | отдельная тренировка метода, в цепочку проекта не входит | c3c6e64 |
| 4 | Источник и права на данные, Data Card, схема, split по исполнителю, план B | [sources.md](../zadanie-4-data-card/sources.md), [data_card.md](../zadanie-4-data-card/data_card.md), [split_and_plan.md](../zadanie-4-data-card/split_and_plan.md) | текущий по источникам и правам; Data Card v1 и числа split исторические — split пересобран в задании 6 | a95b038, 030f42e |
| 5 | EDA: 8 графиков, проверки качества, proxy-признак `n_genres` и номер строки исключены | [eda_spotify.ipynb](../zadanie-5-eda/eda_spotify.ipynb), [quality_checks.md](../zadanie-5-eda/results/quality_checks.md) | текущий | a93160c |
| 6 | Разметка типа записи («не музыка», второго разметчика нет — контроль против правила), набор 1.1 с контрольной суммой, split по хешу исполнителя, Data Card 1.2 | [annotation_results.md](../zadanie-6-annotation/annotation_results.md), [data_card_update.md](../zadanie-6-annotation/data_card_update.md), [dataset_version.json](../zadanie-6-annotation/results/dataset_version.json), [prepare_data.py](../zadanie-6-annotation/prepare_data.py) | текущий: набор 1.1, split и правило 1.2 используются до alpha | c4c59d0 |
| 7 | Baseline: лестница C0–C3, основной C3, ROC-AUC 0,792 на validation | [README](../zadanie-7-baseline/README.md), [baseline_findings.md](../zadanie-7-baseline/baseline_findings.md), [baseline.py](../zadanie-7-baseline/baseline.py) | текущий: C3 — модель alpha | e533bd6, a7233d9 |
| 8 | Главная метрика ПТИ, пороги alpha, сегменты, таксономия ошибок, гипотеза H1 | [metric_spec.md](../zadanie-8-metrics/metric_spec.md), [error_taxonomy.md](../zadanie-8-metrics/error_taxonomy.md), [hypothesis.md](../zadanie-8-metrics/hypothesis.md) | текущий | 33e3c32, 7451c30 |
| 9 | Эксперимент E01 «аудио × жанр»: H1 не подтверждена, изменение не включено, план E02 | [decision.md](../zadanie-9-experiment/decision.md), [comparison.md](../zadanie-9-experiment/comparison.md), [summary.json](../zadanie-9-experiment/results/summary.json) | текущий: решение «не включать» и E02 | ed19386, 69c3ca4, 2fd813e |
| 10 | Матрица выбора, схема alpha с резервным путём, допущения Д1–Д5 | [architecture_decision.md](../zadanie-10-architecture/architecture_decision.md), [architecture_matrix.md](../zadanie-10-architecture/architecture_matrix.md), [architecture.md](../zadanie-10-architecture/architecture.md) | текущий, кроме Streamlit и model.pkl: в задании 11 заменены на API и model.json | 9508715 |
| 11 | Модуль ранжирования: контракт API, проверка ввода, модель C3 в JSON, 51 сложный вход, тесты | [contract.md](../zadanie-11-module/contract.md), [cases.md](../zadanie-11-module/cases.md), [api_examples.json](../zadanie-11-module/results/api_examples.json) | текущий | 266fff3 |
| 12 | Словарь жанров с версиями, правки и эскалации музыканта, проверка дата-инженером | [knowledge_layer.md](../zadanie-12-knowledge-hitl/knowledge_layer.md), [genre_lexicon_1.0.json](../zadanie-12-knowledge-hitl/knowledge/genre_lexicon_1.0.json), [feedback_examples.json](../zadanie-12-knowledge-hitl/results/feedback_examples.json) | текущий: ядро alpha | 57457e9 |
| 13 | Alpha целиком: сценарий, отказы, резерв, консольный клиент, запись показа | [walkthrough.md](../zadanie-13-alpha/walkthrough.md), [walkthrough.gif](../zadanie-13-alpha/results/walkthrough.gif), [walkthrough.txt](../zadanie-13-alpha/results/walkthrough.txt), [limitations.md](../zadanie-13-alpha/limitations.md) | текущий: это и показывается на защите | a014f50 |
| 14 | Model Card, реестр рисков RK1–RK16, проверяемые ограничения, тесты мер | [model_card.md](../zadanie-14-model-card/model_card.md), [risk_register.md](../zadanie-14-model-card/risk_register.md), [failure_examples.md](../zadanie-14-model-card/failure_examples.md) | текущий, версия v1.1 (дополнена после задания 15) | 935c40e, 11d565e |
| 15 | Пользовательская проверка: протокол, сессии U1 и U2, разбор заданий, бэклог | [research_protocol.md](../zadanie-15-user-check/research_protocol.md), [session_notes.md](../zadanie-15-user-check/session_notes.md), [research_findings.md](../zadanie-15-user-check/research_findings.md) | текущий | 1b6d1a4, 01e5b5f |

## Что в сдачу не входит и почему

* Исходный набор и набор 1.1 — в `.gitignore`. Их скачивает и готовит `zadanie-6-annotation/prepare_data.py`, совпадение проверяется по контрольной сумме из `dataset_version.json`.
* Скриншоты переписки из задания 15 — там имена и аватары. В репозитории только заметки без имён, ников и контактов; цитаты в них дословные, как требовало задание 15.
* Журналы запусков alpha (`runtime/`, `logs/`) — в них пишутся названия треков из запросов.

## Как проверить, что всё открывается и запускается

Из корня репозитория:

```
python zadanie-16-defense/check_portfolio.py
```

Скрипт проверяет ссылки в документах задания 16, гоняет тесты заданий 11–14, проверку ограничений и демо. Результат последнего прогона — [results/check_output.txt](results/check_output.txt). Как прогонял на чистой копии из GitHub — в [rehearsal.md](rehearsal.md).
