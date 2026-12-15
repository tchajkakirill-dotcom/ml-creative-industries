"""Проверка портфолио перед защитой. Запуск из корня репозитория:  python zadanie-16-defense/check_portfolio.py

1. Все ссылки на файлы в portfolio.md, defense_slides.md, contribution_map.md, rehearsal.md и README.md ведут на
   существующие файлы. Кроме двух файлов, которые пишет сама эта проверка (results/check_output.txt и
   results/clean_clone_check.txt): на чистой копии до первого запуска их может не быть.
2. Тесты работ, которым не нужен набор данных: задания 11, 12, 13, 14 и проверка ограничений задания 14.
3. Демо для защиты (demo.py) отрабатывает без ошибок.
С флагом --full ещё тесты заданий 6, 7, 8, 9. Им нужен набор 1.1 из задания 6 (его скачивает и готовит
zadanie-6-annotation/prepare_data.py), pandas и scikit-learn; если набора нет, эти строки помечаются «пропущено».
С флагом --save итог пишется в zadanie-16-defense/results/check_output.txt.
Код выхода 1, если что-то не прошло.
"""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = ["portfolio.md", "defense_slides.md", "contribution_map.md", "rehearsal.md", "README.md"]
LIGHT = [("задание 11, тесты", "zadanie-11-module", ["-m", "unittest", "discover", "-s", "tests"]),
         ("задание 12, тесты", "zadanie-12-knowledge-hitl", ["-m", "unittest", "discover", "-s", "tests"]),
         ("задание 13, тесты", "zadanie-13-alpha", ["-m", "unittest", "discover", "-s", "tests"]),
         ("задание 14, тесты", "zadanie-14-model-card", ["-m", "unittest", "discover", "-s", "tests"]),
         ("задание 14, ограничения L1–L11", "zadanie-14-model-card", ["check_limitations.py"]),
         ("задание 16, демо", ".", [os.path.join("zadanie-16-defense", "demo.py")])]
FULL = [("задание 6, тесты", "zadanie-6-annotation", ["-m", "unittest", "discover", "-s", "tests"]),
        ("задание 7, тесты", "zadanie-7-baseline", ["-m", "unittest", "discover", "-s", "tests"]),
        ("задание 8, тесты", "zadanie-8-metrics", ["-m", "unittest", "discover", "-s", "tests"]),
        ("задание 9, тесты", "zadanie-9-experiment", ["-m", "unittest", "discover", "-s", "tests"])]
DATA = os.path.join(ROOT, "zadanie-6-annotation", "data")
OWN_OUTPUT = {"results/check_output.txt", "results/clean_clone_check.txt"}


def check_links():
    bad, total = [], 0
    for name in DOCS:
        path = os.path.join(HERE, name)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for link in re.findall(r"\]\(([^)#\s]+)", text):
            if link.startswith("http") or link in OWN_OUTPUT:
                continue
            total += 1
            if not os.path.exists(os.path.normpath(os.path.join(HERE, link))):
                bad.append(f"{name}: {link}")
    return total, bad


def run(cwd, args):
    start = time.time()
    p = subprocess.run([sys.executable, *args], cwd=os.path.join(ROOT, cwd), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    out = p.stdout + p.stderr
    tail = [l for l in out.splitlines() if re.match(r"^(Ran \d+ tests|OK|FAILED)", l)]
    return p.returncode, " / ".join(tail) or "код выхода 0", round(time.time() - start)


def main():
    rows, failed = [], False
    total, bad = check_links()
    rows.append(("ссылки в документах задания 16", "да" if not bad else "нет", f"ссылок: {total}, битых: {len(bad)}"))
    failed |= bool(bad)
    steps = LIGHT + (FULL if "--full" in sys.argv else [])
    for title, cwd, args in steps:
        if (title, cwd, args) in FULL and not os.path.isdir(DATA):
            rows.append((title, "пропущено", "нет набора 1.1, см. zadanie-6-annotation/README.md"))
            continue
        code, tail, sec = run(cwd, args)
        rows.append((title, "да" if code == 0 else "нет", f"{tail}, {sec} с"))
        failed |= code != 0
    lines = [f"{t:<34} {ok:<10} {info}" for t, ok, info in rows] + [f"  битая ссылка: {b}" for b in bad]
    print("\n".join(lines))
    if "--save" in sys.argv:
        os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
        with open(os.path.join(HERE, "results", "check_output.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(f"$ python zadanie-16-defense/check_portfolio.py{' --full' if '--full' in sys.argv else ''}\n")
            f.write("\n".join(lines) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
