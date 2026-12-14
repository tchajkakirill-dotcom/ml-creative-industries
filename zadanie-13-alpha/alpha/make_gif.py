"""GIF из записи терминала (walkthrough.cast): чтобы посмотреть показ без проигрывателя asciinema.

Нужен Pillow (pip install pillow). Кадры строятся из той же записи, ничего не дописывается: каждая строка
появляется в тот момент, когда её напечатал record_demo, паузы те же.
Запуск отдельно: python -m alpha.make_gif results/walkthrough.cast results/walkthrough.gif
"""
import json
import os
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont

COLS, ROWS = 120, 40
BG, FG, HEAD = (24, 26, 33), (220, 223, 228), (120, 200, 255)
FONTS = [r"C:\Windows\Fonts\consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
         "/System/Library/Fonts/Menlo.ttc"]


def font(size=14):
    for path in FONTS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def read_cast(path):
    with open(path, encoding="utf-8") as f:
        f.readline()  # заголовок
        return [json.loads(line) for line in f if line.strip()]


def make_gif(cast_path, gif_path):
    events = read_cast(cast_path)
    fnt = font()
    cw = int(fnt.getlength("M")) + 1
    lh = 17
    size = (COLS * cw + 20, ROWS * lh + 20)
    frames, durations, screen = [], [], []
    i = 0
    while i < len(events):
        t = events[i][0]
        while i < len(events) and events[i][0] - t < 0.05:  # строки, напечатанные разом, — один кадр
            line = events[i][2].rstrip("\r\n")
            # длинную строку переношу по словам, а не обрезаю
            screen.extend(textwrap.wrap(line, COLS, subsequent_indent="      ",
                                        replace_whitespace=False) or [""])
            i += 1
        img = Image.new("RGB", size, BG)
        d = ImageDraw.Draw(img)
        for row, line in enumerate(screen[-ROWS:]):
            color = HEAD if line.startswith(("===", "$")) else FG
            d.text((10, 10 + row * lh), line[:COLS], font=fnt, fill=color)
        frames.append(img)
        nxt = events[i][0] if i < len(events) else t + 4
        durations.append(max(80, int((nxt - t) * 1000)))
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return len(frames)


if __name__ == "__main__":
    print(make_gif(sys.argv[1], sys.argv[2]), "кадров")
