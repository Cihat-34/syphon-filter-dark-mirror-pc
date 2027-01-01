"""Programin simgesini cizer: python tools/prompts/make_icon.py  ->  targets/dark-mirror/assets/icon.ico
Oyundan gorsel icermez: ayna cizgisinin iki yaninda yarisi acik, yarisi yesil bir nisangah."""
import os
from PIL import Image, ImageDraw
OUT = os.path.abspath(os.path.dirname(os.path.abspath(__file__)) + '/../../targets/dark-mirror/assets/icon.ico')


def ciz(n):
    k = 8; N = n * k; im = Image.new('RGBA', (N, N)); d = ImageDraw.Draw(im); u = N / 64; w = max(k, round((4 if n > 32 else 6) * u)); c = N / 2
    d.rounded_rectangle((0, 0, N - 1, N - 1), 12 * u, fill=(12, 18, 20, 255))
    for yan, renk in ((0, (226, 232, 232, 255)), (1, (24, 200, 150, 255))):
        t = Image.new('RGBA', (N, N)); q = ImageDraw.Draw(t); r = 19 * u; q.ellipse((c - r, c - r, c + r, c + r), outline=renk, width=w)
        for a, b in ((8, 22), (42, 56)):
            q.rectangle((a * u, c - w / 2, b * u, c + w / 2), fill=renk); q.rectangle((c - w / 2, a * u, c + w / 2, b * u), fill=renk)
        q.ellipse((c - 3.5 * u, c - 3.5 * u, c + 3.5 * u, c + 3.5 * u), fill=renk)
        g = round(u); kutu = (0, 0, int(c) - g, N) if not yan else (int(c) + g, 0, N, N); p = t.crop(kutu); im.alpha_composite(p, kutu[:2])
    return im.resize((n, n), Image.LANCZOS)


if __name__ == '__main__':
    L = [ciz(n) for n in (256, 64, 48, 32, 24, 16)]; L[0].save(OUT, sizes=[i.size for i in L], append_images=L[1:]); print(OUT)
