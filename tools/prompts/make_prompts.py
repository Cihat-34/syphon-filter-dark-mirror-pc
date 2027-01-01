"""Tus simgelerini cizer: python tools/prompts/make_prompts.py  ->  targets/dark-mirror/assets/prompts/*.png
Oyunun PSP simgelerinin tarzi: koyu zemin, acik gri cerceve ve yazi. Yukseklik hep 128 piksel; genislik serbest (en cok 1,7 kat).
Bir simgeyi elle degistirmek icin ayni adla PNG koymak yeter; dosya yoksa oyun kendi simgesini gosterir."""
import os
from PIL import Image, ImageDraw, ImageFont
OUT = os.path.abspath(os.path.dirname(os.path.abspath(__file__)) + '/../../targets/dark-mirror/assets/prompts')
H, SS = 128, 4                      # cikti yuksekligi, kenar yumusatma icin buyutme
FILL, EDGE, INK, HOT = (30, 26, 27, 255), (178, 178, 178, 255), (214, 214, 214, 255), (24, 239, 160, 255)
FONT = 'C:/Windows/Fonts/bahnschrift.ttf'
W = 9                               # cerceve kalinligi
os.makedirs(OUT, exist_ok=True)

def font(size, cond):
    f = ImageFont.truetype(FONT, size * SS); f.set_variation_by_axes([700, 75 if cond else 100]); return f
def new(w): im = Image.new('RGBA', (w * SS, H * SS), FILL[:3] + (0,)); return im, ImageDraw.Draw(im)
def box(b): return [v * SS for v in b]
def save(im, name): im.resize((im.width // SS, H), Image.LANCZOS).save(f'{OUT}/{name}.png', optimize=True)
def text(d, w, s, size, cond=False, y=0, ink=INK):
    f = font(size, cond); l, t, r, b = d.textbbox((0, 0), s, font=f)
    d.text((w * SS / 2 - (l + r) / 2, (H / 2 + y) * SS - (t + b) / 2), s, font=f, fill=ink)
def tri(d, cx, cy, r, way, ink=INK):
    p = {'u': [(0, -r), (r, r * .8), (-r, r * .8)], 'd': [(0, r), (r, -r * .8), (-r, -r * .8)],
         'l': [(-r, 0), (r * .8, r), (r * .8, -r)], 'r': [(r, 0), (-r * .8, r), (-r * .8, -r)]}[way]
    d.polygon([((cx + x) * SS, (cy + y) * SS) for x, y in p], fill=ink)
def cap(d, b, rad=24, w=W, fill=FILL): d.rounded_rectangle(box(b), rad * SS, fill, EDGE, w * SS)

def key(name, s, w=None):
    n = len(s); w = w or (H if n < 3 else 156 if n == 3 else 172 if n == 4 else 182)
    im, d = new(w); cap(d, (2, 2, w - 3, H - 3))
    text(d, w, s, 84 if n == 1 else 66 if n == 2 else 68 if n == 3 else 62 if n == 4 else 54, n > 2); save(im, name)
def arrow_key(name, way):
    im, d = new(H); cap(d, (2, 2, H - 3, H - 3)); tri(d, 64, 64, 28, way); save(im, name)
def arrows(name, hot):
    w = 190; im, d = new(w); s = 58
    for way, x, y in (('u', 66, 3), ('l', 3, 66), ('d', 66, 66), ('r', 129, 66)):
        on = way in hot; cap(d, (x, y, x + s, y + s), 13, 6)
        tri(d, x + s / 2, y + s / 2, 14, way, INK if on else (92, 92, 92, 255))
    save(im, name)
def mouse(name, part=None, mark=None):
    w = 104 if not mark or part else 128; im, d = new(w); x0, x1 = w / 2 - 44, w / 2 + 44; b = (x0, 2, x1, H - 3)
    d.rounded_rectangle(box(b), 42 * SS, FILL, EDGE, W * SS)
    if part in ('left', 'right'):
        m = Image.new('L', im.size, 0); q = ImageDraw.Draw(m); q.rounded_rectangle(box((x0 + W, 2 + W, x1 - W, H - 3 - W)), 34 * SS, 255)
        c = Image.new('L', im.size, 0); a = (x0, 0, w / 2 - 3, 56) if part == 'left' else (w / 2 + 3, 0, x1, 56)
        ImageDraw.Draw(c).rectangle(box(a), 255)
        from PIL import ImageChops
        im.paste(HOT, (0, 0), ImageChops.multiply(m, c))
    d.line(box((x0 + 6, 59, x1 - 6, 59)), EDGE, 6 * SS); d.line(box((w / 2, 8, w / 2, 59)), EDGE, 6 * SS)
    if part in ('wheel', 'up', 'down', 'middle'):
        d.rounded_rectangle(box((w / 2 - 13, 18, w / 2 + 13, 60)), 12 * SS, HOT, FILL, 4 * SS)
        if part == 'up': tri(d, w / 2, 90, 17, 'u', HOT)
        if part == 'down': tri(d, w / 2, 90, 17, 'd', HOT)
        if part == 'wheel': tri(d, w / 2, 80, 11, 'u', HOT); tri(d, w / 2, 103, 11, 'd', HOT)
    if mark: text(d, w, mark, 46, y=28, ink=HOT)
    save(im, name)
def disc(name, s, ink=INK, size=82):
    im, d = new(H); d.ellipse(box((2, 2, H - 3, H - 3)), FILL, EDGE, W * SS); text(d, H, s, size, ink=ink); save(im, name)
def shoulder(name, s, trig=False):
    w = 176; im, d = new(w); b = (3, 6 if trig else 22, w - 4, 121 if trig else 105)
    d.rounded_rectangle(box(b), 34 * SS, FILL, EDGE, W * SS, corners=(True, True, not trig or False, not trig or False) if trig else None)
    text(d, w, s, 68); save(im, name)
def pill(name, draw):
    w = 176; im, d = new(w); d.rounded_rectangle(box((3, 22, w - 4, 105)), 41 * SS, FILL, EDGE, W * SS); draw(d, w); save(im, name)
def stick(name, s, way=None):
    im, d = new(H)
    if way:
        x, y = {'u': (0, 1), 'd': (0, -1), 'l': (1, 0), 'r': (-1, 0)}[way]; c = (64 + x * 22, 64 + y * 22)
        d.ellipse(box((c[0] - 41, c[1] - 41, c[0] + 41, c[1] + 41)), FILL, EDGE, W * SS); f = font(54, False); l, t, r, b = d.textbbox((0, 0), s, font=f)
        d.text((c[0] * SS - (l + r) / 2, c[1] * SS - (t + b) / 2), s, font=f, fill=INK); tri(d, 64 - x * 42, 64 - y * 42, 21, way, HOT)
    else:
        d.ellipse(box((20, 20, 107, 107)), FILL, EDGE, W * SS); text(d, H, s, 60)
        for a, x, y in (('u', 64, 8), ('d', 64, 119), ('l', 8, 64), ('r', 119, 64)): tri(d, x, y, 8, a)
    save(im, name)
def shape(name, kind):
    im, d = new(H); d.ellipse(box((2, 2, H - 3, H - 3)), FILL, EDGE, W * SS); t = 10 * SS
    if kind == 'cross': d.line(box((38, 38, 89, 89)), INK, t); d.line(box((89, 38, 38, 89)), INK, t)
    if kind == 'circle': d.ellipse(box((33, 33, 94, 94)), None, INK, t)
    if kind == 'square': d.rectangle(box((37, 37, 90, 90)), None, INK, t)
    if kind == 'triangle':
        p = [(64, 28), (99, 86), (29, 86)]; d.line(box(sum(map(list, p + p[:2]), [])), INK, t, joint='curve')
    save(im, name)

for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789': key('key_' + c.lower(), c)
for c in '-=[];\',./\\`<*+"ĞÜŞİÖÇ': key('key_u%04x' % ord(c.lower() if c != 'İ' else 'i'), c) if c != 'İ' else None
key('key_u0131', 'I')
for i in range(1, 13): key('key_f%d' % i, 'F%d' % i)
for n, s in dict(space='SPACE', enter='ENTER', esc='ESC', tab='TAB', shift='SHIFT', ctrl='CTRL', alt='ALT', capslock='CAPS', backspace='BACK',
                 insert='INS', delete='DEL', home='HOME', end='END', pageup='PGUP', pagedown='PGDN', win='WIN').items(): key('key_' + n, s)
for n, w in dict(up='u', down='d', left='l', right='r').items(): arrow_key('key_' + n, w)
arrows('arrows', 'udlr'); arrows('arrows_updown', 'ud'); arrows('arrows_leftright', 'lr')
mouse('mouse_left', 'left'); mouse('mouse_right', 'right'); mouse('mouse_middle', 'middle')
mouse('mouse_wheel', 'wheel'); mouse('mouse_wheel_up', 'up'); mouse('mouse_wheel_down', 'down')
mouse('mouse_x1', None, '4'); mouse('mouse_x2', None, '5'); mouse('mouse', None)
for c, k in (('A', (108, 200, 90, 255)), ('B', (226, 88, 80, 255)), ('X', (88, 150, 232, 255)), ('Y', (236, 196, 72, 255))): disc('pad_' + c.lower(), c, k)
for c in ('cross', 'circle', 'square', 'triangle'): shape('pad_' + c, c)
for s in ('LB', 'RB', 'L1', 'R1'): shoulder('pad_' + s.lower(), s)
for s in ('LT', 'RT', 'L2', 'R2'): shoulder('pad_' + s.lower(), s, True)
disc('pad_l3', 'L3', size=62); disc('pad_r3', 'R3', size=62); stick('pad_ls', 'L'); stick('pad_rs', 'R')
for n, w in dict(up='u', down='d', left='l', right='r').items(): stick('pad_ls_' + n, 'L', w)
def lines(d, w):
    for y in (47, 64, 81): d.line(box((w / 2 - 24, y, w / 2 + 24, y)), INK, 7 * SS)
def views(d, w):
    d.rectangle(box((w / 2 - 26, 42, w / 2 + 8, 70)), FILL, INK, 6 * SS); d.rectangle(box((w / 2 - 8, 56, w / 2 + 26, 84)), FILL, INK, 6 * SS)
pill('pad_start', lines); pill('pad_back', views)
print(len(os.listdir(OUT)), 'simge ->', OUT)
if __name__ == '__main__' and os.environ.get('SHEET'):
    F = sorted(os.listdir(OUT)); C = 14; S = Image.new('RGB', (C * 118, -(-len(F) // C) * 90), (20, 70, 60)); D = ImageDraw.Draw(S)
    for i, f in enumerate(F):
        m = Image.open(f'{OUT}/{f}'); m = m.resize((m.width // 2, 64)); S.paste(m, (i % C * 118 + 4, i // C * 90 + 16), m); D.text((i % C * 118 + 4, i // C * 90 + 2), f[:-4], fill='white')
    S.save(os.environ['SHEET'])
