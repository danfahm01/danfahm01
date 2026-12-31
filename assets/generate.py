"""Membuat assets/blackhole.svg dan assets/meteor.svg (butuh numpy).

Garis piringan black hole adalah kurva isoradial metrik Schwarzschild (M = 1):
lintasan cahaya diintegrasikan mundur dari pengamat sampai memotong piringan.
Jalankan: python assets/generate.py
"""
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent
BG = "#00000f"  # sama dengan latar profile-night-rainbow.svg
rng = np.random.default_rng(7)

# ---------- pelensaan ----------
INC = np.radians(81)
BC = np.sqrt(27)
B = np.concatenate([np.linspace(0.3, BC - 0.01, 260),
                    BC + np.geomspace(1e-5, 30, 700)])
N, PHI = 1500, 2 * np.pi
H = PHI / N


def trace():
    """u(phi) untuk tiap parameter impak b, dari u'' = 3u^2 - u."""
    u, v = np.zeros_like(B), 1 / B
    out = [u.copy()]
    f = lambda q: 3 * q * q - q
    alive = np.ones_like(B, bool)
    for _ in range(N):
        k1u, k1v = v, f(u)
        k2u, k2v = v + H / 2 * k1v, f(u + H / 2 * k1u)
        k3u, k3v = v + H / 2 * k2v, f(u + H / 2 * k2u)
        k4u, k4v = v + H * k3v, f(u + H * k3u)
        u = u + H / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        v = v + H / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        alive &= (u < 0.5) & (u > 0)   # jatuh ke horizon / lolos
        u, v = np.where(alive, u, 0), np.where(alive, v, 0)
        out.append(np.where(alive, u, np.nan))
    return np.array(out)


U = trace()


def isoradial(r, order=0, n=1440):
    """Bayangan cincin berjari-jari r di bidang gambar (satuan M)."""
    pts = []
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        phi = np.arctan2(np.cos(INC), -np.sin(th) * np.sin(INC)) + order * np.pi
        k = min(int(phi / H), N - 1)
        q = phi / H - k
        u = (1 - q) * U[k] + q * U[k + 1]
        ok = np.isfinite(u) & (u > 0)
        b, w = B[ok], u[ok] - 1 / r
        # b terbesar dengan u = 1/r: cabang yang pertama kali memotong piringan
        s = np.nonzero(np.diff(np.sign(w)))[0]
        if not len(s):
            continue
        i = s[-1]
        bb = b[i] - w[i] * (b[i + 1] - b[i]) / (w[i + 1] - w[i])
        pts.append((bb * np.cos(th), bb * np.sin(th)))
    return np.array(pts)


def simplify(p, eps):
    """Douglas-Peucker: buang titik yang tidak mengubah bentuk kurva."""
    if len(p) < 3:
        return p
    a, d = p[0], p[-1] - p[0]
    L = np.hypot(*d)
    v = p - a
    dist = np.abs(d[0] * v[:, 1] - d[1] * v[:, 0]) / L if L > 1e-9 else np.hypot(*v.T)
    i = int(dist.argmax())
    if dist[i] <= eps:
        return p[[0, -1]]
    return np.vstack([simplify(p[:i + 1], eps)[:-1], simplify(p[i:], eps)])


def path(p, s):
    p = p * [s, -s]
    q = np.round(simplify(np.vstack([p, p[:1]]), .12)[:-1], 1)
    return "M" + "L".join(f"{x:g} {y:g}" for x, y in q) + "Z"


# ---------- bagian bersama ----------
def stars(w, h, n, avoid=None, text=None):
    o = []
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        if avoid and np.hypot(x - avoid[0], y - avoid[1]) < avoid[2]:
            continue
        if text and text[0] < x < text[2] and text[1] < y < text[3]:
            continue
        r = rng.choice([.6, .8, 1.1, 1.6], p=[.45, .3, .18, .07])
        c = rng.choice(["#fff", "#cfdcff", "#ffe3c2"], p=[.6, .25, .15])
        tw = (f' class="t" style="animation-delay:-{rng.uniform(0, 6):.1f}s"'
              if rng.random() < .22 else "")
        o.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill="{c}" '
                 f'opacity="{rng.uniform(.35, .95):.2f}"{tw}/>')
    return "".join(o)


def meteor(x, y, ang, length, dist, dur, delay, width=2):
    """Bintang jatuh; kepala di (x, y), bergerak searah ang (derajat)."""
    return (f'<g transform="translate({x} {y}) rotate({ang})">'
            f'<g class="m" style="--d:{dist}px;animation-duration:{dur}s;animation-delay:{delay}s">'
            f'<path d="M{-length} 0L0 {-width / 2}A{width / 2} {width / 2} 0 0 1 0 {width / 2}Z" fill="url(#trail)"/>'
            f'<circle r="{width * .9}" fill="#fff"/></g></g>')


TRAIL = ('<linearGradient id="trail"><stop offset="0" stop-color="#8fb4ff" stop-opacity="0"/>'
         '<stop offset="1" stop-color="#fff"/></linearGradient>')
CSS = """
.t{animation:t 5s ease-in-out infinite}
@keyframes t{50%{opacity:.12}}
.m{opacity:0;animation:m 9s linear infinite}
@keyframes m{0%{opacity:0;transform:translateX(0)}2%{opacity:1}11%{opacity:1}15%,100%{opacity:0;transform:translateX(var(--d))}}
.o{animation:o linear infinite}
@keyframes o{to{stroke-dashoffset:-100}}
@media (prefers-reduced-motion:reduce){.t,.m,.o{animation:none}}
"""


def svg(w, h, label, defs, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{label}"><title>{label}</title><style>{CSS}</style>'
            f'<defs><clipPath id="c"><rect width="{w}" height="{h}" rx="14"/></clipPath>{TRAIL}{defs}</defs>'
            f'<g clip-path="url(#c)"><rect width="{w}" height="{h}" fill="{BG}"/>{body}</g></svg>')


# ---------- banner black hole ----------
def blackhole():
    W, HH, cx, cy, S = 1200, 460, 800, 225, 15.5
    R0, R1 = 6.2, 21
    ramp = [(0, (255, 246, 226)), (.18, (255, 208, 138)), (.45, (246, 140, 56)),
            (.75, (178, 66, 26)), (1, (84, 24, 22))]

    def color(t):
        return [int(np.interp(t, [a for a, _ in ramp], [c[k] for _, c in ramp])) for k in range(3)]

    defs, body, fil, glow = [], [], [], []
    # Doppler beaming: sisi kiri mendekat, jadi lebih terang
    NG = 8
    for g in range(NG):
        c = "rgb(%d,%d,%d)" % tuple(color(g / (NG - 1)))
        defs.append(f'<linearGradient id="g{g}" gradientUnits="userSpaceOnUse" x1="-330" x2="330" y1="0" y2="0">'
                    f'<stop offset="0" stop-color="{c}"/><stop offset=".45" stop-color="{c}" stop-opacity=".72"/>'
                    f'<stop offset="1" stop-color="{c}" stop-opacity=".2"/></linearGradient>')
    defs.append('<filter id="b" x="-30%" y="-60%" width="160%" height="220%"><feGaussianBlur stdDeviation="13"/></filter>'
                '<radialGradient id="n1"><stop offset="0" stop-color="#5a2a86" stop-opacity=".42"/><stop offset="1" stop-color="#5a2a86" stop-opacity="0"/></radialGradient>'
                '<radialGradient id="n2"><stop offset="0" stop-color="#14508c" stop-opacity=".4"/><stop offset="1" stop-color="#14508c" stop-opacity="0"/></radialGradient>')

    n = 34
    for i, r in enumerate(np.linspace(R0, R1, n)):
        t = i / (n - 1)
        g = min(int(t * NG), NG - 1)
        d = path(isoradial(r), S)
        fade = 1 - .75 * t
        body.append(f'<path d="{d}" stroke="url(#g{g})" stroke-width="7" opacity="{.34 * fade:.2f}"/>')
        if i % 4 == 0:
            glow.append(f'<path d="{d}" stroke="url(#g{g})" stroke-width="14" opacity="{.6 * fade:.2f}"/>')
        # filamen: pola putus-putus berjumlah 100 supaya putarannya mulus
        k = rng.integers(3, 6)
        cut = rng.dirichlet(np.ones(2 * k) * 2) * 100
        dash = " ".join(f"{v:.1f}" for v in cut[:-1])
        dash += f" {100 - sum(round(v, 1) for v in cut[:-1]):.1f}"
        dur = 9 * (r / R0) ** 1.5      # hukum Kepler
        fil.append(f'<path class="o" d="{d}" pathLength="100" stroke="url(#g{max(g - 1, 0)})" '
                   f'stroke-width="{rng.uniform(.8, 2.2):.1f}" stroke-dasharray="{dash}" '
                   f'opacity="{.95 - .5 * t:.2f}" style="animation-duration:{dur:.0f}s"/>')
    second = "".join(f'<path d="{path(isoradial(r, 1), S)}" stroke="url(#g1)" stroke-width="3" opacity="{o:.2f}"/>'
                     for r, o in zip(np.geomspace(R0, R1, 16), np.linspace(.5, .07, 16)))
    # bagian depan piringan menutupi bayangan
    front = (f'<path clip-path="url(#s)" d="{path(isoradial(R0), S)}{path(isoradial(R1), S)}" '
             'fill="#3a1408" fill-rule="evenodd"/>')
    defs.append(f'<clipPath id="s"><circle r="{BC * S + .5:.1f}"/></clipPath>')

    font = "font-family=\"'Segoe UI',-apple-system,BlinkMacSystemFont,Ubuntu,Helvetica,Arial,sans-serif\""
    scene = (f'<ellipse cx="860" cy="190" rx="560" ry="330" fill="url(#n1)"/>'
             f'<ellipse cx="180" cy="430" rx="480" ry="280" fill="url(#n2)"/>'
             + stars(W, HH, 230, (cx, cy, 120), (40, 180, 330, 325))
             + "".join(meteor(*m) for m in (
                 # x, y, sudut, ekor, jarak, durasi, jeda, tebal
                 (90, 30, 24, 150, 520, 9, 1.5), (420, -10, 24, 110, 480, 13, 6, 1.6),
                 (-40, -30, 20, 300, 1400, 14, 3, 4),      # meteor besar, lewat di belakang black hole
                 (640, -20, 24, 130, 700, 10, 4.5, 2), (980, -10, 24, 120, 420, 11, 8, 1.8),
                 (-20, 170, 24, 140, 640, 12, 9.5, 2), (260, 250, 24, 100, 460, 10, 7, 1.6),
                 (860, 300, 24, 90, 380, 13, 11, 1.5)))
             + f'<g transform="translate({cx} {cy}) rotate(-7)" fill="none" stroke-linejoin="round">'
             + f'<g filter="url(#b)">{"".join(glow)}</g>'
             + f'<circle r="{BC * S:.1f}" fill="#000"/>{second}{front}'
             + "".join(body) + "".join(fil) + '</g>'
             + f'<g {font} fill="#fff"><text x="56" y="222" font-size="34" fill="#ffd08a">Hello, call me</text>'
             + '<text x="50" y="312" font-size="104" font-weight="700" letter-spacing="-2">Danu</text></g>')
    return svg(W, HH, "Hello, call me Danu. Black hole dengan piringan akresi yang berputar", "".join(defs), scene)


# ---------- penutup hujan meteor ----------
def meteors():
    W, HH = 1200, 260
    defs = ('<radialGradient id="p" gradientUnits="userSpaceOnUse" cx="600" cy="1570" r="1420">'
            '<stop offset=".93" stop-color="#02030f"/><stop offset=".985" stop-color="#0b2350"/><stop offset="1" stop-color="#5f9dff"/></radialGradient>'
            '<radialGradient id="a" gradientUnits="userSpaceOnUse" cx="600" cy="1570" r="1500">'
            '<stop offset=".945" stop-color="#4d8dff" stop-opacity=".55"/><stop offset="1" stop-color="#4d8dff" stop-opacity="0"/></radialGradient>')
    ms = [(60, 10, 170, 560, 9, .5, 2.4), (330, -10, 120, 480, 11, 3, 1.8), (520, 20, 200, 620, 9, 5.5, 2.6),
          (760, -10, 110, 420, 12, 1.8, 1.6), (900, 15, 140, 460, 10, 7.2, 2), (200, 60, 100, 380, 13, 8.5, 1.5)]
    scene = stars(W, HH, 150) + '<circle cx="600" cy="1570" r="1500" fill="url(#a)"/>'
    scene += "".join(meteor(x, y, 22, l, d, du, de, w) for x, y, l, d, du, de, w in ms)
    scene += '<circle cx="600" cy="1570" r="1420" fill="url(#p)"/>'
    return svg(W, HH, "Hujan bintang jatuh di atas cakrawala planet", defs, scene)


for name, s in (("blackhole", blackhole()), ("meteor", meteors())):
    (OUT / f"{name}.svg").write_text(s, encoding="utf-8")
    print(name, len(s) // 1024, "KB")
