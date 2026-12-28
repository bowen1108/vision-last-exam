"""Machine dimensions, projection, visibility tests and drawing."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import ConvexHull

W, H, SS, FPS, SUB = 960, 540, 2, 25, 3
DT = 1.0 / (FPS * SUB)
COLS, N = 6, 24
GX, GY, IN = (34.0, 104.0, 174.0), (18.0, 88.0), 14.5
RAD, HOLE, RIM = 34.4, 7.2, 10.0
CAM = np.array([104.0, -230.0, 345.0])
AIM = np.array([104.0, 80.0, 0.0])
F = 1500.0
UP, DOWN, T_LOWER = 40.0, -14.0, 0.2
BOX = (15.0, 15.0, 56.0, 92.0)
ARM = (9.0, 62.0, 80.0)
DIE = 5.6
THICK = 1.5
CUP = 4.2
ROD = 2.0
LIGHT = np.array([0.42, 0.30])
HOME = (np.array([-38.0, 53.0]), np.array([246.0, 53.0]))
LEFT_END, RIGHT_END = -260.0, 470.0
TPM, X0, Y0, X1, Y1 = 5, -80, -80, 290, 220


def well(i):
    c, r = i % COLS, i // COLS
    return np.array([GX[c // 2] + (IN if c % 2 else -IN), GY[r // 2] + (IN if r % 2 else -IN)])


def table_of(i):
    return (i % COLS) // 2 + 3 * (i // COLS // 2)


def centre(g):
    return np.array([GX[g % 3], GY[g // 3]])


def turned(i, q):
    """New position of the magazine at position i after its table made q quarter turns, x towards y."""
    d = well(i) - centre(table_of(i))
    for _ in range(q % 4):
        d = np.array([-d[1], d[0]])
    p = centre(table_of(i)) + d
    return min(range(N), key=lambda j: np.abs(well(j) - p).sum())


class Camera:
    def __init__(self):
        self.fw = AIM - CAM
        self.fw /= np.linalg.norm(self.fw)
        self.rt = np.cross(self.fw, [0, 0, 1.0])
        self.rt /= np.linalg.norm(self.rt)
        self.dn = np.cross(self.fw, self.rt)

    def __call__(self, p):
        q = np.asarray(p, float) - CAM
        d = q @ self.fw
        return np.stack([W / 2 + F * (q @ self.rt) / d, H / 2 + F * (q @ self.dn) / d], -1)


proj = Camera()


def machine():
    """What the candidate is told, in mm, seconds and pixels."""
    r = lambda a: [round(float(x), 3) for x in a]
    return dict(
        units="mm, s, px",
        frame=dict(width=W, height=H, fps=FPS),
        camera=dict(
            position=r(CAM),
            looks_at=r(AIM),
            focal_px=F,
            note="Pinhole. x points right, y away from the camera and z up. The table is at z = 0. The optical axis meets the image at its centre.",
        ),
        positions=[r(well(i)) for i in range(N)],
        well_opening=2 * HOLE,
        magazine=2 * RIM,
        head=dict(
            box_x=2 * BOX[0],
            box_y=2 * BOX[1],
            z_low=BOX[2],
            z_high=BOX[3],
            arm_y=2 * ARM[0],
            arm_z_low=ARM[1],
            arm_z_high=ARM[2],
            rod_x=2 * ROD,
            home=dict(L=r(HOME[0]), R=r(HOME[1])),
        ),
        nozzle=dict(
            z_raised=UP,
            z_bottom=DOWN,
            seconds_down=T_LOWER,
            seconds_up=T_LOWER,
            cup_diameter=2 * CUP,
        ),
        die=dict(side=2 * DIE, thickness=THICK),
        shadow=dict(shift_per_mm_height=r(LIGHT)),
    )


# ---------- what hides what ----------
def hit(p, lo, hi):
    """Does the line from p to the camera cross the box lo..hi. p (..., 3), lo and hi broadcast."""
    d = CAM - p
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t1, t2 = (lo - p) / d, (hi - p) / d
    a, b = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    return (b > np.maximum(a, 1e-6)) & (a < 1)


def hidden(p, k, xy):
    """Points p (n, m, 3) hidden by head k at xy (n, 2)."""
    x, y = xy[:, 0], xy[:, 1]
    o = np.ones_like(x)
    c = lambda *a: np.stack([q * o for q in a], -1)[:, None]
    b = hit(p, c(x - BOX[0], y - BOX[1], BOX[2]), c(x + BOX[0], y + BOX[1], BOX[3]))
    lo, hi = (LEFT_END, x) if k == 0 else (x, RIGHT_END)
    return b | hit(p, c(lo, y - ARM[0], ARM[1]), c(hi, y + ARM[0], ARM[2]))


def off_screen(p):
    q = proj(p)
    return (q[..., 0] < 4) | (q[..., 0] > W - 4) | (q[..., 1] < 4) | (q[..., 1] > H - 4)


EDGE = np.array(
    [[x, -DIE, z] for x in np.linspace(-DIE * 0.95, DIE * 0.95, 7) for z in (0.2, THICK - 0.2)]
)


def edge_seen(k, me, z, other):
    """Quick path test. At least 80% of the sampled edge must be visible."""
    p = EDGE[None] + np.concatenate([me, z[:, None]], 1)[:, None]
    bad = off_screen(p) | hidden(p, k, me) | hidden(p, 1 - k, other)
    return (bad.mean(1) <= 0.2) & (z > 2)


# ---------- drawing ----------
def ground(rng):
    """The table top seen straight from above."""
    w, h = (X1 - X0) * TPM, (Y1 - Y0) * TPM
    im = Image.new("RGB", (w, h), (128, 131, 133))
    dr = ImageDraw.Draw(im)
    q = lambda x, y: ((x - X0) * TPM, (y - Y0) * TPM)
    sq = lambda x, y, r, c: dr.rectangle([q(x - r, y - r), q(x + r, y + r)], fill=c)
    dr.rectangle([q(-8, -24), q(216, 130)], fill=(150, 152, 150))
    for i in range(N):
        x, y = well(i)
        sq(x, y, RIM, (112, 115, 118))
        sq(x, y, HOLE, (44, 46, 52))
    t = Image.fromarray(
        (128 + 9 * rng.normal(0, 1, (h // 4 + 1, w // 4 + 1))).clip(0, 255).astype("uint8")
    ).resize((w, h), Image.BICUBIC)
    return Image.fromarray(
        (np.asarray(im, float) + np.asarray(t, float)[..., None] - 128).clip(0, 255).astype("uint8")
    )


def coeffs():
    """Map the four projected corners back to the table texture."""
    g = np.array([[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]], float)
    p = proj(np.c_[g, np.zeros(4)]) * SS
    u = (g - [X0, Y0]) * TPM
    A = []
    for (x, y), (a, b) in zip(p, u):
        A += [[x, y, 1, 0, 0, 0, -a * x, -a * y], [0, 0, 0, x, y, 1, -b * x, -b * y]]
    return np.linalg.solve(np.array(A), u.ravel())


CACHE = {}


def background(top, angles):
    key = (id(top),) + tuple(np.round(angles, 3))
    if key not in CACHE:
        im = top.copy()
        for g, a in enumerate(angles):
            if a % 360:
                x, y = (centre(g) - [X0, Y0]) * TPM
                r = int(RAD * TPM) + 1
                box = (int(x) - r, int(y) - r, int(x) + r + 1, int(y) + r + 1)
                part = top.crop(box)
                mask = Image.new("L", part.size, 0)
                ImageDraw.Draw(mask).ellipse([0, 0, 2 * r, 2 * r], fill=255)
                im.paste(part.rotate(-a, Image.BICUBIC), box, mask)
        if len(CACHE) > 6:
            CACHE.clear()
        CACHE[key] = im.transform(
            (W * SS, H * SS), Image.PERSPECTIVE, coeffs(), Image.BICUBIC, fillcolor=(128, 131, 133)
        )
    return CACHE[key]


def box_faces(x0, x1, y0, y1, z0, z1):
    f = [
        ("front", [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]),
        ("top", [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]),
    ]
    if x0 > CAM[0]:
        f.insert(0, ("side", [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]]))
    if x1 < CAM[0]:
        f.insert(0, ("side", [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]))
    return f


def shade_box(x0, x1, y0, y1, z0, z1):
    c = np.array(
        [
            [x + LIGHT[0] * z, y + LIGHT[1] * z, 0]
            for x in (x0, x1)
            for y in (y0, y1)
            for z in (z0, z1)
        ]
    )
    return c[ConvexHull(c[:, :2]).vertices]


def square(x, y, z, a, r=DIE):
    c = np.array([[-r, -r], [r, -r], [r, r], [-r, r]]) @ np.array(
        [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    )
    return np.c_[c + [x, y], np.full(4, z)]


def draw(bg, heads, flying=None, pen=None):
    """One instant. heads: two of (x, y, z, dies held). flying: (x, y, z, angle). pen: (x, y, z, has a die)."""
    pl = lambda dr, pts, c: dr.polygon([tuple(q * SS) for q in proj(pts)], fill=c)
    # Cast the shadows before drawing the tools from back to front.
    sh = Image.new("L", bg.size, 0)
    d = ImageDraw.Draw(sh)
    order = sorted((0, 1), key=lambda k: -heads[k][1])
    for k in order:
        x, y, z, n = heads[k]
        pl(d, shade_box(x - BOX[0], x + BOX[0], y - BOX[1], y + BOX[1], BOX[2], BOX[3]), 90)
        pl(
            d,
            shade_box(
                *((LEFT_END, x) if k == 0 else (x, RIGHT_END)),
                y - ARM[0],
                y + ARM[0],
                ARM[1],
                ARM[2],
            ),
            90,
        )
        if z > 0:
            r = DIE if n else CUP * 0.8
            pl(d, shade_box(x - r, x + r, y - r, y + r, z, z + 1), 90)
    if flying:
        x, y, z, a = flying
        s = square(x, y, 0, a)
        pl(d, s + [LIGHT[0] * z, LIGHT[1] * z, 0], 90)
    if pen:
        x, y, z, n = pen
        a, b = np.array([x, y, max(z, 0)]), np.array([x + 8, y - 120, max(z, 0) + 90])
        s = lambda p: [p[0] + LIGHT[0] * p[2], p[1] + LIGHT[1] * p[2], 0]
        w = np.array([2.5, 0, 0])
        pl(d, [s(a - w), s(a + w), s(b + w), s(b - w)], 90)
    im = Image.composite(
        Image.new("RGB", bg.size, (20, 22, 28)), bg, sh.filter(ImageFilter.GaussianBlur(5 * SS))
    )
    dr = ImageDraw.Draw(im)
    for k in order:
        x, y, zt, n = heads[k]
        for m in reversed(range(int(n))):
            lo, hi = max(zt - THICK * m, 0), zt - THICK * (m - 1)
            if hi > 0.3:
                pl(
                    dr,
                    [
                        [x - DIE, y - DIE, lo],
                        [x + DIE, y - DIE, lo],
                        [x + DIE, y - DIE, hi],
                        [x - DIE, y - DIE, hi],
                    ],
                    (66, 70, 80),
                )
                pl(dr, square(x, y, hi, 0), (100, 104, 114))
                e = proj([[x - DIE, y - DIE, lo], [x + DIE, y - DIE, lo]]) * SS
                dr.line([tuple(e[0]), tuple(e[1])], fill=(36, 38, 44), width=2)
        if zt > 0.5:
            th = np.linspace(0, 2 * np.pi, 20)
            pl(
                dr,
                np.stack([x + CUP * np.cos(th), y + CUP * np.sin(th), np.full(20, zt + 2.0)], -1),
                (70, 74, 84),
            )
        zb = max(zt + 2, 0)
        pl(
            dr,
            [[x - ROD, y, zb], [x + ROD, y, zb], [x + ROD, y, BOX[2]], [x - ROD, y, BOX[2]]],
            (168, 170, 172),
        )
    if flying:
        x, y, z, a = flying
        pl(dr, square(x, y, max(z - THICK, 0), a), (58, 62, 72))
        pl(dr, square(x, y, z, a), (100, 104, 114))
    for k in order:
        x, y = heads[k][:2]
        ar = box_faces(
            *((LEFT_END, x - BOX[0]) if k == 0 else (x + BOX[0], RIGHT_END)),
            y - ARM[0],
            y + ARM[0],
            ARM[1],
            ARM[2],
        )
        hd = box_faces(x - BOX[0], x + BOX[0], y - BOX[1], y + BOX[1], BOX[2], BOX[3])
        for name, pts in ar:
            pl(
                dr,
                pts,
                dict(front=(150, 152, 156), top=(196, 198, 200), side=(120, 122, 126))[name],
            )
        for name, pts in hd:
            pl(dr, pts, dict(front=(88, 104, 126), top=(120, 138, 160), side=(70, 84, 104))[name])
    if pen:
        x, y, z, n = pen
        if n and z > 0.3:
            pl(dr, square(x, y, max(z - THICK, 0), 0), (58, 62, 72))
            pl(dr, square(x, y, z, 0), (100, 104, 114))
        zz = max(z, 0)
        at = lambda u: np.array([x + 8 * u, y - 120 * u, zz + 90 * u])
        for u0, u1, w0, w1, c in (
            (0, 0.16, 0.9, 1.3, (176, 178, 180)),
            (0.16, 1, 2.6, 3.6, (58, 60, 66)),
        ):
            a, b = at(u0), at(u1)
            pl(dr, [a - [w0, 0, 0], a + [w0, 0, 0], b + [w1, 0, 0], b - [w1, 0, 0]], c)
    return im
