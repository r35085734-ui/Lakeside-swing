#!/usr/bin/env python3
"""
LAKESIDE SWING  -  procedural pixel-art seasons (NumPy + Pygame)

Everything is drawn on a tiny 320x180 grid as NumPy arrays (no image files),
then upscaled with nearest-neighbour for a crisp retro look.

    pip install numpy pygame
    python lakeside_swing.py

Controls
    SPACE        pause / resume the season cycle
    LEFT / RIGHT step half a season back / forward
    1 2 3 4      jump to Summer / Autumn / Winter / Spring
    UP / DOWN    season speed x2 / x0.5
    F            fullscreen        S  save screenshot        ESC / Q  quit

Options
    --scale N    window pixel scale (default 4)    --cycle SEC  one full year (default 96)
    --start 0-3  starting season                   --shots      save 4 season PNGs and exit
"""
import argparse
import math
import os

import numpy as np

W, H = 320, 180
HORIZON = 100          # far shore / start of the lake
TX = 240               # tree trunk x
SUN_X = 152.0          # sun peeks through the left edge of the canopy
SW_X, SW_L = 184, 46   # swing pivot x and rope length

# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
def smooth(x):
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def norm(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-6)


YY, XX = np.mgrid[0:H, 0:W]
YYf, XXf = YY.astype(np.float32), XX.astype(np.float32)
_B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32)
BAY = (_B4[YY % 4, XX % 4] + 0.5) / 16.0            # ordered-dither thresholds 0..1


def value_noise(h, w, cx, cy, rng, wrap=True):
    """Smooth value noise, horizontally tileable (so it can be scrolled with np.roll)."""
    gh = int(math.ceil(h / cy)) + 2
    gw = max(2, int(round(w / cx)))
    g = rng.random((gh, gw + 1)).astype(np.float32)
    if wrap:
        g[:, gw] = g[:, 0]
    ys = np.arange(h, dtype=np.float32) / cy
    xs = np.arange(w, dtype=np.float32) * gw / w
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = smooth(ys - y0), smooth(xs - x0)
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    top = a + (b - a) * fx[None, :]
    bot = c + (d - c) * fx[None, :]
    return top + (bot - top) * fy[:, None]


def fbm(h, w, cx, cy, octaves, rng):
    out, amp, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    for i in range(octaves):
        out += amp * value_noise(h, w, max(cx / 2 ** i, 1.5), max(cy / 2 ** i, 1.5), rng)
        tot += amp
        amp *= 0.5
    return norm(out / tot)


def dilate(m):
    return m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)


def draw_line(col, mask, x0, y0, x1, y1, c):
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.rint(np.linspace(x0, x1, n)).astype(int)
    ys = np.rint(np.linspace(y0, y1, n)).astype(int)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    col[ys[ok], xs[ok]] = c
    mask[ys[ok], xs[ok]] = True


def disc(mask, cx, cy, r):
    r = max(r, 0.5)
    ys, xs = np.mgrid[int(cy - r - 1):int(cy + r + 2), int(cx - r - 1):int(cx + r + 2)]
    sel = ((xs - cx) ** 2 + (ys - cy) ** 2 <= r * r) & (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    mask[ys[sel], xs[sel]] = True


# --------------------------------------------------------------------------- #
#  season keyframes  (Summer, Autumn, Winter, Spring) - everything is blended
# --------------------------------------------------------------------------- #
def K(**kw):
    return {k: np.array(v, np.float32) for k, v in kw.items()}


KEYS = [
    K(  # SUMMER
        sky_top=(70, 140, 222), sky_bot=(188, 226, 244), hill_far=(118, 160, 196), hill_near=(64, 124, 104),
        pine=((24, 78, 62), (36, 102, 74), (60, 134, 88)), water_deep=(28, 86, 138), water_lite=(130, 196, 226),
        grass=((40, 112, 48), (62, 142, 58), (104, 176, 68)),
        leaf_a=((28, 96, 44), (52, 138, 54), (112, 190, 76)), leaf_b=((46, 108, 40), (92, 156, 50), (156, 204, 84)),
        variation=0.45, sun=(255, 244, 176), sun_y=24.0, density=1.0, fall=0.0, snow_fall=0.0, snow_ground=0.0,
        flowers=0.8, cloud=((168, 186, 214), (226, 236, 248), (255, 255, 255)), cloud_thr=0.64, beam=0.20),
    K(  # AUTUMN
        sky_top=(104, 128, 190), sky_bot=(244, 204, 156), hill_far=(168, 144, 156), hill_near=(150, 92, 62),
        pine=((38, 70, 56), (52, 92, 62), (84, 118, 70)), water_deep=(48, 76, 120), water_lite=(208, 172, 150),
        grass=((108, 112, 48), (150, 136, 58), (196, 160, 68)),
        leaf_a=((150, 48, 30), (204, 92, 36), (238, 152, 52)), leaf_b=((170, 100, 20), (226, 166, 40), (252, 218, 92)),
        variation=0.6, sun=(255, 206, 128), sun_y=31.0, density=0.42, fall=1.0, snow_fall=0.0, snow_ground=0.0,
        flowers=0.05, cloud=((176, 150, 168), (236, 206, 196), (255, 238, 220)), cloud_thr=0.57, beam=0.23),
    K(  # WINTER
        sky_top=(116, 138, 176), sky_bot=(226, 232, 242), hill_far=(184, 198, 218), hill_near=(150, 166, 192),
        pine=((30, 58, 62), (42, 76, 72), (70, 100, 92)), water_deep=(50, 80, 122), water_lite=(172, 202, 228),
        grass=((106, 104, 72), (128, 122, 86), (150, 144, 104)),
        leaf_a=((90, 70, 50), (120, 95, 60), (150, 120, 80)), leaf_b=((90, 70, 50), (120, 95, 60), (150, 120, 80)),
        variation=0.0, sun=(255, 246, 224), sun_y=43.0, density=0.0, fall=0.0, snow_fall=1.0, snow_ground=1.0,
        flowers=0.0, cloud=((150, 160, 184), (200, 208, 224), (236, 240, 248)), cloud_thr=0.45, beam=0.13),
    K(  # SPRING
        sky_top=(104, 168, 236), sky_bot=(212, 236, 246), hill_far=(150, 186, 206), hill_near=(100, 152, 112),
        pine=((32, 92, 74), (46, 120, 86), (80, 156, 104)), water_deep=(40, 108, 160), water_lite=(152, 212, 232),
        grass=((62, 138, 66), (96, 172, 80), (148, 208, 108)),
        leaf_a=((60, 130, 70), (100, 170, 85), (160, 215, 120)), leaf_b=((214, 112, 156), (244, 158, 190), (255, 212, 228)),
        variation=0.62, sun=(255, 246, 192), sun_y=27.0, density=0.6, fall=0.35, snow_fall=0.0, snow_ground=0.18,
        flowers=1.0, cloud=((172, 192, 220), (232, 240, 250), (255, 255, 255)), cloud_thr=0.6, beam=0.19),
]
SEASONS = ["Summer", "Autumn", "Winter", "Spring"]
SNOW_COL = np.array((250, 252, 255), np.float32)
SNOW_PAL = np.array([(246, 249, 255), (222, 232, 247), (192, 208, 232)], np.float32)
BARK = np.array([(52, 34, 30), (92, 60, 42), (132, 94, 64)], np.float32)
OUTLINE = np.array((34, 22, 22), np.float32)


def season_params(p):
    p %= 4.0
    i = int(p)
    f = smooth(p - i)
    a, b = KEYS[i], KEYS[(i + 1) % 4]
    return {k: a[k] + (b[k] - a[k]) * f for k in a}


# --------------------------------------------------------------------------- #
#  the world
# --------------------------------------------------------------------------- #
class World:
    def __init__(self, seed=7):
        rng = self.rng = np.random.default_rng(seed)
        x = np.arange(W, dtype=np.float32)

        # --- terrain: lake, shoreline, hills -------------------------------
        s = smooth(np.clip((x - 100) / 140, 0, 1))
        bump = 3 * np.sin(x * .045 + .5) + 2 * np.sin(x * .12 + 2) + 1.5 * np.sin(x * .31)
        self.land_top = np.clip(np.rint(163 - 38 * s + bump * (.4 + .6 * (1 - s))), HORIZON + 4, H - 6).astype(int)
        self.LAND = YY >= self.land_top[None, :]
        self.WATER = (YY >= HORIZON) & ~self.LAND
        self.WATER_S = self.WATER[HORIZON:]
        self.far_y = 80 + 6 * np.sin(x * .022 + .7) + 4 * np.sin(x * .057 + 2.1) + 2 * np.sin(x * .13 + .3)
        self.near_y = 91 + 5 * np.sin(x * .017 + 2.8) + 3 * np.sin(x * .049 + 1.0) + 1.5 * np.sin(x * .11 + 4)
        self.pf = self._pines(self.far_y, 4, 7, 8)
        self.pn = self._pines(self.near_y, 7, 13, 12)

        # --- noise textures -------------------------------------------------
        self.cloud_n = fbm(H, W, 90, 28, 4, rng)
        self.water_n = fbm(64, W, 12, 1.6, 3, rng)
        self.dap_n = norm(value_noise(H, W, 7, 5, rng))
        self.snow_n = fbm(H, W, 12, 7, 4, rng)
        self.snow_tone = np.digitize(fbm(H, W, 6, 4, 3, rng), [.35, .7]).astype(int)[..., None].squeeze(-1)
        gn = 0.65 * fbm(H, W, 20, 9, 3, rng) + 0.35 * rng.random((H, W))
        self.grass_tone = np.digitize(gn, np.quantile(gn, [.33, .7])).astype(int)
        blade = rng.random((H, W)) < 0.05
        self.grass_tone[blade] = 2
        self.grass_tone[np.roll(blade, 1, 0)] = 0
        self.sh_x = np.exp(-((XXf - 252) / 64) ** 2)
        self.fg_dark = 1 - 0.18 * np.clip((YYf - 150) / 30, 0, 1)

        # --- the tree -------------------------------------------------------
        self._build_tree(rng)

        # --- decorations ----------------------------------------------------
        n = 46
        self.rx = rng.integers(3, W - 3, n)
        self.ry = self.land_top[self.rx]
        self.rh = rng.integers(4, 10, n)
        n = 90
        self.fx = rng.integers(2, W - 2, n)
        self.fy = np.array([rng.integers(self.land_top[x_] + 4, H - 1) for x_ in self.fx])
        self.f_thr = rng.random(n)
        self.f_col = np.array([(255, 240, 120), (255, 255, 255), (250, 130, 170), (170, 150, 255)], np.float32)[
            rng.integers(0, 4, n)]

        # --- particles --------------------------------------------------------
        self.leaves, self.ripples = [], []
        self.fall_acc = self.rip_acc = 0.0
        self.vis_idx = np.array([], int)
        N = 300
        self.sn_x, self.sn_y = rng.random(N) * W, rng.random(N) * H
        self.sn_z, self.sn_ph = 0.25 + 0.75 * rng.random(N), rng.random(N) * 6.28
        self.swing_theta = 0.0

    # ------------------------------------------------------------------ pines
    def _pines(self, base_y, hmin, hmax, gap):
        rng = self.rng
        mask = np.zeros((H, W), bool)
        tone = np.zeros((H, W), int)
        snow = np.zeros((H, W), bool)
        x = int(rng.integers(0, gap))
        while x < W:
            h, by = int(rng.integers(hmin, hmax + 1)), int(base_y[x]) + 1
            if by < HORIZON + 1:
                for r in range(h):
                    y = by - h + r
                    hw = 0 if r == 0 else 1 + int(r * 0.27)
                    for xx in range(x - hw, x + hw + 1):
                        if 0 <= xx < W and 0 <= y < H:
                            mask[y, xx] = True
                            tone[y, xx] = 2 if xx < x - hw * .3 else (0 if xx > x + hw * .3 else 1)
                            snow[y, xx] = (r % 3 == 0)
            x += int(rng.integers(gap // 2 + 2, gap + 4))
        return mask, tone, snow

    # ------------------------------------------------------------------- tree
    def _build_tree(self, rng):
        m = np.zeros((H, W), bool)
        for y in range(52, 141):                                     # trunk with root flare
            cx = TX + 2 * math.sin(y * .05)
            hw = 4.5 + max(0, y - 66) * .07 + max(0, y - 128) * .45
            m[y, int(cx - hw):int(cx + hw) + 1] = True

        # the big swing branch (quadratic bezier) - remember its underside
        P0, P1, P2 = np.array([TX - 3, 92.]), np.array([TX - 35, 86.]), np.array([176., 60.])
        bx, by = [], []
        for s in np.linspace(0, 1, 90):
            pt = (1 - s) ** 2 * P0 + 2 * (1 - s) * s * P1 + s * s * P2
            th = 6.5 - 3.2 * s
            disc(m, pt[0], pt[1], th / 2)
            bx.append(pt[0])
            by.append(pt[1] + th / 2)
        o = np.argsort(bx)
        self.bx, self.by = np.array(bx)[o], np.array(by)[o]

        tips = [(180., 48.)]

        def grow(x, y, ang, length, thick, depth):
            for _ in range(int(length)):
                ang += rng.normal(0, .05)
                x, y = x + math.cos(ang), y + math.sin(ang)
                disc(m, x, y, thick / 2)
            if depth <= 0 or thick < 1.3:
                tips.append((x, y))
                return
            for k in range(2 + (rng.random() < .25)):
                da = rng.uniform(.35, .8) * (1 if k % 2 == 0 else -1)
                grow(x, y, ang + da, length * rng.uniform(.68, .82), thick * .7, depth - 1)

        grow(TX + 1, 60, -math.pi / 2, 14, 7, 5)
        grow(TX + 2, 70, -math.pi / 2 + .95, 22, 4.6, 4)
        grow(TX - 2, 72, -math.pi / 2 - .95, 22, 4.6, 4)
        self.tree_mask = m

        # bark colours: noisy vertical streaks, lit from the left
        bn = norm(value_noise(H, W, 2.2, 9, rng))
        tone = np.where(bn > .64, 2, np.where(bn > .36, 1, 0))
        tone[m & ~np.roll(m, 1, 1)] = 2
        tone[m & ~np.roll(m, -1, 1)] = 0
        outline = dilate(m) & ~m
        self.st_mask = m | outline
        self.st_col = np.zeros((H, W, 3), np.float32)
        self.st_col[m] = BARK[tone][m]
        self.st_col[outline] = OUTLINE
        self.cap_cand = m & ~np.roll(m, 2, 0)
        self.cap_noise = rng.random((H, W))

        # leaf clusters sit on every branch tip
        clusters = [(tx, ty, 13, 10, 1.0) for tx, ty in tips if ty < 90]
        clusters += [(TX, 48, 30, 11, .7), (TX + 20, 45, 22, 11, .6)]
        lx, ly, tone_l = [], [], []
        for cx, cy, rx, ry, dens in clusters:
            n = int(.42 * math.pi * rx * ry * dens)
            r = np.sqrt(rng.random(n))
            a = rng.random(n) * 6.283
            px, py = cx + rx * r * np.cos(a), cy + ry * r * np.sin(a)
            shade = .5 - .35 * (py - cy) / ry - .15 * (px - cx) / rx + rng.normal(0, .17, n)
            lx.append(px)
            ly.append(py)
            tone_l.append(np.digitize(shade, [.32, .62]))
        lx, ly, tone_l = np.concatenate(lx), np.concatenate(ly), np.concatenate(tone_l)
        o = np.argsort(ly)
        self.lx = np.clip(np.rint(lx[o]), 1, W - 3).astype(int)
        self.ly = np.clip(np.rint(ly[o]), 1, H - 3).astype(int)
        self.l_tone = tone_l[o]
        n = len(self.lx)
        self.l_thr, self.l_var, self.l_rag = rng.random(n), rng.random(n), rng.random(n) < .35

    # ----------------------------------------------------------------- canopy
    def draw_canopy(self, t, P, fgc, fgm):
        idx = np.nonzero(self.l_thr < float(P['density']))[0]
        self.vis_idx = idx
        if len(idx) == 0:
            return
        x = self.lx[idx] + np.rint(np.sin(t * 1.0 + self.lx[idx] * .035 + self.ly[idx] * .05) * 1.2).astype(int)
        y = self.ly[idx] + np.rint(np.sin(t * .8 + self.lx[idx] * .05) * .6).astype(int)
        tone = self.l_tone[idx]
        isb = (self.l_var[idx] < float(P['variation']))[:, None]
        col = np.where(isb, P['leaf_b'][tone], P['leaf_a'][tone])
        rag = self.l_rag[idx]
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            sel = ~rag if (ox, oy) == (1, 1) else slice(None)
            xx, yy = np.clip(x[sel] + ox, 0, W - 1), np.clip(y[sel] + oy, 0, H - 1)
            fgc[yy, xx] = col[sel]
            fgm[yy, xx] = True

    # ------------------------------------------------------------------ swing
    def draw_swing(self, t, snow, fgc, fgm):
        A = .42 + .08 * math.sin(t * .13)
        th = A * math.sin(t * 2 * math.pi / 3.4) + .03 * math.sin(t * 1.3)
        self.swing_theta = th
        ends = []
        for px in (SW_X - 6, SW_X + 6):
            ty = float(np.interp(px, self.bx, self.by)) - 1
            ex, ey = px + SW_L * math.sin(th), ty + SW_L * math.cos(th)
            draw_line(fgc, fgm, px, ty, ex, ey, (214, 170, 104))
            draw_line(fgc, fgm, px + 1, ty, ex + 1, ey, (92, 62, 38))
            ends.append((ex, ey))
        (xl, yl), (xr, yr) = ends
        for k, c in enumerate(((214, 166, 100), (170, 118, 70), (128, 86, 50), (84, 56, 38))):
            draw_line(fgc, fgm, xl - 1, yl + k, xr + 2, yr + k, c)
        if snow > .55:
            draw_line(fgc, fgm, xl - 1, yl - 1, xr + 2, yr - 1, SNOW_COL)

    # -------------------------------------------------------------- particles
    def update_particles(self, t, dt, P):
        r = self.rng
        # falling leaves / petals shed by the canopy
        self.fall_acc += dt * 9.0 * float(P['fall'])
        while self.fall_acc >= 1:
            self.fall_acc -= 1
            if len(self.vis_idx) and len(self.leaves) < 140:
                i = int(r.choice(self.vis_idx))
                x, y = float(self.lx[i]), float(self.ly[i])
                lt = int(self.land_top[min(int(x), W - 1)])
                ty = r.uniform(HORIZON + 8, lt + 24)
                self.leaves.append(dict(x=x, y=y, ty=ty, ph=r.random() * 6.28, var=r.random(),
                                        tone=int(r.integers(1, 3)), rest=0.0, water=ty < lt - 1))
        keep = []
        for lf in self.leaves:
            if lf['rest'] > 0:
                lf['rest'] -= dt
                if lf['rest'] <= 0:
                    continue
            else:
                lf['y'] += (12 + 4 * math.sin(lf['ph'])) * dt
                lf['x'] += (math.sin(t * 1.7 + lf['ph']) * 9 + 3) * dt
                if lf['y'] >= lf['ty']:
                    lf['rest'] = r.uniform(4, 8)
                    if lf['water']:
                        self.ripples.append([lf['x'], lf['ty'], 0.0, 2.6])
            keep.append(lf)
        self.leaves = keep
        # ambient lake ripples
        self.rip_acc += dt * 1.1
        while self.rip_acc >= 1:
            self.rip_acc -= 1
            for _ in range(6):
                x, y = r.uniform(8, W - 8), r.uniform(HORIZON + 6, H - 20)
                if y < self.land_top[int(x)] - 4:
                    self.ripples.append([x, y, 0.0, r.uniform(2.4, 3.8)])
                    break
        for rp in self.ripples:
            rp[2] += dt
        self.ripples = [rp for rp in self.ripples if rp[2] < rp[3]]
        # snow
        z = self.sn_z
        self.sn_y += (7 + 16 * z) * dt
        self.sn_x += (np.sin(t * .6 + self.sn_ph) * 5 - 4) * z * dt
        gone = self.sn_y >= H
        self.sn_y[gone] = -2
        self.sn_x[gone] = r.random(int(gone.sum())) * W
        self.sn_x %= W

    # ----------------------------------------------------------------- render
    def render(self, t, p, dt):
        P = season_params(p)
        snow, dens = float(P['snow_ground']), float(P['density'])
        sun_col, sy = P['sun'], float(P['sun_y'])
        self.update_particles(t, dt, P)

        # ===== sky (dithered gradient), sun, clouds ========================
        q = np.floor(np.clip(YYf / HORIZON, 0, 1) * 9 + BAY) / 9
        img = lerp(P['sky_top'], P['sky_bot'], q[..., None]).astype(np.float32)
        d = np.hypot(XXf - SUN_X, YYf - sy)
        gq = np.floor(np.clip(1 - d / 58, 0, 1) ** 2 * 5 + BAY) / 5
        img = lerp(img, lerp(sun_col, 255.0, .55), gq[..., None] * .6)
        img[d < 6.5] = sun_col
        img[d < 4] = lerp(sun_col, 255.0, .6)

        cn = np.roll(self.cloud_n, int(t * 1.8), axis=1)
        cm = (cn > float(P['cloud_thr']) + (YYf / HORIZON) * .10) & (YY < HORIZON - 6)
        lite = np.clip((cn - np.roll(cn, -2, 0)) * 9 + .5 + (cn - float(P['cloud_thr'])) * 2, 0, .999)
        img[cm] = P['cloud'][(lite * 3).astype(int)][cm]

        # ===== far hills + pines, mist =====================================
        haze = lerp(P['sky_bot'], 255.0, .35)
        for ridge, base, pines, mist in ((self.far_y, P['hill_far'], self.pf, .55), (self.near_y, P['hill_near'], self.pn, .3)):
            qh = np.floor(np.clip((YYf - ridge) / 22, 0, 1) * 3 + BAY) / 3
            col = lerp(base, haze, mist * qh[..., None])
            col = lerp(col, SNOW_COL, snow * .65 * ((YYf - ridge) < 2)[..., None])
            m = (YYf >= ridge) & (YY < HORIZON)
            img[m] = col[m]
            pm, pt, ps = pines
            pc = P['pine'][pt]
            pc = lerp(pc, SNOW_COL, (snow * .85 * ps)[..., None])
            if mist > .5:
                pc = lerp(pc, haze, .45)
            img[pm] = pc[pm]
        hz = np.where(YY < HORIZON, np.exp(-(HORIZON - YYf) / 9.0) * .45, 0)
        hq = np.floor(hz * 4 + BAY) / 4
        img = lerp(img, lerp(P['sky_bot'], 255.0, .3), hq[..., None] * .6)

        # ===== foreground object layer: trunk, canopy, swing ===============
        fgc, fgm = self.st_col.copy(), self.st_mask.copy()
        if snow > .02:
            fgc[self.cap_cand & (self.cap_noise < snow * 1.05)] = SNOW_COL
        self.draw_canopy(t, P, fgc, fgm)
        self.draw_swing(t, snow, fgc, fgm)
        upper = img.copy()
        upper[fgm] = fgc[fgm]                       # what the lake will mirror

        # ===== lake: mirrored scene + drifting streaks + glitter ===========
        rows = slice(HORIZON, H)
        v = YYf[rows] - HORIZON
        xs_ = XX[rows]
        dx = np.rint(np.sin(v * .85 + t * 1.7 + XXf[rows] * .045) * (.6 + v * .035)).astype(int)
        dy = np.rint(np.sin(v * .5 - t * 1.2 + XXf[rows] * .09) * .9).astype(int)
        sy_ = np.clip(HORIZON - 1 - v.astype(int) + dy, 0, H - 1)
        refl = upper[sy_, np.clip(xs_ + dx, 0, W - 1)]
        depth = np.clip(v / 48, 0, 1)
        dq = np.floor(depth * 6 + BAY[rows]) / 6
        wbase = lerp(P['water_lite'], P['water_deep'], np.clip(dq, 0, 1)[..., None])
        col = lerp(refl, wbase, (.28 + .42 * depth)[..., None])
        ridx = (np.sqrt(v[:, 0]) * 6).astype(int) % 64
        offs = (t * (3 + (ridx % 4) * 1.5) * np.where(ridx % 2 == 0, 1, -1)).astype(int)
        wn = self.water_n[ridx[:, None], (xs_ + offs[:, None]) % W]
        wl = lerp(P['water_lite'], 255.0, .5)
        col = lerp(col, wl, ((wn > .74) * .45)[..., None])
        col = np.where((wn < .20)[..., None], col * .88, col)
        gx = np.abs(XXf[rows] - SUN_X)
        gw = 6 + v * .5
        glit = ((wn > .55) & (gx < gw)) * np.clip(1 - gx / gw, 0, 1) * (1 - depth * .5)
        col = lerp(col, lerp(sun_col, 255.0, .4), (glit * .85)[..., None])
        spk = np.random.default_rng(int(t * 8)).random(v.shape) < .012 * (gx < 40)
        col[spk] = 255
        rip = np.zeros((H, W), np.float32)
        for cx, cy, age, life in self.ripples:
            r_, inten = 2 + age * 6.5, max(0.0, 1 - age / life)
            y0, y1 = max(HORIZON, int(cy - r_ * .4 - 3)), min(H, int(cy + r_ * .4 + 4))
            x0, x1 = max(0, int(cx - r_ - 3)), min(W, int(cx + r_ + 4))
            if y1 <= y0 or x1 <= x0:
                continue
            dd = np.hypot(XXf[y0:y1, x0:x1] - cx, (YYf[y0:y1, x0:x1] - cy) / .4)
            ring = (np.abs(dd - r_) < .9) & (BAY[y0:y1, x0:x1] < inten)
            rip[y0:y1, x0:x1] = np.maximum(rip[y0:y1, x0:x1], ring * inten)
        col = lerp(col, wl, (rip[rows] * .6)[..., None])
        foam = (YY[rows] >= self.land_top[None, :] - 2) & self.WATER_S
        col = lerp(col, 255.0, (foam * (.25 + .2 * np.sin(t * 2 + XXf[rows] * .3)))[..., None])
        out = img
        out[HORIZON:][self.WATER_S] = col[self.WATER_S]

        # ===== shore / meadow / snow =======================================
        gcol = P['grass'][self.grass_tone]
        fac = 1 - .32 * dens * self.sh_x
        dm = np.roll(self.dap_n, (int(2 * math.sin(t * .5)), int(t * 2.2)), axis=(0, 1)) > .60
        fac = np.where(dm, 1 - .08 * dens * self.sh_x, fac) * self.fg_dark
        lcol = np.where((self.snow_n < snow * 1.1)[..., None], SNOW_PAL[self.snow_tone], gcol) * fac[..., None]
        e0 = self.LAND & (YY - self.land_top[None, :] < 1)
        e1 = self.LAND & (YY - self.land_top[None, :] == 1)
        mud = lerp(np.array((70, 52, 38), np.float32), np.array((186, 198, 220), np.float32), min(1.0, snow * 1.2))
        lcol[e0], lcol[e1] = mud, mud * 1.3
        out[self.LAND] = lcol[self.LAND]

        # reeds (cattails) and flowers
        reed_tip = lerp(np.array((120, 80, 46), np.float32), SNOW_COL, 1.0 if snow > .5 else 0.0)
        for k in range(10):
            sel = k < self.rh
            sway = np.rint(np.sin(t * 1.4 + self.rx * .3) * (k / 9) * 1.4).astype(int)
            xk = np.clip(self.rx + sway, 0, W - 1)
            yk = self.ry - k - 1
            c = np.where((k >= self.rh - 2)[:, None], reed_tip, P['grass'][2])
            out[yk[sel], xk[sel]] = c[sel]
        fv = self.f_thr < float(P['flowers'])
        out[self.fy[fv], self.fx[fv]] = self.f_col[fv]

        # ===== tree, canopy and swing in front =============================
        out[fgm] = fgc[fgm]

        # ===== falling leaves, snow ========================================
        for lf in self.leaves:
            isb = lf['var'] < float(P['variation'])
            c = (P['leaf_b'] if isb else P['leaf_a'])[lf['tone']]
            x, y = int(lf['x']), int(lf['y'])
            horiz = lf['rest'] > 0 or math.sin(t * 5 + lf['ph']) > 0
            for ox, oy in ((0, 0), (1, 0)) if horiz else ((0, 0), (0, 1)):
                if 0 <= x + ox < W and 0 <= y + oy < H:
                    out[y + oy, x + ox] = c
        n = int(float(P['snow_fall']) * len(self.sn_x))
        if n:
            z = self.sn_z[:n, None]
            fx_, fy_ = self.sn_x[:n].astype(int) % W, self.sn_y[:n].astype(int)
            ok = (fy_ >= 0) & (fy_ < H - 1)
            fc = lerp(np.array((196, 212, 236), np.float32), SNOW_COL, z)
            out[fy_[ok], fx_[ok]] = fc[ok]
            big = ok & (self.sn_z[:n] > .8)
            out[fy_[big], np.minimum(fx_[big] + 1, W - 1)] = SNOW_COL
            out[np.minimum(fy_[big] + 1, H - 1), fx_[big]] = SNOW_COL

        # ===== sunbeams filtering through the branches (additive) ==========
        ang = np.arctan2(YYf - sy, XXf - SUN_X)
        b = .5 + .5 * np.sin(ang * 22 + 2.2 * np.sin(ang * 5 + t * .25) + t * .18)
        b = np.clip((b - .55) * 3, 0, 1)
        fade = np.clip(1 - np.hypot(XXf - SUN_X, YYf - sy) / 190, 0, 1) ** 1.2
        bq = np.floor(b * fade * (.75 + .25 * math.sin(t * .5)) * 4 + BAY) / 4
        out = out + sun_col * (bq * float(P['beam']) * 1.1)[..., None]

        return (np.clip(out, 0, 255).astype(np.uint8) & 0xF8)    # slightly reduced palette


# --------------------------------------------------------------------------- #
#  main loop
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--cycle", type=float, default=96.0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--shots", action="store_true")
    a = ap.parse_args()
    if a.shots:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((W * a.scale, H * a.scale), pygame.RESIZABLE)
    small = pygame.Surface((W, H))
    world = World()

    def blit(frame):
        pygame.surfarray.blit_array(small, frame.swapaxes(0, 1))
        sw, sh = screen.get_size()
        s = max(1, min(sw // W, sh // H))
        screen.fill((8, 8, 12))
        screen.blit(pygame.transform.scale(small, (W * s, H * s)), ((sw - W * s) // 2, (sh - H * s) // 2))
        pygame.display.flip()

    if a.shots:
        for k in range(4):
            t = 0.0
            for _ in range(160):
                t += .05
                frame = world.render(t, float(k), .05)
            pygame.surfarray.blit_array(small, frame.swapaxes(0, 1))
            pygame.image.save(pygame.transform.scale(small, (W * 3, H * 3)), f"shot_{SEASONS[k].lower()}.png")
        return

    clock = pygame.time.Clock()
    t, p, speed, paused, cap_t = 0.0, float(a.start % 4), 1.0, False, 0.0
    running = True
    while running:
        dt = min(clock.tick(60) / 1000.0, .05)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_RIGHT:
                    p += .5
                elif e.key == pygame.K_LEFT:
                    p -= .5
                elif e.key == pygame.K_UP:
                    speed = min(speed * 2, 16)
                elif e.key == pygame.K_DOWN:
                    speed = max(speed / 2, .125)
                elif e.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    p = float(e.key - pygame.K_1)
                elif e.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
                elif e.key == pygame.K_s:
                    pygame.image.save(small, "lakeside_swing_shot.png")
        t += dt
        if not paused:
            p += dt * 4.0 / a.cycle * speed
        blit(world.render(t, p, dt))
        cap_t += dt
        if cap_t > .3:
            cap_t = 0
            pygame.display.set_caption(f"Lakeside Swing - {SEASONS[int((p % 4) + .5) % 4]}"
                                       f"{'  [paused]' if paused else ''}  x{speed:g}")
    pygame.quit()


if __name__ == "__main__":
    main()
