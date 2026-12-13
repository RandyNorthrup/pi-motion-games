"""Base Scene class, shared GPU particle emitter, fading decals, and floating popups."""

import math
import random
from dataclasses import dataclass

from ..vision import SCREEN_W, SCREEN_H


@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple
    size: float
    life: float
    max_life: float
    gravity: float = 0.0
    tex_key: str = "spark"
    angle: float = 0.0
    v_ang: float = 0.0


@dataclass
class Decal:
    x: float
    y: float
    size: float
    color: tuple
    angle: float
    life: float
    max_life: float
    tex_key: str = "splat"


@dataclass
class Popup:
    x: float
    y: float
    text: str
    color: tuple
    life: float
    max_life: float = 0.9


class BaseScene:
    id = "base"
    name = "Base"
    category = "arcade"  # sports | arcade | pets | zen
    accent = (34, 211, 238)
    uses_score = True
    description = ""

    def __init__(self, gfx, sound):
        self.gfx = gfx
        self.sound = sound
        self.sparks = []
        self.decals = []
        self.popups = []
        self.score = 0
        self.combo = 0
        self.best = 0
        self.last_score_ts = 0.0

    def reset(self):
        self.sparks.clear()
        self.decals.clear()
        self.popups.clear()
        self.score = 0
        self.combo = 0

    def clear_canvas(self):
        self.decals.clear()

    def add_score(self, pts: int, now: float, popup_pos=None, popup_color=None, label=None):
        if pts > 0:
            if now - self.last_score_ts < 2.2:
                self.combo += 1
            else:
                self.combo = 1
            self.last_score_ts = now
            mult = min(5, 1 + self.combo // 3)
            total = pts * mult
            self.score += total
            if self.score > self.best:
                self.best = self.score
            txt = label or f"+{total}"
        else:
            self.combo = 0
            self.score = max(0, self.score + pts)
            txt = label or str(pts)
        if popup_pos is not None:
            self.popups.append(Popup(popup_pos[0], popup_pos[1], txt, popup_color or self.accent, 0.9))

    def emit_burst(self, x, y, color, count=14, speed=320.0, size=24.0, gravity=180.0, tex_key="spark"):
        for _ in range(count):
            ang = random.uniform(0, math.tau)
            spd = random.uniform(speed * 0.28, speed)
            life = random.uniform(0.32, 0.72)
            self.sparks.append(Spark(
                x, y, math.cos(ang) * spd, math.sin(ang) * spd,
                color, random.uniform(size * 0.65, size * 1.25), life, life,
                gravity=gravity, tex_key=tex_key,
                angle=random.uniform(0, 360), v_ang=random.uniform(-320, 320),
            ))

    def add_decal(self, x, y, color, size=92.0, life=9.0, tex_key="splat"):
        self.decals.append(Decal(x, y, size, color, random.uniform(0, 360), life, life, tex_key))
        if len(self.decals) > 28:
            self.decals.pop(0)

    def update_fx(self, dt: float, now: float):
        if self.combo > 0 and now - self.last_score_ts > 2.4:
            self.combo = 0

        next_s = []
        for p in self.sparks:
            p.life -= dt
            if p.life <= 0:
                continue
            p.vy += p.gravity * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.96
            p.angle += p.v_ang * dt
            next_s.append(p)
        self.sparks = next_s[-180:]

        next_d = []
        for d in self.decals:
            d.life -= dt
            if d.life > 0:
                next_d.append(d)
        self.decals = next_d

        next_pop = []
        for pop in self.popups:
            pop.life -= dt
            if pop.life > 0:
                pop.y -= 58.0 * dt
                next_pop.append(pop)
        self.popups = next_pop

    def draw_decals(self):
        for d in self.decals:
            alpha = int(min(1.0, d.life / 2.0) * 185)
            self.gfx.draw_tex(self.gfx.tex[d.tex_key], d.x, d.y, d.size, d.size,
                              angle=d.angle, alpha=alpha, color=d.color)

    def draw_fx(self):
        for p in self.sparks:
            frac = p.life / p.max_life
            sz = max(4, p.size * (0.35 + 0.65 * frac))
            self.gfx.draw_tex(self.gfx.tex[p.tex_key], p.x, p.y, sz, sz,
                              angle=p.angle, alpha=int(frac * 255), color=p.color)
        for pop in self.popups:
            self.gfx.draw_text(pop.text, pop.x, pop.y, "md", pop.color, "center")

    def draw_bg_with_mirror(self, bg_tex, mirror_rgb, view_mode, mirror_alpha, tint=(255, 255, 255)):
        bg_tex.alpha = 255
        bg_tex.color = (255, 255, 255)
        bg_tex.draw(dstrect=(0, 0, SCREEN_W, SCREEN_H))
        if view_mode == "mirror" and mirror_rgb is not None:
            self.gfx.draw_eyetoy_mirror(mirror_rgb, mirror_alpha, tint)

    def update(self, dt: float, now: float, blobs, flow, state):
        pass

    def draw(self, now: float, blobs, mirror_rgb, state):
        pass
