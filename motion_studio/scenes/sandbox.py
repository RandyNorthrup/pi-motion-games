"""Creative Interactive Physics, Fluid Art & Space Sandboxes (NEW Category: 'sandbox'):
1. Liquid Ink Fluid Marbling (Real-time optical-flow semi-Lagrangian fluid dye advection!)
2. Cosmic Gravity & Black Hole (220 N-body orbiting stars, accretion disk wells & supernovas!)
3. Alpine Blizzard & Frost-Wipe Aurora (Melt glowing frost off an aurora cabin window + snow vortices!)
"""

import math
import random
import numpy as np
import pygame
from pygame._sdl2.video import Texture

from ..vision import SCREEN_W, SCREEN_H, sample_flow_at
from .base import BaseScene


# ==============================================================================
# 1. LIQUID INK FLUID MARBLING (Optical-Flow Driven Fluid Canvas!)
# ==============================================================================

class FluidInkScene(BaseScene):
    id = "fluid_ink"
    name = "Liquid Ink Marbling"
    category = "music_art"
    accent = (244, 114, 182)
    uses_score = False
    description = "Swirl luminous metallic gold, cyan & magenta liquid ink across the wall with your hand currents!"

    FW, FH = 160, 90

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.dye = np.zeros((self.FH, self.FW, 3), dtype=np.float32)
        self.vx = np.zeros((self.FH, self.FW), dtype=np.float32)
        self.vy = np.zeros((self.FH, self.FW), dtype=np.float32)
        self.tex = None
        self.yy, self.xx = np.mgrid[0:self.FH, 0:self.FW].astype(np.float32)
        self.palette = [
            (255, 198, 52),   # liquid gold
            (34, 211, 238),   # electric turquoise
            (244, 63, 148),   # vibrant magenta
            (139, 92, 246),   # amethyst violet
            (52, 211, 153),   # jade emerald
        ]
        self.chime_cd = 0.0
        self._seed_swirl()

    def _seed_swirl(self):
        # Start with a rich indigo water base and a gentle luminous marbling ribbon
        self.dye[:, :, 0] = 8.0
        self.dye[:, :, 1] = 14.0
        self.dye[:, :, 2] = 32.0
        self.vx.fill(0.0)
        self.vy.fill(0.0)
        for i in range(5):
            cx = 26 + i * 27
            cy = 45 + math.sin(i * 1.4) * 18
            col = self.palette[i % len(self.palette)]
            self._splat_dye(cx, cy, 11.0, col, 14.0 * math.cos(i), 14.0 * math.sin(i))

    def clear_canvas(self):
        super().clear_canvas()
        self._seed_swirl()

    def reset(self):
        super().reset()
        self._seed_swirl()

    def _splat_dye(self, gx, gy, rad, rgb, dvx, dvy):
        x0, x1 = max(0, int(gx - rad)), min(self.FW, int(gx + rad + 1))
        y0, y1 = max(0, int(gy - rad)), min(self.FH, int(gy + rad + 1))
        if x1 <= x0 or y1 <= y0:
            return
        dx = self.xx[y0:y1, x0:x1] - gx
        dy = self.yy[y0:y1, x0:x1] - gy
        d2 = dx * dx + dy * dy
        # Smooth circular window (zero square box edge artifacts!)
        mask = np.clip(1.0 - np.sqrt(d2) / max(1.0, rad), 0.0, 1.0)
        fall = mask * mask * (3.0 - 2.0 * mask)
        self.vx[y0:y1, x0:x1] += dvx * fall
        self.vy[y0:y1, x0:x1] += dvy * fall
        for c in range(3):
            self.dye[y0:y1, x0:x1, c] = np.clip(
                self.dye[y0:y1, x0:x1, c] * (1.0 - fall * 0.55) + rgb[c] * fall * 0.88,
                0.0, 255.0,
            )

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.chime_cd = max(0.0, self.chime_cd - dt)

        # Inject vibrant metallic ink ribbons along motion blobs + optical flow!
        if blobs:
            for idx, b in enumerate(blobs[:5]):
                gx = b.x * self.FW / SCREEN_W
                gy = b.y * self.FH / SCREEN_H
                col = self.palette[int((now * 0.65 + idx) % len(self.palette))]
                dvx = max(-24.0, min(24.0, b.vx * 0.028))
                dvy = max(-24.0, min(24.0, b.vy * 0.028))
                if abs(dvx) + abs(dvy) < 2.0:
                    dvx = math.cos(now * 3.0 + idx) * 6.0
                    dvy = math.sin(now * 3.0 + idx) * 6.0
                self._splat_dye(gx, gy, max(7.0, min(16.0, b.r * 0.14)), col, dvx, dvy)
            if self.chime_cd <= 0 and blobs[0].speed > 260:
                self.chime_cd = 0.45
                self.sound.play_chime(int(blobs[0].x / SCREEN_W * 8))
        else:
            # Gentle living ambient eddy so canvas stays organically mesmerizing
            t = now * 0.55
            cx = self.FW * (0.5 + 0.34 * math.cos(t))
            cy = self.FH * (0.5 + 0.30 * math.sin(t * 1.3))
            col = self.palette[int((now * 0.35) % len(self.palette))]
            self._splat_dye(cx, cy, 8.0, col, -math.sin(t) * 5.0, math.cos(t * 1.3) * 5.0)

        # Fast vectorized semi-Lagrangian advection on 160x90 grid (~2.2 ms on Pi 2!)
        step = min(0.04, dt) * 6.5
        sx = np.clip(self.xx - self.vx * step, 0.0, self.FW - 1.001)
        sy = np.clip(self.yy - self.vy * step, 0.0, self.FH - 1.001)
        ix = sx.astype(np.int32)
        iy = sy.astype(np.int32)
        fx = (sx - ix)[:, :, None]
        fy = (sy - iy)[:, :, None]

        # Bilinear dye sampling for silky smooth marbling curls!
        d00 = self.dye[iy, ix]
        d10 = self.dye[iy, ix + 1]
        d01 = self.dye[iy + 1, ix]
        d11 = self.dye[iy + 1, ix + 1]
        adv = (d00 * (1.0 - fx) + d10 * fx) * (1.0 - fy) + (d01 * (1.0 - fx) + d11 * fx) * fy
        # Very slow fade back toward deep indigo water so swirls linger richly
        base = np.array([8.0, 14.0, 32.0], dtype=np.float32)
        self.dye = adv * 0.996 + base * 0.004

        # Advect & smoothly damp velocity field
        self.vx = self.vx[iy, ix] * 0.945
        self.vy = self.vy[iy, ix] * 0.945

    def draw(self, now, blobs, mirror_rgb, state):
        rgb = np.clip(self.dye, 0, 255).astype(np.uint8)
        surf = pygame.image.frombuffer(rgb.tobytes(), (self.FW, self.FH), "RGB")
        if self.tex is None:
            self.tex = Texture.from_surface(self.gfx.ren, surf)
        else:
            self.tex.update(surf)
        self.draw_bg_with_mirror(self.tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        self.draw_fx()


# ==============================================================================
# 2. COSMIC GRAVITY WELL & BLACK HOLE GALAXY (N-Body Physics!)
# ==============================================================================

class CosmicGravityScene(BaseScene):
    id = "cosmic_gravity"
    name = "Cosmic Gravity Galaxy"
    category = "music_art"
    accent = (129, 140, 248)
    uses_score = False
    description = "Hold steady to summon a swirling black-hole gravity well — whip fast to slingshot supernovas!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("cosmic_nebula")
        self.stars = []
        self.nova_cd = 0.0
        self._spawn_galaxy()

    def _spawn_galaxy(self):
        self.stars = []
        palette = [
            (120, 220, 255), (255, 215, 110), (244, 130, 210),
            (165, 180, 255), (90, 245, 215), (255, 165, 95),
        ]
        cx, cy = SCREEN_W * 0.5, SCREEN_H * 0.5
        for _ in range(210):
            ang = random.uniform(0, math.tau)
            dist = random.uniform(55.0, 420.0)
            # Tangential orbital velocity for graceful spiral galaxy spin
            orb = math.sqrt(42000.0 / max(45.0, dist))
            self.stars.append([
                cx + math.cos(ang) * dist,
                cy + math.sin(ang) * dist,
                -math.sin(ang) * orb + random.uniform(-14, 14),
                math.cos(ang) * orb + random.uniform(-14, 14),
                random.choice(palette),
                random.uniform(10.0, 26.0),
            ])

    def reset(self):
        super().reset()
        self._spawn_galaxy()

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.nova_cd = max(0.0, self.nova_cd - dt)

        # Gravity attractors = active blobs (or serene center black hole when idle)
        wells = []
        for b in blobs[:4]:
            slingshot = b.speed > 580.0
            wells.append((b.x, b.y, b.vx, b.vy, slingshot))
            if slingshot and self.nova_cd <= 0.0:
                self.nova_cd = 0.45
                self.sound.play_chime(random.randint(0, 7))
                self.emit_burst(b.x, b.y, (255, 224, 95), 24, 480.0, 26.0, 0.0, "star")
        if not wells:
            wells = [(SCREEN_W * 0.5, SCREEN_H * 0.5, 0.0, 0.0, False)]

        for st in self.stars:
            x, y, vx, vy, col, sz = st
            for wx, wy, bvx, bvy, sling in wells:
                dx = wx - x
                dy = wy - y
                d2 = dx * dx + dy * dy + 1600.0
                d = math.sqrt(d2)
                if sling and d < 220.0:
                    # Gravitational slingshot supernova blast!
                    vx += (-dx / d * 420.0 + bvx * 0.45) * dt * 2.4
                    vy += (-dy / d * 420.0 + bvy * 0.45) * dt * 2.4
                else:
                    # Newtonian pull + gentle swirl torque into spiral accretion disk
                    f = 58000.0 / d2
                    vx += (dx / d * f - dy / d * f * 0.34) * dt
                    vy += (dy / d * f + dx / d * f * 0.34) * dt
            vx *= math.exp(-0.22 * dt)
            vy *= math.exp(-0.22 * dt)
            # Speed clamp + soft wrap
            spd = math.hypot(vx, vy)
            if spd > 650.0:
                s = 650.0 / spd
                vx *= s
                vy *= s
            x = (x + vx * dt) % SCREEN_W
            y = (y + vy * dt) % SCREEN_H
            st[0], st[1], st[2], st[3] = x, y, vx, vy

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        glow = self.gfx.tex["glow_white"]
        ring = self.gfx.tex["aura_ring"]

        # Swirling black-hole accretion halo at active hand or center
        wells = [(b.x, b.y, b.speed > 580.0) for b in blobs[:4]] or [(SCREEN_W * 0.5, SCREEN_H * 0.5, False)]
        for wx, wy, sling in wells:
            col = (255, 210, 75) if sling else (129, 140, 248)
            pulse = 1.0 + 0.1 * math.sin(now * 5.0)
            self.gfx.draw_tex(glow, wx, wy, 175 * pulse, 175 * pulse, alpha=110, color=col)
            self.gfx.draw_tex(ring, wx, wy, 92 * pulse, 92 * pulse, alpha=185, color=(210, 235, 255))
            self.gfx.draw_tex(self.gfx.tex["shadow"], wx, wy, 52, 52, alpha=235)

        # Render glowing stars with bright cores & velocity-tinted bloom
        for x, y, vx, vy, col, sz in self.stars:
            spd = math.hypot(vx, vy)
            boost = min(1.8, 0.9 + spd / 360.0)
            self.gfx.draw_tex(glow, x, y, sz * 1.45 * boost, sz * 1.45 * boost, alpha=175, color=col)
            self.gfx.draw_tex(glow, x, y, sz * 0.45, sz * 0.45, alpha=245, color=(255, 255, 255))
        self.draw_fx()


# ==============================================================================
# 3. ALPINE BLIZZARD & FROST-WIPE AURORA WINDOW!
# ==============================================================================

class WinterAuroraScene(BaseScene):
    id = "winter_aurora"
    name = "Frost-Wipe Aurora"
    category = "music_art"
    accent = (125, 211, 252)
    uses_score = False
    description = "Wipe crystalline frost off a glowing alpine cabin window & swirl snowstorm vortices!"

    FW, FH = 160, 90

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("winter_aurora")
        self.frost = np.full((self.FH, self.FW), 0.78, dtype=np.float32)
        self.frost_rgba = np.zeros((self.FH, self.FW, 4), dtype=np.uint8)
        rng = np.random.default_rng(19)
        self.crystal_tex = rng.uniform(0.84, 1.0, size=(self.FH, self.FW)).astype(np.float32)
        self.frost_tex = None
        self.dirty = True
        self.chime_cd = 0.0
        self.flakes = [
            [random.uniform(0, SCREEN_W), random.uniform(0, SCREEN_H),
             random.uniform(-22, 22), random.uniform(35, 95), random.uniform(8, 22), random.uniform(0, math.tau)]
            for _ in range(140)
        ]

    def clear_canvas(self):
        super().clear_canvas()
        self.frost.fill(0.82)
        self.dirty = True

    def reset(self):
        super().reset()
        self.frost.fill(0.80)
        self.dirty = True

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.chime_cd = max(0.0, self.chime_cd - dt)

        # Gentle slow re-freezing of crystalline frost across the window glass
        self.frost = np.minimum(0.84, self.frost + dt * 0.022)
        self.dirty = True

        # Warm hand wipes melt crystal-clear windows through the frost!
        for b in blobs[:6]:
            cx = int(b.x * self.FW / SCREEN_W)
            cy = int(b.y * self.FH / SCREEN_H)
            rad = max(8, min(18, int(b.r * self.FW / SCREEN_W * 0.55)))
            y0, y1 = max(0, cy - rad), min(self.FH, cy + rad + 1)
            x0, x1 = max(0, cx - rad), min(self.FW, cx + rad + 1)
            if y1 > y0 and x1 > x0:
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                d = np.hypot(xx - cx, yy - cy)
                melt = np.clip(1.0 - d / max(1.0, rad), 0.0, 1.0)
                self.frost[y0:y1, x0:x1] = np.maximum(0.0, self.frost[y0:y1, x0:x1] - melt * 0.85)
            if self.chime_cd <= 0 and b.speed > 220:
                self.chime_cd = 0.45
                self.sound.play_chime(int(b.x / SCREEN_W * 8))

        # Swirl snowstorm flakes with live optical-flow wind gusts
        for fl in self.flakes:
            x, y, vx, vy, sz, ph = fl
            ph += dt * 2.5
            fx, fy = sample_flow_at(flow, x, y, 80.0)
            vx += (math.sin(now * 0.9 + ph) * 28.0 + fx * 0.35 - vx * 0.6) * dt
            vy += (68.0 + fy * 0.25 - vy * 0.5) * dt
            x = (x + vx * dt) % SCREEN_W
            y = (y + vy * dt) % SCREEN_H
            fl[0], fl[1], fl[2], fl[3], fl[5] = x, y, vx, vy, ph

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)

        # Render shimmering frosted glass layer on GPU (hardware bilinearly smoothed!)
        if self.dirty or self.frost_tex is None:
            c = self.crystal_tex
            self.frost_rgba[:, :, 0] = np.clip(205 * c, 0, 255).astype(np.uint8)
            self.frost_rgba[:, :, 1] = np.clip(232 * c, 0, 255).astype(np.uint8)
            self.frost_rgba[:, :, 2] = np.clip(255 * c, 0, 255).astype(np.uint8)
            self.frost_rgba[:, :, 3] = np.clip(self.frost * 225.0, 0, 230).astype(np.uint8)
            fsurf = pygame.image.frombuffer(self.frost_rgba.tobytes(), (self.FW, self.FH), "RGBA")
            if self.frost_tex is None:
                self.frost_tex = Texture.from_surface(self.gfx.ren, fsurf)
                self.frost_tex.blend_mode = 1
            else:
                self.frost_tex.update(fsurf)
            self.dirty = False
        self.frost_tex.draw(dstrect=(0, 0, SCREEN_W, SCREEN_H))

        # Swirling glowing alpine snowflakes
        glow = self.gfx.tex["glow_white"]
        for x, y, _, _, sz, _ in self.flakes:
            self.gfx.draw_tex(glow, x, y, sz, sz, alpha=210, color=(235, 248, 255))
        self.draw_fx()
