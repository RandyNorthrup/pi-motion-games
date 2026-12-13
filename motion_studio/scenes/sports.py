"""Sports Motion Games — Real optical-flow velocity & 2D rigid-body physics:
1. Stadium Soccer (1v1 vs AI Goalie, real directional kick spin & goal nets)
2. Neon Air Hockey (High-speed puck, glowing rails, reactive AI opponent)
3. Glass Marbles Ring (12 jewel cat's-eye marbles, true elastic billiard collisions)
"""

import math
import random
import numpy as np
import pygame

from ..vision import SCREEN_W, SCREEN_H, sample_flow_at
from .base import BaseScene


# ==============================================================================
# 1. STADIUM SOCCER
# ==============================================================================

class SoccerScene(BaseScene):
    id = "soccer"
    name = "Stadium Soccer"
    category = "sports"
    accent = (52, 211, 153)
    description = "Kick the spinning soccer ball with real swipe velocity past the AI goalie!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("soccer", self._build_pitch_tex)
        self.ball_r = 38.0
        self.goal_top = 270.0
        self.goal_bot = 455.0
        self.left_line = 96.0
        self.right_line = SCREEN_W - 96.0
        self.top_line = 56.0
        self.bot_line = SCREEN_H - 54.0
        self.you_goals = 0
        self.cpu_goals = 0
        self.goal_banner = ""
        self.goal_banner_until = 0.0
        self.ai_y = (self.goal_top + self.goal_bot) * 0.5
        self.ai_x = self.right_line - 42.0
        self.kick_cd = 0.0
        self._kickoff()

    def _build_pitch_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        # Alternating mowed-grass turf stripes with subtle organic grain
        stripe_w = 80
        for i in range(0, SCREEN_W, stripe_w):
            col = (34, 118, 56) if (i // stripe_w) % 2 == 0 else (28, 104, 49)
            pygame.draw.rect(s, col, (i, 0, stripe_w, SCREEN_H))
        # Subtle grass texture noise
        rng = np.random.default_rng(11)
        arr = pygame.surfarray.pixels3d(s)
        noise = rng.integers(-6, 7, size=(SCREEN_W, SCREEN_H, 1), dtype=np.int16)
        arr[:] = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        del arr

        # Crisp white pitch lines
        lc = (232, 246, 236)
        rect = pygame.Rect(78, 72, SCREEN_W - 156, SCREEN_H - 102)
        pygame.draw.rect(s, lc, rect, 4)
        cx, cy = SCREEN_W // 2, (72 + SCREEN_H - 30) // 2
        pygame.draw.line(s, lc, (cx, 72), (cx, SCREEN_H - 30), 4)
        pygame.draw.circle(s, lc, (cx, cy), 92, 4)
        pygame.draw.circle(s, lc, (cx, cy), 8)
        # Penalty boxes
        pygame.draw.rect(s, lc, (78, 155, 165, 450), 4)
        pygame.draw.rect(s, lc, (SCREEN_W - 78 - 165, 155, 165, 450), 4)
        # Goal cages with net hatching
        for gx, _side in ((16, 0), (SCREEN_W - 78, 1)):
            grect = pygame.Rect(gx, 215, 62, 330)
            pygame.draw.rect(s, (18, 52, 32), grect)
            for ny in range(225, 545, 22):
                pygame.draw.line(s, (180, 205, 195), (gx, ny), (gx + 62, ny), 1)
            for nx in range(gx + 12, gx + 62, 16):
                pygame.draw.line(s, (180, 205, 195), (nx, 215), (nx, 545), 1)
            pygame.draw.rect(s, (245, 250, 255), grect, 5)
        return self.gfx.make_tex(s)

    def _kickoff(self, toward_right=True):
        self.bx = SCREEN_W * 0.44 if toward_right else SCREEN_W * 0.56
        self.by = (self.top_line + self.bot_line) * 0.5 + random.uniform(-45, 45)
        self.bvx = 0.0
        self.bvy = 0.0
        self.ball_ang = 0.0
        self.kick_cd = 0.3

    def reset(self):
        super().reset()
        self.you_goals = 0
        self.cpu_goals = 0
        self._kickoff()

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.kick_cd = max(0.0, self.kick_cd - dt)

        # AI Goalie smoothly tracks the ball inside the right goal mouth
        target_y = max(self.goal_top + 48, min(self.goal_bot - 48, self.by + self.bvy * 0.16))
        dy_ai = target_y - self.ai_y
        self.ai_y += max(-310 * dt, min(310 * dt, dy_ai * 5.0 * dt))

        # Kick interaction from real optical flow + overlapping blobs
        if self.kick_cd <= 0:
            fx, fy = sample_flow_at(flow, self.bx, self.by, 70.0)
            for b in blobs[:6]:
                dx = self.bx - b.x
                dy = self.by - b.y
                dist = math.hypot(dx, dy)
                if dist < self.ball_r + b.r * 0.85:
                    nx, ny = (dx / dist, dy / dist) if dist > 1 else (1.0, 0.0)
                    # Blend optical-flow swing direction with radial push away from player foot/hand
                    kvx = b.vx * 0.85 + fx * 0.45 + nx * 420.0
                    kvy = b.vy * 0.85 + fy * 0.45 + ny * 420.0
                    spd = math.hypot(kvx, kvy)
                    if spd < 340.0:
                        kvx = nx * 460.0
                        kvy = ny * 460.0
                    elif spd > 1250.0:
                        sc = 1250.0 / spd
                        kvx *= sc
                        kvy *= sc
                    self.bvx, self.bvy = kvx, kvy
                    self.kick_cd = 0.13
                    self.sound.play("kick")
                    self.emit_burst(self.bx - nx * 24, self.by - ny * 24, (190, 255, 200), 10, 240.0, 18.0)
                    break

        # AI Goalie collision
        dx_a = self.bx - self.ai_x
        dy_a = self.by - self.ai_y
        dist_a = math.hypot(dx_a, dy_a)
        if dist_a < self.ball_r + 42.0 and dist_a > 0.1:
            nx, ny = dx_a / dist_a, dy_a / dist_a
            self.bx = self.ai_x + nx * (self.ball_r + 43.0)
            self.by = self.ai_y + ny * (self.ball_r + 43.0)
            self.bvx = -abs(max(460.0, abs(self.bvx) * 0.92))
            self.bvy = ny * 380.0 + random.uniform(-140, 140)
            self.sound.play("kick")
            self.emit_burst(self.ai_x, self.ai_y, (255, 110, 160), 12, 260.0, 20.0)

        # Ball physics & turf roll friction
        self.bx += self.bvx * dt
        self.by += self.bvy * dt
        drag = math.exp(-1.25 * dt)
        self.bvx *= drag
        self.bvy *= drag
        spd = math.hypot(self.bvx, self.bvy)
        self.ball_ang = (self.ball_ang + spd * dt * 0.55 * (1 if self.bvx >= 0 else -1)) % 360.0

        # Top / bottom sidelines
        if self.by < self.top_line + self.ball_r:
            self.by = self.top_line + self.ball_r
            self.bvy = abs(self.bvy) * 0.82
            self.sound.play("clack")
        elif self.by > self.bot_line - self.ball_r:
            self.by = self.bot_line - self.ball_r
            self.bvy = -abs(self.bvy) * 0.82
            self.sound.play("clack")

        # Left / right endlines & goal detection
        in_goal_y = self.goal_top + 14 < self.by < self.goal_bot - 14
        if self.bx > self.right_line - self.ball_r:
            if in_goal_y:
                self.you_goals += 1
                self.add_score(100, now, (self.right_line - 120, self.by), (52, 211, 153), "GOAL!")
                self.goal_banner = f"GOAL!  YOU {self.you_goals} - {self.cpu_goals} CPU"
                self.goal_banner_until = now + 2.2
                self.sound.play("goal")
                self.emit_burst(self.right_line - 20, self.by, (52, 211, 153), 36, 460.0, 28.0, 140.0, "star")
                self._kickoff(toward_right=True)
            else:
                self.bx = self.right_line - self.ball_r
                self.bvx = -abs(self.bvx) * 0.82
                self.sound.play("clack")
        elif self.bx < self.left_line + self.ball_r:
            if in_goal_y:
                self.cpu_goals += 1
                self.goal_banner = f"CPU SCORES!  YOU {self.you_goals} - {self.cpu_goals} CPU"
                self.goal_banner_until = now + 2.2
                self.sound.play("bomb")
                self.emit_burst(self.left_line + 20, self.by, (251, 113, 133), 24, 360.0, 22.0)
                self._kickoff(toward_right=True)
            else:
                self.bx = self.left_line + self.ball_r
                self.bvx = abs(self.bvx) * 0.82
                self.sound.play("clack")

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        if state.show_aura:
            self.gfx.draw_motion_aura(blobs, (120, 255, 180))

        # AI Goalie glove/striker
        self.gfx.draw_tex(self.gfx.tex["shadow"], self.ai_x + 8, self.ai_y + 12, 84, 84, alpha=130)
        self.gfx.draw_tex(self.gfx.tex["mallet_ai"], self.ai_x, self.ai_y, 88, 88)
        self.gfx.draw_text("GK", self.ai_x, self.ai_y - 11, "sm", (255, 255, 255), "center", shadow=False)

        # Ball shadow + spinning soccer ball
        self.gfx.draw_tex(self.gfx.tex["shadow"], self.bx + 10, self.by + 16, 76, 54, alpha=145)
        self.gfx.draw_tex(self.gfx.tex["soccer_ball"], self.bx, self.by, 76, 76, angle=self.ball_ang)

        # Match score pill centered near top
        self.gfx.draw_text(f"YOU  {self.you_goals}  :  {self.cpu_goals}  CPU",
                           SCREEN_W * 0.5, 76, "lg", (255, 255, 255), "center")
        if now < self.goal_banner_until:
            self.gfx.draw_text(self.goal_banner, SCREEN_W * 0.5, SCREEN_H * 0.42, "xl", (255, 232, 80), "center")
        self.draw_fx()


# ==============================================================================
# 2. NEON AIR HOCKEY
# ==============================================================================

class AirHockeyScene(BaseScene):
    id = "air_hockey"
    name = "Neon Air Hockey"
    category = "sports"
    accent = (34, 211, 238)
    description = "High-speed neon air hockey table — smash bank shots past the AI striker!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("air_hockey", self._build_table_tex)
        self.L, self.R = 54.0, SCREEN_W - 54.0
        self.T, self.B = 56.0, SCREEN_H - 52.0
        self.goal_top, self.goal_bot = 258.0, 462.0
        self.puck_r = 28.0
        self.mal_r = 42.0
        self.p_score = 0
        self.ai_score = 0
        self.px, self.py = 240.0, (self.T + self.B) * 0.5
        self.pvx, self.pvy = 0.0, 0.0
        self.ax, self.ay = SCREEN_W - 210.0, (self.T + self.B) * 0.5
        self.avx, self.avy = 0.0, 0.0
        self.banner = ""
        self.banner_until = 0.0
        self.trail = []
        self._serve(1)

    def _build_table_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        s.fill((10, 14, 26))
        # Subtle recessed acrylic air-hole micro grid
        for x in range(74, SCREEN_W - 74, 26):
            for y in range(94, SCREEN_H - 54, 26):
                pygame.draw.circle(s, (22, 32, 52), (x, y), 2)
        cx, cy = SCREEN_W // 2, (74 + SCREEN_H - 34) // 2
        pygame.draw.line(s, (244, 63, 140), (cx, 74), (cx, SCREEN_H - 34), 3)
        pygame.draw.circle(s, (34, 211, 238), (cx, cy), 88, 3)
        pygame.draw.circle(s, (34, 211, 238), (cx, cy), 10)
        # Goal creases
        pygame.draw.arc(s, (34, 211, 238), (54 - 110, cy - 120, 220, 240), -math.pi / 2, math.pi / 2, 3)
        pygame.draw.arc(s, (244, 63, 140), (SCREEN_W - 54 - 110, cy - 120, 220, 240), math.pi / 2, 3 * math.pi / 2, 3)
        # Glowing rink border rails (with goal openings!)
        rail_c = (45, 212, 238)
        pygame.draw.line(s, rail_c, (54, 74), (SCREEN_W - 54, 74), 6)
        pygame.draw.line(s, rail_c, (54, SCREEN_H - 34), (SCREEN_W - 54, SCREEN_H - 34), 6)
        # Left goal walls
        pygame.draw.line(s, rail_c, (54, 74), (54, 265), 6)
        pygame.draw.line(s, rail_c, (54, 505), (54, SCREEN_H - 34), 6)
        pygame.draw.rect(s, (16, 48, 68), (12, 265, 42, 240))
        # Right goal walls
        pygame.draw.line(s, (244, 63, 140), (SCREEN_W - 54, 74), (SCREEN_W - 54, 265), 6)
        pygame.draw.line(s, (244, 63, 140), (SCREEN_W - 54, 505), (SCREEN_W - 54, SCREEN_H - 34), 6)
        pygame.draw.rect(s, (68, 16, 44), (SCREEN_W - 54, 265, 42, 240))
        return self.gfx.make_tex(s)

    def _serve(self, side=1):
        self.bx = SCREEN_W * 0.5 + side * 90
        self.by = (self.T + self.B) * 0.5 + random.uniform(-40, 40)
        self.bvx = side * -180.0
        self.bvy = random.uniform(-160, 160)
        self.trail.clear()

    def reset(self):
        super().reset()
        self.p_score = 0
        self.ai_score = 0
        self._serve(1)

    def _collide_mallet(self, mx, my, mvx, mvy, spark_col):
        dx = self.bx - mx
        dy = self.by - my
        dist = math.hypot(dx, dy)
        min_d = self.puck_r + self.mal_r
        if dist < min_d and dist > 0.1:
            nx, ny = dx / dist, dy / dist
            self.bx = mx + nx * (min_d + 2.0)
            self.by = my + ny * (min_d + 2.0)
            rel_vx = self.bvx - mvx
            rel_vy = self.bvy - mvy
            vn = rel_vx * nx + rel_vy * ny
            if vn < 0:
                self.bvx -= 1.85 * vn * nx
                self.bvy -= 1.85 * vn * ny
            self.bvx += mvx * 0.65 + nx * 180.0
            self.bvy += mvy * 0.65 + ny * 180.0
            spd = math.hypot(self.bvx, self.bvy)
            if spd > 1350.0:
                sc = 1350.0 / spd
                self.bvx *= sc
                self.bvy *= sc
            self.sound.play("clack")
            self.emit_burst(self.bx - nx * self.puck_r, self.by - ny * self.puck_r, spark_col, 10, 260.0, 16.0)

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return

        # Player striker follows strongest motion blob on the left half (or any blob clamped to left side)
        old_px, old_py = self.px, self.py
        left_blobs = [b for b in blobs if b.x < SCREEN_W * 0.62]
        chosen = left_blobs[0] if left_blobs else (blobs[0] if blobs else None)
        if chosen is not None:
            tx = max(self.L + self.mal_r, min(SCREEN_W * 0.5 - self.mal_r, chosen.x))
            ty = max(self.T + self.mal_r, min(self.B - self.mal_r, chosen.y))
            lerp = min(1.0, dt * 22.0)
            self.px += (tx - self.px) * lerp
            self.py += (ty - self.py) * lerp
        self.pvx = (self.px - old_px) / dt
        self.pvy = (self.py - old_py) / dt

        # AI striker defends right goal & counter-strikes when puck enters right half
        old_ax, old_ay = self.ax, self.ay
        if self.bx > SCREEN_W * 0.48:
            target_ax = max(SCREEN_W * 0.55, min(self.R - 65, self.bx - 12 if self.bvx < 40 else self.R - 95))
            target_ay = max(self.T + self.mal_r, min(self.B - self.mal_r, self.by + self.bvy * 0.12))
        else:
            target_ax = self.R - 105
            target_ay = (self.T + self.B) * 0.5 + (self.by - (self.T + self.B) * 0.5) * 0.45
        self.ax += max(-480 * dt, min(480 * dt, (target_ax - self.ax) * 7.0 * dt))
        self.ay += max(-480 * dt, min(480 * dt, (target_ay - self.ay) * 7.0 * dt))
        self.avx = (self.ax - old_ax) / dt
        self.avy = (self.ay - old_ay) / dt

        # Collisions & puck integration
        self._collide_mallet(self.px, self.py, self.pvx, self.pvy, (34, 211, 238))
        self._collide_mallet(self.ax, self.ay, self.avx, self.avy, (244, 63, 140))

        self.bx += self.bvx * dt
        self.by += self.bvy * dt
        drag = math.exp(-0.28 * dt)
        self.bvx *= drag
        self.bvy *= drag
        self.trail.append((self.bx, self.by))
        if len(self.trail) > 10:
            self.trail.pop(0)

        # Rails
        if self.by < self.T + self.puck_r:
            self.by = self.T + self.puck_r
            self.bvy = abs(self.bvy) * 0.94
            self.sound.play("clack")
        elif self.by > self.B - self.puck_r:
            self.by = self.B - self.puck_r
            self.bvy = -abs(self.bvy) * 0.94
            self.sound.play("clack")

        in_goal = self.goal_top + 10 < self.by < self.goal_bot - 10
        if self.bx > self.R - self.puck_r:
            if in_goal:
                self.p_score += 1
                self.add_score(100, now, (self.R - 110, self.by), (34, 211, 238), "SCORE!")
                self.sound.play("goal")
                self.emit_burst(self.R - 15, self.by, (34, 211, 238), 32, 420.0, 26.0, 0.0, "star")
                if self.p_score >= 7:
                    self.banner = "YOU WIN THE MATCH!"
                    self.p_score = self.ai_score = 0
                else:
                    self.banner = f"YOU SCORE!  {self.p_score} - {self.ai_score}"
                self.banner_until = now + 2.0
                self._serve(-1)
            else:
                self.bx = self.R - self.puck_r
                self.bvx = -abs(self.bvx) * 0.94
                self.sound.play("clack")
        elif self.bx < self.L + self.puck_r:
            if in_goal:
                self.ai_score += 1
                self.sound.play("bomb")
                self.emit_burst(self.L + 15, self.by, (244, 63, 140), 26, 360.0, 22.0)
                if self.ai_score >= 7:
                    self.banner = "CPU WINS — NEW MATCH!"
                    self.p_score = self.ai_score = 0
                else:
                    self.banner = f"CPU SCORES!  {self.p_score} - {self.ai_score}"
                self.banner_until = now + 2.0
                self._serve(1)
            else:
                self.bx = self.L + self.puck_r
                self.bvx = abs(self.bvx) * 0.94
                self.sound.play("clack")

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        # Puck motion trail
        glow = self.gfx.tex["glow_white"]
        for i, (tx, ty) in enumerate(self.trail):
            frac = (i + 1) / max(1, len(self.trail))
            self.gfx.draw_tex(glow, tx, ty, 52 * frac, 52 * frac, alpha=int(frac * 95), color=(255, 90, 150))

        self.gfx.draw_tex(self.gfx.tex["puck"], self.bx, self.by, 76, 76)
        self.gfx.draw_tex(self.gfx.tex["mallet_p"], self.px, self.py, 108, 108)
        self.gfx.draw_tex(self.gfx.tex["mallet_ai"], self.ax, self.ay, 108, 108)

        self.gfx.draw_text(f"{self.p_score}   :   {self.ai_score}", SCREEN_W * 0.5, 82, "xl", (240, 250, 255), "center")
        if now < self.banner_until:
            self.gfx.draw_text(self.banner, SCREEN_W * 0.5, SCREEN_H * 0.44, "lg", (255, 225, 70), "center")
        self.draw_fx()


# ==============================================================================
# 3. GLASS MARBLES RING
# ==============================================================================

class MarblesScene(BaseScene):
    id = "marbles"
    name = "Glass Marbles"
    category = "sports"
    accent = (251, 191, 36)
    description = "Swipe to flick glass cat's-eye marbles with real elastic billiard collisions!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.ring_cx, self.ring_cy = SCREEN_W * 0.5, SCREEN_H * 0.50
        self.ring_r = 255.0
        self.bg_tex = self.gfx.load_bg("marbles", self._build_arena_tex)
        self.colors = ["blue", "emerald", "ruby", "amber", "violet", "teal"]
        self.wave = 1
        self.marbles = []
        self._spawn_rack()

    def _build_arena_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        # Warm walnut tabletop planks
        for y in range(0, SCREEN_H, 60):
            base = 44 + (y // 60 % 3) * 6
            pygame.draw.rect(s, (base + 18, base + 4, base - 10), (0, y, SCREEN_W, 60))
            pygame.draw.line(s, (24, 15, 10), (0, y), (SCREEN_W, y), 2)
        cx, cy = int(self.ring_cx), int(self.ring_cy)
        # Velvet green marble play ring with inlaid brass border
        pygame.draw.circle(s, (18, 22, 16), (cx + 8, cy + 10), int(self.ring_r + 16))
        pygame.draw.circle(s, (195, 158, 72), (cx, cy), int(self.ring_r + 12))
        pygame.draw.circle(s, (24, 72, 54), (cx, cy), int(self.ring_r))
        pygame.draw.circle(s, (34, 96, 72), (cx, cy), int(self.ring_r - 12), 2)
        pygame.draw.circle(s, (195, 158, 72), (cx, cy), 44, 2)
        return self.gfx.make_tex(s)

    def _spawn_rack(self):
        self.marbles = []
        # Cluster 12 target cat's-eye marbles inside the center ring
        coords = [(0, 0)]
        for i in range(6):
            a = i * math.tau / 6
            coords.append((math.cos(a) * 58, math.sin(a) * 58))
        for i in range(5):
            a = i * math.tau / 5 + 0.3
            coords.append((math.cos(a) * 116, math.sin(a) * 116))
        for idx, (ox, oy) in enumerate(coords):
            c = self.colors[idx % len(self.colors)]
            self.marbles.append({
                "x": self.ring_cx + ox, "y": self.ring_cy + oy,
                "vx": 0.0, "vy": 0.0, "r": 25.0, "mass": 1.0,
                "tex": f"marble_{c}", "shooter": False, "scored": False, "ang": random.uniform(0, 360),
            })
        # Heavy gleaming opal shooter marble near bottom-left
        self.marbles.append({
            "x": 220.0, "y": SCREEN_H - 140.0,
            "vx": 0.0, "vy": 0.0, "r": 31.0, "mass": 1.65,
            "tex": "marble_shooter", "shooter": True, "scored": False, "ang": 0.0,
        })

    def reset(self):
        super().reset()
        self.wave = 1
        self._spawn_rack()

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return

        # Optical-flow flick impulses on any marble touched by motion
        for m in self.marbles:
            for b in blobs[:6]:
                dx, dy = m["x"] - b.x, m["y"] - b.y
                dist = math.hypot(dx, dy)
                if dist < m["r"] + b.r * 0.78 and dist > 0.5:
                    nx, ny = dx / dist, dy / dist
                    push = 1.15 if m["shooter"] else 0.75
                    m["vx"] += (b.vx * 0.65 + nx * 360.0) * push * dt * 10.0
                    m["vy"] += (b.vy * 0.65 + ny * 360.0) * push * dt * 10.0
                    spd = math.hypot(m["vx"], m["vy"])
                    if spd > 1150.0:
                        sc = 1150.0 / spd
                        m["vx"] *= sc
                        m["vy"] *= sc

        # Pairwise elastic billiard collisions
        n = len(self.marbles)
        for i in range(n):
            a = self.marbles[i]
            for j in range(i + 1, n):
                b = self.marbles[j]
                dx, dy = b["x"] - a["x"], b["y"] - a["y"]
                dist = math.hypot(dx, dy)
                min_d = a["r"] + b["r"]
                if 0.01 < dist < min_d:
                    nx, ny = dx / dist, dy / dist
                    overlap = (min_d - dist) * 0.52
                    a["x"] -= nx * overlap
                    a["y"] -= ny * overlap
                    b["x"] += nx * overlap
                    b["y"] += ny * overlap

                    rvx, rvy = b["vx"] - a["vx"], b["vy"] - a["vy"]
                    vn = rvx * nx + rvy * ny
                    if vn < 0:
                        rest = 0.94
                        imp = -(1.0 + rest) * vn / (1.0 / a["mass"] + 1.0 / b["mass"])
                        a["vx"] -= (imp / a["mass"]) * nx
                        a["vy"] -= (imp / a["mass"]) * ny
                        b["vx"] += (imp / b["mass"]) * nx
                        b["vy"] += (imp / b["mass"]) * ny
                        if abs(vn) > 90:
                            self.sound.play("marble")
                            mx, my = (a["x"] + b["x"]) * 0.5, (a["y"] + b["y"]) * 0.5
                            self.emit_burst(mx, my, (255, 248, 215), 6, 170.0, 14.0)

        # Integrate, friction, wall bounces, and ring knock-out scoring!
        drag = math.exp(-1.1 * dt)
        remaining = 0
        for m in self.marbles:
            m["x"] += m["vx"] * dt
            m["y"] += m["vy"] * dt
            m["vx"] *= drag
            m["vy"] *= drag
            m["ang"] = (m["ang"] + math.hypot(m["vx"], m["vy"]) * dt * 0.4) % 360.0

            if m["x"] < m["r"] + 16:
                m["x"], m["vx"] = m["r"] + 16, abs(m["vx"]) * 0.85
            elif m["x"] > SCREEN_W - m["r"] - 16:
                m["x"], m["vx"] = SCREEN_W - m["r"] - 16, -abs(m["vx"]) * 0.85
            if m["y"] < m["r"] + 62:
                m["y"], m["vy"] = m["r"] + 62, abs(m["vy"]) * 0.85
            elif m["y"] > SCREEN_H - m["r"] - 16:
                m["y"], m["vy"] = SCREEN_H - m["r"] - 16, -abs(m["vy"]) * 0.85

            if not m["shooter"]:
                d_ring = math.hypot(m["x"] - self.ring_cx, m["y"] - self.ring_cy)
                if not m["scored"] and d_ring > self.ring_r + m["r"]:
                    m["scored"] = True
                    self.add_score(25, now, (m["x"], m["y"]), (251, 191, 36), "KNOCKOUT +25")
                    self.sound.play("goal")
                    self.emit_burst(m["x"], m["y"], (255, 225, 95), 16, 280.0, 22.0, 0.0, "star")
                if not m["scored"]:
                    remaining += 1

        if remaining == 0:
            self.wave += 1
            self.add_score(100, now, (self.ring_cx, self.ring_cy), (52, 211, 153), f"RING CLEARED! WAVE {self.wave}")
            self._spawn_rack()

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        if state.show_aura:
            self.gfx.draw_motion_aura(blobs, (251, 191, 36))
        for m in self.marbles:
            sz = int(m["r"] * 2)
            a = 135 if m["scored"] else 255
            self.gfx.draw_tex(self.gfx.tex["shadow"], m["x"] + 6, m["y"] + 8, sz, sz, alpha=int(a * 0.5))
            self.gfx.draw_tex(self.gfx.tex[m["tex"]], m["x"], m["y"], sz + (14 if m["shooter"] else 0),
                              sz + (14 if m["shooter"] else 0), angle=m["ang"], alpha=a)
        self.gfx.draw_text(f"KNOCK MARBLES OUT OF THE BRASS RING  •  WAVE {self.wave}",
                           SCREEN_W * 0.5, SCREEN_H - 34, "sm", (235, 215, 165), "center")
        self.draw_fx()


# ==============================================================================
# 4. 10-PIN PRO BOWLING
# ==============================================================================

class BowlingScene(BaseScene):
    id = "bowling"
    name = "10-Pin Bowling"
    category = "sports"
    accent = (168, 85, 247)
    description = "Swing up to bowl down a maple alley — real pin-to-pin physics, strikes & spares!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("bowling", self._build_alley_tex)
        self.frame_num = 1
        self.ball_num = 1
        self.pins = []
        self.ball = None
        self.roll_state = "ready"  # ready | rolling | settle
        self.settle_t = 0.0
        self.banner = ""
        self.banner_until = 0.0
        self.first_ball_down = 0
        self._rack_pins()
        self._reset_ball()

    def _build_alley_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        s.fill((14, 16, 28))
        # Subtle neon alley side wall ambiance
        pygame.draw.rect(s, (28, 18, 52), (0, 54, SCREEN_W, 130))
        # Perspective maple wood bowling lane trapezoid (wide at bottom, narrower at pins)
        lane_pts = [(390, 125), (890, 125), (1055, SCREEN_H), (225, SCREEN_H)]
        gutter_l = [(340, 125), (390, 125), (225, SCREEN_H), (145, SCREEN_H)]
        gutter_r = [(890, 125), (940, 125), (1135, SCREEN_H), (1055, SCREEN_H)]
        pygame.draw.polygon(s, (22, 26, 38), gutter_l)
        pygame.draw.polygon(s, (22, 26, 38), gutter_r)
        pygame.draw.polygon(s, (216, 174, 114), lane_pts)
        # Maple plank perspective lines
        for i in range(1, 14):
            t = i / 14.0
            tx = int(390 + (890 - 390) * t)
            bx = int(225 + (1055 - 225) * t)
            pygame.draw.line(s, (188, 144, 86), (tx, 125), (bx, SCREEN_H), 2)
        # Foul line + aiming chevron arrows
        pygame.draw.line(s, (220, 46, 62), (245, 610), (1035, 610), 5)
        for dx, dy in ((-160, 0), (-80, -24), (0, -48), (80, -24), (160, 0)):
            ax, ay = 640 + dx, 480 + dy
            pygame.draw.polygon(s, (78, 54, 34), [(ax, ay - 16), (ax - 9, ay + 8), (ax + 9, ay + 8)])
        # Glowing neon bumper rails along gutters
        pygame.draw.line(s, (34, 211, 238), (340, 125), (145, SCREEN_H), 4)
        pygame.draw.line(s, (244, 114, 182), (940, 125), (1135, SCREEN_H), 4)
        # Pin deck header hood
        pygame.draw.rect(s, (24, 28, 44), (340, 62, 600, 66), border_radius=8)
        pygame.draw.rect(s, (168, 85, 247), (340, 62, 600, 66), 3, border_radius=8)
        return self.gfx.make_tex(s)

    def _lane_bounds(self, y):
        t = max(0.0, min(1.0, (y - 185.0) / (SCREEN_H - 185.0)))
        left = 515.0 + (225.0 - 515.0) * t
        right = 765.0 + (1055.0 - 765.0) * t
        return left, right

    def _rack_pins(self):
        self.pins = []
        # Standard 10-pin triangle seated cleanly on the maple pin deck
        rows = [
            (290.0, [0.0]),
            (256.0, [-30.0, 30.0]),
            (224.0, [-58.0, 0.0, 58.0]),
            (194.0, [-84.0, -28.0, 28.0, 84.0]),
        ]
        for y, xs in rows:
            for ox in xs:
                self.pins.append({
                    "x": 640.0 + ox, "y": y, "vx": 0.0, "vy": 0.0,
                    "down": False, "ang": 0.0, "vang": 0.0, "r": 16.0,
                })

    def _reset_ball(self):
        self.ball = {"x": 640.0, "y": 640.0, "vx": 0.0, "vy": 0.0, "ang": 0.0, "gutter": False}
        self.roll_state = "ready"

    def reset(self):
        super().reset()
        self.frame_num = 1
        self.ball_num = 1
        self.first_ball_down = 0
        self._rack_pins()
        self._reset_ball()

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        b = self.ball

        if self.roll_state == "ready":
            # Follow player position along launch zone; an upward swipe launches the ball!
            low_blobs = [bl for bl in blobs if bl.y > 410]
            lead = low_blobs[0] if low_blobs else (blobs[0] if blobs else None)
            if lead is not None:
                b["x"] += (max(260.0, min(1020.0, lead.x)) - b["x"]) * min(1.0, dt * 10.0)
                if lead.vy < -230.0 or (lead.y < 540 and lead.speed > 320):
                    spd_y = max(540.0, min(1050.0, abs(lead.vy) * 0.95 + 320.0))
                    b["vy"] = -spd_y
                    b["vx"] = max(-280.0, min(280.0, lead.vx * 0.45))
                    self.roll_state = "rolling"
                    self.sound.play("kick")
                    self.emit_burst(b["x"], b["y"], (192, 132, 252), 10, 220.0, 18.0)

        elif self.roll_state == "rolling":
            b["x"] += b["vx"] * dt
            b["y"] += b["vy"] * dt
            b["ang"] = (b["ang"] + b["vy"] * dt * 0.65) % 360.0

            left, right = self._lane_bounds(b["y"])
            if not b["gutter"] and (b["x"] < left + 16 or b["x"] > right - 16):
                b["gutter"] = True
                b["vx"] *= 0.15
                b["x"] = left - 18 if b["x"] < left + 16 else right + 18
                self.banner = "GUTTER BALL!"
                self.banner_until = now + 1.4

            # Ball-to-pin collisions!
            if not b["gutter"]:
                for p in self.pins:
                    if p["down"]:
                        continue
                    dx, dy = p["x"] - b["x"], p["y"] - b["y"]
                    d = math.hypot(dx, dy)
                    if d < 42.0 and d > 0.1:
                        nx, ny = dx / d, dy / d
                        p["down"] = True
                        p["vx"] = b["vx"] * 0.55 + nx * 380.0 + random.uniform(-80, 80)
                        p["vy"] = b["vy"] * 0.55 + ny * 380.0
                        p["vang"] = random.choice((-1, 1)) * random.uniform(320, 620)
                        b["vx"] -= nx * 45.0
                        self.sound.play("pins")
                        self.emit_burst(p["x"], p["y"], (255, 240, 190), 8, 220.0, 14.0)

            # Pin-to-pin chain reactions!
            for i, a in enumerate(self.pins):
                if not a["down"]:
                    continue
                for j, c in enumerate(self.pins):
                    if i == j or c["down"]:
                        continue
                    dx, dy = c["x"] - a["x"], c["y"] - a["y"]
                    d = math.hypot(dx, dy)
                    if d < 36.0 and math.hypot(a["vx"], a["vy"]) > 90.0 and d > 0.1:
                        nx, ny = dx / d, dy / d
                        c["down"] = True
                        c["vx"] = a["vx"] * 0.72 + nx * 240.0
                        c["vy"] = a["vy"] * 0.72 + ny * 240.0
                        c["vang"] = random.choice((-1, 1)) * random.uniform(280, 560)
                        self.sound.play("pins")

            if b["y"] < 182.0:
                self.roll_state = "settle"
                self.settle_t = 1.45

        elif self.roll_state == "settle":
            self.settle_t -= dt
            if self.settle_t <= 0.0:
                down_total = sum(1 for p in self.pins if p["down"])
                if self.ball_num == 1:
                    knocked = down_total
                    self.first_ball_down = knocked
                    if knocked == 10:
                        self.add_score(100, now, (640, 280), (255, 225, 60), "STRIKE!! +100")
                        self.banner = "STRIKE!!"
                        self.banner_until = now + 2.0
                        self.sound.play("goal")
                        self.emit_burst(640, 240, (255, 225, 60), 34, 460.0, 28.0, 100.0, "star")
                        self.frame_num += 1
                        self._rack_pins()
                    else:
                        if knocked > 0:
                            self.add_score(knocked * 10, now, (640, 280), (192, 132, 252), f"{knocked} PINS!")
                        # Remove knocked pins for Ball 2 spare attempt
                        self.pins = [p for p in self.pins if not p["down"]]
                        self.ball_num = 2
                else:
                    spare_hits = down_total
                    if len(self.pins) == down_total:
                        self.add_score(75, now, (640, 280), (52, 211, 153), "SPARE!! +75")
                        self.banner = "SPARE!!"
                        self.banner_until = now + 2.0
                        self.sound.play("goal")
                        self.emit_burst(640, 240, (52, 211, 153), 26, 400.0, 24.0, 100.0, "star")
                    elif spare_hits > 0:
                        self.add_score(spare_hits * 10, now, (640, 280), (192, 132, 252), f"+{spare_hits} PINS")
                    self.frame_num += 1
                    self.ball_num = 1
                    self._rack_pins()
                self._reset_ball()

        # Animate tumbling knocked pins (keep them inside the pin deck below the pinsetter hood)
        for p in self.pins:
            if p["down"]:
                p["x"] = max(420.0, min(860.0, p["x"] + p["vx"] * dt))
                p["y"] = max(180.0, min(420.0, p["y"] + p["vy"] * dt))
                p["vx"] *= math.exp(-2.6 * dt)
                p["vy"] *= math.exp(-2.6 * dt)
                p["ang"] = (p["ang"] + p["vang"] * dt) % 360.0

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        self.gfx.draw_text(f"FRAME {self.frame_num}  •  BALL {self.ball_num}", 640, 80, "md", (230, 220, 255), "center")

        # Draw pins back-to-front for natural perspective depth
        for p in sorted(self.pins, key=lambda item: item["y"]):
            scale = 0.72 + (p["y"] - 180.0) / 500.0 * 0.45
            w, h = 44 * scale, 96 * scale
            self.gfx.draw_tex(self.gfx.tex["shadow"], p["x"] + 5, p["y"] + h * 0.38, w * 1.1, w * 0.55, alpha=115)
            self.gfx.draw_tex(self.gfx.tex["bowling_pin"], p["x"], p["y"], w, h, angle=p["ang"])

        # Draw perspective-scaled bowling ball (hides cleanly when entering the dark pit under pinsetter)
        b = self.ball
        if self.roll_state != "settle" and b["y"] >= 182.0:
            bscale = 0.48 + max(0.0, (b["y"] - 182.0) / (SCREEN_H - 182.0)) * 0.72
            bsz = 104 * bscale
            self.gfx.draw_tex(self.gfx.tex["shadow"], b["x"] + 8, b["y"] + bsz * 0.25, bsz, bsz * 0.5, alpha=130)
            self.gfx.draw_tex(self.gfx.tex["bowling_ball"], b["x"], b["y"], bsz, bsz, angle=b["ang"])

        if self.roll_state == "ready":
            self.gfx.draw_text("SWING UP TO BOWL!", b["x"], b["y"] - 72, "sm", (255, 232, 110), "center")
        if now < self.banner_until:
            self.gfx.draw_text(self.banner, SCREEN_W * 0.5, SCREEN_H * 0.44, "xl", (255, 225, 65), "center")
        self.draw_fx()


# ==============================================================================
# 5. REFLEX BOXING (FOCUS MITTS & PUNCH POWER METER)
# ==============================================================================

class BoxingScene(BaseScene):
    id = "boxing"
    name = "Reflex Boxing"
    category = "sports"
    accent = (244, 63, 94)
    description = "Punch pop-up JAB / CROSS / HOOK leather focus mitts — optical flow measures your punch power!"

    CALLOUTS = [("JAB!", "box_pad_cyan", (34, 211, 238)),
                ("CROSS!", "box_pad_red", (244, 63, 94)),
                ("HOOK!", "box_pad_gold", (251, 191, 36))]

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("boxing", self._build_ring_tex)
        self.pads = []
        self.spawn_t = 0.25
        self.last_power = 0.0
        self.shake_t = 0.0

    def _build_ring_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        # Dramatic spotlight boxing gym arena with ring ropes
        for y in range(0, SCREEN_H, 4):
            t = y / SCREEN_H
            c = (int(16 + 10 * (1 - t)), int(14 + 8 * (1 - t)), int(28 + 14 * t))
            pygame.draw.rect(s, c, (0, y, SCREEN_W, 4))
        # Ring corner posts & horizontal ropes
        pygame.draw.rect(s, (190, 32, 52), (24, 90, 26, SCREEN_H - 130))
        pygame.draw.rect(s, (28, 92, 198), (SCREEN_W - 50, 90, 26, SCREEN_H - 130))
        for ry, rc in ((220, (220, 42, 62)), (360, (235, 240, 248)), (500, (42, 118, 228))):
            pygame.draw.line(s, rc, (50, ry), (SCREEN_W - 50, ry), 7)
        # Canvas mat floor
        pygame.draw.polygon(s, (34, 42, 64), [(0, 580), (SCREEN_W, 580), (SCREEN_W, SCREEN_H), (0, SCREEN_H)])
        return self.gfx.make_tex(s)

    def reset(self):
        super().reset()
        self.pads.clear()
        self.last_power = 0.0

    def _spawn_pad(self, now):
        lbl, tkey, col = random.choice(self.CALLOUTS)
        # Keep pads inside natural shoulder/chest punch zone
        x = random.uniform(220, SCREEN_W - 220)
        y = random.uniform(175, SCREEN_H - 190)
        self.pads.append({
            "x": x, "y": y, "label": lbl, "tex": tkey, "col": col,
            "life": random.uniform(1.5, 2.2), "max_life": 2.2, "born": now,
        })

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.shake_t = max(0.0, self.shake_t - dt)
        self.spawn_t -= dt
        if self.spawn_t <= 0 and len(self.pads) < 3:
            self._spawn_pad(now)
            self.spawn_t = random.uniform(0.55, 1.05)

        alive = []
        for p in self.pads:
            p["life"] -= dt
            if p["life"] <= 0:
                continue
            hit_b = None
            if now - p["born"] > 0.22:
                for b in blobs[:6]:
                    if (p["x"] - b.x) ** 2 + (p["y"] - b.y) ** 2 <= (68 + b.r * 0.72) ** 2:
                        hit_b = b
                        break
            if hit_b is not None:
                fx, fy = sample_flow_at(flow, p["x"], p["y"], 70.0)
                pwr = min(100.0, max(20.0, (hit_b.speed * 0.65 + math.hypot(fx, fy) * 0.45) / 11.5))
                self.last_power = pwr
                self.shake_t = 0.14
                self.sound.play("punch")
                if pwr >= 78:
                    pts, tag, tc = 50, f"KO SMASH! {int(pwr)}%", (255, 225, 60)
                elif pwr >= 48:
                    pts, tag, tc = 25, f"HEAVY! {int(pwr)}%", p["col"]
                else:
                    pts, tag, tc = 15, f"SOLID! {int(pwr)}%", (225, 240, 255)
                self.add_score(pts, now, (p["x"], p["y"] - 20), tc, tag)
                self.emit_burst(p["x"], p["y"], tc, 18 if pwr >= 75 else 10, 380.0, 26.0, 90.0, "star")
            else:
                alive.append(p)
        self.pads = alive

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        sx = random.randint(-7, 7) if self.shake_t > 0 else 0
        sy = random.randint(-5, 5) if self.shake_t > 0 else 0
        if state.show_aura:
            self.gfx.draw_motion_aura(blobs, (255, 110, 130))

        ring = self.gfx.tex["aura_ring"]
        for p in self.pads:
            frac = max(0.0, min(1.0, p["life"] / p["max_life"]))
            px, py = p["x"] + sx, p["y"] + sy
            # Shrinking timing ring around focus mitt
            self.gfx.draw_tex(ring, px, py, 126 + frac * 72, 126 + frac * 72, alpha=165, color=p["col"])
            self.gfx.draw_tex(self.gfx.tex["shadow"], px + 10, py + 12, 128, 152, alpha=110)
            self.gfx.draw_tex(self.gfx.tex[p["tex"]], px, py, 118, 150)
            self.gfx.draw_text(p["label"], px, py - 12, "md", (255, 255, 255), "center")

        # Bottom punch power gauge
        gw = 320
        gx = SCREEN_W * 0.5 - gw * 0.5
        gy = SCREEN_H - 44
        self.gfx.draw_rect(gx, gy, gw, 16, (20, 26, 40, 220))
        pcol = (255, 220, 50, 255) if self.last_power >= 75 else (244, 63, 94, 255)
        self.gfx.draw_rect(gx, gy, int(gw * (self.last_power / 100.0)), 16, pcol)
        self.gfx.draw_rect_outline(gx, gy, gw, 16, (200, 215, 235, 200))
        self.gfx.draw_text(f"PUNCH POWER: {int(self.last_power)}%", SCREEN_W * 0.5, gy - 24, "sm", (235, 240, 250), "center")
        self.draw_fx()


# ==============================================================================
# 6. NEON CYBERPUNK PINBALL (NEW!)
# ==============================================================================

class NeonPinballScene(BaseScene):
    id = "neon_pinball"
    name = "Neon Arcade Pinball"
    category = "sports"
    accent = (34, 211, 238)
    description = "Wave left or right to snap cyber flippers — smash neon pop-bumpers & unlock Multiball!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("pinball")
        self.bumpers = [
            {"x": 640.0, "y": 245.0, "r": 42.0, "tex": "bumper_cyan", "col": (34, 211, 238), "flash": 0.0, "pts": 50},
            {"x": 510.0, "y": 355.0, "r": 38.0, "tex": "bumper_gold", "col": (251, 191, 36), "flash": 0.0, "pts": 40},
            {"x": 770.0, "y": 355.0, "r": 38.0, "tex": "bumper_pink", "col": (244, 63, 140), "flash": 0.0, "pts": 40},
        ]
        self.targets = [
            {"x": 360.0, "y": 170.0, "lit": False},
            {"x": 540.0, "y": 135.0, "lit": False},
            {"x": 740.0, "y": 135.0, "lit": False},
            {"x": 920.0, "y": 170.0, "lit": False},
        ]
        # Flipper pivots aligned to the Nano Banana pinball inlanes
        self.fl_left = {"px": 455.0, "py": 625.0, "ang": 0.42, "rest": 0.42, "up": -0.48, "len": 152.0, "active": 0.0}
        self.fl_right = {"px": 825.0, "py": 625.0, "ang": math.pi - 0.42, "rest": math.pi - 0.42, "up": math.pi + 0.48, "len": 152.0, "active": 0.0}
        self.balls = []
        self.banner = ""
        self.banner_until = 0.0
        self._launch_ball()

    def _launch_ball(self, x=None, y=None):
        self.balls.append({
            "x": x if x is not None else random.uniform(520, 760),
            "y": y if y is not None else 118.0,
            "vx": random.uniform(-220, 220),
            "vy": random.uniform(60, 140),
            "r": 21.0,
            "trail": [],
        })

    def reset(self):
        super().reset()
        self.balls.clear()
        for t in self.targets:
            t["lit"] = False
        self._launch_ball()

    def _collide_segment(self, b, x1, y1, x2, y2, boost_vy=0.0, boost_vx=0.0, bounce=0.88):
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1.0:
            return False
        t = max(0.0, min(1.0, ((b["x"] - x1) * dx + (b["y"] - y1) * dy) / l2))
        cx, cy = x1 + t * dx, y1 + t * dy
        nx, ny = b["x"] - cx, b["y"] - cy
        dist = math.hypot(nx, ny)
        min_d = b["r"] + 12.0
        if 0.05 < dist < min_d:
            nx /= dist
            ny /= dist
            b["x"] = cx + nx * (min_d + 1.5)
            b["y"] = cy + ny * (min_d + 1.5)
            vn = b["vx"] * nx + b["vy"] * ny
            if vn < 0:
                b["vx"] -= (1.0 + bounce) * vn * nx
                b["vy"] -= (1.0 + bounce) * vn * ny
            b["vx"] += boost_vx
            b["vy"] += boost_vy
            return True
        return False

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return

        # Left/Right motion activates Left/Right cyber flippers!
        left_trig = any(b.x < SCREEN_W * 0.52 for b in blobs[:6])
        right_trig = any(b.x > SCREEN_W * 0.48 for b in blobs[:6])
        if left_trig:
            if self.fl_left["active"] <= 0.02:
                self.sound.play("clack")
            self.fl_left["active"] = 0.20
        if right_trig:
            if self.fl_right["active"] <= 0.02:
                self.sound.play("clack")
            self.fl_right["active"] = 0.20

        for fl in (self.fl_left, self.fl_right):
            fl["active"] = max(0.0, fl["active"] - dt)
            want = fl["up"] if fl["active"] > 0 else fl["rest"]
            fl["ang"] += (want - fl["ang"]) * min(1.0, dt * 28.0)

        for bmp in self.bumpers:
            bmp["flash"] = max(0.0, bmp["flash"] - dt * 3.5)

        # Flipper tip coordinates
        l_tip = (self.fl_left["px"] + math.cos(self.fl_left["ang"]) * self.fl_left["len"],
                 self.fl_left["py"] + math.sin(self.fl_left["ang"]) * self.fl_left["len"])
        r_tip = (self.fl_right["px"] + math.cos(self.fl_right["ang"]) * self.fl_right["len"],
                 self.fl_right["py"] + math.sin(self.fl_right["ang"]) * self.fl_right["len"])

        alive_balls = []
        for b in self.balls:
            b["vy"] += 590.0 * dt
            # Clamp max speed for smooth sub-stepping
            spd = math.hypot(b["vx"], b["vy"])
            if spd > 1250.0:
                s = 1250.0 / spd
                b["vx"] *= s
                b["vy"] *= s
            b["x"] += b["vx"] * dt
            b["y"] += b["vy"] * dt
            b["trail"].append((b["x"], b["y"]))
            if len(b["trail"]) > 10:
                b["trail"].pop(0)

            # Outer chrome playfield rails + sloped drain guides
            if b["x"] < 148.0 + b["r"]:
                b["x"] = 148.0 + b["r"]
                b["vx"] = abs(b["vx"]) * 0.85
            elif b["x"] > SCREEN_W - 148.0 - b["r"]:
                b["x"] = SCREEN_W - 148.0 - b["r"]
                b["vx"] = -abs(b["vx"]) * 0.85
            if b["y"] < 82.0 + b["r"]:
                b["y"] = 82.0 + b["r"]
                b["vy"] = abs(b["vy"]) * 0.85

            # Sloped left/right lower guide rails feeding cleanly into flippers
            self._collide_segment(b, 148.0, 505.0, self.fl_left["px"], self.fl_left["py"], bounce=0.72)
            self._collide_segment(b, SCREEN_W - 148.0, 505.0, self.fl_right["px"], self.fl_right["py"], bounce=0.72)

            # Active spring flippers!
            if self._collide_segment(
                b, self.fl_left["px"], self.fl_left["py"], l_tip[0], l_tip[1],
                boost_vy=-620.0 if self.fl_left["active"] > 0 else 0.0,
                boost_vx=random.uniform(90, 240) if self.fl_left["active"] > 0 else 0.0,
                bounce=0.92,
            ) and self.fl_left["active"] > 0:
                self.sound.play("kick")
                self.emit_burst(b["x"], b["y"], (34, 211, 238), 10, 280.0, 18.0)

            if self._collide_segment(
                b, self.fl_right["px"], self.fl_right["py"], r_tip[0], r_tip[1],
                boost_vy=-620.0 if self.fl_right["active"] > 0 else 0.0,
                boost_vx=-random.uniform(90, 240) if self.fl_right["active"] > 0 else 0.0,
                bounce=0.92,
            ) and self.fl_right["active"] > 0:
                self.sound.play("kick")
                self.emit_burst(b["x"], b["y"], (244, 63, 140), 10, 280.0, 18.0)

            # Pop-bumpers with high-voltage kickback!
            for bmp in self.bumpers:
                dx, dy = b["x"] - bmp["x"], b["y"] - bmp["y"]
                d = math.hypot(dx, dy)
                md = b["r"] + bmp["r"]
                if 0.1 < d < md:
                    nx, ny = dx / d, dy / d
                    b["x"] = bmp["x"] + nx * (md + 2.0)
                    b["y"] = bmp["y"] + ny * (md + 2.0)
                    b["vx"] = nx * 690.0 + random.uniform(-60, 60)
                    b["vy"] = ny * 690.0 - 80.0
                    bmp["flash"] = 1.0
                    self.sound.play("marble")
                    self.add_score(bmp["pts"], now, (bmp["x"], bmp["y"] - 36), bmp["col"], f"+{bmp['pts']}")
                    self.emit_burst(bmp["x"] + nx * bmp["r"], bmp["y"] + ny * bmp["r"], bmp["col"], 14, 340.0, 22.0)

            # Glowing drop targets -> light all 4 for 2-BALL MULTIBALL!
            for tgt in self.targets:
                if not tgt["lit"] and (b["x"] - tgt["x"]) ** 2 + (b["y"] - tgt["y"]) ** 2 < 46.0 ** 2:
                    tgt["lit"] = True
                    self.sound.play("chime" if hasattr(self.sound, "chime") else "goal")
                    self.add_score(75, now, (tgt["x"], tgt["y"]), (251, 191, 36), "TARGET +75")
                    self.emit_burst(tgt["x"], tgt["y"], (251, 191, 36), 14, 280.0, 22.0, 0.0, "star")
                    if all(t["lit"] for t in self.targets):
                        for t in self.targets:
                            t["lit"] = False
                        self.banner = "MULTIBALL JACKPOT! +250"
                        self.banner_until = now + 2.2
                        self.add_score(250, now, (640, 290), (52, 211, 153), "MULTIBALL!")
                        self.sound.play("goal")
                        if len(self.balls) < 3:
                            self._launch_ball(640.0, 120.0)

            if b["y"] < SCREEN_H + 45:
                alive_balls.append(b)

        self.balls = alive_balls
        if not self.balls:
            self.banner = "BALL LAUNCHED!"
            self.banner_until = now + 1.2
            self._launch_ball()

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        glow = self.gfx.tex["glow_white"]

        # Drop targets
        for tgt in self.targets:
            col = (255, 224, 64) if tgt["lit"] else (60, 180, 210)
            self.gfx.draw_tex(glow, tgt["x"], tgt["y"], 64 if tgt["lit"] else 42, 64 if tgt["lit"] else 42,
                              alpha=210 if tgt["lit"] else 115, color=col)
            self.gfx.draw_rect(tgt["x"] - 18, tgt["y"] - 8, 36, 16, (*col, 240))

        # Neon pop-bumpers
        for bmp in self.bumpers:
            sz = bmp["r"] * 2 + 24 + bmp["flash"] * 22
            self.gfx.draw_tex(self.gfx.tex["shadow"], bmp["x"] + 6, bmp["y"] + 8, sz, sz, alpha=125)
            self.gfx.draw_tex(self.gfx.tex[bmp["tex"]], bmp["x"], bmp["y"], sz, sz)
            if bmp["flash"] > 0.05:
                self.gfx.draw_tex(glow, bmp["x"], bmp["y"], sz * 1.5, sz * 1.5, alpha=int(bmp["flash"] * 170), color=bmp["col"])

        # Sleek rotated chrome-and-neon GPU flipper sprites!
        for fl, tkey, col in ((self.fl_left, "flipper_cyan", (34, 211, 238)),
                              (self.fl_right, "flipper_pink", (244, 63, 140))):
            mid_x = fl["px"] + math.cos(fl["ang"]) * (fl["len"] * 0.46)
            mid_y = fl["py"] + math.sin(fl["ang"]) * (fl["len"] * 0.46)
            deg = math.degrees(fl["ang"])
            if fl["active"] > 0:
                self.gfx.draw_tex(glow, mid_x, mid_y, 190, 96, angle=deg, alpha=115, color=col)
            self.gfx.draw_tex(self.gfx.tex["shadow_wide"], mid_x + 5, mid_y + 8, 174, 46, angle=deg, alpha=110)
            self.gfx.draw_tex(self.gfx.tex[tkey], mid_x, mid_y, 174, 46, angle=deg)

        # Chrome pinballs with motion trails
        for b in self.balls:
            for i, (tx, ty) in enumerate(b["trail"]):
                frac = (i + 1) / max(1, len(b["trail"]))
                self.gfx.draw_tex(glow, tx, ty, 38 * frac, 38 * frac, alpha=int(frac * 90), color=(140, 235, 255))
            self.gfx.draw_tex(self.gfx.tex["shadow"], b["x"] + 5, b["y"] + 7, 46, 46, alpha=130)
            self.gfx.draw_tex(self.gfx.tex["pinball"], b["x"], b["y"], 48, 48)

        self.gfx.draw_text("WAVE LEFT / RIGHT TO FLIP", SCREEN_W * 0.5, SCREEN_H - 36, "sm", (180, 230, 250), "center")
        if now < self.banner_until:
            self.gfx.draw_text(self.banner, SCREEN_W * 0.5, SCREEN_H * 0.46, "xl", (255, 228, 70), "center")
        self.draw_fx()

