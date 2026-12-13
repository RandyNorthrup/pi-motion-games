"""Arcade Motion Games — Distinct illustrated art, animations, decals & gameplay:
4. Fruit Ninja Slice (Splitting fruit halves, juice splats, glowing samurai blade trail)
5. Bug Splat Frenzy (Scuttling ladybugs, beetles, spiders, wasps + splat decals)
6. Whack-a-Mole Meadow (3x3 sculpted burrows with real pop-up occlusion + bonk stars)
7. Crystal Piano Jam (8 luminous harmonic bars playing live pentatonic chords)
"""

import math
import random
import pygame

from ..vision import SCREEN_W, SCREEN_H, sample_flow_at
from .base import BaseScene


# ==============================================================================
# 4. FRUIT NINJA SLICE
# ==============================================================================

class FruitSliceScene(BaseScene):
    id = "fruit_slice"
    name = "Fruit Slice Dojo"
    category = "arcade"
    accent = (244, 63, 94)
    description = "Slash watermelons, oranges, kiwis & strawberries into spinning juicy halves!"

    FRUITS = [
        ("watermelon", 46, (238, 52, 74), 15),
        ("orange", 40, (255, 168, 34), 15),
        ("kiwi", 38, (112, 204, 52), 20),
        ("strawberry", 38, (226, 32, 62), 20),
    ]

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("fruit_dojo", self._build_dojo_tex)
        self.items = []
        self.halves = []
        self.blade_pts = []  # recent fast-swipe trail points
        self.spawn_t = 0.6

    def _build_dojo_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        # Dark lacquered Japanese wood planks
        for y in range(0, SCREEN_H, 72):
            v = 26 + ((y // 72) % 3) * 5
            pygame.draw.rect(s, (v + 16, v + 4, v - 6), (0, y, SCREEN_W, 72))
            pygame.draw.line(s, (14, 9, 6), (0, y), (SCREEN_W, y), 3)
            for gx in range(0, SCREEN_W, 240):
                pygame.draw.line(s, (v + 8, v - 2, v - 10), (gx, y + 18), (gx + 190, y + 20), 1)
        # Subtle warm dojo lantern radial vignette
        return self.gfx.make_tex(s)

    def reset(self):
        super().reset()
        self.items.clear()
        self.halves.clear()
        self.blade_pts.clear()

    def _spawn_wave(self):
        cnt = random.randint(2, 4)
        for _ in range(cnt):
            is_bomb = random.random() < 0.16
            x = random.uniform(160, SCREEN_W - 160)
            vx = random.uniform(-190, 190)
            if x < 340:
                vx = abs(vx)
            elif x > SCREEN_W - 340:
                vx = -abs(vx)
            vy = random.uniform(-820, -640)
            if is_bomb:
                self.items.append({
                    "x": x, "y": SCREEN_H + 50, "vx": vx, "vy": vy,
                    "r": 42, "bomb": True, "kind": "bomb", "color": (244, 63, 94),
                    "pts": -40, "ang": 0.0, "vang": random.uniform(-150, 150),
                })
            else:
                kind, rad, col, pts = random.choice(self.FRUITS)
                self.items.append({
                    "x": x, "y": SCREEN_H + 50, "vx": vx, "vy": vy,
                    "r": rad, "bomb": False, "kind": kind, "color": col,
                    "pts": pts, "ang": random.uniform(0, 360), "vang": random.uniform(-210, 210),
                })

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return

        # Track glowing blade ribbon on moving blobs
        if blobs:
            lead = blobs[0]
            self.blade_pts.append((lead.x, lead.y, now))
        self.blade_pts = [p for p in self.blade_pts if now - p[2] < 0.18][-14:]

        self.spawn_t -= dt
        if self.spawn_t <= 0 and len(self.items) < 8:
            self._spawn_wave()
            self.spawn_t = random.uniform(1.15, 1.85)

        alive = []
        sliced_this_frame = 0
        for it in self.items:
            it["x"] += it["vx"] * dt
            it["y"] += it["vy"] * dt
            it["vy"] += 560.0 * dt
            it["ang"] = (it["ang"] + it["vang"] * dt) % 360.0
            if it["y"] > SCREEN_H + 110 and it["vy"] > 0:
                continue

            hit_blob = None
            for b in blobs[:6]:
                if (it["x"] - b.x) ** 2 + (it["y"] - b.y) ** 2 <= (it["r"] + b.r * 0.72) ** 2:
                    hit_blob = b
                    break

            if hit_blob is not None:
                if it["bomb"]:
                    self.sound.play("bomb")
                    self.add_score(-40, now, (it["x"], it["y"]), (255, 80, 95), "BOMB! -40")
                    self.emit_burst(it["x"], it["y"], (255, 120, 40), 30, 460.0, 32.0, 120.0)
                else:
                    sliced_this_frame += 1
                    self.sound.play("slice")
                    self.add_score(it["pts"], now, (it["x"], it["y"]), it["color"])
                    self.add_decal(it["x"], it["y"], it["color"], 115.0, 8.0)
                    self.emit_burst(it["x"], it["y"], it["color"], 18, 360.0, 20.0, 320.0)
                    # Spawn spinning LEFT and RIGHT cut fruit halves!
                    for side, suffix in ((-1, "L"), (1, "R")):
                        self.halves.append({
                            "x": it["x"] + side * 14, "y": it["y"],
                            "vx": it["vx"] + side * random.uniform(140, 240),
                            "vy": it["vy"] - random.uniform(40, 110),
                            "ang": it["ang"], "vang": side * random.uniform(220, 380),
                            "tex": f"fruit_{it['kind']}_{suffix}", "sz": it["r"] * 2 + 6,
                        })
            else:
                alive.append(it)
        self.items = alive

        if sliced_this_frame >= 2:
            self.add_score(25 * sliced_this_frame, now, (SCREEN_W * 0.5, 140), (255, 225, 60),
                           f"{sliced_this_frame}x FRUIT BLITZ!")

        # Update flying sliced halves
        next_h = []
        for h in self.halves:
            h["x"] += h["vx"] * dt
            h["y"] += h["vy"] * dt
            h["vy"] += 640.0 * dt
            h["ang"] = (h["ang"] + h["vang"] * dt) % 360.0
            if h["y"] < SCREEN_H + 120:
                next_h.append(h)
        self.halves = next_h[-24:]

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        self.draw_decals()

        for h in self.halves:
            self.gfx.draw_tex(self.gfx.tex[h["tex"]], h["x"], h["y"], h["sz"], h["sz"], angle=h["ang"])
        for it in self.items:
            tkey = "bomb" if it["bomb"] else f"fruit_{it['kind']}"
            sz = it["r"] * 2 + 8
            self.gfx.draw_tex(self.gfx.tex["shadow"], it["x"] + 10, it["y"] + 14, sz, sz, alpha=90)
            self.gfx.draw_tex(self.gfx.tex[tkey], it["x"], it["y"], sz, sz, angle=it["ang"])

        # Luminous samurai blade trail
        glow = self.gfx.tex["glow_white"]
        for i, (bx, by, ts) in enumerate(self.blade_pts):
            frac = max(0.0, 1.0 - (now - ts) / 0.18)
            self.gfx.draw_tex(glow, bx, by, 44 * frac, 44 * frac, alpha=int(frac * 210), color=(200, 248, 255))
            if i > 0:
                px, py, _ = self.blade_pts[i - 1]
                self.gfx.draw_line((px, py), (bx, by), (255, 255, 255, int(frac * 240)))
        self.draw_fx()


# ==============================================================================
# 5. BUG SPLAT FRENZY
# ==============================================================================

class BugSplatScene(BaseScene):
    id = "bug_splat"
    name = "Bug Splat!"
    category = "arcade"
    accent = (132, 204, 22)
    description = "Splat scuttling ladybugs, emerald beetles, spiders & wasps before they escape!"

    TYPES = [
        ("ladybug", 76, 130.0, (220, 38, 52), 15),
        ("beetle", 88, 165.0, (34, 197, 94), 20),
        ("cricket", 94, 215.0, (74, 222, 128), 25),
        ("spider", 88, 210.0, (168, 85, 247), 30),
        ("wasp", 80, 245.0, (250, 204, 21), 35),
    ]

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("bug_garden", self._build_table_tex)
        self.bugs = []
        self.spawn_t = 0.2
        self._seed_bugs()

    def _seed_bugs(self):
        for _ in range(4):
            kind, sz, spd, col, pts = random.choice(self.TYPES)
            self.bugs.append({
                "x": random.uniform(220, SCREEN_W - 220),
                "y": random.uniform(160, SCREEN_H - 130),
                "ang": random.uniform(0, math.tau),
                "spd": spd * random.uniform(0.85, 1.15),
                "kind": kind, "sz": sz, "col": col, "pts": pts,
                "turn_t": random.uniform(0.4, 1.2), "wiggle": random.uniform(0, math.tau),
            })

    def _build_table_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        # Warm sunlit cedar picnic planks
        for x in range(0, SCREEN_W, 128):
            c = 178 + ((x // 128) % 3) * 10
            pygame.draw.rect(s, (c, int(c * 0.78), int(c * 0.56)), (x, 0, 128, SCREEN_H))
            pygame.draw.line(s, (108, 76, 48), (x, 0), (x, SCREEN_H), 3)
        return self.gfx.make_tex(s)

    def reset(self):
        super().reset()
        self.bugs.clear()
        self._seed_bugs()

    def _spawn_bug(self):
        kind, sz, spd, col, pts = random.choice(self.TYPES)
        edge = random.randint(0, 3)
        if edge == 0:
            x, y, ang = -40.0, random.uniform(100, SCREEN_H - 60), random.uniform(-0.5, 0.5)
        elif edge == 1:
            x, y, ang = SCREEN_W + 40.0, random.uniform(100, SCREEN_H - 60), math.pi + random.uniform(-0.5, 0.5)
        elif edge == 2:
            x, y, ang = random.uniform(100, SCREEN_W - 100), 60.0, math.pi * 0.5 + random.uniform(-0.6, 0.6)
        else:
            x, y, ang = random.uniform(100, SCREEN_W - 100), SCREEN_H + 40.0, -math.pi * 0.5 + random.uniform(-0.6, 0.6)
        self.bugs.append({
            "x": x, "y": y, "ang": ang, "spd": spd * random.uniform(0.85, 1.25),
            "kind": kind, "sz": sz, "col": col, "pts": pts,
            "turn_t": random.uniform(0.3, 1.1), "wiggle": random.uniform(0, math.tau),
        })

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.spawn_t -= dt
        if self.spawn_t <= 0 and len(self.bugs) < 10:
            self._spawn_bug()
            self.spawn_t = random.uniform(0.45, 0.95)

        alive = []
        for bug in self.bugs:
            bug["turn_t"] -= dt
            if bug["turn_t"] <= 0:
                bug["turn_t"] = random.uniform(0.35, 1.2)
                bug["ang"] += random.uniform(-1.1, 1.1)
            bug["wiggle"] += dt * 16.0
            a = bug["ang"] + math.sin(bug["wiggle"]) * 0.12
            bug["x"] += math.cos(a) * bug["spd"] * dt
            bug["y"] += math.sin(a) * bug["spd"] * dt

            if bug["x"] < -90 or bug["x"] > SCREEN_W + 90 or bug["y"] < 20 or bug["y"] > SCREEN_H + 90:
                continue

            hit = False
            for b in blobs[:6]:
                if (bug["x"] - b.x) ** 2 + (bug["y"] - b.y) ** 2 <= (bug["sz"] * 0.45 + b.r * 0.65) ** 2:
                    hit = True
                    break
            if hit:
                self.sound.play("splat")
                self.add_score(bug["pts"], now, (bug["x"], bug["y"]), bug["col"], f"SPLAT +{bug['pts']}")
                self.add_decal(bug["x"], bug["y"], bug["col"], 96.0, 10.0)
                self.emit_burst(bug["x"], bug["y"], bug["col"], 14, 260.0, 18.0)
            else:
                alive.append(bug)
        self.bugs = alive

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        self.draw_decals()
        if state.show_aura:
            self.gfx.draw_motion_aura(blobs, (52, 211, 153))
        for bug in self.bugs:
            # Bug sprites face UP (-90 deg), so convert math angle (0=right) -> SDL degrees
            deg = math.degrees(bug["ang"]) + 90.0 + math.sin(bug["wiggle"]) * 7.0
            self.gfx.draw_tex(self.gfx.tex["shadow"], bug["x"] + 6, bug["y"] + 8, bug["sz"] * 0.8, bug["sz"] * 0.8, alpha=95)
            self.gfx.draw_tex(self.gfx.tex[f"bug_{bug['kind']}"], bug["x"], bug["y"], bug["sz"], bug["sz"], angle=deg)
        self.draw_fx()


# ==============================================================================
# 6. WHACK-A-MOLE MEADOW
# ==============================================================================

class WhackAMoleScene(BaseScene):
    id = "whack_a_mole"
    name = "Whack-a-Mole"
    category = "arcade"
    accent = (245, 158, 11)
    description = "Bonk popping brown & golden crown moles out of 3D burrows — dodge spiky helmets!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("whack_meadow", self._build_meadow_tex)
        self.holes = []
        for y in (285, 445, 600):
            for x in (300, 640, 980):
                self.holes.append({
                    "x": x, "y": y, "state": "idle", "kind": "normal",
                    "pop": 0.0, "hold_t": 0.0, "cd": random.uniform(0.6, 2.4),
                })

    def _build_meadow_tex(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        # Sky-to-meadow lush gradient
        for y in range(0, SCREEN_H, 4):
            if y < 140:
                t = y / 140
                c = (int(90 + 50 * t), int(180 + 40 * t), 235)
            else:
                t = (y - 140) / (SCREEN_H - 140)
                c = (int(66 - 18 * t), int(158 - 32 * t), int(68 - 16 * t))
            pygame.draw.rect(s, c, (0, y, SCREEN_W, 4))
        # Rolling hillside silhouettes
        pygame.draw.ellipse(s, (58, 146, 62), (-160, 105, 860, 180))
        pygame.draw.ellipse(s, (52, 138, 58), (540, 95, 920, 195))
        return self.gfx.make_tex(s)

    def reset(self):
        super().reset()
        for h in self.holes:
            h["state"] = "idle"
            h["pop"] = 0.0
            h["cd"] = random.uniform(0.5, 2.0)

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        active_cnt = sum(1 for h in self.holes if h["state"] != "idle")
        for h in self.holes:
            if h["state"] == "idle":
                h["cd"] -= dt
                if h["cd"] <= 0 and active_cnt < 3:
                    active_cnt += 1
                    r = random.random()
                    h["kind"] = "gold" if r < 0.18 else ("spiky" if r < 0.34 else "normal")
                    h["state"] = "rising"
                    h["pop"] = 0.0
                    h["hold_t"] = random.uniform(0.9, 1.55) if h["kind"] != "gold" else 0.78
            elif h["state"] == "rising":
                h["pop"] = min(1.0, h["pop"] + dt * 4.5)
                if h["pop"] >= 1.0:
                    h["state"] = "up"
            elif h["state"] == "up":
                h["hold_t"] -= dt
                if h["hold_t"] <= 0:
                    h["state"] = "falling"
            elif h["state"] == "falling":
                h["pop"] = max(0.0, h["pop"] - dt * 4.2)
                if h["pop"] <= 0.0:
                    h["state"] = "idle"
                    h["cd"] = random.uniform(0.9, 2.8)

            # Hit detection when mole is popped up >= 45%
            if h["state"] in ("rising", "up") and h["pop"] >= 0.45:
                mx, my = h["x"], h["y"] - 36 * h["pop"]
                for b in blobs[:6]:
                    if (mx - b.x) ** 2 + (my - b.y) ** 2 <= (54 + b.r * 0.65) ** 2:
                        h["state"] = "falling"
                        h["pop"] = 0.4
                        if h["kind"] == "spiky":
                            self.sound.play("bomb")
                            self.add_score(-30, now, (mx, my - 30), (244, 63, 94), "OUCH! -30")
                            self.emit_burst(mx, my, (244, 63, 94), 16, 300.0, 22.0)
                        elif h["kind"] == "gold":
                            self.sound.play("goal")
                            self.add_score(50, now, (mx, my - 30), (255, 220, 45), "GOLDEN +50!")
                            self.emit_burst(mx, my - 10, (255, 225, 60), 18, 340.0, 28.0, 120.0, "star")
                        else:
                            self.sound.play("bonk")
                            self.add_score(15, now, (mx, my - 30), (255, 240, 120), "BONK! +15")
                            self.emit_burst(mx, my - 10, (255, 220, 65), 10, 260.0, 24.0, 120.0, "star")
                        break

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        if state.show_aura:
            self.gfx.draw_motion_aura(blobs, (251, 191, 36))
        for h in self.holes:
            hx, hy = h["x"], h["y"]
            # 1. Back burrow hole
            self.gfx.draw_tex(self.gfx.tex["burrow_back"], hx, hy, 162, 74)
            # 2. Popping mole clipped cleanly via srcrect so it emerges FROM inside the hole!
            if h["pop"] > 0.02:
                tex = self.gfx.tex[f"mole_{h['kind']}"]
                vis_h = max(4, int(tex.height * h["pop"]))
                dst_y = int(hy + 6 - vis_h)
                tex.alpha = 255
                tex.color = (255, 255, 255)
                tex.draw(srcrect=(0, 0, tex.width, vis_h), dstrect=(int(hx - tex.width // 2), dst_y, tex.width, vis_h))
            # 3. Front grassy dirt lip overlapping the base of the mole
            self.gfx.draw_tex(self.gfx.tex["burrow_lip"], hx, hy + 18, 172, 42)
        self.draw_fx()


# ==============================================================================
# 7. CRYSTAL PIANO / HARP JAM
# ==============================================================================

class PianoJamScene(BaseScene):
    id = "piano_jam"
    name = "Crystal Piano Jam"
    category = "music_art"
    accent = (168, 85, 247)
    uses_score = False
    description = "Sweep across 8 glowing crystal chime bars to play harmonic pentatonic chords!"

    NOTES = ["C5", "D5", "E5", "G5", "A5", "C6", "D6", "E6"]
    COLORS = [
        (244, 63, 94), (251, 146, 60), (251, 191, 36), (52, 211, 153),
        (34, 211, 238), (59, 130, 246), (139, 92, 246), (236, 72, 153),
    ]

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self._build_bg()
        self.energy = [0.0] * 8
        self.cd = [0.0] * 8

    def _build_bg(self):
        s = pygame.Surface((SCREEN_W, SCREEN_H))
        for y in range(0, SCREEN_H, 4):
            t = y / SCREEN_H
            pygame.draw.rect(s, (int(8 + 10 * t), int(10 + 8 * t), int(24 + 14 * (1 - t))), (0, y, SCREEN_W, 4))
        return self.gfx.make_tex(s)

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        bar_w = SCREEN_W / 8.0
        for i in range(8):
            self.energy[i] = max(0.0, self.energy[i] - dt * 1.65)
            self.cd[i] = max(0.0, self.cd[i] - dt)
        for b in blobs[:6]:
            idx = max(0, min(7, int(b.x / bar_w)))
            if self.cd[idx] <= 0.0:
                self.energy[idx] = 1.0
                self.cd[idx] = 0.24
                self.sound.play_chime(idx)
                cx = (idx + 0.5) * bar_w
                self.emit_burst(cx, b.y, self.COLORS[idx], 10, 240.0, 24.0, -90.0)

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        bar_w = SCREEN_W / 8.0
        glow = self.gfx.tex["glow_white"]
        for i in range(8):
            x = int(i * bar_w) + 10
            w = int(bar_w) - 20
            e = self.energy[i]
            r, g, b = self.COLORS[i]
            # Vertical translucent harmonic crystal bar
            self.gfx.draw_rect(x, 76, w, SCREEN_H - 104, (r, g, b, int(38 + e * 145)))
            self.gfx.draw_rect_outline(x, 76, w, SCREEN_H - 104, (r, g, b, int(130 + e * 125)))
            if e > 0.05:
                self.gfx.draw_tex(glow, x + w * 0.5, SCREEN_H * 0.5, w * 1.8, 340 * e + 80, alpha=int(e * 175), color=(r, g, b))
            self.gfx.draw_text(self.NOTES[i], x + w * 0.5, SCREEN_H - 68, "lg", (255, 255, 255), "center")
        self.draw_fx()


# ==============================================================================
# 8. SYNTHWAVE BEAT SLASH (3D RHYTHM DIRECTIONAL OPTICAL-FLOW SLASH!)
# ==============================================================================

class SynthBeatSlashScene(BaseScene):
    id = "beat_slash"
    name = "Synthwave Beat Slash"
    category = "arcade"
    accent = (236, 72, 153)
    description = "Neon rhythm cubes fly out of a 3D synthwave tunnel — slash them in the arrow direction!"

    LANES = [
        (330.0, 285.0, (34, 211, 238)),
        (330.0, 505.0, (34, 211, 238)),
        (950.0, 285.0, (244, 63, 140)),
        (950.0, 505.0, (244, 63, 140)),
    ]
    DIRS = [
        ("UP", (0.0, -1.0), "▲"),
        ("DOWN", (0.0, 1.0), "▼"),
        ("LEFT", (-1.0, 0.0), "◄"),
        ("RIGHT", (1.0, 0.0), "►"),
    ]

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("synth_tunnel")
        self.cubes = []
        self.beat_t = 0.45
        self.beat_idx = 0
        self.pulse = 0.0

    def reset(self):
        super().reset()
        self.cubes.clear()
        self.beat_t = 0.45
        self.beat_idx = 0

    def _spawn_cube(self):
        lane_i = random.randint(0, 3)
        tx, ty, col = self.LANES[lane_i]
        dname, dvec, sym = random.choice(self.DIRS)
        self.cubes.append({
            "tx": tx, "ty": ty, "col": col, "dir": dname, "vec": dvec, "sym": sym,
            "z": 0.08, "note": self.beat_idx % 8,
        })
        self.beat_idx += 1

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.pulse = max(0.0, self.pulse - dt * 2.8)
        self.beat_t -= dt
        if self.beat_t <= 0:
            self._spawn_cube()
            self.beat_t = 0.72
            self.pulse = 1.0

        vx_c, vy_c = SCREEN_W * 0.5, 345.0
        alive = []
        for c in self.cubes:
            c["z"] += dt * 0.62
            persp = c["z"] ** 1.45
            cx = vx_c + (c["tx"] - vx_c) * persp
            cy = vy_c + (c["ty"] - vy_c) * persp
            sz = 24.0 + persp * 110.0

            if c["z"] > 1.28:
                continue

            hit = False
            # Slashable in the foreground strike zone (z in 0.65..1.20)
            if 0.62 <= c["z"] <= 1.22:
                for b in blobs[:6]:
                    if (cx - b.x) ** 2 + (cy - b.y) ** 2 <= (sz * 0.62 + b.r * 0.65) ** 2:
                        fx, fy = sample_flow_at(flow, cx, cy, 70.0)
                        mvx = b.vx * 0.65 + fx * 0.35
                        mvy = b.vy * 0.65 + fy * 0.35
                        mag = math.hypot(mvx, mvy)
                        align = (mvx * c["vec"][0] + mvy * c["vec"][1]) / max(1.0, mag)
                        self.sound.play_chime(c["note"])
                        if align > 0.35 or mag < 80:
                            self.add_score(50, now, (cx, cy - 20), (255, 228, 70), "PERFECT +50!")
                            self.emit_burst(cx, cy, c["col"], 22, 420.0, 26.0, 40.0, "star")
                        else:
                            self.add_score(20, now, (cx, cy - 20), c["col"], "SLASH +20")
                            self.emit_burst(cx, cy, c["col"], 12, 300.0, 20.0)
                        hit = True
                        break
            if not hit:
                alive.append(c)
        self.cubes = alive

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        glow = self.gfx.tex["glow_white"]
        ring = self.gfx.tex["aura_ring"]

        # Foreground stereo strike-zone frames
        for tx, ty, col in self.LANES:
            a = int(90 + self.pulse * 65)
            self.gfx.draw_rect_outline(tx - 66, ty - 66, 132, 132, (*col, a))
            self.gfx.draw_tex(glow, tx, ty, 120, 120, alpha=int(24 + self.pulse * 32), color=col)

        if state.show_aura:
            self.gfx.draw_motion_aura(blobs, (236, 72, 153))

        vx_c, vy_c = SCREEN_W * 0.5, 345.0
        for c in sorted(self.cubes, key=lambda it: it["z"]):
            persp = c["z"] ** 1.45
            cx = vx_c + (c["tx"] - vx_c) * persp
            cy = vy_c + (c["ty"] - vy_c) * persp
            sz = 24.0 + persp * 110.0
            in_zone = 0.65 <= c["z"] <= 1.18
            alpha = int(min(255, 85 + persp * 170))
            col = c["col"]
            # Vibrant beveled neon rhythm cube with crisp bright border & glowing directional prompt
            self.gfx.draw_tex(glow, cx, cy, sz * 2.1, sz * 2.1, alpha=int(alpha * (0.78 if in_zone else 0.45)), color=col)
            self.gfx.draw_rect(cx - sz * 0.5, cy - sz * 0.5, sz, sz, (*col, min(255, alpha)))
            self.gfx.draw_rect(cx - sz * 0.41, cy - sz * 0.41, sz * 0.82, sz * 0.82, (16, 20, 42, min(245, alpha)))
            self.gfx.draw_rect_outline(cx - sz * 0.5, cy - sz * 0.5, sz, sz, (255, 255, 255, alpha))
            if sz > 44:
                self.gfx.draw_text(c["dir"], cx, cy - 14, "md" if sz > 78 else "sm", (255, 255, 255), "center")
            if in_zone:
                self.gfx.draw_tex(ring, cx, cy, sz * 1.48, sz * 1.48, alpha=190, color=(255, 255, 255))
        self.draw_fx()


# ==============================================================================
# 9. LASER HEIST VAULT (DODGE SECURITY LASERS & CRACK VAULT NODES!)
# ==============================================================================

class LaserHeistScene(BaseScene):
    id = "laser_heist"
    name = "Laser Heist Vault"
    category = "arcade"
    accent = (244, 63, 94)
    description = "Dodge sweeping crimson security lasers to crack glowing cyan vault switches! Amazing in EyeToy mode!"

    def __init__(self, gfx, sound):
        super().__init__(gfx, sound)
        self.bg_tex = self.gfx.load_bg("museum_vault")
        self.lasers = [
            {"x1": 140.0, "y1": 120.0, "ang": 0.4, "spd": 0.48, "span": 0.9, "base": 0.55},
            {"x1": SCREEN_W - 140.0, "y1": 120.0, "ang": 2.4, "spd": -0.58, "span": 0.85, "base": 2.55},
            {"x1": SCREEN_W * 0.5, "y1": 74.0, "ang": 1.57, "spd": 0.72, "span": 0.65, "base": 1.57},
        ]
        self.node = None
        self.alarm_t = 0.0
        self.alarm_cd = 0.0
        self.streak = 0
        self._spawn_node()

    def _spawn_node(self):
        self.node = {
            "x": random.uniform(190, SCREEN_W - 190),
            "y": random.uniform(220, SCREEN_H - 130),
            "prog": 0.0,
        }

    def reset(self):
        super().reset()
        self.alarm_t = 0.0
        self.streak = 0
        self._spawn_node()

    @staticmethod
    def _pt_seg_dist(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1.0:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def update(self, dt, now, blobs, flow, state):
        self.update_fx(dt, now)
        if dt <= 0:
            return
        self.alarm_t = max(0.0, self.alarm_t - dt)
        self.alarm_cd = max(0.0, self.alarm_cd - dt)

        # Sweep security laser emitters smoothly
        active_beams = []
        for idx, ls in enumerate(self.lasers):
            ang = ls["base"] + math.sin(now * ls["spd"] + idx * 1.7) * ls["span"]
            ls["ang"] = ang
            x2 = ls["x1"] + math.cos(ang) * 1450.0
            y2 = ls["y1"] + math.sin(ang) * 1450.0
            active_beams.append((ls["x1"], ls["y1"], x2, y2))

        # Check laser trip against player motion blobs
        tripped = False
        if self.alarm_cd <= 0.0:
            for b in blobs[:5]:
                for x1, y1, x2, y2 in active_beams:
                    if self._pt_seg_dist(b.x, b.y, x1, y1, x2, y2) < 28.0:
                        tripped = True
                        break
                if tripped:
                    break
        if tripped:
            self.alarm_t = 0.65
            self.alarm_cd = 1.0
            self.streak = 0
            self.sound.play("bomb")
            self.add_score(-25, now, (SCREEN_W * 0.5, 160), (244, 63, 94), "LASER TRIPPED! -25")

        # Check cyan vault switch crack!
        nd = self.node
        touching = False
        for b in blobs[:6]:
            if (nd["x"] - b.x) ** 2 + (nd["y"] - b.y) ** 2 <= (54 + b.r * 0.65) ** 2:
                touching = True
                break
        if touching and self.alarm_t <= 0.05:
            nd["prog"] = min(1.0, nd["prog"] + dt * 2.6)
            if nd["prog"] >= 1.0:
                self.streak += 1
                pts = 100 + min(150, (self.streak - 1) * 25)
                self.sound.play("goal")
                self.add_score(pts, now, (nd["x"], nd["y"] - 25), (34, 211, 238), f"VAULT CRACKED +{pts}!")
                self.emit_burst(nd["x"], nd["y"], (34, 211, 238), 26, 380.0, 26.0, 0.0, "star")
                self._spawn_node()
        else:
            nd["prog"] = max(0.0, nd["prog"] - dt * 0.9)

    def draw(self, now, blobs, mirror_rgb, state):
        self.draw_bg_with_mirror(self.bg_tex, mirror_rgb, state.view_mode, state.mirror_alpha)
        glow = self.gfx.tex["glow_white"]
        ring = self.gfx.tex["aura_ring"]

        # Alarm flash wash
        if self.alarm_t > 0:
            self.gfx.draw_rect(0, 54, SCREEN_W, SCREEN_H - 54, (244, 20, 48, int(self.alarm_t * 130)))

        # Glowing cyan diamond vault lock node
        nd = self.node
        pulse = 1.0 + 0.12 * math.sin(now * 6.0)
        self.gfx.draw_tex(glow, nd["x"], nd["y"], 145 * pulse, 145 * pulse, alpha=145, color=(34, 211, 238))
        self.gfx.draw_tex(ring, nd["x"], nd["y"], 96 * pulse, 96 * pulse, alpha=235, color=(120, 245, 255))
        if nd["prog"] > 0.02:
            self.gfx.draw_tex(ring, nd["x"], nd["y"], 96 * (1.0 - nd["prog"] * 0.65), 96 * (1.0 - nd["prog"] * 0.65),
                              alpha=255, color=(52, 211, 153))
        self.gfx.draw_text("CRACK", nd["x"], nd["y"] - 10, "sm", (255, 255, 255), "center")

        # Sweeping crimson laser beams (multi-pass glowing beam!)
        for ls in self.lasers:
            x1, y1 = ls["x1"], ls["y1"]
            x2 = x1 + math.cos(ls["ang"]) * 1450.0
            y2 = y1 + math.sin(ls["ang"]) * 1450.0
            self.gfx.draw_tex(glow, x1, y1, 44, 44, alpha=220, color=(255, 35, 65))
            for off in (-3, -2, -1, 0, 1, 2, 3):
                a = 255 if off == 0 else (180 if abs(off) == 1 else 80)
                c = (255, 235, 240, a) if off == 0 else (255, 28, 62, a)
                self.gfx.draw_line((x1 + off, y1), (x2 + off, y2), c)

        if state.show_aura:
            self.gfx.draw_motion_aura(blobs, (52, 211, 153))
        self.gfx.draw_text(f"STEALTH STREAK: {self.streak}", SCREEN_W * 0.5, SCREEN_H - 36, "sm", (180, 240, 255), "center")
        self.draw_fx()
