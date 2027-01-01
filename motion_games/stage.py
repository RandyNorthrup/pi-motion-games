"""What every scene is built on: the room, particles, the score display and rounds."""

from dataclasses import dataclass, field as attribute
import math

import numpy as np

from .bodies import Aside, Bodies, Glass, Slide
from .engine.field import Field
from .gfx import BLUE, GOLD, GREEN, INK, PINK, RED, WHITE
from .mirror import People
from .vision import SCREEN_H as H, SCREEN_W as W

TAU = math.tau
RAINBOW = np.array([(255, 92, 108), (255, 158, 66), (255, 214, 72), (110, 214, 110), (72, 196, 240), (120, 132, 255),
                    (222, 116, 240)], np.float32)
# Cells of the "ui" sheet.
TROPHY, STAR, CROWN, HEART, CLOCK, HAND, FEET, POPPER, MEDAL = range(9)
EDGE = 44.0  # how close the marker of a controller gets to the edge


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def ease(value):
    """Smooth 0..1, for a number or an array."""
    value = np.minimum(np.maximum(value, 0.0), 1.0) if isinstance(value, np.ndarray) else clamp(value)
    return value * value * (3 - 2 * value)


def bounce(age, length=0.45):
    """Pop-in scale that overshoots once and settles at 1."""
    if isinstance(age, np.ndarray):
        t = np.minimum(np.maximum(age / length, 0), 1)
        return 1 - np.cos(t * 7.5) * (1 - t) ** 2
    t = clamp(age / length)
    return 1 - math.cos(t * 7.5) * (1 - t) ** 2


@dataclass
class Room:
    """What the scene may know about the people in front of it."""

    field: Field = attribute(default_factory=Field)
    blobs: list = attribute(default_factory=list)
    view_mode: str = "wall"
    players: int = 1
    mirror: object = None
    bodies: Bodies = attribute(default_factory=Bodies)  # what the players hide in the mirror view
    mirror_alpha: float = 0.38
    present: float = 0.0  # seconds since somebody arrived, 0 when empty
    absent: float = 0.0   # seconds since the last person left
    problem: str = ""     # why tracking cannot work, for the operator
    news: bool = True     # whether the field changed since the last frame. The camera is slower than the display
    touch: bool = True    # whether games are chosen on the picture itself
    code: bool = False    # whether the menu shows how to join with a phone
    ways: object = None   # how a phone gets here at the moment (network.Ways), once that is known
    untouched: float = 0.0  # seconds since somebody used a phone or a key
    offer: bool = False   # whether a press may start a calibration, because the last one does not fit any more
    blind: bool = False   # whether no camera sees the people, even if that is no problem
    hands: bool = False   # whether somebody plays by touch or with a controller (hands.py)
    button: str = ""      # what stands on the button of the controller in use, if there is one
    taps: list = attribute(default_factory=list)      # where fingers have tapped and buttons were pressed since the last frame
    standing: list = attribute(default_factory=list)  # the markers of controllers that stand in the picture without touching it
    invited: int | None = None  # the animal of the phone that has its turn and should choose a game

    def advance(self, dt):
        if self.hands or self.field.coverage > 0.0015:
            self.present += dt
            self.absent = 0.0
        else:
            self.absent += dt
            if self.absent > 1.5:
                self.present = 0.0


class Particles:
    """A fixed pool of particles that move and draw as arrays."""

    def __init__(self, capacity=700):
        self.data = np.zeros((11, capacity), np.float32)
        self.x, self.y, self.vx, self.vy, self.life, self.span, self.size, self.gravity, self.drag, self.spin, self.turn = self.data
        self.color = np.zeros((capacity, 3), np.float32)
        self.cell = np.zeros(capacity, np.intp)
        self._next = 0
        self.alive = 0

    def add(self, x, y, vx, vy, color, *, life=0.7, size=20.0, gravity=0.0, drag=1.5, spin=0.0, cell=0):
        n = len(np.atleast_1d(x))
        at = (self._next + np.arange(n)) % len(self.x)
        self._next = (self._next + n) % len(self.x)
        for row, value in ((self.x, x), (self.y, y), (self.vx, vx), (self.vy, vy), (self.life, life), (self.span, life),
                           (self.size, size), (self.gravity, gravity), (self.drag, drag), (self.spin, spin)):
            row[at] = value
        self.turn[at] = np.random.uniform(0, TAU, n)
        self.color[at], self.cell[at] = color, cell
        self.alive = max(self.alive, float(np.max(life)))

    def update(self, dt):
        if self.alive <= 0:
            return
        self.life -= dt
        self.alive = float(self.life.max())
        keep = np.maximum(0, 1 - self.drag * dt)
        self.vx *= keep
        self.vy *= keep
        self.vy += self.gravity * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.turn += self.spin * dt

    def live(self):
        return np.flatnonzero(self.life > 0) if self.alive > 0 else np.empty(0, np.intp)


class Effects:
    """Sparks, confetti, stars, rings and floating text, on top of any scene."""

    def __init__(self, gfx, pull=1.0):
        """``pull`` is how much things fall towards the lower edge: not at all when the camera looks straight down."""
        self.gfx, self.rng, self.pull = gfx, np.random.default_rng(), pull
        self.sparks, self.paper, self.stars = Particles(700), Particles(400), Particles(120)
        self.rings, self.words = [], []
        self.ui = gfx.sheet("ui")

    def _spray(self, count, speed):
        angle, power = self.rng.uniform(0, TAU, count), speed * self.rng.uniform(0.25, 1.0, count)
        return np.cos(angle) * power, np.sin(angle) * power

    def burst(self, x, y, color=GOLD, count=18, speed=420.0, size=34.0, gravity=300.0, life=0.7):
        vx, vy = self._spray(count, speed)
        self.sparks.add(np.full(count, x), y, vx, vy, color, life=life * self.rng.uniform(0.6, 1.1, count),
                        size=size * self.rng.uniform(0.5, 1.2, count), gravity=gravity * self.pull, drag=2.6)

    def confetti(self, x, y, count=26, speed=620.0, colors=RAINBOW):
        vx, vy = self._spray(count, speed)
        self.paper.add(np.full(count, x), y, vx, vy - speed * 0.35 * self.pull, colors[self.rng.integers(len(colors), size=count)],
                       life=self.rng.uniform(1.0, 1.9, count), size=self.rng.uniform(9, 17, count), gravity=560.0 * self.pull, drag=1.9,
                       spin=self.rng.uniform(-9, 9, count))

    def star(self, x, y, count=6, speed=420.0, size=44.0):
        vx, vy = self._spray(count, speed)
        self.stars.add(np.full(count, x), y, vx, vy - 120 * self.pull, WHITE, life=self.rng.uniform(0.7, 1.1, count),
                       size=size * self.rng.uniform(0.6, 1.1, count), gravity=500.0 * self.pull, spin=self.rng.uniform(-5, 5, count), cell=STAR)

    def ring(self, x, y, color=WHITE, size=220.0, life=0.5):
        self.rings.append([x, y, color, size, life, life])
        del self.rings[:-24]

    def word(self, text, x, y, color=WHITE, size=48, life=0.95):
        self.words.append([text, clamp(x, 90, W - 90), clamp(y, 90, H - 40), color, size, life, life])
        del self.words[:-10]

    def update(self, dt):
        for pool in (self.sparks, self.paper, self.stars):
            pool.update(dt)
        for item in self.rings:
            item[4] -= dt
        for item in self.words:
            item[5] -= dt
            item[2] -= 62 * dt
        self.rings = [r for r in self.rings if r[4] > 0]
        self.words = [w for w in self.words if w[5] > 0]

    def draw(self):
        ren = self.gfx.ren
        for x, y, color, size, life, span in self.rings:
            t = life / span
            self.gfx.draw(self.gfx.ring, x, y, size * (1 - t * t * 0.85), color=color, alpha=t)
        p = self.paper
        at = p.live()
        if len(at):
            # Paper tumbles: its apparent height follows a second rotation.
            ren.sprites(self.gfx.white, p.x[at], p.y[at], p.size[at], p.size[at] * (0.25 + 0.75 * np.abs(np.cos(p.turn[at] * 2.3))), p.turn[at],
                        color=p.color[at], alpha=np.minimum(1, p.life[at] * 3))
        p = self.stars
        at = p.live()
        if len(at):
            self.ui.draw(p.cell[at], p.x[at], p.y[at], p.size[at], angle=np.sin(p.turn[at]) * 0.6, alpha=np.minimum(1, p.life[at] * 3))
        p = self.sparks
        at = p.live()
        if len(at):
            t = p.life[at] / p.span[at]
            ren.points(self.gfx.spark, p.x[at], p.y[at], p.size[at] * (0.35 + 0.65 * t), color=p.color[at], alpha=t)
        for text, x, y, color, size, life, span in self.words:
            self.gfx.text(text, x, y, size, color, alpha=min(1, life * 4), scale=float(bounce(span - life, 0.35)))


class Scene:
    """A world to play in, without score or end. Subclasses fill in build, update and draw."""

    id = name = hint = ""
    category = "nature"  # nature | world | games | music | pets
    # Where the picture is seen from. All art of a scene has to share this view, or the illusion breaks:
    # "above" looks straight down and suits a floor, "front" stands upright and suits a wall, "any" has no up or down.
    camera = ""
    accent = (90, 200, 240)
    description = ""
    music = "calm"
    # How it feels to play with a controller or by touch.
    floats = False      # whether the marker of a controller touches nothing on its way, only while its button is held
    gentle = False      # whether a touch comes down softly. Elsewhere it has the force of a stomp or a slap
    over_players = False  # whether the scene is in front of the players in the mirror, because nearly all of it is buttons
    banner = 200          # how wide the clock or the title at the upper edge is

    def __init__(self, gfx, sound):
        self.gfx, self.ren, self.sound = gfx, gfx.ren, sound
        self.rng = np.random.default_rng()
        self.fx = Effects(gfx, 0.0 if self.camera == "above" else 1.0)
        self.top = Slide(W / 2)  # where the clock or a title is, so that it covers no face
        self.glass = Glass()     # where the players see through themselves
        self.age = 0.0
        self.score = self.best = 0
        self.build()

    def build(self):
        """Load the art and set up the state."""

    def update(self, dt, room):
        """Move everything by dt seconds."""

    def draw(self, room):
        """Draw the frame below the shared effects. The players in the mirror stand in front of it."""

    def needed(self, room):
        """What everybody has to see right now although it cannot make room for the players: (x, y, width, height) of each."""
        return ()

    def signs(self, room):
        """Draw what has to stay readable in front of the players: marks, names and cards."""

    def clear(self):
        """Wipe whatever the players left behind."""

    def area(self, _number):
        """Where the marker of this player may go: left, top, right and bottom."""
        return EDGE, EDGE, W - EDGE, H - EDGE

    # Called by the main loop.
    def advance(self, dt, room):
        self.age += dt
        self.top.lead(dt, room.bodies, 60, self.banner, 110, 400, W - 400)
        self.update(dt, room)
        needed = self.needed(room) if room.bodies.here else ()
        if needed or self.glass.on:
            self.glass.lead(dt, needed)
        self.fx.update(dt)

    def render(self, room, *, hud=True):
        self.draw(room)
        if not self.over_players and isinstance(room.mirror, People):
            self.gfx.mirror(room.mirror, glass=self.glass)
        self.signs(room)
        self.fx.draw()
        if hud:
            self.overlay(room)

    def overlay(self, room):
        left = 5.0 - self.age
        if left > 0 and self.hint:
            self.title_card(min(1.0, left * 2, self.age * 4))

    def title_card(self, alpha):
        self.gfx.plate(W / 2, H - 92, max(620, self.gfx.width(self.hint, 30) + 90), 116, self.dark(), 0.86 * alpha, 40)
        self.gfx.text(self.name, W / 2, H - 116, 46, self.accent, alpha=alpha)
        self.gfx.text(self.hint, W / 2, H - 70, 30, alpha=alpha, edge=None)

    def dark(self):
        """A deep plate color that suits the scene."""
        return tuple(int(c * 0.16 + i * 0.75) for c, i in zip(self.accent, INK, strict=True))

    @classmethod
    def suits(cls, surface):
        """Whether the scene looks right there. Things that stand upright look fallen over on a floor."""
        return surface != "floor" or cls.camera != "front"

    # Helpers for scenes.
    def background(self, tex, room):
        self.ren.backdrop(tex)
        self.mirror(room)

    def mirror(self, room, share=1.0):
        """The place for the pale picture of the room, if the players see that. Those who are cut out of it come later."""
        people = isinstance(room.mirror, People)
        if room.mirror is not None and (self.over_players or not people):
            self.gfx.mirror(room.mirror, 1.0 if people else room.mirror_alpha * share)

    def random(self, low, high, size=None):
        return self.rng.uniform(low, high, size)


class Game(Scene):
    """A round with a clock: wait for players, count down, play, show the result, repeat."""

    category = "games"
    music = "play"
    seconds = 75
    versus = False      # can be played by two teams, one on each half of the screen
    computer = False    # the computer takes the place of a missing second team
    own_half = False    # whether each of two teams stays on its half
    medals = (20, 45, 80)  # points for one, two and three stars
    noun = "points"

    def __init__(self, gfx, sound):
        self.phase, self.phase_age, self.clock = "wait", 0.0, float(self.seconds)
        self.teams = False
        self.points = [0, 0]
        self.streak, self._streak_left = 0, 0.0
        self._kept_hud = None
        self._shown = [0.0, 0.0]
        self._bump = [0.0, 0.0]
        super().__init__(gfx, sound)

    def area(self, number):
        """With two teams, the first and third player are red and the others blue."""
        left, top, right, bottom = super().area(number)
        if not (self.teams and self.own_half):
            return left, top, right, bottom
        return (left, top, W / 2 - EDGE, bottom) if self.team_of(number) == 0 else (W / 2 + EDGE, top, right, bottom)

    def team_of(self, number):
        return number % 2

    # Subclasses fill these in.
    def start(self, room):
        """Reset for a new round."""

    def play(self, dt, room):
        """Advance the running round."""

    def ambient(self, dt, room):
        """Keep the scene alive between rounds."""

    def award(self, points, x=None, y=None, *, team=0, color=GOLD, text=None):
        if self.phase == "play":  # a ball may still roll when the time is up
            self.points[team] = max(0, self.points[team] + points)
            self._bump[team] = 1.0
        if points > 0:
            self.streak, self._streak_left = self.streak + 1, 1.6
        else:
            self.streak = 0
        if x is not None:
            self.fx.word(text or f"{points:+d}", x, y, color if points > 0 else RED, 52 if points > 0 else 44)

    def finish(self):
        if self.phase == "play":
            self._enter("over")
            self.best = max(self.best, *self.points)
            self.sound.play("win")

    def _enter(self, phase):
        self.phase, self.phase_age, self._kept_hud = phase, 0.0, None

    @property
    def playing(self):
        return self.phase == "play"

    def side(self, x):
        """Team that owns a place on the screen."""
        return int(x > W / 2) if self.teams else 0

    def update(self, dt, room):
        before, self.phase_age = self.phase_age, self.phase_age + dt
        for i in (0, 1):
            self._shown[i] += (self.points[i] - self._shown[i]) * min(1, 12 * dt)
            self._bump[i] = max(0.0, self._bump[i] - 4 * dt)
        self._streak_left -= dt
        if self._streak_left < 0:
            self.streak = 0
        if self.phase == "wait":
            self.ambient(dt, room)
            if self.phase_age > 1.2 and room.present > 0.5:
                self._enter("count")
        elif self.phase == "count":
            self.ambient(dt, room)
            if int(before / 0.8) != int(self.phase_age / 0.8) or before == 0:
                self.sound.play("tick")
            if self.phase_age > 2.4:
                self.points, self.clock, self.streak = [0, 0], float(self.seconds), 0
                self.teams = self.versus and room.players == 2
                self.start(room)
                self._enter("play")
                self.sound.play("go")
        elif self.phase == "play":
            if room.absent < 10:
                last = self.clock
                self.clock -= dt
                if self.clock < 5 and int(last) != int(self.clock):
                    self.sound.play("tick")
            elif room.absent > 25:
                self._enter("wait")
            self.play(dt, room)
            if self.clock <= 0:
                self.finish()
        else:
            self.ambient(dt, room)
            if self.stars() and int(before * 5) != int(self.phase_age * 5) and self.phase_age < 2.5:
                self.fx.confetti(self.random(120, W - 120), self.random(60, 220), 14)
            if self.phase_age > 9:
                self._enter("wait")
        self.score = self.points[0]

    def stars(self):
        return sum(max(self.points) >= goal for goal in self.medals)

    # -- display ------------------------------------------------------------------------
    def overlay(self, room):
        if self.phase == "wait":
            self._title(room)
        elif self.phase == "count":
            step = self.phase_age / 0.8
            self.gfx.text(("3", "2", "1")[min(2, int(step))], W / 2, H / 2, 220, GOLD, scale=float(bounce(step % 1 * 0.8, 0.4)))
        elif self.phase == "play":
            # Lettering takes time to lay out, and half the frame rate is plenty for it.
            if self._kept_hud is None:
                self._kept_hud = self.ren.keep(self.hud)
            else:
                self.ren.repeat(self._kept_hud)
                self._kept_hud = None
            if self.phase_age < 0.8:
                self.gfx.text("GO!", W / 2, H / 2, 220, GREEN, scale=float(bounce(self.phase_age, 0.4)), alpha=min(1, (0.8 - self.phase_age) * 4))
        else:
            self._result()

    def _title(self, room):
        size = float(bounce(self.phase_age, 0.5))
        gfx = self.gfx
        middle = H / 2 if room.mirror is None else H - 142  # whoever sees themselves is not covered
        gfx.plate(W / 2, middle, 860, 250, self.dark(), 0.9, 56)
        gfx.text(self.name, W / 2, middle - 62, 92, self.accent, scale=size, fit=800)
        gfx.text(self.hint, W / 2, middle + 14, 36, edge=None, fit=790)
        nod = math.sin(self.age * 5) * 8
        feet = room.view_mode == "floor" and not room.blind
        self.fx.ui.draw(FEET if feet else HAND, W / 2 - 150, middle + 76 + nod, 74)
        gfx.text("Step in to play!" if feet else "Touch to play!" if room.blind else "Wave to play!", W / 2 - 100, middle + 78, 36, PINK, align=0)

    def hud(self):
        """The display during a round, made of quads only: images, plates and lettering."""
        gfx, ui, middle = self.gfx, self.fx.ui, self.top.x
        left = max(0, math.ceil(self.clock))
        hurry = left <= 10
        beat = 1 + (0.12 * (1 - self.clock % 1) if hurry else 0)
        gfx.plate(middle, 44, 168, 60, RED if hurry else self.dark(), 0.88, 30)
        ui.draw(CLOCK, middle - 62, 42, 66 * beat, angle=math.sin(self.age * 12) * 0.12 if hurry else 0.0)
        gfx.text(f"{left // 60}:{left % 60:02d}", middle + 22, 44, 40, scale=beat)
        if self.teams:
            for team, (x, color) in enumerate(((150, RED), (W - 150, BLUE))):
                gfx.plate(x, 48, 220, 68, color, 0.95, 34)
                gfx.text(round(self._shown[team]), x, 48, 56, scale=1 + 0.35 * self._bump[team])
        else:
            text = str(round(self._shown[0]))
            width = 116 + gfx.width(text, 52)
            gfx.plate(26 + width / 2, 46, width, 64, self.dark(), 0.88, 32)
            ui.draw(STAR, 66, 44, 72 * (1 + 0.3 * self._bump[0]), angle=self._bump[0] * 0.5)
            gfx.text(text, 106, 46, 52, GOLD, align=0, scale=1 + 0.18 * self._bump[0])
        if self.streak >= 5:
            gfx.text(f"{self.streak} in a row!", middle, 104, 36, GOLD, scale=1 + 0.05 * math.sin(self.age * 14))

    def headline(self):
        if self.teams:
            red, blue = self.points
            return ("It's a tie!", GOLD) if red == blue else ("Red team wins!", RED) if red > blue else ("Blue team wins!", BLUE)
        return ("Good try!", "Well done!", "Fantastic!", "Superstars!")[self.stars()], GOLD

    def _result(self):
        gfx, ui, age = self.gfx, self.fx.ui, self.phase_age
        gfx.rect(0, 0, W, H, (14, 8, 40), 0.45 * clamp(age * 3))
        grow = float(bounce(age, 0.5))
        gfx.plate(W / 2, H / 2 + 24, 780 * grow, 430 * grow, self.dark(), 0.95, 60)
        if age < 0.35:
            return
        text, color = self.headline()
        gfx.text(text, W / 2, H / 2 - 62, 84, color, fit=700)
        if self.teams:
            ui.draw(TROPHY, W / 2, H / 2 - 190, 210 * float(bounce(age - 0.35)))
            for x, points, tint in ((W / 2 - 170, self.points[0], RED), (W / 2 + 170, self.points[1], BLUE)):
                gfx.plate(x, H / 2 + 74, 250, 130, tint, 1.0, 40)
                gfx.text(points, x, H / 2 + 74, 104)
        else:
            for i in range(3):
                since = age - 0.45 - 0.4 * i
                x, y = W / 2 + (i - 1) * 170, H / 2 - 178 - (24 if i == 1 else 0)
                won = i < self.stars() and since > 0
                ui.draw(STAR, x, y, 170 * (float(bounce(since)) if won else 0.8), color=WHITE if won else (70, 60, 110), angle=(i - 1) * 0.16)
            gfx.text(round(self._shown[0]), W / 2, H / 2 + 52, 124, WHITE)
            best = "New record!" if self.points[0] >= self.best > 0 else f"Best: {self.best}"
            gfx.text(f"{self.noun}    {best}", W / 2, H / 2 + 136, 36, (214, 206, 240), edge=None)
        gfx.text(f"Next round in {max(1, math.ceil(9 - age))}", W / 2, H / 2 + 204, 30, GOLD, edge=None)


class Flock:
    """Moving creatures as arrays, with the steering rules several scenes share."""

    def __init__(self, count, rng, *, speed=90.0, margin=60.0):
        # Both directions in one array: for so few creatures each step takes as long as for thousands, so half as many are twice as quick.
        self.places = np.array((rng.uniform(80, W - 80, count), rng.uniform(80, H - 80, count)), np.float32)
        self.heading = rng.uniform(-math.pi, math.pi, count).astype(np.float32)
        self.ways = np.array((np.cos(self.heading), np.sin(self.heading)), np.float32) * speed
        self.phase = rng.uniform(0, TAU, count).astype(np.float32)
        self.speed, self.margin, self.rng = speed, margin, rng
        self.count = count
        self._far = np.array(((W - margin,), (H - margin,)), np.float32)
        self._itself = np.eye(count, dtype=np.float32) * 1e6

    x = property(lambda self: self.places[0], lambda self, value: np.copyto(self.places[0], value, "unsafe"))
    y = property(lambda self: self.places[1], lambda self, value: np.copyto(self.places[1], value, "unsafe"))
    vx = property(lambda self: self.ways[0], lambda self, value: np.copyto(self.ways[0], value, "unsafe"))
    vy = property(lambda self: self.ways[1], lambda self, value: np.copyto(self.ways[1], value, "unsafe"))

    def spread(self, distance):
        """Unit-scale push away from close neighbors, plus the pair distances."""
        away = self.places[:, :, None] - self.places[:, None]
        d = np.hypot(away[0], away[1]) + self._itself
        push = np.add.reduce(away * np.maximum(0, 1 / np.maximum(d, 1) - 1 / distance), 2)
        return push[0], push[1], d

    def steer(self, dt, ax, ay, *, top=None, low=None, turn=9.0, edge=700.0, drag=0.0):
        """Accelerate, stay on screen, keep speeds within limits, and turn the body smoothly."""
        places, ways = self.places, self.ways
        pull = (np.minimum(np.maximum(places, self.margin), self._far) - places) * (edge / self.margin)
        pull[0] += ax
        pull[1] += ay
        ways *= max(0.0, 1 - drag * dt)
        ways += pull * dt
        pace = np.hypot(ways[0], ways[1]) + 1e-3
        limited = np.minimum(np.maximum(pace, self.speed * 0.5 if low is None else low), self.speed if top is None else top)
        ways *= limited / pace
        places += ways * dt
        want = np.arctan2(ways[1], ways[0])
        delta = (want - self.heading + math.pi) % TAU - math.pi
        self.heading += delta * np.where(limited > 6, min(1.0, turn * dt), 0)
        return limited


__all__ = ["Aside", "BLUE", "FEET", "GOLD", "GREEN", "Game", "Effects", "Flock", "HAND", "HEART", "H", "INK", "MEDAL", "PINK", "POPPER", "Particles",
           "RAINBOW", "RED", "Room", "STAR", "Scene", "Slide", "TAU", "TROPHY", "W", "WHITE", "CROWN", "CLOCK", "bounce", "clamp", "ease"]
