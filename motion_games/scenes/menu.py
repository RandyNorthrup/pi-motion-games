"""The menu on the picture itself: stand on a game or touch it, and it starts. No phone needed."""

import math

import cv2
import numpy as np

from ..engine.render import Texture
from ..gfx import ASSETS_DIR, Sheet
from ..navigation import NIGHT, Spot, card, progress, stay
from ..network import other_way
from ..overlays import code_pictures
from ..saver import Saver
from ..stage import BLUE, FEET, GOLD, HAND, RED, WHITE, H, Scene, W, bounce, clamp, ease
from ..turns import ANIMALS, animal

PITCH, PICTURE, ROW = 259, 232, 318     # distance and size of the cards, and the middle of their row
PHONES = 622                            # the middle of the plate that shows how to use a phone
ON_PAGE, COLUMNS = 4, 8                 # cards on a page, and pictures side by side in the texture
FLIP = 7.0                              # seconds until the next page while nobody is there
TEAMS_WAIT = 9.0
SAVER = 180.0                           # seconds without anybody until the screen saver comes
ORDER = ("games", "nature", "world", "music", "pets")
SOFT = (206, 198, 240)
# Which part of a wide card its square shows, from 0 (left) to 1 (right), where the middle would miss the point.
LOOK = {"planet_earth": 0.0, "sheep_roundup": 0.0, "soccer": 0.0, "crab_beach": 0.0, "frosty_window": 0.15, "safari": 0.9, "cloud_sweep": 0.9,
        "cat_and_mouse": 0.8}


class Menu(Scene):
    id, name, category = "menu", "All Games", "setup"
    camera = "any"
    description = "The menu on the picture. Stand on a game or touch it for a moment, and it starts."
    accent = (255, 209, 72)
    music = "calm"
    floats = gentle = True

    def build(self):
        from . import SCENES  # it lists this scene as well

        self.sky, self.faces = self.gfx.backdrop("galaxy", 0.5), self.gfx.sheet("animals")
        self.entries = sorted((cls for cls in SCENES.values() if cls.category in ORDER), key=lambda cls: ORDER.index(cls.category))
        self.pictures = self._pictures([cls.id for cls in self.entries])
        self.number = {cls.id: i for i, cls in enumerate(self.entries)}
        self.ways, self.codes, self.kept = None, {}, None   # how phones get here, and the finished drawing of that
        self.shown, self.page, self.surface = self.entries, 0, None
        self.cards = [Spot(W / 2 + (i - 1.5) * PITCH, ROW, 246, 316) for i in range(ON_PAGE)]
        self.arrows = [Spot(56, ROW, 104, 330, 0.7, again=True), Spot(W - 56, ROW, 104, 330, 0.7, again=True)]
        self.teams = [Spot(W / 2 - 215, ROW + 20, 370, 330), Spot(W / 2 + 215, ROW + 20, 370, 330)]
        self.game = None        # chosen, but the number of teams is still open
        self.chosen = None      # (scene, play mode or None) for the show to open
        self.phones, self.card = Spot(W / 2, PHONES, 860, 168), False  # a tap there asks the show for the large card with the codes
        self.repair, self.wants_calibration = Spot(W - 116, 62, 208, 92), False    # shown while the camera does not see the picture in its place
        self.since = self.slid = self.quiet = 0.0
        self.saving, self.awake = 0.0, 1.0      # seconds of the screen saver, and since its end
        self.saver = Saver(self.ren)
        self.way = 1

    def _pictures(self, names):
        """A square of every card, with round corners, side by side in one texture."""
        rows, size = math.ceil(len(names) / COLUMNS), PICTURE
        atlas = np.zeros((rows * size, COLUMNS * size, 4), np.uint8)
        mask = np.zeros((size * 4, size * 4), np.uint8)
        edge, corner = size * 4 - 1, 30 * 4
        cv2.rectangle(mask, (corner, 0), (edge - corner, edge), 255, -1)
        cv2.rectangle(mask, (0, corner), (edge, edge - corner), 255, -1)
        for x in (corner, edge - corner):
            for y in (corner, edge - corner):
                cv2.circle(mask, (x, y), corner, 255, -1)
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
        soft = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        for i, name in enumerate(names):
            picture = cv2.imread(str(ASSETS_DIR / "cards" / f"{name}.jpg"))
            high, wide = picture.shape[:2]
            left = round((wide - high) * LOOK.get(name, 0.5))
            square = cv2.resize(picture[:, left:left + high], (size, size), interpolation=cv2.INTER_AREA)
            y, x = i // COLUMNS * size, i % COLUMNS * size
            atlas[y:y + size, x:x + size, :3] = cv2.multiply(cv2.cvtColor(square, cv2.COLOR_BGR2RGB), soft, scale=1 / 255)
            atlas[y:y + size, x:x + size, 3] = mask
        return Sheet(Texture.from_array(self.ren, atlas), COLUMNS, rows, np.ones((COLUMNS * rows, 2), np.float32))

    # -- choosing ---------------------------------------------------------------------
    @property
    def pages(self):
        return math.ceil(len(self.shown) / ON_PAGE)

    def listed(self):
        """The games on this page."""
        return self.shown[self.page * ON_PAGE:(self.page + 1) * ON_PAGE]

    def turn(self, way):
        self.page, self.way, self.slid, self.quiet = (self.page + way) % self.pages, way, 0.0, 0.0
        self._fresh(self.cards)

    @staticmethod
    def _fresh(spots):
        for spot in spots:
            spot.fill, spot.ready = 0.0, False

    def update(self, dt, room):
        if room.view_mode != self.surface:
            self.surface, self.page = room.view_mode, 0
            self.shown = [cls for cls in self.entries if cls.suits(room.view_mode)]
        self.since, self.slid, self.quiet = self.since + dt, self.slid + dt, self.quiet + dt
        if room.absent < 1.5:
            self.quiet = 0.0
        self._rest(dt, room)
        if room.taps and room.code and self.game is None and self.phones.tapped(room.taps):
            self.card = True
        elif room.taps and room.offer and self.game is None and self.repair.tapped(room.taps):
            self.sound.play("go")
            self.wants_calibration = True
        elif self.chosen is not None or room.problem or not room.touch:
            pass
        elif self.game is None:
            self._choose_game(dt, room)
        else:
            self._choose_teams(dt, room)
        if self.game is None and self.quiet > FLIP:
            self.turn(1)

    def _rest(self, dt, room):
        """Whoever steps into the picture, or uses a phone or a key, ends the screen saver."""
        alone = 0.0 if self.game is not None or room.invited is not None else min(room.absent, room.untouched, self.age)
        if self.saving > 0 and alone < SAVER:
            self._fresh([*self.cards, *self.arrows])  # nobody has seen yet what they stand on
            self.slid = self.awake = 0.0
        self.saving, self.awake = max(0.0, alone - SAVER), self.awake + dt

    def _choose_game(self, dt, room):
        cards = self.cards[:len(self.listed())]
        if self.slid > 3:  # whoever still stands there means it
            for spot in cards:
                spot.ready = True
        spot = stay([*cards, *self.arrows], room.field, dt, room.taps)
        if spot is None:
            return
        self.fx.ring(spot.x, spot.y, GOLD, 420, 0.5)
        if spot in self.arrows:
            self.sound.play("flip")
            self.turn(-1 if spot is self.arrows[0] else 1)
            return
        game = self.listed()[self.cards.index(spot)]
        self.sound.play("go")
        self.fx.star(spot.x, spot.y - 40, 8)
        if getattr(game, "versus", False):
            self.game, self.since = game, 0.0
            self._fresh([*self.teams, *self.arrows])
        else:
            self.chosen = game.id, None

    def back(self):
        """From the number of teams to the games."""
        if self.game is not None and self.chosen is None:
            self.sound.play("flip")
            self.game = None
            self._fresh([*self.cards, *self.arrows])
            self.slid = 0.0

    def _choose_teams(self, dt, room):
        spot = stay([*self.teams, self.arrows[0]], room.field, dt, room.taps)
        if spot is self.arrows[0]:
            self.back()
        elif spot is not None:
            self.sound.play("go")
            self.fx.star(spot.x, spot.y, 8)
            self.chosen = self.game.id, "1p" if spot is self.teams[0] else "2p"
        elif self.since > TEAMS_WAIT:
            self.chosen = self.game.id, None

    # -- picture ----------------------------------------------------------------------
    def draw(self, room):
        if self.saving > 2:
            self._draw_saver(room, self.saving - 2)
            return
        self._draw_menu(room)
        dark = max(ease(self.saving / 2), 1 - ease(self.awake / 0.3))
        if dark > 0:
            self.gfx.rect(0, 0, W, H, (0, 0, 0), dark)

    def _draw_saver(self, room, seconds):
        """Light wanders over a black picture (see saver.py), and an invitation with it."""
        light = min(1.0, seconds / 3)
        self.saver.draw(seconds, light)
        if not room.touch or room.problem:
            text = "Pick a game on your phone!" if self._by_phone(room) else ""
        else:
            text = "Step in and play!"
        if text:
            self.gfx.text(text, W / 2 + 330 * math.sin(seconds * 0.031), H / 2 + 260 * math.sin(seconds * 0.047 + 1), 50, (150, 140, 90), alpha=light)

    def _draw_menu(self, room):
        self.ren.backdrop(self.sky, (0.62, 0.55, 0.85))
        if room.mirror is not None:
            self.gfx.mirror(room.mirror, room.mirror_alpha)
        self._heading(room)
        touch = room.touch and not room.problem
        if self.game is None:
            self._cards()
            if self.pages > 1 and touch:
                self._arrow(self.arrows[0], math.pi)
                self._arrow(self.arrows[1], 0.0)
            if self.pages > 1:
                for i in range(self.pages):
                    here = i == self.page
                    self.gfx.draw(self.gfx.disc, W / 2 + (i - (self.pages - 1) / 2) * 30, 502, 18 if here else 12, color=GOLD if here else SOFT, alpha=1 if here else 0.6)
            if touch:
                self._show_how(room)
            if room.offer:
                self._offer()
        else:
            self._teams()
            self._arrow(self.arrows[0], math.pi)
        if room.code and room.ways is not None:
            self._connect(room.ways)

    def _heading(self, room):
        gfx, sign = self.gfx, FEET if room.view_mode == "floor" and not room.blind else HAND
        how = {"floor": "Stand on a picture to start", "mirror": "Hold your hand on a picture to start"}.get("" if room.blind else room.view_mode, "Touch a picture to start")
        if room.button:
            how = f"Move with the stick, choose with {room.button}"
        color = WHITE
        if self.game is not None:
            title = self.game.name
        elif room.invited is not None:
            title, how, color = f"{animal(room.invited)}, it is your turn!", "Pick a game on your phone" + (", or right here" if room.touch and not room.problem else ""), GOLD
        elif room.problem or not room.touch:
            title, how, color = "Pick a game on your phone!" if self._by_phone(room) else "The next game starts soon!", room.problem, (255, 176, 120)
        else:
            title = "Pick a game!"
        gfx.text(title, W / 2, 56, 68, GOLD, fit=1000)
        if room.invited is not None and self.game is None:
            for x in (90, W - 90):
                gfx.draw(gfx.disc, x, 78, 128, color=GOLD)
                self.faces.draw(room.invited % len(ANIMALS), x, 78 + math.sin(self.age * 5) * 4, 112, flip=x > W / 2)
        if self.game is None and how:
            gfx.text(how, W / 2 + 26, 122, 34, color, fit=1000)
            if room.touch and not room.problem:
                wide = min(1000, gfx.width(how, 34))
                self.fx.ui.draw(sign, W / 2 + 26 - wide / 2 - 44, 120 + math.sin(self.age * 5) * 6, 62)
        elif self.game is not None:
            gfx.text("Who plays?", W / 2, 122, 34)

    def _offer(self):
        """The one press that repairs the touches of a camera."""
        spot = self.repair
        self.gfx.plate(spot.x, spot.y, spot.w, spot.h, (196, 84, 30), 0.95, 40)
        self.gfx.text("Calibrate", spot.x, spot.y - 14, 32, fit=spot.w - 28)
        self.gfx.text("the camera", spot.x, spot.y + 20, 24, fit=spot.w - 28)

    def _cards(self):
        gfx, slide = self.gfx, (1 - ease(self.slid / 0.3)) * 130 * self.way
        shade = clamp(self.slid / 0.2)
        for spot, cls in zip(self.cards, self.listed(), strict=False):
            grow = 1 + 0.05 * ease(spot.fill * 3)
            gfx.plate(spot.x + slide, spot.y, spot.w * grow, spot.h * grow, tuple(int(c * 0.42 + 22) for c in cls.accent), shade, 36)
        for spot, cls in zip(self.cards, self.listed(), strict=False):
            grow = 1 + 0.05 * ease(spot.fill * 3)
            self.pictures.draw(self.number[cls.id], spot.x + slide, spot.y - 35 * grow, PICTURE * grow, alpha=shade)
        for spot, cls in zip(self.cards, self.listed(), strict=False):
            gfx.text(cls.name, spot.x + slide, spot.y + 119, 32, alpha=shade, fit=226)
            spot.ring(gfx, y=spot.y - 35)

    def _arrow(self, spot, angle):
        gfx, press = self.gfx, spot.fill
        gfx.plate(spot.x, spot.y, 88 + 10 * press, 150 + 14 * press, GOLD if press > 0.05 else NIGHT, 0.9, 44)
        gfx.draw(gfx.arrow, spot.x, spot.y, 68, angle=angle)

    def _teams(self):
        gfx, size = self.gfx, float(bounce(self.since, 0.4))
        alone = "Against the computer" if getattr(self.game, "computer", False) else "One team"
        for spot, title, color, people in ((self.teams[0], alone, (120, 72, 190), (GOLD,)), (self.teams[1], "Two teams", (38, 112, 150), (RED, BLUE))):
            card(gfx, spot, color, title)
            for i, tint in enumerate(people):
                x, y = spot.x + (i - (len(people) - 1) / 2) * 150, spot.y - 50
                gfx.draw(gfx.disc, x, y - 46 * size, 74 * size, color=tint)
                gfx.plate(x, y + 50 * size, 124 * size, 96 * size, tint, 1.0, 44, shadow=False)
            spot.ring(gfx, 84, y=spot.y - 30)

    def _show_how(self, room):
        """While nobody is there, a hand or a foot shows how to choose."""
        t = self.quiet - 1.5
        if not 0 < t < FLIP - 2:
            return
        cards = self.listed()
        spot = self.cards[(self.page + 1) % len(cards)]
        come, press = ease(t / 0.9), clamp((t - 1.1) / 1.8)
        progress(self.gfx, spot.x, spot.y - 35, 64, press)
        alpha = min(1.0, t * 3, (FLIP - 2 - t) * 3)
        self.fx.ui.draw(FEET if room.view_mode == "floor" else HAND, spot.x + (1 - come) * 160, spot.y + 40 + (1 - come) * 170, 150, alpha=alpha)

    # -- phones -----------------------------------------------------------------------
    @staticmethod
    def _by_phone(room):
        """Whether a phone can get here."""
        return room.code and room.ways is not None and bool(room.ways.page)

    def _connect(self, ways):
        """How to use a phone instead. This is there all the time, so it is only put together when the network has changed."""
        if ways is self.ways:
            self.ren.repeat(self.kept)
            return
        self.ways, self.codes = ways, code_pictures(self.ren, ways, self.codes)
        self.kept = self.ren.keep(self._ways_in)

    def _ways_in(self):
        ways = self.ways
        if None in self.codes.values():
            return  # without the qrcode package
        if ways.near:
            self.gfx.plate(W / 2, PHONES, 1200, 168, NIGHT, 0.9, 40)
            self._way_in(ways.near, 60, f"Phone in {other_way(ways.wifi)[0]}", ("Point its camera at this code.", "The games open."), 360)
            self._way_in(ways.join, 640, "Any other phone", ("Point its camera at this code and", "join the Wi-Fi. The games open."), 380)
            return
        self.gfx.plate(W / 2, PHONES, 860, 168, NIGHT, 0.9, 40)
        title, network = "Or play with your phone", ways.wifi.get("wifi")
        if ways.join:
            self._way_in(ways.join, W / 2 - 416, title, ("Point its camera at the code and join the Wi-Fi.", "The games open by themselves."), 620)
        elif ways.page:
            self._way_in(ways.page, W / 2 - 416, title, ("Point its camera at the code.", f"It has to be in the same Wi-Fi: {network}" if network else "It has to be in the same network."), 620)
        else:
            self._words(W / 2 - 380, "No network for phones", ("Connect a network cable or a Wi-Fi, or switch the hotspot on.", "The code to scan then appears here."), 760)

    def _way_in(self, text, left, title, lines, wide):
        """A code, and what to do with it."""
        gfx, code = self.gfx, self.codes[text]
        side = code.width * max(3, 145 // code.width)  # whole pixels keep the code sharp
        gfx.plate(left + 82, PHONES, side + 4, side + 4, WHITE, 1.0, 10, shadow=False)
        gfx.draw(code, left + 82, PHONES, side, side)
        self._words(left + 186, title, lines, wide)

    def _words(self, left, title, lines, wide):
        gfx = self.gfx
        gfx.text(title, left, PHONES - 38, 42, GOLD, align=0, fit=wide)
        gfx.text(lines[0], left, PHONES + 10, 28, edge=None, align=0, fit=wide)
        gfx.text(lines[1], left, PHONES + 46, 28, SOFT, edge=None, align=0, fit=wide)


SCENES = (Menu,)
