"""Shows the players in the picture, for the view in which they see themselves.

Usually they stand in the scene, cut out of their room (see cutout.py). The graphics chip makes the edges of the cutout
from the large camera picture, and gives the people as much light as a scene has. An operator can also have the whole
room shown, as a pale picture over the scene.
"""

from dataclasses import dataclass
import time

import cv2
import numpy as np

from .cutout import HIGH, WIDE
from .engine.render import Texture, corners
from .framing import FAINT, FALLS, WHOLE, Part, cells
from .vision import SCREEN_H, SCREEN_W

GLIDE = 0.12  # seconds in which the display follows most of the way that the part of the camera picture moves
GLASS = 0.4   # how much of the game people see through themselves at most, where that is necessary
LINE = 2.3    # how wide the light line around the people is, in points of a picture of 640x360
PLANES = "light", "colors", "edges", "room", "detail"
DETAIL_EVERY = 8        # camera pictures between two looks at the detail of the room, which hardly changes

# ``edges`` holds first, slope, third and a very soft mask, ``room`` the empty room and how well it is known, and ``detail`` what is
# too fine for that (see ``refine`` and ``learn_detail`` in cutout.c). Only the rim needs
# all of this. The Raspberry Pi leaves out what is behind an ``if`` where nothing needs it, and that is most of the picture.
_PEOPLE_FS = """
precision mediump float; varying vec2 uv;
uniform sampler2D t0; uniform sampler2D t1; uniform sampler2D t2; uniform sampler2D t3; uniform sampler2D t4;
uniform float u_side; uniform float u_calm; uniform vec3 u_levels;
void main() {
  vec2 at = vec2(0.5 + (uv.x - 0.5) * u_side, uv.y);
  vec4 edge = texture2D(t2, at);
  gl_FragColor = vec4(0.0);
  if (edge.a > 0.004) {
    float fine = texture2D(t0, at).r;
    float mask = clamp(edge.r + (edge.g - 0.50196) * 31.875 * (fine - edge.b), 0.0, 1.0);
    if (max(mask, edge.r) > 0.01) {
      vec3 seen = vec3(fine, texture2D(t1, at).ra);
      float rim = max(mask * (1.0 - mask), edge.r * (1.0 - edge.r));
      mask = smoothstep(0.4, 0.85, mask);
      if (rim > 0.01 || mask < 0.99) {
        // The camera mixes the person with the room here. The room is known, and a little further inside is only the person.
        vec4 room = texture2D(t3, at);
        room.r += texture2D(t4, at).r - 0.50196;
        float unsure = min(4.0 * rim, 1.0) * room.a * (1.0 - 0.8 * smoothstep(0.78, 0.95, edge.r));
        vec2 place = vec2(1.0 / 128.0, 1.0 / 72.0);
        vec2 rise = vec2(texture2D(t2, at + vec2(place.x, 0.0)).r - texture2D(t2, at - vec2(place.x, 0.0)).r,
                         texture2D(t2, at + vec2(0.0, place.y)).r - texture2D(t2, at - vec2(0.0, place.y)).r);
        vec2 further = at + rise / (length(rise) + 0.05) * vec2(7.0 / 640.0, 7.0 / 360.0);
        vec3 inside = vec3(texture2D(t0, further).r, texture2D(t1, further).ra);
        vec3 contrast = inside - room.rgb;
        vec3 other = seen - room.rgb;
        // A shadow on the wall is darker than the wall and has its color.
        float dark = (1.0 - smoothstep(0.02, 0.05, length(other.gb))) * step(other.r, 0.0) * smoothstep(0.5, 0.65, seen.r / (room.r + 0.02));
        other.r *= 1.0 - 0.8 * dark;
        float along = dot(other, contrast) / (dot(contrast, contrast) + 0.0004);
        // A hand at the end of a sleeve is neither the room nor a veil of the sleeve.
        float own = smoothstep(0.03, 0.07, length((other - along * contrast).gb));
        // If the person has another color than the wall, only the color counts. It tells more than the brightness.
        float colored = smoothstep(0.05, 0.1, length(contrast.gb));
        float share = max(mix(length(other) / (length(contrast) + 0.02), length(other.gb) / (length(contrast.gb) + 0.01), colored), own);
        // A fast hand is a thin veil in the camera picture. It is made as solid as the rest, with the color from further inside.
        float known = unsure * smoothstep(0.1, 0.235, max(dot(abs(contrast), vec3(1.0)), dot(abs(other), vec3(0.4, 3.0, 3.0))));
        float veil = max(1.0 - mask, known * (1.0 - min(share, 1.0)));
        mask = mix(mask, smoothstep(0.05, 0.6, share), known);
        mask *= 1.0 - unsure * (1.0 - smoothstep(0.02, 0.055, dot(abs(other), vec3(1.0, 1.5, 1.5)) * u_calm));
        seen = mix(seen, inside, vec3(veil, min(2.0 * veil, 1.0), min(2.0 * veil, 1.0)));
      }
      seen -= vec3(0.0, 0.50196, 0.50196);
      // A webcam in a room is dim and flat, and the scenes are not. So the people get the whole range from dark to bright, and more
      // contrast in what is small, like a face.
      float light = clamp((seen.r + 0.4 * mask * (fine - edge.b) - u_levels.x) * u_levels.y, 0.0, 1.0);
      light = pow(light, u_levels.z);
      // The colors grow less than the light, so that skin stays natural. What would be too bright for the display gets a little darker and paler, not garish.
      seen.gb *= clamp(1.1 * sqrt(light / (seen.r + 0.02)), 0.6, 1.45);
      vec3 tone = vec3(1.402 * seen.b, -0.344 * seen.g - 0.714 * seen.b, 1.772 * seen.g);
      float most = max(tone.r, max(tone.g, tone.b));
      light -= 0.6 * max(light + most - 1.03, 0.0);
      vec3 rgb = light + tone * min(1.0, (1.03 - light) / max(most, 0.001));
      gl_FragColor = vec4(clamp(rgb, 0.0, 1.0) * mask, mask);
    }
  }
}
"""

# A light line around the people, everywhere of the same width, and a soft shadow behind them. So they stand out from every scene.
_LINE_FS = """
precision mediump float; varying vec2 uv; uniform sampler2D t0; uniform sampler2D t1;
uniform float u_side; uniform float u_size;
void main() {
  vec4 here = texture2D(t0, uv);
  if (here.a < 0.99) {
    float middle = 0.5 + (uv.x - 0.5) * u_side, line = 0.0;
    if (texture2D(t1, vec2(middle, uv.y)).a > 0.004) {
      vec2 far = vec2(1.0 / 640.0, 1.0 / 360.0) * u_line * u_size, near = 0.7 * far;
      float around = max(max(max(texture2D(t0, uv + vec2(far.x, 0.0)).a, texture2D(t0, uv - vec2(far.x, 0.0)).a),
                             max(texture2D(t0, uv + vec2(0.0, far.y)).a, texture2D(t0, uv - vec2(0.0, far.y)).a)),
                         max(max(texture2D(t0, uv + near).a, texture2D(t0, uv - near).a),
                             max(texture2D(t0, uv + vec2(near.x, -near.y)).a, texture2D(t0, uv + vec2(-near.x, near.y)).a)));
      line = 0.9 * smoothstep(0.25, 0.75, max(around, here.a));
    }
    float shadow = 0.5 * smoothstep(u_faint, 0.81, texture2D(t1, vec2(middle - u_right * u_side * u_size, uv.y - u_down * u_size)).a);
    here += (1.0 - here.a) * vec4(vec3(line), line + (1.0 - line) * shadow);
  }
  gl_FragColor = here;
}
""".replace("u_line", str(LINE)).replace("u_faint", str(FAINT)).replace("u_right", str(FALLS[0])).replace("u_down", str(FALLS[1]))
# The same where people see through themselves (see ``bodies.Glass``). The line stays as it is, so everybody still sees where they are.
_GLASS_FS = _LINE_FS.replace("uniform float u_size;", "uniform float u_size; uniform sampler2D t2; uniform vec3 u_part;").replace(
    "  gl_FragColor = here;", "  gl_FragColor = here * (1.0 - u_glass * inner * texture2D(t2, (uv - u_part.xy) * u_part.z).r);").replace(
    "  if (here.a < 0.99) {", "  float inner = smoothstep(0.85, 1.0, here.a);\n  if (here.a < 0.99) {").replace("u_glass", str(GLASS))


@dataclass
class People:
    """The people in one camera picture."""

    picture: np.ndarray        # a ``cutout.PICTURE``
    place: tuple | None        # the part of it that holds them, or None if there is nobody
    stamp: float               # when it was taken
    flip: bool = True          # whether left and right change places, as in a mirror
    levels: tuple = (0.0, 1.0, 1.0)  # what makes them as rich in contrast as a scene: their black, a factor, and an exponent for the middle
    calm: float = 1.0          # less than 1 if the camera picture is noisy
    part: Part = WHOLE         # what the display shows of the camera picture
    cells: tuple | None = None  # the pieces of the display with something of them, see ``framing.cells``. Without them the display looks for itself
    maps: np.ndarray | None = None  # what they hide, a ``framing.MAPS``. Whoever sends cells also sends this, a moment later

    def seen(self, wide, high):
        """Their mask as the display shows it, in this size."""
        mask = self.part.cut(self.picture["edges"][..., 0], wide, high)
        return cv2.flip(mask, 1) if self.flip else mask


class Mirror:
    """Draws the players over what has been drawn so far."""

    def __init__(self, renderer):
        self.ren = renderer
        self.whole = None                   # the picture of the room
        self.planes, self.taken, self.turn = None, None, 0
        self.at, self.next = None, None     # the pieces of the picture that hold the finished people, and what is still to do for the next ones
        self.glided_at = 0.0
        self.part = WHOLE

    def _prepare(self, picture):
        ren = self.ren
        self.planes = [Texture.from_array(ren, picture[name]) for name in PLANES]
        self.shader = ren.shader(_PEOPLE_FS)
        self.line, self.glass, self.window = ren.shader(_LINE_FS), None, None
        self.bare, self.people = ren.target(WIDE, HIGH), ren.target(WIDE, HIGH)

    def room(self, rgb, alpha):
        """Lay the pale picture of the camera over the scene."""
        if self.whole is None or (self.whole.height, self.whole.width) != rgb.shape[:2]:
            self.whole = Texture.from_array(self.ren, rgb)
        else:
            self.whole.update(rgb)
        self.ren.quad(self.whole, SCREEN_W / 2, SCREEN_H / 2, SCREEN_W, SCREEN_H, alpha=alpha)

    def draw(self, people, glass=None):
        """Put the people into the scene. ``glass`` tells where they see through themselves."""
        if people.place is None:
            self.at = self.next = self.taken = None
            self.glided_at = 0.0            # whoever comes next is at once where they belong
            return
        # The graphics chip of a Raspberry Pi would take too long for both steps in one picture of the display.
        if self.next is not None:
            self._outline(glass)
        if people.stamp != self.taken:
            if self.planes is None:
                self._prepare(people.picture)
            else:
                self.turn = (self.turn + 1) % DETAIL_EVERY
                for plane, name in zip(self.planes, PLANES, strict=True):
                    if name != "detail" or self.turn == 0:
                        plane.update(people.picture[name])
            self._cut(people)
            self.taken = people.stamp
            if self.at is None:             # nobody was there before
                self._outline(glass)
        part = self._glide(people)
        if len(self.at):
            self.ren.patches(self.people.tex, -part.left * SCREEN_W / part.size, -part.top * SCREEN_H / part.size, self.at, (255, 255, 255), scale=1 / part.size)

    def _glide(self, people):
        """The part that the display shows. The camera sends fewer pictures than the display shows, so the way in between is divided."""
        now, goal = time.monotonic(), people.part.mirrored() if people.flip else people.part
        share = 1 - 0.1 ** ((now - self.glided_at) / GLIDE)
        self.glided_at = now
        ways = goal.left - self.part.left, goal.top - self.part.top, goal.size - self.part.size
        if share > 0.99 or max(map(abs, ways)) < 0.001:
            self.part = goal
        else:
            self.part = Part(*(at + way * share for at, way in zip((self.part.left, self.part.top, self.part.size), ways, strict=True)))
        return self.part

    def _cut(self, people):
        """The first step for a new camera picture: the people alone."""
        part, side = people.part.mirrored() if people.flip else people.part, {"u_side": -1.0 if people.flip else 1.0}
        alone, around = people.cells or cells(people.picture["edges"], people.flip, part.size)
        self.next = around, side, part
        self.ren.draw_to(self.bare, (0, 0, 0, 0))
        self.ren.fullscreen(self.shader, *self.planes, cells=alone, **side, u_calm=people.calm, u_levels=people.levels)
        self.ren.draw_to(None)

    def _outline(self, glass):
        """The second step: what sets them off from the scene. After it they can be shown."""
        (around, side, part), self.next = self.next, None
        at = corners(around)
        self.at = np.concatenate((at * np.array((SCREEN_W, SCREEN_H), np.float32), at), 2)
        shader, textures, how = self.line, [self.bare, self.planes[PLANES.index("edges")]], {**side, "u_size": part.size}
        if glass is not None and glass.on:
            if self.window is None:
                self.glass, self.window = self.ren.shader(_GLASS_FS), Texture.from_array(self.ren, glass.picture)
            else:
                self.window.update(glass.picture)
            shader, how = self.glass, {**how, "u_part": (part.left, part.top, 1 / part.size)}
            textures.append(self.window)
        self.ren.draw_to(self.people, (0, 0, 0, 0))
        self.ren.fullscreen(shader, *textures, cells=around, **how)
        self.ren.draw_to(None)
