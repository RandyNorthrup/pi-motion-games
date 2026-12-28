"""Shows the players in the picture, for the view in which they see themselves.

Usually they stand in the scene, cut out of their room (see cutout.py). The graphics chip makes the edges of the cutout
from the large camera picture, and lets the light of the scene fall on the people. An operator can also have the whole
room shown, as a pale picture over the scene.
"""

from dataclasses import dataclass
import time

import numpy as np

from .cutout import HIGH, WIDE
from .engine.render import Texture
from .vision import SCREEN_H, SCREEN_W

LIGHT_EVERY = 0.2      # seconds between looks at the light of the scene
LIGHT_W, LIGHT_H = 16, 9
BRIGHT, LIFT = 0.3, 0.35  # people who are darker than this, because of a window behind them, get more light, up to that much
PLANES = "light", "colors", "edges", "room"

# ``edges`` holds first, slope, third and a very soft mask, ``room`` the empty room (see ``refine`` in cutout.c).
_PEOPLE_FS = """
precision mediump float; varying vec2 uv;
uniform sampler2D t0; uniform sampler2D t1; uniform sampler2D t2; uniform sampler2D t3; uniform sampler2D t4;
uniform float u_side; uniform float u_lift; uniform float u_calm;
void main() {
  vec2 at = vec2(0.5 + (uv.x - 0.5) * u_side, uv.y);
  vec4 edge = texture2D(t2, at);
  vec4 room = texture2D(t4, at);
  vec3 here = vec3(texture2D(t0, at).r, texture2D(t1, at).ra);
  float mask = clamp(edge.r + (edge.g - 0.50196) * 31.875 * (here.r - edge.b), 0.0, 1.0);
  float unsure = min(4.0 * max(mask * (1.0 - mask), edge.r * (1.0 - edge.r)), 1.0) * room.a;
  mask = smoothstep(0.32, 0.82, mask);
  // At the rim the camera mixes the person with the room. The room is known, and a little further inside is only the person.
  vec2 step = vec2(1.0 / 128.0, 1.0 / 72.0);
  vec2 rise = vec2(texture2D(t2, at + vec2(step.x, 0.0)).r - texture2D(t2, at - vec2(step.x, 0.0)).r,
                   texture2D(t2, at + vec2(0.0, step.y)).r - texture2D(t2, at - vec2(0.0, step.y)).r);
  vec2 further = at + rise / (length(rise) + 0.05) * vec2(7.0 / 640.0, 7.0 / 360.0);
  vec3 inside = vec3(texture2D(t0, further).r, texture2D(t1, further).ra);
  vec3 contrast = inside - room.rgb;
  vec3 other = here - room.rgb;
  float share = length(other) / (length(contrast) + 0.02);
  // A fast hand is a thin veil in the camera picture. It is made as solid as the rest, with the color from further inside.
  float known = unsure * smoothstep(0.1, 0.235, dot(abs(contrast), vec3(1.0)));
  float veil = max(1.0 - mask, known * (1.0 - min(share, 1.0)));
  mask = mix(mask, smoothstep(0.05, 0.6, share), known);
  mask *= 1.0 - unsure * (1.0 - smoothstep(0.02, 0.055, dot(abs(other), vec3(1.0, 1.5, 1.5)) * u_calm));
  vec3 seen = mix(here, inside, vec3(veil, min(2.0 * veil, 1.0), min(2.0 * veil, 1.0))) - vec3(0.0, 0.50196, 0.50196);
  vec3 rgb = clamp(vec3(seen.r + 1.402 * seen.b, seen.r - 0.344 * seen.g - 0.714 * seen.b, seen.r + 1.772 * seen.g), 0.0, 1.0);
  rgb *= 1.0 + u_lift * (1.0 - rgb);
  // The light of the scene
  vec3 scene = texture2D(t3, uv).rgb;
  float bright = dot(scene, vec3(0.3, 0.59, 0.11));
  rgb *= mix(vec3(1.0), scene / (bright + 0.04), 0.13) * (0.9 + 0.25 * bright);
  rgb *= 1.0 + scene * (0.5 - 0.5 * smoothstep(0.55, 0.9, edge.r));
  float shadow = 0.4 * smoothstep(0.1, 0.9, texture2D(t2, at - vec2(0.012 * u_side, 0.03)).a);
  gl_FragColor = vec4(clamp(rgb, 0.0, 1.0) * mask, mask + (1.0 - mask) * shadow);
}
"""

# A thin line around the people in the color of the scene, lighter than it. Without the line dark clothes get lost in a dark
# scene. Bright clothes in a bright scene get a darker one.
_LINE_FS = """
precision mediump float; varying vec2 uv; uniform sampler2D t0; uniform sampler2D t1;
void main() {
  vec4 here = texture2D(t0, uv);
  vec2 step = vec2(1.6 / 640.0, 1.6 / 360.0);
  vec4 a = texture2D(t0, uv + step), b = texture2D(t0, uv - step);
  vec4 c = texture2D(t0, uv + vec2(step.x, -step.y)), d = texture2D(t0, uv + vec2(-step.x, step.y));
  float near = max(max(a.a, b.a), max(c.a, d.a));
  vec4 all = a + b + c + d;
  vec3 gray = vec3(0.3, 0.59, 0.11);
  vec3 scene = texture2D(t1, uv).rgb;
  float bright = dot(scene, gray), both = 0.5 * (bright + dot(all.rgb, gray) / (all.a + 0.01));
  vec3 light = mix(scene / (max(scene.r, max(scene.g, scene.b)) + 0.04), vec3(1.0), 0.15);
  float line = smoothstep(0.45, 0.95, near) * (1.0 - smoothstep(0.45, 1.0, here.a)) * 0.5;
  vec3 color = mix(light, scene * 0.3, smoothstep(0.6, 0.66, both));
  gl_FragColor = vec4(mix(here.rgb, color, line), mix(here.a, 1.0, line));
}
"""


@dataclass
class People:
    """The people in one camera picture."""

    picture: np.ndarray        # a ``cutout.PICTURE``
    place: tuple | None        # the part of it that holds them, or None if there is nobody
    stamp: float               # when it was taken
    flip: bool = True          # whether left and right change places, as in a mirror
    bright: float = 0.5        # how bright the people are, from 0 to 1
    calm: float = 1.0          # less than 1 if the camera picture is noisy


class Mirror:
    """Draws the players over what has been drawn so far."""

    def __init__(self, renderer):
        self.ren = renderer
        self.whole = None                   # the picture of the room
        self.planes, self.shown = None, None
        self.lit_at = 0.0

    def _prepare(self, picture):
        ren = self.ren
        self.planes = [Texture.from_array(ren, picture[name]) for name in PLANES]
        self.shader = ren.shader(_PEOPLE_FS)
        self.line = ren.shader(_LINE_FS)
        self.bare, self.people = ren.target(WIDE, HIGH), ren.target(WIDE, HIGH)
        self.look, self.light = ren.target(LIGHT_W, LIGHT_H), ren.target(LIGHT_W, LIGHT_H)

    def room(self, rgb, alpha):
        """Lay the pale picture of the camera over the scene."""
        if self.whole is None or (self.whole.height, self.whole.width) != rgb.shape[:2]:
            self.whole = Texture.from_array(self.ren, rgb)
        else:
            self.whole.update(rgb)
        self.ren.quad(self.whole, SCREEN_W / 2, SCREEN_H / 2, SCREEN_W, SCREEN_H, alpha=alpha)

    def draw(self, people):
        """Put the people into the scene."""
        if people.place is None:
            return
        fresh = people.stamp != self.shown
        if fresh:
            if self.planes is None:
                self._prepare(people.picture)
            else:
                for plane, name in zip(self.planes, PLANES, strict=True):
                    plane.update(people.picture[name])
            self._light()
            self._cut(people)
            self.shown = people.stamp
        left, top, right, bottom = self.at
        self.ren.quad(self.people.tex, (left + right) / 2 * SCREEN_W, (top + bottom) / 2 * SCREEN_H, (right - left) * SCREEN_W, (bottom - top) * SCREEN_H,
                      uv=self.at)

    def _light(self):
        """Look at the scene behind the people now and then. Its light changes slowly on them, even if it flashes."""
        now = time.monotonic()
        if now - self.lit_at < LIGHT_EVERY:
            return
        first, self.lit_at = now - self.lit_at > 2, now
        self.ren.echo(self.look)
        self.ren.draw_to(self.light)
        self.ren.quad(self.look.tex, SCREEN_W / 2, SCREEN_H / 2, SCREEN_W, SCREEN_H, alpha=1.0 if first else 0.25)
        self.ren.draw_to(None)

    def _cut(self, people):
        left, top, right, bottom = people.place
        if people.flip:
            left, right = 1 - right, 1 - left
        # The shadow falls to the right and down.
        self.at = left, top, right, bottom = max(0.0, left - 0.06), max(0.0, top - 0.06), min(1.0, right + 0.08), min(1.0, bottom + 0.1)
        self.ren.draw_to(self.bare, (0, 0, 0, 0))
        light, colors, edges, room = self.planes
        self.ren.fullscreen(self.shader, light, colors, edges, self.light, room, rows=(top, bottom), u_side=-1.0 if people.flip else 1.0, u_calm=people.calm,
                            u_lift=min(LIFT, max(0.0, (BRIGHT - people.bright) * 1.8)))
        self.ren.draw_to(self.people, (0, 0, 0, 0))
        self.ren.fullscreen(self.line, self.bare, self.light, rows=(top, bottom))
        self.ren.draw_to(None)
