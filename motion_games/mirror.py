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
LIGHT_W, LIGHT_H = 32, 18
BRIGHT, LIFT = 0.42, 0.5  # people who are darker than this, because of a window behind them, get more light, up to that much

# ``edges`` holds first, slope, third and a very soft mask (see ``refine`` in cutout.c).
_PEOPLE_FS = """
precision mediump float; varying vec2 uv;
uniform sampler2D t0; uniform sampler2D t1; uniform sampler2D t2; uniform sampler2D t3; uniform float u_side; uniform float u_lift;
void main() {
  vec2 at = vec2(0.5 + (uv.x - 0.5) * u_side, uv.y);
  vec4 edge = texture2D(t2, at);
  float shadow = texture2D(t2, at - vec2(0.012 * u_side, 0.03)).a;
  shadow = 0.4 * smoothstep(0.1, 0.9, shadow);
  float mask = edge.r + (edge.g - 0.50196) * 31.875 * (texture2D(t0, at).r - edge.b);
  mask = smoothstep(0.32, 0.82, mask);
  vec2 step = vec2(1.0 / 128.0, 1.0 / 72.0);
  vec2 rise = vec2(texture2D(t2, at + vec2(step.x, 0.0)).r - texture2D(t2, at - vec2(step.x, 0.0)).r,
                   texture2D(t2, at + vec2(0.0, step.y)).r - texture2D(t2, at - vec2(0.0, step.y)).r);
  // At the rim the camera mixes the person with the room. Their color comes from a little further inside.
  vec2 inside = rise / (length(rise) + 0.05) * vec2(1.0 / 640.0, 1.0 / 360.0);
  float light = texture2D(t0, at + inside * 4.0 * (1.0 - mask)).r;
  vec2 color = texture2D(t1, at + inside * (2.0 + 4.0 * (1.0 - mask))).ra - 0.50196;
  vec3 rgb = vec3(light + 1.402 * color.y, light - 0.344 * color.x - 0.714 * color.y, light + 1.772 * color.x);
  rgb = clamp(rgb, 0.0, 1.0);
  rgb *= 1.0 + u_lift * (1.0 - rgb);
  vec3 scene = 0.4 * texture2D(t3, uv).rgb + 0.15 * (texture2D(t3, uv + vec2(0.12, 0.0)).rgb + texture2D(t3, uv - vec2(0.12, 0.0)).rgb
             + texture2D(t3, uv + vec2(0.0, 0.16)).rgb + texture2D(t3, uv - vec2(0.0, 0.16)).rgb);
  float bright = dot(scene, vec3(0.3, 0.59, 0.11));
  rgb *= mix(vec3(1.0), scene / (bright + 0.04), 0.13) * (0.8 + 0.34 * bright);
  rgb += scene * (0.22 * (1.0 - smoothstep(0.55, 0.98, edge.r)));
  gl_FragColor = vec4(clamp(rgb, 0.0, 1.0) * mask, mask + (1.0 - mask) * shadow);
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


class Mirror:
    """Draws the players over what has been drawn so far."""

    def __init__(self, renderer):
        self.ren = renderer
        self.whole = None                   # the picture of the room
        self.planes, self.shown = None, None
        self.lit_at = 0.0

    def _prepare(self, picture):
        ren = self.ren
        self.planes = [Texture.from_array(ren, picture[name]) for name in ("light", "colors", "edges")]
        self.shader = ren.shader(_PEOPLE_FS)
        self.people = ren.target(WIDE, HIGH)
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
                for plane, name in zip(self.planes, ("light", "colors", "edges"), strict=True):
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
        self.ren.draw_to(self.people, (0, 0, 0, 0))
        self.ren.fullscreen(self.shader, *self.planes, self.light, rows=(top, bottom), u_side=-1.0 if people.flip else 1.0,
                            u_lift=min(LIFT, max(0.0, (BRIGHT - people.bright) * 1.8)))
        self.ren.draw_to(None)
