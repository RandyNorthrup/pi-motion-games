"""Runs the studio without an operator: changes scenes and keeps opening hours."""

IDLE_PHASES = ("", "wait", "over")


def minutes(text):
    hours, _, rest = text.partition(":")
    return int(hours) * 60 + int(rest)


def is_open(display, opens, closes, now):
    """Whether the picture should be on. ``now`` is the minute of the day, None while unknown."""
    if display != "hours":
        return display == "on"
    if now is None:
        return True
    opens, closes = minutes(opens), minutes(closes)
    return opens <= now < closes if opens <= closes else now >= opens or now < closes


class Program:
    """Moves on to the next scene of the playlist, but never in the middle of a round."""

    PATIENCE = 1.6  # longest stay on one scene, as a multiple of the chosen time

    def __init__(self):
        self.scene, self.stay = None, 0.0

    def next_scene(self, dt, scene_id, playlist, limit, *, phase, occupied):
        """The scene to open now, or None."""
        if scene_id != self.scene:
            self.scene, self.stay = scene_id, 0.0
        self.stay += dt
        if self.stay < limit or not playlist or list(playlist) == [scene_id]:
            return None
        busy = phase not in IDLE_PHASES or (not phase and occupied)
        if busy and self.stay < limit * self.PATIENCE:
            return None
        at = playlist.index(scene_id) if scene_id in playlist else -1
        return playlist[(at + 1) % len(playlist)]
