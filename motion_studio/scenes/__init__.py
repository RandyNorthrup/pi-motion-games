"""All scenes, in the order the controls show them."""

from . import games, music, nature, pets, setup, sports, world

CATEGORIES = {"world": "World", "games": "Games", "nature": "Nature", "music": "Music", "pets": "Pets", "setup": "Setup"}
SCENES = {
    cls.id: cls
    for module in (world, games, sports, nature, music, pets, setup)
    for cls in module.SCENES
}
