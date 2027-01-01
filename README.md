# Motion Games

[![CI](https://github.com/RandyNorthrup/pi-motion-games/actions/workflows/ci.yml/badge.svg)](https://github.com/RandyNorthrup/pi-motion-games/actions/workflows/ci.yml)
[![CodeQL](https://github.com/RandyNorthrup/pi-motion-games/actions/workflows/codeql.yml/badge.svg)](https://github.com/RandyNorthrup/pi-motion-games/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)

Interactive projections for floors and walls, on a Raspberry Pi. A webcam watches the picture, and everything in it reacts to the people in front of it: leaves scatter under their feet, ice cracks, planets roll, balloons pop. Phones control the studio over its own Wi-Fi, without an app.

The games were part of [Motion Studio](https://github.com/RandyNorthrup/pi-motion-studio) up to version 3, which now is a tool for performers. Both can be installed on the same Raspberry Pi: `sudo systemctl start motion-games` or `motion-studio` switches between them.

| | | |
|---|---|---|
| ![Planet Earth](docs/screenshots/planet_earth.jpg) | ![World Explorer](docs/screenshots/world_explorer.jpg) | ![Whack-a-Mole](docs/screenshots/whack_a_mole.jpg) |
| ![Safari](docs/screenshots/safari.jpg) | ![Koi Pond](docs/screenshots/koi_pond.jpg) | ![Thin Ice](docs/screenshots/thin_ice.jpg) |
| ![Soccer](docs/screenshots/soccer.jpg) | ![The Floor Is Lava](docs/screenshots/lava_floor.jpg) | ![Crab Beach](docs/screenshots/crab_beach.jpg) |
| ![Above the Clouds](docs/screenshots/cloud_sweep.jpg) | ![Picnic Patrol](docs/screenshots/picnic_patrol.jpg) | ![Rainbow Piano](docs/screenshots/rainbow_piano.jpg) |

## How to play

**On the picture.** The studio starts with a menu of large pictures. Stand on one, or touch it on a wall, and the game starts. The small house in the corner leads back to the menu from everywhere. During a round it asks first.

**By touch or with a controller.** Neither needs a camera or any setup: [see below](#play-by-touch-or-with-a-controller).

**With a phone.** Scan the code in the menu and join the Wi-Fi. The games open by themselves, without an app or an account: tap a picture, and it plays. The phone then is the remote, with pause, teams, sound, and *Stop playing*.

![The menu](docs/screenshots/menu.jpg)

**Everybody gets a turn.** Whoever starts a game with a phone has the remote, and no other phone can disturb the game. The others tap *I am next!* and become an animal in the line. They can put their phone away: the picture calls them when it is their turn ("Lion, you are next!"), and they answer there or on the phone.

| What happens | What the studio does |
|---|---|
| The player walks away | The remote is free after a minute without anybody in the picture, and the menu comes back. |
| The phone stays connected, but nobody plays | The phone is asked "Are you still playing?" if somebody waits. Otherwise the remote is free after two minutes, or after five in scenes without rounds. |
| Somebody waits | A turn lasts five minutes, and the running round is always played to its end. |
| Somebody in the line has left | They do not answer the call, and the next one is called. The game goes on in the meantime. |
| Friends play without a phone | Nobody can interrupt their round. After it, the first in the line has a turn. |

The admin can always step in, change the length of a turn, or let every phone, or only their own, choose games.

## Play by touch or with a controller

The camera is optional. Plug in a touch screen, a mouse or game controllers, and play. With [Pi Home](https://github.com/RandyNorthrup/pi-home), the screen of a phone or a tablet works too. All of it works at the same time, together with a camera as well.

- **Touch:** a finger is a hand or a foot in the picture. Tap, hold and swipe, with as many fingers and people as the screen can tell apart. In the menu, one tap starts a game. A mouse is a finger while its button is held.
- **Controller:** any that SDL knows, up to four, plugged in at any time. The first press brings a marker in the color of the player into the picture: red, blue, green or gold. It leaves after 20 seconds without use, and comes back with the next press.

| Control | What it does |
|---|---|
| Left stick or cross | walks: animals run away or come closer, balls are kicked, frost and clouds are wiped away, stones carry you |
| A, X or Y (on PlayStation ✕, □ or △) | touches, steps, hits or throws, in the direction of the stick. Hold it and walk to slice |
| B or the menu button (on PlayStation ○ or Options) | leads to the menu. During a round it asks first, and pressing it again means yes |

**On a phone or a tablet, with Pi Home:** open the address of the Raspberry Pi and tap **Play on this screen**. The picture appears there with its sound, and your fingers are the hands in it. The button beside the picture says where it leads: **Menu** during a game, **All games** once the picture asks whether to stop, **Back** where the number of teams is chosen, **Close** on the card with the codes. It goes away while somebody plays with a controller.

With two teams, players 1 and 3 are red, 2 and 4 are blue, and each team stays on its half where the game is divided. Against the computer, everybody plays for red. On the piano and the globe the marker floats, so only the button touches.

## What is in it

31 scenes, and a test picture for aiming the camera:

- **World:** Planet Earth (a globe to spin, with countries and postcards), World Explorer and Map Quest (a map of the world to discover and to be quizzed on), Above the Clouds.
- **Games:** Balloon Party, Sheep Roundup, Sweet Match, The Floor Is Lava, Picnic Patrol, Whack-a-Mole, Fruit Splash, Soccer, Air Hockey, Bowling, Cosmic Pinball, Robot Boxing. Games run in rounds with a countdown, a score and a result. Seven of them can be played by two teams, and in Soccer, Air Hockey and Robot Boxing the computer takes the place of a missing opponent.
- **Nature:** Safari, Autumn Leaves, Magic Garden, Crab Beach, Thin Ice, Frosty Window, Koi Pond, Coral Reef, Firefly Glade.
- **Music:** Drum Stage, Rainbow Piano, Light Trails, Galaxy Dance.
- **Pets:** Cat and Mouse, Puppy Park.

**Floor or wall:** the controls show for every scene where it looks best. Everything in a floor scene is drawn from directly above, so it looks right from every side. Wall scenes stand upright.

| Surface | Scenes |
|---|---|
| Floor or table | Sheep Roundup, Sweet Match, The Floor Is Lava, Picnic Patrol, Soccer, Air Hockey, Cosmic Pinball, Autumn Leaves, Magic Garden, Crab Beach, Thin Ice, Koi Pond, Cat and Mouse, Puppy Park |
| Wall or screen | Balloon Party, Whack-a-Mole, Fruit Splash, Bowling, Robot Boxing, Safari, Frosty Window, Coral Reef, Firefly Glade, Drum Stage, Planet Earth, Above the Clouds |
| Both | World Explorer, Map Quest, Rainbow Piano, Light Trails, Galaxy Dance |

The controls also offer a playlist that changes scenes by itself (on a floor it leaves out wall scenes unless you add them), opening hours, and the mirror view.

**Mirror view:** a camera at the screen looks at the players, and they stand in the middle of the game themselves, cut out of their room. Things in the game fly past in front of them, its light falls on them, and only what belongs to a person touches anything. Nobody sees the room. If you would rather have all of the camera picture over the game, choose *Behind the players: The room* in the controls. What to know: the camera has to stand still, whoever has not moved at all since it started appears with the first wave, and things that people wear or hold may be missing at the edges. A sleeve in a vivid color can have a gap for a moment, as long as the program does not know the wall behind it yet. On a Raspberry Pi 3 Model B+ the players see themselves 15 times a second and about 0.11 to 0.15 seconds late (measured in three scenes), while the game around them moves 50 to 60 times a second in most scenes.

## What you need

- A Raspberry Pi 3 Model B+, the model it is tuned and tested on, or a newer one, with Raspberry Pi OS Lite. With the camera tracking two simulated players, every scene averages 57 to 60 frames per second in 1280 × 720 there, most of them a steady 60. The mirror view asks more of it. Measured with two people from a film, most scenes ran at 50 to 60, and the slowest, Koi Pond and Autumn Leaves, at 46 to 48. Those are measurements of version 3.4.0. Three scenes were measured again with version 3.4.1: Koi Pond at 46, Drum Stage and Crab Beach at 59. With a real webcam and somebody close to it, Koi Pond ran at 40. No other scene has been measured that way. Give the board a heatsink or a small fan: without one it reaches its temperature limit and slows down for moments.
- A power supply with 5.1 V and 2.5 A or more, made for the Raspberry Pi. A webcam draws up to 500 mA of that. Use a short, sturdy cable: a long, thin or worn one takes voltage away, and with one of those a 3 B+ slowed down to less than half, and games ran at 50 instead of 60 pictures a second. The controls say when the power is too weak. A USB hub with its own power supply for the webcam helps as well.
- To play with your hands and feet: a USB webcam that sees the whole picture. A second webcam, facing the players, is optional and serves the mirror view. With several cameras the calibration finds the one that sees the picture, and the controls let you choose. The studio knows a camera again when it is in another USB port. Two of the same kind without a serial number are told apart by their ports.
- To play without a camera: a touch screen, a mouse, or one to four game controllers.
- A projector or a screen.

## Installation

With [Pi Home](https://github.com/RandyNorthrup/pi-home), the home screen for the Raspberry Pi: open its Pi Store on the picture, choose Motion Games and then *Get*. That is all.

Without it, the Raspberry Pi starts straight into the games:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends git \
  python3-opencv python3-pygame python3-numpy python3-pil python3-qrcode \
  libturbojpeg0 v4l-utils alsa-utils hostapd dnsmasq iptables rfkill
git clone https://github.com/RandyNorthrup/pi-motion-games.git
sudo pi-motion-games/scripts/setup_pi_ap.sh
```

The script turns the Wi-Fi chip of the Pi into a hotspot and starts the studio with every boot. The wired network stays as it is. The script can be run again at any time and keeps the Wi-Fi password. `MS_WIFI_SSID` and `MS_WIFI_PASS` choose a name and a password.

With Pi Home, the hotspot belongs to the home screen: it can be on together with a Wi-Fi or a cable, or be off. The script then leaves the network alone.

The codes on the picture always show the way that works at the moment, and follow a change within a few seconds. With the hotspot beside another network there is a code for phones in each of them. Without any network the picture says so.

## First steps

1. At its first start the studio shows two codes to scan and the first admin password. A tap or a controller puts this card away, and a tap on the codes in the menu brings it back. Join the Wi-Fi **MotionGames** with the first code.
2. The controls open by themselves, as the login page of a hotel does. If they do not, scan the second code or open <http://192.168.4.1>.
3. Sign in as admin. The card with the codes disappears. The controls, or <kbd>i</kbd> on a keyboard at the Pi, bring it back, without the password.
4. With a camera, follow the setup: aim the camera so that all four edges of the picture are visible, then calibrate. The picture turns black and white a few times, shows nine dots, and then patches of color. Keep out of it until that is done, about fifteen seconds.

Calibrate again whenever the camera or the projector has moved, or when the room has become much brighter. The studio notices that and says so. When a camera comes back in another port, it first compares the picture with what the camera sees, which takes a few seconds, and until then nothing in the picture can be touched through the camera. If the calibration still fits, it stays. If not, the menu shows *Calibrate the camera*: one tap, or <kbd>A</kbd> on a controller. Some projectors cover part of the picture with an information bar right after they start. Wait until it is gone.

Guests can choose scenes, pause, and change volume and speed while it is their turn. A PIN for guests is optional. Everything else needs the admin password. To replace a lost one, delete `~/.motion_games_auth.json` on the Pi and restart it with `sudo systemctl restart motion-games`. The first start begins again, with the settings and calibration as they were.

## How it works

```mermaid
flowchart LR
  Camera[USB camera] --> Vision
  subgraph Pi[Raspberry Pi]
    Vision["Vision process<br>finds people, 30 per second"] -- "interaction field" --> Show["Studio process<br>OpenGL ES 2, 60 frames per second"]
    Show -- "small copy of every second frame" --> Vision
    Web["Controls<br>port 8080"] <--> Show
  end
  Show --> Projector
  Phone <-- "Wi-Fi hotspot" --> Web
```

The camera sees the players and the projected picture at the same time. [`engine/projection.py`](motion_games/engine/projection.py) therefore predicts what the camera should see of the current scene. The calibration has measured how each color looks to the camera and how much light arrives at each spot, and the camera keeps its exposure from then on. Whatever the prediction cannot explain is a person. Scenes receive the result as an *interaction field* ([`engine/field.py`](motion_games/engine/field.py)) and ask it for hundreds of objects at once who touches them and in which direction they are pushed. Fingers and controllers ([`hands.py`](motion_games/hands.py)) are added to the same field, so scenes hardly notice the difference.

In the mirror view a small neural network finds the people in the picture of the camera ([`cutout.c`](motion_games/cutout.c)). It alone would lose fast hands and take a coat on a hook for a person. The camera stands still, though, so the program also learns what the empty room looks like, and joins both. The graphics chip then takes the edges from the large camera picture and puts the people into the scene ([`mirror.py`](motion_games/mirror.py)).

## Development

The studio also runs on a Windows or Linux workstation with OpenGL ES 2:

```bash
pip install -r requirements-dev.txt
python -m motion_games.app --demo 2      # two simulated players instead of a camera
python -m pytest
```

The controls are then at <http://localhost:8080>. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add a scene. [view_pi.ps1](view_pi.ps1) shows the picture of a Pi on a Windows PC with an HDMI capture card.

## License

The code is under the [MIT license](LICENSE). See [docs/ARTWORK.md](docs/ARTWORK.md) for images, maps, sound, the font and the network that finds people, and [SECURITY.md](SECURITY.md) for how the controls are protected.
