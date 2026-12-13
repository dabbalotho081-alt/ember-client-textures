# Ember texture packs

Five resource packs for Minecraft 26.4 made for the Ember Launcher:

| Pack | Look |
|---|---|
| Ember PvP | Clean 16x blocks with thin edges, outlined ores, small swords and axes in hand, low fire, a simple crosshair |
| Ember Realism | Detailed 64x blocks |
| Ember Dark UI | Dark buttons, sliders, text boxes, hotbar and menus, with a darker world |
| Ember Clear View | Clear glass and water, bright ore outlines, no pumpkin blur or dark screen edges |
| Ember Flat | Clean, flat 16x colours |

Every texture is drawn by `tools/make_packs.py` from noise, shapes and a colour table. Nothing is
copied from Mojang or from another pack. `tools/scan_jar.py` reads only the names and sizes of the
game's textures, so the script knows which files to draw. Textures the script doesn't draw stay as
the game's own; [the latest release](../../releases/latest) lists how many each pack covers.

## Get them

In the Ember Launcher, pick an instance and press **Download textures**. The packs land in that
instance's resource packs folder; turn them on in game under Options > Resource Packs.

You can also download the zips from the latest release and put them in `.minecraft/resourcepacks`.

## Build

Every push to `main` runs the build on GitHub and replaces the zips in the `latest` release.
To build locally: `pip install pillow numpy`, then
`python3 tools/scan_jar.py 26.4 index.json && python3 tools/make_packs.py index.json out`.
