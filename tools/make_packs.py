#!/usr/bin/env python3
"""Draws Ember's five resource packs for Minecraft 26.4 from scratch and zips them.

Usage: python3 -I tools/make_packs.py <index.json> <output folder>

index.json comes from tools/scan_jar.py and holds only the names, sizes and
frame counts of the game's textures. No pixel of Mojang's art is read or copied:
every texture here is drawn by this script from noise, shapes and a colour
table keyed on the texture's name. Textures the script has no drawing for are
left out, so the game keeps its own for those, and COVERAGE.md says how many.
"""
import hashlib
import io
import json
import math
import os
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

MIN_FORMAT = 75   # 1.21.11
MAX_FORMAT = 104  # 26.4

# =========================================================== noise helpers (all tileable)


def value_noise(size, cells, rng):
    cells = max(1, min(cells, size))
    g = rng.random((cells, cells))
    t = np.arange(size) / size * cells
    i0 = np.floor(t).astype(int)
    f = t - i0
    u = f * f * (3 - 2 * f)
    a0 = i0 % cells
    a1 = (i0 + 1) % cells
    top = g[np.ix_(a0, a0)] * (1 - u)[None, :] + g[np.ix_(a0, a1)] * u[None, :]
    bot = g[np.ix_(a1, a0)] * (1 - u)[None, :] + g[np.ix_(a1, a1)] * u[None, :]
    return top * (1 - u)[:, None] + bot * u[:, None]


def fbm(size, base, octaves, rng, gain=0.5):
    out = np.zeros((size, size))
    amp, total, cells = 1.0, 0.0, max(1, base)
    for _ in range(octaves):
        out += value_noise(size, cells, rng) * amp
        total += amp
        amp *= gain
        cells *= 2
    return out / total


def norm(a):
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo + 1e-9)


def nz(R, rng, base=None, octaves=4, gain=0.5):
    """Tileable noise in -1..1."""
    return norm(fbm(R, base or max(2, R // 8), octaves, rng, gain)) * 2 - 1


def streak(R, rng, vertical=True, cells=None):
    """Noise stretched along one axis (wood grain, bark, straw). Tileable."""
    cells = cells or max(4, R // 2)
    line = rng.random(cells)
    t = np.arange(R) / R * cells
    i0 = np.floor(t).astype(int)
    f = t - i0
    v = line[i0 % cells] * (1 - f) + line[(i0 + 1) % cells] * f
    long = nz(R, rng, base=2, octaves=2) * 0.25
    img = (v[None, :] if vertical else v[:, None]) + np.zeros((R, R))
    return norm(img + long) * 2 - 1


def voronoi(R, count, rng):
    pts = rng.random((count, 2)) * R
    yy, xx = np.mgrid[0:R, 0:R] + 0.5
    d = np.empty((count, R, R))
    for k, (px, py) in enumerate(pts):
        dx = np.abs(xx - px)
        dy = np.abs(yy - py)
        dx = np.minimum(dx, R - dx)
        dy = np.minimum(dy, R - dy)
        d[k] = np.sqrt(dx * dx + dy * dy)
    order = np.argsort(d, axis=0)
    nearest = order[0]
    d1 = np.take_along_axis(d, order[0:1], 0)[0]
    d2 = np.take_along_axis(d, order[1:2], 0)[0]
    return nearest, d1, d2


def grid(R):
    yy, xx = np.mgrid[0:R, 0:R]
    return xx, yy


def C(c):
    return np.array(c, float)


def fill(R, c):
    return np.zeros((R, R, 3)) + C(c)


def shade(c, s):
    return C(c)[None, None, :] * (1 + s[..., None])


def mix(a, b, t):
    return tuple(float(x) * (1 - t) + float(y) * t for x, y in zip(a, b))


def lighten(c, k):
    return mix(c, (255, 255, 255), k)


def darken(c, k):
    return tuple(float(x) * (1 - k) for x in c)


def bevel(rgb, R, light=0.10, dark=0.12, bw=None):
    bw = bw or max(1, R // 16)
    out = rgb.copy()
    out[:bw, :] *= 1 + light
    out[:, :bw] *= 1 + light
    out[R - bw:, :] *= 1 - dark
    out[:, R - bw:] *= 1 - dark
    return out


def border(rgb, R, c, bw=None):
    bw = bw or max(1, R // 16)
    out = rgb.copy()
    out[:bw, :] = c
    out[R - bw:, :] = c
    out[:, :bw] = c
    out[:, R - bw:] = c
    return out


def blobs(R, rng, count, radius):
    """Mask of round-ish clusters (ore veins, spots). Tileable."""
    m = np.zeros((R, R), bool)
    xx, yy = grid(R)
    for _ in range(count):
        cx, cy = rng.random(2) * R
        r = radius * (0.7 + rng.random() * 0.6)
        dx = np.minimum(np.abs(xx + 0.5 - cx), R - np.abs(xx + 0.5 - cx))
        dy = np.minimum(np.abs(yy + 0.5 - cy), R - np.abs(yy + 0.5 - cy))
        jitter = (rng.random((R, R)) - 0.5) * radius * 0.6
        m |= (dx * dx + dy * dy) < (r + jitter) ** 2
    return m


# =========================================================== colour tables (Ember's own picks)

DYES = {
    "white": (232, 234, 234), "orange": (238, 120, 24), "magenta": (186, 70, 176),
    "light_blue": (64, 172, 214), "yellow": (246, 196, 44), "lime": (114, 184, 30),
    "pink": (234, 142, 172), "gray": (66, 70, 74), "light_gray": (144, 144, 138),
    "cyan": (24, 136, 144), "purple": (120, 46, 170), "blue": (54, 58, 156),
    "brown": (112, 72, 42), "green": (84, 108, 30), "red": (158, 40, 36), "black": (24, 24, 28),
}
TERRA = (150, 92, 66)

# name: (planks, bark, stripped / heart)
WOODS = {
    "oak": ((164, 132, 80), (104, 82, 50), (176, 142, 86)),
    "spruce": ((116, 86, 50), (60, 40, 20), (122, 92, 54)),
    "birch": ((196, 178, 122), (214, 212, 204), (200, 182, 128)),
    "jungle": ((160, 114, 80), (88, 68, 28), (168, 124, 84)),
    "acacia": ((170, 92, 52), (104, 98, 88), (176, 98, 58)),
    "dark_oak": ((70, 46, 22), (62, 48, 28), (90, 64, 36)),
    "mangrove": ((118, 56, 48), (86, 68, 42), (120, 60, 50)),
    "cherry": ((224, 178, 170), (56, 34, 46), (220, 168, 160)),
    "pale_oak": ((226, 216, 210), (90, 82, 80), (230, 220, 214)),
    "poplar": ((196, 176, 128), (150, 142, 124), (204, 186, 138)),
    "bamboo": ((196, 174, 82), (124, 142, 44), (200, 180, 90)),
    "crimson": ((104, 50, 72), (96, 26, 30), (140, 60, 84)),
    "warped": ((44, 106, 100), (58, 58, 78), (60, 140, 128)),
}

# stone-like materials: base colour and secondary (mortar, speck)
STONES = {
    "stone": ((126, 126, 128), (96, 96, 98)),
    "cobblestone": ((120, 120, 122), (70, 70, 72)),
    "granite": ((150, 104, 86), (186, 140, 122)),
    "diorite": ((192, 190, 190), (120, 120, 122)),
    "andesite": ((134, 136, 136), (100, 102, 102)),
    "deepslate": ((78, 78, 84), (52, 52, 58)),
    "cobbled_deepslate": ((74, 74, 78), (44, 44, 48)),
    "tuff": ((108, 110, 102), (82, 86, 80)),
    "calcite": ((222, 224, 220), (196, 198, 196)),
    "blackstone": ((44, 38, 44), (30, 26, 32)),
    "basalt": ((82, 82, 88), (60, 60, 66)),
    "smooth_basalt": ((72, 72, 78), (56, 56, 62)),
    "sandstone": ((216, 202, 154), (196, 180, 130)),
    "red_sandstone": ((184, 98, 34), (160, 82, 26)),
    "end_stone": ((220, 222, 160), (196, 198, 136)),
    "purpur": ((168, 124, 168), (140, 100, 140)),
    "prismarine": ((100, 156, 150), (74, 128, 124)),
    "dark_prismarine": ((52, 92, 78), (36, 70, 60)),
    "netherrack": ((100, 38, 38), (72, 26, 28)),
    "nether": ((46, 22, 27), (30, 14, 18)),
    "red_nether": ((72, 10, 12), (44, 6, 8)),
    "quartz": ((234, 228, 220), (210, 204, 196)),
    "obsidian": ((18, 12, 28), (40, 26, 62)),
    "crying_obsidian": ((30, 12, 56), (120, 40, 200)),
    "mud": ((138, 104, 80), (110, 82, 62)),
    "packed_mud": ((142, 106, 80), (118, 86, 64)),
    "dripstone": ((134, 108, 92), (112, 88, 74)),
    "smooth_stone": ((160, 160, 160), (128, 128, 128)),
    "cinnabar": ((156, 54, 46), (120, 36, 32)),
    "sulfur": ((196, 186, 72), (160, 150, 50)),
    "potent_sulfur": ((210, 200, 60), (170, 160, 40)),
    "soulshale": ((88, 72, 58), (64, 52, 42)),
    "resin": ((214, 100, 30), (176, 74, 20)),
    "amethyst": ((134, 98, 190), (168, 132, 222)),
    "bedrock": ((86, 86, 86), (40, 40, 40)),
    "end_stone_bricks": ((220, 222, 160), (190, 192, 130)),
    "snow": ((246, 250, 250), (222, 232, 236)),
    "packed_ice": ((140, 178, 246), (118, 156, 230)),
    "clay": ((160, 166, 178), (140, 146, 158)),
    "terracotta": (TERRA, darken(TERRA, 0.15)),
    "brick": ((150, 96, 82), (178, 170, 160)),
    "copper": ((194, 108, 80), (150, 76, 56)),
    "exposed_copper": ((162, 126, 104), (128, 96, 80)),
    "weathered_copper": ((108, 152, 110), (80, 120, 86)),
    "oxidized_copper": ((84, 162, 132), (60, 128, 104)),
}

ORES = {
    "coal": (28, 28, 30), "iron": (214, 172, 140), "copper": (220, 120, 76), "gold": (250, 214, 64),
    "redstone": (232, 30, 20), "emerald": (40, 214, 96), "lapis": (36, 76, 200),
    "diamond": (100, 236, 226), "quartz": (240, 236, 228),
}

BLOCKS = {  # simple solid materials: name -> (colour, pattern, amp)
    "iron_block": ((216, 216, 218), "metal", 1), "gold_block": ((246, 206, 64), "metal", 1),
    "diamond_block": ((100, 228, 220), "gem", 1), "emerald_block": ((44, 200, 92), "gem", 1),
    "lapis_block": ((34, 70, 150), "rough", 0.8), "redstone_block": ((176, 26, 10), "rough", 0.8),
    "coal_block": ((20, 20, 22), "rough", 1.4), "netherite_block": ((68, 62, 66), "metal", 1),
    "raw_iron_block": ((168, 136, 108), "rough", 1.2), "raw_gold_block": ((222, 170, 48), "rough", 1.2),
    "raw_copper_block": ((156, 106, 80), "rough", 1.2), "amethyst_block": ((134, 98, 190), "gem", 1),
    "budding_amethyst": ((124, 88, 180), "gem", 1.4),
    "dirt": ((134, 96, 66), "grain", 1), "coarse_dirt": ((120, 86, 60), "grain", 1.5),
    "rooted_dirt": ((140, 100, 72), "grain", 1.2), "sand": ((218, 206, 162), "grain", 0.8),
    "red_sand": ((190, 102, 36), "grain", 0.8), "gravel": ((132, 126, 124), "cobble_small", 1),
    "clay": ((160, 166, 178), "smooth", 2), "soul_sand": ((82, 62, 50), "grain", 1.4),
    "soul_soil": ((76, 58, 46), "grain", 1.2), "snow": ((246, 250, 250), "grain", 0.35),
    "powder_snow": ((248, 252, 252), "grain", 0.3), "packed_ice": ((140, 178, 246), "smooth", 2),
    "blue_ice": ((116, 166, 252), "smooth", 2), "moss_block": ((90, 110, 46), "grain", 1.2),
    "pale_moss_block": ((108, 116, 106), "grain", 1), "pale_moss_carpet": ((108, 116, 106), "grain", 1),
    "sculk": ((12, 42, 50), "rough", 1.3), "glowstone": ((200, 160, 96), "glow", 1),
    "shroomlight": ((240, 148, 72), "glow", 1), "sponge": ((196, 192, 76), "sponge", 1),
    "wet_sponge": ((170, 180, 70), "sponge", 1), "honeycomb_block": ((228, 150, 40), "tiles", 1),
    "nether_wart_block": ((116, 4, 4), "rough", 1), "warped_wart_block": ((22, 120, 122), "rough", 1),
    "dried_kelp_side": ((50, 58, 38), "rough", 1), "dried_kelp_top": ((50, 58, 38), "rings", 1),
    "dried_kelp_bottom": ((50, 58, 38), "rings", 1), "dripstone_block": ((134, 108, 92), "rough", 1),
    "chorus_plant": ((96, 60, 96), "rough", 1), "chorus_flower": ((150, 110, 150), "chiseled", 1),
    "chorus_flower_dead": ((104, 86, 104), "chiseled", 1), "mud": ((60, 56, 62), "grain", 1),
    "magma": ((140, 62, 30), "magma", 1), "obsidian": ((18, 12, 28), "rough", 1.3),
    "crying_obsidian": ((30, 12, 56), "crying", 1), "bedrock": ((86, 86, 86), "cobble", 1.4),
    "terracotta": (TERRA, "terracotta", 1), "smooth_stone": ((160, 160, 160), "polished", 1),
    "smooth_stone_slab_side": ((160, 160, 160), "cut_h", 1), "smooth_basalt": ((72, 72, 78), "smooth", 2),
    "resin_block": ((214, 100, 30), "smooth", 2), "slime_block": ((110, 190, 90), "slime", 1),
    "honey_block_top": ((240, 170, 40), "honey", 1), "honey_block_side": ((240, 170, 40), "honey", 1),
    "honey_block_bottom": ((240, 170, 40), "honey", 1), "ice": ((150, 186, 252), "ice", 1),
    "tinted_glass": ((40, 34, 44), "tinted_glass", 1), "mushroom_stem": ((206, 200, 186), "grain", 0.6),
    "mushroom_block_inside": ((214, 180, 140), "grain", 0.6),
    "brown_mushroom_block": ((150, 112, 82), "grain", 0.8), "red_mushroom_block": ((190, 36, 34), "spots", 1),
    "brain_coral_block": ((206, 90, 160), "coral", 1), "bubble_coral_block": ((168, 28, 170), "coral", 1),
    "fire_coral_block": ((204, 46, 46), "coral", 1), "horn_coral_block": ((214, 196, 58), "coral", 1),
    "tube_coral_block": ((50, 82, 208), "coral", 1), "reinforced_deepslate_side": ((70, 74, 74), "metal", 1),
    "reinforced_deepslate_top": ((70, 74, 74), "metal", 1), "reinforced_deepslate_bottom": ((70, 74, 74), "metal", 1),
    "ancient_debris_side": ((96, 66, 58), "pillar", 1.2), "ancient_debris_top": ((96, 66, 58), "rings", 1.2),
    "lodestone_side": ((128, 128, 132), "chiseled", 1), "lodestone_top": ((128, 128, 132), "polished", 1),
    "cauldron_side": ((70, 70, 74), "metal", 1), "cauldron_inner": ((60, 60, 64), "smooth", 2),
    "hopper_outside": ((64, 64, 68), "metal", 1), "hopper_inside": ((50, 50, 54), "smooth", 2),
    "anvil": ((68, 68, 70), "metal", 1), "iron_door_bottom": ((200, 200, 204), "door_metal", 1),
    "dirt_path_top": ((150, 124, 70), "grain", 0.6), "farmland": ((100, 68, 44), "farmland", 1),
    "farmland_moist": ((70, 46, 30), "farmland", 1), "bone_block_side": ((228, 224, 206), "pillar", 0.6),
    "bone_block_top": ((228, 224, 206), "rings", 0.6), "hay_block_side": ((190, 156, 40), "straw", 1),
    "hay_block_top": ((190, 156, 40), "straw_top", 1), "melon_side": ((112, 148, 34), "melon", 1),
    "melon_top": ((112, 148, 34), "rings", 1), "pumpkin_side": ((206, 122, 24), "ribs", 1),
    "pumpkin_top": ((206, 122, 24), "pumpkin_top", 1), "carved_pumpkin": ((206, 122, 24), "face", 1),
    "jack_o_lantern": ((206, 122, 24), "face_lit", 1), "tnt_side": ((200, 46, 36), "tnt_side", 1),
    "tnt_top": ((200, 46, 36), "tnt_top", 1), "tnt_bottom": ((200, 46, 36), "smooth", 2),
    "bookshelf": ((164, 132, 80), "bookshelf", 1), "note_block": ((120, 80, 56), "speaker", 1),
    "jukebox_side": ((120, 80, 56), "polished", 1), "jukebox_bottom": ((120, 80, 56), "planks", 1),
    "jukebox_top": ((120, 80, 56), "disc_slot", 1), "redstone_lamp": ((112, 70, 40), "lamp", 1),
    "redstone_lamp_on": ((240, 196, 120), "lamp_on", 1), "target_side": ((224, 220, 200), "target", 1),
    "target_top": ((224, 220, 200), "target", 1), "sea_lantern": ((176, 204, 196), "sea_lantern", 1),
    "nether_portal": ((120, 40, 220), "portal", 1), "water_still": ((180, 180, 180), "water", 1),
    "water_flow": ((180, 180, 180), "water_flow", 1),
    "lava_still": ((222, 96, 20), "lava", 1), "lava_flow": ((222, 96, 20), "lava_flow", 1),
    "grass_block_top": ((150, 150, 150), "grass_top", 1), "grass_block_side": ((134, 96, 66), "grass_side", 1),
    "grass_block_side_overlay": ((150, 150, 150), "grass_overlay", 1),
    "grass_block_snow": ((134, 96, 66), "snow_side", 1), "podzol_top": ((92, 64, 26), "grain", 1.2),
    "podzol_side": ((134, 96, 66), "fringe", 1), "mycelium_top": ((112, 100, 106), "grain", 1),
    "mycelium_side": ((134, 96, 66), "fringe", 1), "crimson_nylium": ((140, 24, 24), "grain", 1),
    "crimson_nylium_side": ((100, 38, 38), "fringe", 1), "warped_nylium": ((40, 120, 110), "grain", 1),
    "warped_nylium_side": ((100, 38, 38), "fringe", 1), "barrel_side": ((120, 86, 50), "barrel_side", 1),
    "barrel_top": ((120, 86, 50), "barrel_top", 1), "barrel_bottom": ((120, 86, 50), "barrel_top", 1),
    "barrel_top_open": ((120, 86, 50), "barrel_open", 1), "crafting_table_top": ((164, 132, 80), "craft_top", 1),
    "crafting_table_side": ((120, 86, 50), "craft_side", 1), "crafting_table_front": ((120, 86, 50), "craft_front", 1),
    "furnace_front": ((126, 126, 128), "furnace", 1), "furnace_front_on": ((126, 126, 128), "furnace_on", 1),
    "furnace_side": ((126, 126, 128), "polished", 1), "furnace_top": ((126, 126, 128), "polished", 1),
    "smoker_front": ((90, 80, 72), "furnace", 1), "smoker_front_on": ((90, 80, 72), "furnace_on", 1),
    "smoker_side": ((90, 80, 72), "polished", 1), "smoker_top": ((90, 80, 72), "polished", 1),
    "smoker_bottom": ((90, 80, 72), "polished", 1), "blast_furnace_front": ((96, 96, 100), "furnace", 1),
    "blast_furnace_front_on": ((96, 96, 100), "furnace_on", 1), "blast_furnace_side": ((96, 96, 100), "metal", 1),
    "blast_furnace_top": ((96, 96, 100), "metal", 1), "dispenser_front": ((126, 126, 128), "hole_round", 1),
    "dispenser_front_vertical": ((126, 126, 128), "hole_round", 1), "dropper_front": ((126, 126, 128), "hole_square", 1),
    "dropper_front_vertical": ((126, 126, 128), "hole_square", 1), "piston_side": ((126, 126, 128), "piston_side", 1),
    "piston_top": ((164, 132, 80), "piston_top", 1), "piston_top_sticky": ((164, 132, 80), "piston_sticky", 1),
    "piston_bottom": ((126, 126, 128), "polished", 1), "piston_inner": ((126, 126, 128), "polished", 1),
    "observer_front": ((126, 126, 128), "observer_front", 1), "observer_back": ((126, 126, 128), "observer_back", 1),
    "observer_back_on": ((126, 126, 128), "observer_back_on", 1), "observer_side": ((126, 126, 128), "polished", 1),
    "observer_top": ((126, 126, 128), "cut_h", 1), "shulker_box": ((150, 104, 150), "smooth", 2),
    "dragon_egg": ((22, 12, 30), "crying", 1), "muddy_mangrove_roots_side": ((60, 56, 62), "roots_in_mud", 1),
    "muddy_mangrove_roots_top": ((60, 56, 62), "roots_in_mud", 1), "gilded_blackstone": ((44, 38, 44), "gilded", 1),
}

FROGLIGHTS = {"ochre": (244, 220, 150), "verdant": (210, 240, 190), "pearlescent": (240, 214, 236)}
CORAL_DEAD = (130, 124, 120)

FLOWERS = {  # petal colour, centre colour, shape
    "dandelion": ((250, 220, 40), (240, 170, 20), "puff"), "golden_dandelion": ((250, 200, 40), (220, 150, 20), "puff"),
    "poppy": ((214, 30, 30), (40, 30, 20), "cup"), "blue_orchid": ((60, 170, 230), (220, 240, 255), "star"),
    "allium": ((170, 100, 220), (200, 140, 240), "ball"), "azure_bluet": ((236, 240, 246), (240, 220, 80), "small"),
    "red_tulip": ((210, 40, 34), None, "tulip"), "orange_tulip": ((240, 126, 30), None, "tulip"),
    "white_tulip": ((236, 236, 236), None, "tulip"), "pink_tulip": ((240, 160, 196), None, "tulip"),
    "oxeye_daisy": ((240, 240, 236), (246, 200, 40), "star"), "cornflower": ((70, 100, 220), (40, 60, 160), "star"),
    "lily_of_the_valley": ((246, 246, 240), None, "bells"), "wither_rose": ((30, 26, 30), (60, 50, 50), "cup"),
    "torchflower": ((240, 130, 30), (250, 210, 80), "cup"), "cactus_flower": ((236, 130, 170), (250, 220, 120), "star"),
    "open_eyeblossom": ((240, 150, 40), (250, 240, 220), "star"), "closed_eyeblossom": ((120, 110, 120), None, "tulip"),
    "wither": ((30, 26, 30), None, "cup"),
}

TINTED = {"grass_block_top", "grass_block_side_overlay", "short_grass", "tall_grass_bottom", "tall_grass_top",
          "fern", "large_fern_bottom", "large_fern_top", "sugar_cane", "lily_pad", "bush",
          "water_still", "water_flow", "water_overlay", "melon_stem", "pumpkin_stem",
          "attached_melon_stem", "attached_pumpkin_stem"}
TINTED_LEAVES = {"oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove"}

# =========================================================== drawing: each returns (rgb HxWx3, alpha HxW or None)


def p_rough(R, rng, c, A):
    s = nz(R, rng) * 0.16 * A + nz(R, rng, base=max(2, R // 2), octaves=2) * 0.07 * A
    return shade(c, s)


def p_grain(R, rng, c, A):
    s = (rng.random((R, R)) - 0.5) * 0.22 * A + nz(R, rng, octaves=3) * 0.06 * A
    return shade(c, s)


def p_smooth(R, rng, c, A):
    return shade(c, nz(R, rng, base=2, octaves=2) * 0.03 * A)


def p_wool(R, rng, c, A):
    xx, yy = grid(R)
    k = max(1, R // 8)
    weave = (((xx + yy) // k) % 2) * 0.05 - 0.025
    s = nz(R, rng, base=max(2, R // 4), octaves=3) * 0.07 * A + weave * A
    return shade(c, s)


def p_cobble(R, rng, c, c2, A, count=9, gapw=0.07):
    near, d1, d2 = voronoi(R, count, rng)
    cell = (rng.random(count) - 0.5) * 0.26 * min(1.0, A + 0.3)
    gap = np.clip(1 - (d2 - d1) / (R * gapw), 0, 1)
    hl = np.clip(1 - d1 / (R * 0.22), 0, 1) * 0.08
    s = cell[near] + nz(R, rng) * 0.07 * A + hl * A
    rgb = shade(c, s)
    return rgb * (1 - gap[..., None]) + C(c2) * gap[..., None]


def p_bricks(R, rng, c, c2, A, rows=4, cols=2):
    xx, yy = grid(R)
    h = R // rows
    w = R // cols
    mw = max(1, R // 16)
    row = yy // h
    off = (row % 2) * (w // 2)
    col = ((xx + off) // w)
    bid = row * 7 + col * 3
    tone = (np.sin(bid * 12.9898) * 43758.5453) % 1
    s = (tone - 0.5) * 0.18 + nz(R, rng) * 0.07 * A
    rgb = shade(c, s)
    mortar = ((yy % h) < mw) | (((xx + off) % w) < mw)
    rgb[mortar] = shade(c2, nz(R, rng) * 0.05)[mortar]
    # light top edge on each brick
    top = ((yy % h) == mw) & ~mortar
    rgb[top] *= 1.06
    return rgb


def p_tiles(R, rng, c, c2, A, n=4):
    xx, yy = grid(R)
    t = R // n
    mw = max(1, R // 16)
    tid = (yy // t) * n + (xx // t)
    tone = (np.sin(tid * 7.31) * 9341.7) % 1
    s = (tone - 0.5) * 0.16 + nz(R, rng) * 0.05 * A
    rgb = shade(c, s)
    gap = ((xx % t) < mw) | ((yy % t) < mw)
    rgb[gap] = C(c2)
    return rgb


def p_polished(R, rng, c, A):
    return bevel(p_smooth(R, rng, c, A * 2), R)


def p_chiseled(R, rng, c, A):
    rgb = p_polished(R, rng, c, A)
    xx, yy = grid(R)
    q = R // 4
    inner = (xx >= q) & (xx < R - q) & (yy >= q) & (yy < R - q)
    frame = inner & ((xx == q) | (yy == q) | (xx == R - q - 1) | (yy == R - q - 1))
    if R >= 32:
        w = R // 16
        frame = inner & ((xx < q + w) | (yy < q + w) | (xx >= R - q - w) | (yy >= R - q - w))
    rgb[inner] *= 1.05
    rgb[frame] *= 0.78
    cx = np.abs(xx + 0.5 - R / 2) + np.abs(yy + 0.5 - R / 2)
    rgb[cx < R / 8] *= 0.85
    return rgb


def p_pillar(R, rng, c, A):
    s = streak(R, rng, vertical=True) * 0.06 * A + nz(R, rng) * 0.04 * A
    rgb = shade(c, s)
    xx, _ = grid(R)
    bw = max(1, R // 16)
    rgb[:, (xx[0] < bw) | (xx[0] >= R - bw)] *= 0.82
    rgb[:, (xx[0] >= bw) & (xx[0] < 2 * bw)] *= 1.08
    return rgb


def p_rings(R, rng, c, A, outer=None):
    xx, yy = grid(R)
    r = np.maximum(np.abs(xx + 0.5 - R / 2), np.abs(yy + 0.5 - R / 2))
    step = max(2, R // 8)
    ring = ((r // step) % 2) * 0.08 - 0.04
    s = ring + nz(R, rng, octaves=3) * 0.05 * A
    rgb = shade(c, s)
    if outer is not None:
        bw = max(1, R // 16)
        edge = r >= R / 2 - bw
        rgb[edge] = shade(outer, nz(R, rng) * 0.08)[edge]
    return rgb


def p_cut(R, rng, c, A, horizontal_only=False):
    rgb = p_smooth(R, rng, c, A * 2)
    xx, yy = grid(R)
    h = R // 2
    out = rgb.copy()
    for y0 in (0, h):
        xs = [(0, R)] if horizontal_only else [(0, h), (h, R)]
        for x0, x1 in xs:
            sub = out[y0:y0 + h, x0:x1]
            out[y0:y0 + h, x0:x1] = bevel_rect(sub)
    return out


def bevel_rect(sub):
    h, w = sub.shape[:2]
    bw = max(1, h // 8)
    o = sub.copy()
    o[:bw] *= 1.08
    o[:, :bw] *= 1.08
    o[h - bw:] *= 0.86
    o[:, w - bw:] *= 0.86
    return o


def p_planks(R, rng, c, A, boards=4):
    xx, yy = grid(R)
    bh = R // boards
    row = yy // bh
    tone = (np.sin(row * 3.7 + rng.random() * 9) * 951.3) % 1
    grain = streak(R, rng, vertical=False, cells=max(8, R)) * 0.06 * A
    s = (tone - 0.5) * 0.10 + grain + nz(R, rng, base=max(2, R // 4)) * 0.04 * A
    rgb = shade(c, s)
    mw = max(1, R // 16)
    rgb[(yy % bh) >= bh - mw] *= 0.72
    rgb[(yy % bh) == 0] *= 1.06
    for b in range(boards):
        x = int((rng.random() * R)) // mw * mw
        y0, y1 = b * bh, (b + 1) * bh - mw
        rgb[y0:y1, x:x + mw] *= 0.78
    return rgb


def p_bark(R, rng, c, c2, A):
    v = streak(R, rng, vertical=True, cells=max(6, R // 2))
    s = v * 0.12 * A + nz(R, rng) * 0.05 * A
    rgb = shade(c, s)
    dark = v < -0.45
    rgb[dark] = shade(c2, nz(R, rng) * 0.05)[dark] if c2 is not None else rgb[dark] * 0.75
    return rgb


def p_birch_bark(R, rng, c, A):
    rgb = shade(c, nz(R, rng) * 0.05 * A)
    m = blobs(R, rng, 7, R / 12)
    xx, yy = grid(R)
    m &= (yy % max(2, R // 4)) < max(1, R // 10)
    rgb[m] = (40, 40, 40)
    return rgb


def p_log_top(R, rng, heart, bark, A):
    xx, yy = grid(R)
    r = np.hypot(xx + 0.5 - R / 2, yy + 0.5 - R / 2)
    step = max(2, R / 7)
    ring = (np.cos(r / step * math.pi * 2 + nz(R, rng, octaves=2) * 0.8) * 0.06)
    rgb = shade(heart, ring + nz(R, rng, octaves=3) * 0.04 * A)
    bw = max(1, R // 16)
    edge = (xx < bw) | (yy < bw) | (xx >= R - bw) | (yy >= R - bw)
    rgb[edge] = shade(bark, nz(R, rng) * 0.08)[edge]
    return rgb


def p_ore(R, rng, base_rgb, ore, A, outline=False):
    rgb = base_rgb.copy()
    m = blobs(R, rng, 5, R / 9)
    s = nz(R, rng, base=max(2, R // 4), octaves=2) * 0.15
    orergb = shade(ore, s)
    xx, yy = grid(R)
    hl = ((xx + yy) % max(2, R // 4)) == 0
    orergb[hl] = orergb[hl] * 1.15 + 20
    if outline:
        edge = np.zeros_like(m)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            edge |= np.roll(np.roll(m, dx, 1), dy, 0)
        edge &= ~m
        rgb[edge] = rgb[edge] * 0.45
    rgb[m] = orergb[m]
    return rgb


def p_metal(R, rng, c, A):
    rgb = shade(c, nz(R, rng, base=2, octaves=2) * 0.04 * A + streak(R, rng, vertical=False) * 0.025 * A)
    rgb = bevel(rgb, R, 0.14, 0.18)
    q = R // 8
    inner = rgb[q:R - q, q:R - q]
    rgb[q:R - q, q:R - q] = bevel_rect(inner * 0.97)
    rv = max(1, R // 16)
    for x, y in ((q // 2, q // 2), (R - q // 2 - rv, q // 2), (q // 2, R - q // 2 - rv), (R - q // 2 - rv, R - q // 2 - rv)):
        rgb[y:y + rv, x:x + rv] *= 0.7
    return rgb


def p_gem(R, rng, c, A):
    xx, yy = grid(R)
    facet = (((xx + yy) // max(2, R // 4)) % 2) * 0.10 - 0.05
    rgb = shade(c, facet + nz(R, rng, octaves=2) * 0.04 * A)
    return bevel(rgb, R, 0.18, 0.2)


def p_glazed(R, rng, c, A):
    light, dark = lighten(c, 0.45), darken(c, 0.35)
    img = Image.new("RGB", (R, R), tuple(int(v) for v in c))
    d = ImageDraw.Draw(img)
    w = max(1, R // 16)
    d.pieslice([-R // 2, -R // 2, R // 2 - 1, R // 2 - 1], 0, 90, fill=tuple(int(v) for v in light))
    d.arc([-R // 4, -R // 4, R // 4, R // 4], 0, 90, fill=tuple(int(v) for v in dark), width=w * 2)
    d.rectangle([R * 5 // 8, R * 5 // 8, R * 7 // 8, R * 7 // 8], outline=tuple(int(v) for v in dark), width=w)
    d.line([R // 2, R - 1, R - 1, R // 2], fill=tuple(int(v) for v in light), width=w)
    rgb = np.array(img, float)
    return rgb * (1 + nz(R, rng, octaves=2)[..., None] * 0.03 * A)


def p_terracotta(R, rng, c, A):
    _, yy = grid(R)
    band = np.sin(yy / R * math.pi * 6 + rng.random() * 6) * 0.025
    return shade(c, band + nz(R, rng, octaves=3) * 0.05 * A)


def p_leaves(R, rng, c, A):
    b = norm(fbm(R, max(4, R // 4), 4, rng, 0.6))
    alpha = np.where(b > 0.34, 255.0, 0.0)
    s = nz(R, rng, base=max(2, R // 2), octaves=2) * 0.22 * max(0.5, A)
    return shade(c, s), alpha


def p_glass(R, rng, c, a_border=210, a_fill=0, glint=True):
    rgb = fill(R, c)
    alpha = np.full((R, R), float(a_fill))
    bw = max(1, R // 16)
    xx, yy = grid(R)
    edge = (xx < bw) | (yy < bw) | (xx >= R - bw) | (yy >= R - bw)
    alpha[edge] = a_border
    rgb[edge] = C(darken(c, 0.2))
    if glint:
        for k in range(R // 4, R // 2):
            if 0 <= R - k - R // 8 < R:
                alpha[k, R - k - R // 8] = max(alpha[k, R - k - R // 8], 120)
        for k in range(R // 2, R // 2 + R // 8):
            alpha[k, R - k] = max(alpha[k, R - k], 90)
    return rgb, alpha


def p_lamp(R, rng, frame, glow, on, A):
    rgb = shade(frame, nz(R, rng) * 0.08 * A)
    xx, yy = grid(R)
    q = R // 8
    inner = (xx >= q) & (xx < R - q) & (yy >= q) & (yy < R - q)
    g = shade(glow, nz(R, rng, base=2, octaves=3) * (0.12 if on else 0.08))
    if not on:
        g *= 0.55
    rgb[inner] = g[inner]
    t = R // 2
    bars = inner & (((xx - q) % (R // 4) == 0) | ((yy - q) % (R // 4) == 0))
    rgb[bars] = C(frame) * 0.8
    return rgb


def p_animated(R, frames, fn):
    return [fn(i) for i in range(frames)]


def water_frame(R, rng, frames, lo=150, hi=215):
    a = fbm(R, max(2, R // 8), 3, rng)
    b = fbm(R, max(2, R // 8), 3, rng)

    def f(i):
        k = (i * R) // frames
        v = norm(np.roll(a, k, axis=0) * 0.6 + np.roll(b, k, axis=1) * 0.4)
        g = lo + (hi - lo) * v
        return np.dstack([g, g, g])
    return f


def lava_frame(R, rng, frames, c):
    a = fbm(R, max(2, R // 6), 4, rng)
    b = fbm(R, max(2, R // 6), 4, rng)

    def f(i):
        k = (i * R) // frames
        v = norm(np.roll(a, k, axis=0) * 0.5 + np.roll(b, -k, axis=1) * 0.5)
        hot = np.clip((v - 0.55) * 2.5, 0, 1)
        rgb = shade(c, (v - 0.5) * 0.3)
        return rgb * (1 - hot[..., None]) + C((255, 210, 90)) * hot[..., None]
    return f


def portal_frame(R, rng, frames, c):
    a = fbm(R, max(2, R // 4), 3, rng)

    def f(i):
        xx, yy = grid(R)
        ang = (np.arctan2(yy + 0.5 - R / 2, xx + 0.5 - R / 2) / (2 * math.pi))
        r = np.hypot(xx + 0.5 - R / 2, yy + 0.5 - R / 2) / R
        v = np.sin((ang * 3 + r * 6 - i / frames) * 2 * math.pi) * 0.5 + 0.5
        v = v * 0.6 + np.roll(a, (i * R) // frames, 0) * 0.4
        return shade(c, (v - 0.5) * 0.6)
    return f


def lantern_glow_frame(R, rng, frames, c):
    base = p_tiles(R, rng, c, darken(c, 0.25), 0.8, n=2)

    def f(i):
        xx, yy = grid(R)
        wave = np.sin((xx + yy) / R * 2 * math.pi + i / frames * 2 * math.pi) * 0.08
        return base * (1 + wave[..., None])
    return f


# =========================================================== named special blocks


def special(pat, R, rng, c, A, st):
    """Patterns used by BLOCKS. Returns (rgb, alpha) or rgb."""
    xx, yy = grid(R)
    q = R // 8
    bw = max(1, R // 16)
    stone_c = (126, 126, 128)
    wood_c = (164, 132, 80)
    if pat == "rough":
        return p_rough(R, rng, c, A)
    if pat == "grain":
        return p_grain(R, rng, c, A)
    if pat == "smooth":
        return p_smooth(R, rng, c, A)
    if pat == "metal":
        return p_metal(R, rng, c, A)
    if pat == "gem":
        return p_gem(R, rng, c, A)
    if pat == "polished":
        return p_polished(R, rng, c, A)
    if pat == "chiseled":
        return p_chiseled(R, rng, c, A)
    if pat == "pillar":
        return p_pillar(R, rng, c, A)
    if pat == "rings":
        return p_rings(R, rng, c, A)
    if pat == "tiles":
        return p_tiles(R, rng, c, darken(c, 0.3), A)
    if pat == "cobble":
        return p_cobble(R, rng, c, darken(c, 0.45), A)
    if pat == "cobble_small":
        return p_cobble(R, rng, c, darken(c, 0.35), A, count=22, gapw=0.05)
    if pat == "terracotta":
        return p_terracotta(R, rng, c, A)
    if pat == "planks":
        return p_planks(R, rng, c, A)
    if pat == "cut_h":
        return p_cut(R, rng, c, A, horizontal_only=True)
    if pat == "glow":
        rgb = p_cobble(R, rng, c, darken(c, 0.35), A, count=10)
        spots = blobs(R, rng, 6, R / 14)
        rgb[spots] = C(lighten(c, 0.55))
        return rgb
    if pat == "sponge":
        rgb = p_grain(R, rng, c, A)
        rgb[blobs(R, rng, 9, R / 14)] *= 0.72
        return rgb
    if pat == "spots":
        rgb = p_smooth(R, rng, c, A * 2)
        rgb[blobs(R, rng, 5, R / 7)] = C((236, 232, 224))
        return rgb
    if pat == "coral":
        rgb = p_rough(R, rng, c, A * 1.4)
        rgb[blobs(R, rng, 10, R / 16)] *= 1.18
        return rgb
    if pat == "crying":
        rgb = p_rough(R, rng, c, A * 1.3)
        rgb[blobs(R, rng, 6, R / 14)] = C((140, 50, 230))
        return rgb
    if pat == "magma":
        rgb = p_rough(R, rng, c, A)
        n = norm(fbm(R, max(2, R // 4), 3, rng))
        cracks = np.abs(n - 0.5) < 0.05
        rgb[cracks] = C((255, 190, 70))
        return rgb
    if pat == "slime":
        rgb = fill(R, c) * (1 + nz(R, rng, octaves=2)[..., None] * 0.05)
        alpha = np.full((R, R), 170.0)
        inner = (xx >= R // 4) & (xx < R * 3 // 4) & (yy >= R // 4) & (yy < R * 3 // 4)
        alpha[inner] = 235
        rgb[inner] *= 0.9
        return rgb, alpha
    if pat == "honey":
        rgb = fill(R, c) * (1 + nz(R, rng, octaves=2)[..., None] * 0.06)
        return border(rgb, R, C(darken(c, 0.2))), np.full((R, R), 200.0)
    if pat == "ice":
        rgb = shade(c, nz(R, rng, octaves=3) * 0.05)
        alpha = np.full((R, R), 190.0)
        return rgb, alpha
    if pat == "tinted_glass":
        rgb, alpha = p_glass(R, rng, c, a_border=240, a_fill=150, glint=False)
        return rgb, alpha
    if pat == "farmland":
        rgb = p_grain(R, rng, c, A)
        rgb[(yy % max(2, R // 4)) < bw] *= 0.7
        return rgb
    if pat == "straw":
        rgb = shade(c, streak(R, rng, vertical=True, cells=R) * 0.10)
        rgb[(yy >= R // 4) & (yy < R // 4 + bw * 2)] = C((120, 80, 30))
        rgb[(yy >= R * 3 // 4) & (yy < R * 3 // 4 + bw * 2)] = C((120, 80, 30))
        return rgb
    if pat == "straw_top":
        rgb = p_grain(R, rng, c, A * 1.4)
        rgb[((xx // bw + yy // bw) % 3 == 0)] *= 0.85
        return rgb
    if pat == "melon":
        rgb = shade(c, streak(R, rng, vertical=True, cells=6) * 0.08)
        rgb[((xx // max(1, R // 5)) % 2 == 0)] *= 0.8
        return rgb
    if pat == "ribs":
        rib = np.cos((xx + 0.5) / R * math.pi * 6) * 0.08
        return shade(c, rib + nz(R, rng, octaves=3) * 0.04 * A)
    if pat == "pumpkin_top":
        rgb = p_rings(R, rng, c, A)
        st_ = (np.abs(xx + 0.5 - R / 2) < R / 8) & (np.abs(yy + 0.5 - R / 2) < R / 8)
        rgb[st_] = C((90, 110, 40))
        return rgb
    if pat in ("face", "face_lit"):
        rib = np.cos((xx + 0.5) / R * math.pi * 6) * 0.08
        rgb = shade(c, rib)
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img)
        hole = (250, 210, 80) if pat == "face_lit" else (40, 24, 10)
        s = R / 16
        d.polygon([(3 * s, 7 * s), (6 * s, 4 * s), (6 * s, 7 * s)], fill=hole)
        d.polygon([(13 * s, 7 * s), (10 * s, 4 * s), (10 * s, 7 * s)], fill=hole)
        d.polygon([(3 * s, 10 * s), (13 * s, 10 * s), (12 * s, 13 * s), (10 * s, 12 * s), (8 * s, 13 * s),
                   (6 * s, 12 * s), (4 * s, 13 * s)], fill=hole)
        return np.array(img, float)
    if pat == "tnt_side":
        rgb = p_smooth(R, rng, c, A * 2)
        rgb[(yy >= R * 5 // 16) & (yy < R * 11 // 16)] = C((236, 232, 220))
        rgb[(yy >= R * 7 // 16) & (yy < R * 9 // 16) & ((xx // max(1, R // 8)) % 2 == 0)] = C((40, 40, 40))
        rgb[:, (xx[0] % (R // 4)) < bw] *= 0.8
        return rgb
    if pat == "tnt_top":
        rgb = p_smooth(R, rng, c, A * 2)
        r = np.hypot(xx + 0.5 - R / 2, yy + 0.5 - R / 2)
        rgb[r < R / 5] = C((236, 232, 220))
        rgb[r < R / 12] = C((40, 40, 40))
        return rgb
    if pat == "bookshelf":
        rgb = p_planks(R, rng, wood_c, A)
        for y0 in (R * 2 // 16, R * 9 // 16):
            h = R * 5 // 16
            x = bw
            while x < R - bw:
                w = max(bw, int(R / 16 * (1 + rng.integers(0, 2))))
                col = C(list(DYES.values())[rng.integers(0, 16)]) * 0.85
                hh = h - int(rng.integers(0, max(1, R // 16) + 1))
                rgb[y0 + (h - hh):y0 + h, x:min(R - bw, x + w)] = col
                rgb[y0 + (h - hh):y0 + h, x:x + 1] *= 0.8
                x += w
        return rgb
    if pat == "speaker":
        rgb = p_polished(R, rng, c, A)
        holes = ((xx % (R // 4)) == R // 8) & ((yy % (R // 4)) == R // 8)
        rgb[holes] = C((30, 20, 14))
        return rgb
    if pat == "disc_slot":
        rgb = p_polished(R, rng, c, A)
        rgb[(yy >= R // 2 - bw) & (yy < R // 2 + bw) & (xx >= R // 4) & (xx < R * 3 // 4)] = C((24, 18, 14))
        return rgb
    if pat == "lamp":
        return p_lamp(R, rng, (96, 60, 36), (150, 90, 50), False, A)
    if pat == "lamp_on":
        return p_lamp(R, rng, (140, 90, 50), (255, 214, 130), True, A)
    if pat == "target":
        r = np.hypot(xx + 0.5 - R / 2, yy + 0.5 - R / 2)
        band = (r // (R / 8)).astype(int)
        rgb = np.where((band % 2 == 0)[..., None], C((214, 40, 36)), C(c))
        return rgb * (1 + nz(R, rng, octaves=2)[..., None] * 0.04)
    if pat == "barrel_side":
        rgb = shade(c, streak(R, rng, vertical=True, cells=R // 2) * 0.08)
        rgb[:, (xx[0] % (R // 4)) == 0] *= 0.75
        for y0 in (R * 3 // 16, R * 12 // 16):
            rgb[y0:y0 + max(1, R // 16) * 2] = C((70, 70, 74))
        return rgb
    if pat in ("barrel_top", "barrel_open"):
        rgb = p_planks(R, rng, c, A)
        rgb = border(rgb, R, C((70, 70, 74)), bw * 2)
        if pat == "barrel_open":
            rgb[bw * 3:R - bw * 3, bw * 3:R - bw * 3] = C((40, 28, 18))
        return rgb
    if pat == "craft_top":
        rgb = p_planks(R, rng, c, A)
        t = R // 3
        for k in (t, 2 * t):
            rgb[k - bw // 2 - (bw > 1):k + 1, R // 8:R - R // 8] *= 0.7
            rgb[R // 8:R - R // 8, k - bw // 2 - (bw > 1):k + 1] *= 0.7
        return border(rgb, R, C(darken(c, 0.35)), bw)
    if pat in ("craft_side", "craft_front"):
        rgb = p_planks(R, rng, c, A)
        rgb[:R // 4] = shade(wood_c, nz(R, rng)[:R // 4] * 0.05)
        rgb[R // 4 - bw:R // 4] *= 0.7
        if pat == "craft_front":
            rgb[R * 7 // 16:R * 13 // 16, R * 3 // 16:R * 5 // 16] = C((80, 60, 40))
            rgb[R * 7 // 16:R * 9 // 16, R * 2 // 16:R * 6 // 16] = C((150, 150, 156))
            rgb[R * 6 // 16:R * 13 // 16, R * 11 // 16:R * 12 // 16] = C((80, 60, 40))
            rgb[R * 5 // 16:R * 8 // 16, R * 10 // 16:R * 13 // 16] = C((150, 150, 156))
        return rgb
    if pat in ("furnace", "furnace_on"):
        rgb = p_polished(R, rng, c, A)
        y0, y1 = R * 8 // 16, R * 14 // 16
        x0, x1 = R * 4 // 16, R * 12 // 16
        rgb[y0:y1, x0:x1] = C((24, 22, 22))
        rgb[R * 4 // 16:R * 5 // 16, R * 3 // 16:R * 13 // 16] *= 0.7
        if pat == "furnace_on":
            glow = shade((250, 150, 40), nz(R, rng)[y0 + bw:y1, x0 + bw:x1 - bw] * 0.2)
            rgb[y0 + bw:y1, x0 + bw:x1 - bw] = glow
        return rgb
    if pat in ("hole_round", "hole_square"):
        rgb = p_polished(R, rng, c, A)
        if pat == "hole_round":
            r = np.hypot(xx + 0.5 - R / 2, yy + 0.5 - R / 2)
            rgb[r < R / 5] = C((24, 22, 22))
            rgb[(r >= R / 5) & (r < R / 5 + bw)] *= 0.7
        else:
            m = (np.abs(xx + 0.5 - R / 2) < R / 5) & (np.abs(yy + 0.5 - R / 2) < R / 5)
            rgb[m] = C((24, 22, 22))
        return rgb
    if pat == "piston_side":
        rgb = p_polished(R, rng, stone_c, A)
        rgb[:R // 4] = shade(wood_c, nz(R, rng)[:R // 4] * 0.06)
        rgb[R // 4 - bw:R // 4] *= 0.7
        rgb[R // 4:, R // 2 - bw:R // 2 + bw] = C((150, 150, 156))
        return rgb
    if pat in ("piston_top", "piston_sticky"):
        rgb = p_planks(R, rng, wood_c, A)
        rgb[R // 2 - bw:R // 2 + bw] = C((150, 150, 156))
        rgb[:, R // 2 - bw:R // 2 + bw] = C((150, 150, 156))
        if pat == "piston_sticky":
            m = (np.abs(xx + 0.5 - R / 2) < R * 3 / 8) & (np.abs(yy + 0.5 - R / 2) < R * 3 / 8)
            rgb[m] = shade((120, 190, 90), nz(R, rng)[m] * 0.1)
        return border(rgb, R, C((90, 90, 94)), bw)
    if pat == "observer_front":
        rgb = p_polished(R, rng, stone_c, A)
        for x0 in (R * 3 // 16, R * 9 // 16):
            rgb[R * 6 // 16:R * 10 // 16, x0:x0 + R * 4 // 16] = C((24, 22, 22))
        return rgb
    if pat in ("observer_back", "observer_back_on"):
        rgb = p_polished(R, rng, stone_c, A)
        r = np.hypot(xx + 0.5 - R / 2, yy + 0.5 - R / 2)
        rgb[r < R / 6] = C((240, 40, 20)) if pat.endswith("_on") else C((90, 20, 16))
        return rgb
    if pat == "door_metal":
        rgb = p_metal(R, rng, c, A)
        rgb[:, R // 2 - bw:R // 2] *= 0.8
        return rgb
    if pat == "grass_top":
        return p_grain(R, rng, (160, 160, 160), A * 1.2) if st["tint_ok"] else p_grain(R, rng, c, A)
    if pat == "grass_side":
        return p_grain(R, rng, c, A)
    if pat == "grass_overlay":
        alpha = np.zeros((R, R))
        depth = (R * 3 // 16) + (nz(R, rng, octaves=2)[0] * R / 10).astype(int)
        for x in range(R):
            alpha[:max(1, depth[x]), x] = 255
        rgb = shade((160, 160, 160), nz(R, rng) * 0.1)
        return rgb, alpha
    if pat in ("snow_side", "fringe"):
        rgb = p_grain(R, rng, c, A)
        top = {"snow_side": (244, 248, 250)}.get(pat)
        return rgb  # fringe colour is set by fringe() below
    if pat == "roots_in_mud":
        rgb = p_grain(R, rng, c, A)
        v = streak(R, rng, vertical=True, cells=max(4, R // 3))
        rgb[np.abs(v) < 0.12] = C((90, 66, 44))
        return rgb
    if pat == "gilded":
        return p_ore(R, rng, p_rough(R, rng, c, A), (240, 190, 50), A)
    if pat == "sea_lantern":
        return p_tiles(R, rng, c, darken(c, 0.25), A, n=2)
    raise KeyError(pat)


def fringe(rgb, R, rng, col, depth16=4):
    depth = (R * depth16 // 16) + (nz(R, rng, octaves=2)[0] * R / 12).astype(int)
    out = rgb.copy()
    top = shade(col, nz(R, rng) * 0.08)
    for x in range(R):
        out[:max(1, depth[x]), x] = top[:max(1, depth[x]), x]
    return out


# =========================================================== plants (cross-shaped models)

GREEN = (74, 132, 44)
GRAYLEAF = (150, 150, 150)


def plant(R, rng, kind, col=None, col2=None, stage=0, stages=1, tint=False):
    img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = R / 16.0
    lw = max(1, int(round(s)))
    stem = GRAYLEAF if tint else GREEN

    def P(x, y):
        return (x * s, y * s)

    def line(pts, c, w=lw):
        d.line([P(*p) for p in pts], fill=tuple(int(v) for v in c) + (255,), width=w)

    def ell(x0, y0, x1, y1, c):
        x0, y0 = x0 * s, y0 * s
        d.ellipse([x0, y0, max(x0, x1 * s - 1), max(y0, y1 * s - 1)], fill=tuple(int(v) for v in c) + (255,))

    def poly(pts, c):
        d.polygon([P(*p) for p in pts], fill=tuple(int(v) for v in c) + (255,))

    def shade_c(c, k):
        return darken(c, k) if k > 0 else lighten(c, -k)

    if kind in ("grass", "fern", "roots"):
        base_c = col or stem
        n = 7 if kind == "grass" else 5
        for i in range(n):
            x = 1.5 + i * (13.0 / (n - 1)) + rng.random() - 0.5
            h = 6 + rng.random() * 9
            lean = (rng.random() - 0.5) * 5
            line([(x, 16), (x + lean * 0.5, 16 - h * 0.6), (x + lean, 16 - h)], shade_c(base_c, (rng.random() - 0.5) * 0.3))
            if kind == "fern":
                for k in range(2, int(h), 2):
                    y = 16 - k
                    line([(x + lean * k / h, y), (x + lean * k / h + 1.5, y - 1)], base_c)
                    line([(x + lean * k / h, y), (x + lean * k / h - 1.5, y - 1)], base_c)
    elif kind == "dead":
        c = col or (120, 84, 46)
        line([(8, 16), (8, 9)], c)
        for (a, b) in [((8, 12), (4, 7)), ((8, 11), (12, 6)), ((5, 9), (3, 4)), ((11, 8), (13, 3)), ((8, 9), (8, 3))]:
            line([a, b], c)
    elif kind == "flower":
        shape = col2[1]
        petal, centre = col, col2[0]
        line([(8, 16), (8, 7)], stem)
        poly([(8, 13), (4, 10), (5, 12)], stem)
        poly([(8, 12), (12, 9), (11, 11)], stem)
        if shape == "puff":
            ell(5, 2, 11, 8, petal)
            ell(7, 4, 9, 6, centre)
        elif shape == "ball":
            ell(4.5, 1.5, 11.5, 8.5, petal)
            for _ in range(10):
                x, y = 5 + rng.random() * 6, 2 + rng.random() * 6
                ell(x, y, x + 1, y + 1, centre)
        elif shape == "cup":
            poly([(4, 3), (6, 7), (10, 7), (12, 3), (10, 5), (8, 2), (6, 5)], petal)
            if centre:
                ell(7, 5, 9, 7, centre)
        elif shape == "tulip":
            poly([(5, 2), (5, 7), (8, 8), (11, 7), (11, 2), (9.5, 4), (8, 2), (6.5, 4)], petal)
        elif shape == "star":
            for ang in range(0, 360, 72):
                a = math.radians(ang + 18)
                poly([(8, 5), (8 + 3.6 * math.cos(a - 0.35), 5 + 3.6 * math.sin(a - 0.35)),
                      (8 + 3.6 * math.cos(a + 0.35), 5 + 3.6 * math.sin(a + 0.35))], petal)
            if centre:
                ell(7, 4, 9, 6, centre)
        elif shape == "small":
            for (x, y) in ((5, 4), (10, 3), (8, 7)):
                line([(8, 14), (x + 1, y + 2)], stem)
                ell(x - 0.5, y - 0.5, x + 2.5, y + 2.5, petal)
                ell(x + 0.5, y + 0.5, x + 1.5, y + 1.5, centre or petal)
        elif shape == "bells":
            line([(8, 7), (11, 4), (13, 6)], stem)
            for (x, y) in ((10, 5), (12, 7), (7, 8)):
                ell(x - 1, y, x + 1.5, y + 2.5, petal)
    elif kind == "sapling":
        line([(8, 16), (8, 9)], (110, 80, 46))
        ell(3, 2, 13, 11, col)
        ell(5, 4, 9, 8, lighten(col, 0.15))
    elif kind == "crop":
        k = (stage + 1) / stages
        h = 2 + 12 * k
        ripe = stage == stages - 1
        stalk = mix(GREEN, col, 0.85) if (ripe and col2 == "stalk") else GREEN
        for x in (3, 6, 9, 12):
            xh = x + (rng.random() - 0.5)
            line([(xh, 16), (xh, 16 - h)], stalk)
            if ripe and col2 == "head":
                ell(xh - 1.2, 16 - h - 1, xh + 1.8, 16 - h + 3, col)
            if ripe and col2 == "root":
                ell(xh - 1, 13.5, xh + 2, 16, col)
    elif kind == "mushroom":
        line([(8, 16), (8, 9)], (226, 220, 206), max(1, int(round(s * 2))))
        d.pieslice([4 * s, 4 * s, 12 * s - 1, 12 * s - 1], 180, 360, fill=tuple(int(v) for v in col) + (255,))
        if col2:
            for (x, y) in ((6, 6), (9, 5.5)):
                ell(x, y, x + 1.5, y + 1.5, col2)
    elif kind == "cane":
        for x in (4, 8, 12):
            line([(x, 16), (x, 1 + rng.random() * 3)], GRAYLEAF, max(1, int(round(s * 2))))
            for y in (12, 7, 3):
                line([(x - 1, y), (x + 1, y)], darken(GRAYLEAF, 0.25))
    elif kind == "pad":
        d.pieslice([1 * s, 1 * s, 15 * s - 1, 15 * s - 1], 20, 340, fill=(150, 150, 150, 255))
    a = np.array(img, float)
    return a[..., :3], a[..., 3]


CROPS = {"wheat": ((214, 186, 80), "head"), "carrots": ((240, 130, 30), "root"),
         "potatoes": ((210, 170, 90), "root"), "beetroots": ((170, 30, 50), "root"),
         "nether_wart": ((150, 20, 30), "stalk"), "torchflower_crop": ((240, 130, 30), "head")}


# =========================================================== items, drawn on a 16x16 grid

TIERS = {
    "wooden": ((180, 144, 90), (116, 86, 50)), "stone": ((156, 156, 158), (92, 92, 96)),
    "copper": ((226, 136, 96), (150, 80, 56)), "iron": ((232, 232, 234), (150, 152, 158)),
    "golden": ((252, 224, 84), (196, 146, 34)), "diamond": ((130, 242, 232), (36, 160, 160)),
    "netherite": ((96, 88, 94), (48, 42, 48)),
}
HANDLE = ((132, 94, 54), (84, 58, 32))
OUTLINE = (30, 26, 32)


def item_canvas():
    return Image.new("RGBA", (16, 16), (0, 0, 0, 0))


def outlined(img):
    a = np.array(img)
    m = a[..., 3] > 0
    grow = m.copy()
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sh = np.zeros_like(m)
        ys, xs = slice(max(0, dy), 16 + min(0, dy)), slice(max(0, dx), 16 + min(0, dx))
        ys2, xs2 = slice(max(0, -dy), 16 + min(0, -dy)), slice(max(0, -dx), 16 + min(0, -dx))
        sh[ys, xs] = m[ys2, xs2]
        grow |= sh
    edge = grow & ~m
    a[edge] = OUTLINE + (255,)
    return Image.fromarray(a, "RGBA")


def handle(d, x0, y0, n):
    for i in range(n):
        d.point((x0 + i, y0 - i), fill=HANDLE[0] + (255,))
        d.point((x0 + i + 1, y0 - i), fill=HANDLE[1] + (255,))


def tool(kind, tier):
    L, D = (tuple(int(v) for v in c) + (255,) for c in TIERS[tier])
    img = item_canvas()
    d = ImageDraw.Draw(img)
    if kind == "sword":
        handle(d, 1, 14, 3)
        for i in range(9):
            d.point((5 + i, 10 - i), fill=L)
            d.point((6 + i, 10 - i), fill=D)
            d.point((5 + i, 9 - i), fill=L)
        for i in range(5):
            d.point((2 + i, 8 + i), fill=D)
        d.point((0, 15), fill=HANDLE[1] + (255,))
    elif kind == "pickaxe":
        handle(d, 2, 14, 9)
        pts = []
        for t in np.linspace(0, 1, 40):
            x = (1 - t) ** 2 * 3 + 2 * (1 - t) * t * 13.5 + t * t * 14
            y = (1 - t) ** 2 * 2 + 2 * (1 - t) * t * 1.5 + t * t * 12
            pts.append((x, y))
        d.line(pts, fill=L, width=2)
        d.line([(x + 0.6, y + 0.9) for x, y in pts], fill=D, width=1)
    elif kind == "axe":
        handle(d, 2, 14, 9)
        d.polygon([(7, 3), (10, 0), (14, 3), (14, 7), (11, 7)], fill=L)
        d.line([(11, 7), (14, 7), (14, 3)], fill=D)
    elif kind == "shovel":
        handle(d, 2, 14, 8)
        d.polygon([(9, 4), (12, 1), (15, 2), (14, 5), (11, 7)], fill=L)
        d.line([(11, 7), (14, 5), (15, 2)], fill=D)
    elif kind == "hoe":
        handle(d, 2, 14, 9)
        d.line([(7, 2), (11, 2)], fill=L, width=1)
        d.line([(7, 3), (12, 3)], fill=D, width=1)
        d.point((12, 4), fill=D)
    return outlined(img)


def simple_item(kind, c, c2=None):
    c = tuple(int(v) for v in c) + (255,)
    lt = tuple(int(v) for v in lighten(c[:3], 0.3)) + (255,)
    dk = tuple(int(v) for v in darken(c[:3], 0.3)) + (255,)
    img = item_canvas()
    d = ImageDraw.Draw(img)
    if kind == "ingot":
        d.polygon([(2, 10), (9, 6), (14, 8), (7, 12)], fill=dk)
        d.polygon([(3, 9), (9, 5), (13, 7), (7, 11)], fill=c)
        d.line([(4, 9), (9, 6)], fill=lt)
    elif kind == "nugget":
        d.ellipse([5, 6, 11, 11], fill=c)
        d.point((7, 7), fill=lt)
        d.line([(6, 10), (10, 10)], fill=dk)
    elif kind == "gem":
        d.polygon([(8, 2), (13, 6), (8, 14), (3, 6)], fill=c)
        d.polygon([(8, 2), (13, 6), (8, 7), (3, 6)], fill=lt)
        d.line([(8, 14), (13, 6)], fill=dk)
    elif kind == "hexgem":
        d.polygon([(8, 1), (12, 4), (12, 11), (8, 14), (4, 11), (4, 4)], fill=c)
        d.polygon([(8, 1), (12, 4), (8, 6), (4, 4)], fill=lt)
        d.line([(12, 11), (8, 14)], fill=dk)
    elif kind == "crystal":
        d.polygon([(6, 14), (4, 8), (8, 1), (12, 7), (10, 14)], fill=c)
        d.line([(8, 1), (8, 13)], fill=lt)
    elif kind == "lump":
        d.polygon([(3, 9), (5, 4), (10, 3), (13, 7), (12, 12), (6, 13)], fill=c)
        d.point((6, 6), fill=lt)
        d.point((9, 5), fill=lt)
        d.line([(6, 13), (12, 12)], fill=dk)
    elif kind == "dust":
        d.ellipse([3, 8, 13, 14], fill=c)
        d.ellipse([5, 6, 11, 11], fill=c)
        for (x, y) in ((6, 8), (9, 9), (7, 11)):
            d.point((x, y), fill=lt)
    elif kind == "stick":
        for i in range(10):
            d.point((3 + i, 13 - i), fill=HANDLE[0] + (255,))
            d.point((4 + i, 13 - i), fill=HANDLE[1] + (255,))
        return outlined(img)
    elif kind == "shard":
        d.polygon([(4, 12), (6, 3), (12, 5), (11, 13)], fill=c)
        d.line([(6, 3), (12, 5)], fill=lt)
    elif kind == "brick":
        d.polygon([(2, 9), (8, 5), (14, 8), (8, 12)], fill=dk)
        d.polygon([(2, 8), (8, 4), (14, 7), (8, 11)], fill=c)
    elif kind == "dye":
        d.ellipse([3, 9, 13, 14], fill=dk)
        d.ellipse([4, 6, 12, 12], fill=c)
        d.point((6, 8), fill=lt)
    elif kind == "apple":
        d.ellipse([3, 4, 13, 14], fill=c)
        d.line([(8, 5), (9, 1)], fill=HANDLE[1] + (255,))
        d.polygon([(9, 3), (12, 1), (11, 3)], fill=(70, 150, 50, 255))
        d.point((5, 7), fill=lt)
    elif kind == "pearl":
        d.ellipse([3, 3, 13, 13], fill=c)
        d.ellipse([6, 6, 10, 10], fill=dk)
        d.point((5, 5), fill=lt)
    return outlined(img)


ITEM_SIMPLE = {
    "iron_ingot": ("ingot", (226, 226, 228)), "gold_ingot": ("ingot", (250, 214, 70)),
    "copper_ingot": ("ingot", (222, 126, 88)), "netherite_ingot": ("ingot", (90, 82, 88)),
    "iron_nugget": ("nugget", (220, 220, 224)), "gold_nugget": ("nugget", (250, 214, 70)),
    "copper_nugget": ("nugget", (222, 126, 88)), "diamond": ("gem", (100, 236, 226)),
    "emerald": ("hexgem", (40, 210, 96)), "lapis_lazuli": ("lump", (40, 80, 200)),
    "quartz": ("crystal", (236, 232, 224)), "amethyst_shard": ("crystal", (160, 110, 220)),
    "coal": ("lump", (40, 40, 44)), "charcoal": ("lump", (60, 52, 44)), "redstone": ("dust", (220, 30, 20)),
    "raw_iron": ("lump", (196, 160, 128)), "raw_gold": ("lump", (232, 180, 50)),
    "raw_copper": ("lump", (190, 110, 76)), "stick": ("stick", HANDLE[0]), "flint": ("shard", (64, 62, 64)),
    "brick": ("brick", (170, 90, 66)), "nether_brick": ("brick", (70, 30, 36)),
    "apple": ("apple", (210, 30, 30)), "golden_apple": ("apple", (250, 210, 60)),
    "ender_pearl": ("pearl", (40, 150, 140)),
}


# =========================================================== sky


def sun_img(R=32):
    xx, yy = grid(R)
    r = np.hypot(xx + 0.5 - R / 2, yy + 0.5 - R / 2)
    rgb = np.zeros((R, R, 3))
    glow = np.clip(1 - r / (R * 0.5), 0, 1) ** 2
    rgb += C((255, 170, 70)) * glow[..., None] * 0.6
    disc = r < R * 0.26
    rgb[disc] = C((255, 244, 210))
    return rgb


def moon_img(R, phase):
    """phase 0 = full, 4 = new; lit fraction follows the cycle."""
    xx, yy = grid(R)
    cx = R / 2
    r = np.hypot(xx + 0.5 - cx, yy + 0.5 - cx)
    disc = r < R * 0.3
    rgb = np.zeros((R, R, 3))
    rng = np.random.default_rng(7)
    surface = shade((210, 214, 222), nz(R, rng, octaves=3) * 0.12)
    lit = math.cos(phase / 8 * 2 * math.pi)  # 1 full, -1 new
    xr = (xx + 0.5 - cx) / (R * 0.3)
    terminator = xr * (1 if phase < 4 else -1)
    shown = disc & (terminator > -lit)
    rgb[disc] = surface[disc] * 0.12
    rgb[shown] = surface[shown]
    return rgb


MOONS = ["full_moon", "waning_gibbous", "third_quarter", "waning_crescent", "new_moon",
         "waxing_crescent", "first_quarter", "waxing_gibbous"]


# =========================================================== name -> drawing


def cracks(rgb, R, rng):
    out = rgb.copy()
    for _ in range(3):
        x, y = rng.integers(0, R, 2)
        for _ in range(R // 2):
            out[y % R, x % R] *= 0.55
            x += rng.integers(-1, 2)
            y += rng.integers(0, 2)
    return out


def moss(rgb, R, rng):
    out = rgb.copy()
    m = blobs(R, rng, 6, R / 7)
    out[m] = shade((86, 112, 48), nz(R, rng) * 0.1)[m]
    return out


SMALL_BRICK_CORES = {"nether", "red_nether", "mud", "resin", "cinnabar", "sulfur", "prismarine", "snow",
                     "packed_ice", "end_stone"}


def stone_like(n):
    core, mods = n, []
    changed = True
    while changed:
        changed = False
        for pre in ("cracked_", "mossy_", "chiseled_", "polished_", "smooth_", "cut_", "infested_"):
            if core.startswith(pre) and core[len(pre):]:
                mods.append(pre[:-1])
                core = core[len(pre):]
                changed = True
    sufs = []
    changed = True
    while changed:
        changed = False
        for suf in ("_bricks", "_tiles", "_pillar_side", "_pillar_top", "_slab_side", "_top", "_bottom",
                    "_side", "_block", "_pillar"):
            if core.endswith(suf) and core[:-len(suf)]:
                sufs.append(suf)
                core = core[:-len(suf)]
                changed = True
                break
    if n == "bricks":
        core, sufs = "brick", ["_bricks"]
    if core == "stone" and "_bricks" not in sufs and not mods and n != "stone":
        pass
    if core not in STONES:
        return None
    c, c2 = STONES[core]

    def make(R, rng, st):
        A = st["A"]
        if "_bricks" in sufs:
            if core == "brick":
                rgb = p_bricks(R, rng, c, c2, A, rows=4, cols=2)
            elif core in SMALL_BRICK_CORES:
                rgb = p_bricks(R, rng, c, darken(c, 0.35), A, rows=4, cols=2)
            else:
                rgb = p_bricks(R, rng, c, darken(c, 0.38), A, rows=2, cols=1)
            if "chiseled" in mods:
                rgb = p_chiseled(R, rng, c, A)
            if "_top" in sufs:
                rgb = p_chiseled(R, rng, c, A)
        elif "_tiles" in sufs:
            rgb = p_tiles(R, rng, c, darken(c, 0.38), A)
        elif "_pillar_side" in sufs or ("_side" in sufs and core in ("basalt", "purpur", "quartz", "bone")) \
                or ("_pillar" in sufs):
            rgb = p_pillar(R, rng, c, A) if "polished" not in mods else bevel(p_pillar(R, rng, c, A * 0.6), R)
        elif "_pillar_top" in sufs or ("_top" in sufs and core in ("basalt", "deepslate", "blackstone", "quartz"))\
                or ("_bottom" in sufs and core == "quartz"):
            rgb = p_rings(R, rng, c, A)
            if core == "quartz" or "polished" in mods:
                rgb = bevel(rgb, R)
        elif "chiseled" in mods:
            rgb = p_chiseled(R, rng, c, A)
        elif "polished" in mods:
            rgb = p_polished(R, rng, c, A)
        elif "cut" in mods:
            rgb = p_cut(R, rng, c, A)
        elif "smooth" in mods:
            rgb = p_smooth(R, rng, c, A * 2)
        elif "_slab_side" in sufs:
            rgb = p_cut(R, rng, c, A, horizontal_only=True)
        elif core in ("cobblestone", "cobbled_deepslate"):
            rgb = p_cobble(R, rng, c, c2, A)
        elif core in ("sandstone", "red_sandstone"):
            if "_top" in sufs:
                rgb = p_grain(R, rng, c, A * 0.7)
            elif "_bottom" in sufs:
                rgb = p_rough(R, rng, c, A * 0.8)
            else:
                rgb = p_terracotta(R, rng, c, A)
                rgb[: max(1, R // 8)] *= 1.06
                rgb[R - max(1, R // 8):] *= 0.9
        elif core in ("quartz", "purpur", "calcite") or core.endswith("copper"):
            rgb = p_polished(R, rng, c, A)
        elif core in ("snow", "packed_ice", "clay", "terracotta"):
            rgb = p_smooth(R, rng, c, A * 2)
        else:
            rgb = p_rough(R, rng, c, A)
            if core in ("granite", "diorite", "andesite", "tuff", "calcite", "end_stone"):
                rgb[blobs(R, rng, 10, R / 20)] = C(c2)
            if core == "crying_obsidian":
                rgb[blobs(R, rng, 6, R / 14)] = C(c2)
        if "cracked" in mods:
            rgb = cracks(rgb, R, rng)
        if "mossy" in mods:
            rgb = moss(rgb, R, rng)
        return rgb, None
    return make


def ore(n):
    core = n[:-4]
    base = "stone"
    if core.startswith("deepslate_"):
        base, core = "deepslate", core[len("deepslate_"):]
    elif core.startswith("nether_"):
        base, core = "netherrack", core[len("nether_"):]
    if core not in ORES:
        return None
    oc = ORES[core]

    def make(R, rng, st):
        bc = STONES[base][0]
        b = p_rough(R, rng, bc, st["A"])
        return p_ore(R, rng, b, oc, st["A"], outline=st["ore_outline"]), None
    return make


def wood(n):
    for w in sorted(WOODS, key=len, reverse=True):
        planks, bark, heart = WOODS[w]
        stem = "stem" if w in ("crimson", "warped") else ("block" if w == "bamboo" else "log")
        if n == f"{w}_planks":
            return lambda R, rng, st, p=planks: (p_planks(R, rng, p, st["A"]), None)
        if w == "bamboo" and n == "bamboo_mosaic":
            return lambda R, rng, st, p=planks: (p_tiles(R, rng, p, darken(p, 0.35), st["A"], n=2), None)
        if n == f"{w}_{stem}":
            if w == "birch":
                return lambda R, rng, st, b=bark: (p_birch_bark(R, rng, b, st["A"]), None)
            return lambda R, rng, st, b=bark: (p_bark(R, rng, b, darken(b, 0.35), st["A"]), None)
        if n == f"{w}_{stem}_top":
            return lambda R, rng, st, h=heart, b=bark: (p_log_top(R, rng, h, b, st["A"]), None)
        if n == f"stripped_{w}_{stem}":
            return lambda R, rng, st, h=heart: (p_pillar(R, rng, h, st["A"] * 1.5), None)
        if n == f"stripped_{w}_{stem}_top":
            return lambda R, rng, st, h=heart: (p_log_top(R, rng, h, darken(h, 0.15), st["A"]), None)
        if n in (f"{w}_door_bottom", f"{w}_door_top"):
            def door(R, rng, st, p=planks, top=n.endswith("top")):
                rgb = p_planks(R, rng, p, st["A"], boards=4).transpose(1, 0, 2)
                rgb = border(rgb, R, C(darken(p, 0.35)), max(1, R // 8))
                if top:
                    q = R // 4
                    rgb[q:q + R // 4, q:R - q] = C(darken(p, 0.5))
                return rgb, None
            return door
        if n == f"{w}_trapdoor":
            def trap(R, rng, st, p=planks):
                rgb = p_planks(R, rng, p, st["A"], boards=4)
                rgb = border(rgb, R, C(darken(p, 0.35)), max(1, R // 8))
                xx, yy = grid(R)
                diag = np.abs(xx - yy) < max(1, R // 16)
                rgb[diag] *= 0.75
                return rgb, None
            return trap
        if n == f"{w}_sapling":
            leaf = (90, 150, 60) if w not in ("cherry", "pale_oak") else ((236, 170, 200) if w == "cherry" else (180, 186, 170))
            return lambda R, rng, st, c=leaf: plant(R, rng, "sapling", c)
    return None


def leaves(n):
    if not n.endswith("_leaves"):
        return None
    w = n[:-len("_leaves")]
    if w in TINTED_LEAVES:
        c, tint = GRAYLEAF, True
    else:
        c = {"cherry": (234, 164, 196), "azalea": (96, 130, 50), "flowering_azalea": (110, 140, 60),
             "pale_oak": (170, 176, 166), "orange_poplar": (230, 130, 40), "red_poplar": (196, 50, 40),
             "yellow_poplar": (230, 200, 50)}.get(w)
        tint = False
        if c is None:
            return None

    def make(R, rng, st):
        rgb, a = p_leaves(R, rng, c, st["A"])
        if w == "flowering_azalea":
            m = blobs(R, rng, 6, R / 14) & (a > 0)
            rgb[m] = C((220, 120, 200))
        return rgb, a
    make.tint = tint
    return make


def dyed(n):
    for dye in sorted(DYES, key=len, reverse=True):
        if not n.startswith(dye + "_"):
            continue
        rest = n[len(dye) + 1:]
        c = DYES[dye]
        if rest == "wool":
            return lambda R, rng, st: (p_wool(R, rng, c, st["A"]), None)
        if rest == "concrete":
            return lambda R, rng, st: (p_smooth(R, rng, c, st["A"]), None)
        if rest == "concrete_powder":
            return lambda R, rng, st: (p_grain(R, rng, c, st["A"]), None)
        if rest == "terracotta":
            return lambda R, rng, st: (p_terracotta(R, rng, mix(c, TERRA, 0.55), st["A"]), None)
        if rest == "glazed_terracotta":
            return lambda R, rng, st: (p_glazed(R, rng, c, st["A"]), None)
        if rest == "shulker_box":
            return lambda R, rng, st: (p_smooth(R, rng, darken(c, 0.05), st["A"] * 2), None)
        if rest == "stained_glass":
            return lambda R, rng, st: p_glass(R, rng, c, a_border=220, a_fill=st["glass_fill"], glint=False)
        if rest == "stained_glass_pane_top":
            return lambda R, rng, st: (fill(R, darken(c, 0.2)), np.full((R, R), 220.0))
        return None
    return None


def copper(n):
    ox = ""
    core = n
    for p in ("exposed_", "weathered_", "oxidized_"):
        if core.startswith(p):
            ox, core = p, core[len(p):]
    key = (ox + "copper") if ox else "copper"
    if key not in STONES:
        return None
    c = STONES[key][0]
    if core in ("copper", "copper_block"):
        return lambda R, rng, st: (p_metal(R, rng, c, st["A"]), None)
    if core == "cut_copper":
        return lambda R, rng, st: (p_cut(R, rng, c, st["A"]), None)
    if core == "chiseled_copper":
        return lambda R, rng, st: (p_chiseled(R, rng, c, st["A"]), None)
    if core.startswith("copper_bulb"):
        lit = "lit" in core
        return lambda R, rng, st: (p_lamp(R, rng, c, (255, 200, 120) if lit else darken(c, 0.4), lit, st["A"]), None)
    if core in ("copper_door_bottom", "copper_door_top"):
        return lambda R, rng, st: (p_metal(R, rng, c, st["A"]), None)
    if core == "copper_trapdoor":
        def trap(R, rng, st):
            rgb = p_metal(R, rng, c, st["A"])
            alpha = np.full((R, R), 255.0)
            xx, yy = grid(R)
            holes = ((xx % (R // 4)) >= R // 16 * 1.5) & ((yy % (R // 4)) >= R // 16 * 1.5) & \
                (xx >= R // 8) & (xx < R - R // 8) & (yy >= R // 8) & (yy < R - R // 8)
            alpha[holes & ((xx // (R // 4) + yy // (R // 4)) % 2 == 0)] = 0
            return rgb, alpha
        return trap
    if core == "copper_grate":
        def grate(R, rng, st):
            rgb = p_metal(R, rng, c, st["A"] * 0.5)
            xx, yy = grid(R)
            alpha = np.full((R, R), 255.0)
            k = R // 4
            alpha[((xx % k) >= R // 16) & ((yy % k) >= R // 16) & ((xx % k) < k - R // 16) & ((yy % k) < k - R // 16)] = 0
            return rgb, alpha
        return grate
    return None


def plants(n):
    if n in FLOWERS:
        petal, centre, shape = FLOWERS[n]
        return lambda R, rng, st: plant(R, rng, "flower", petal, (centre, shape))
    for crop, (col, how) in CROPS.items():
        if n.startswith(crop + "_stage"):
            try:
                k = int(n.rsplit("stage", 1)[1])
            except ValueError:
                return None
            stages = {"wheat": 8, "nether_wart": 3, "torchflower_crop": 2}.get(crop, 4)
            return lambda R, rng, st: plant(R, rng, "crop", col, how, k, stages)
    table = {
        "short_grass": ("grass", None, True), "tall_grass_bottom": ("grass", None, True),
        "tall_grass_top": ("grass", None, True), "bush": ("grass", None, True),
        "fern": ("fern", None, True), "large_fern_bottom": ("fern", None, True), "large_fern_top": ("fern", None, True),
        "short_dry_grass": ("grass", (196, 176, 110), False), "tall_dry_grass": ("grass", (196, 176, 110), False),
        "dead_bush": ("dead", None, False), "crimson_roots": ("roots", (170, 30, 40), False),
        "warped_roots": ("roots", (30, 160, 150), False), "nether_sprouts": ("grass", (30, 160, 150), False),
        "sugar_cane": ("cane", None, True), "lily_pad": ("pad", None, True),
        "brown_mushroom": ("mushroom", (150, 110, 80), False), "red_mushroom": ("mushroom", (200, 30, 30), False),
        "crimson_fungus": ("mushroom", (170, 30, 30), False), "warped_fungus": ("mushroom", (30, 150, 130), False),
    }
    if n in table:
        kind, col, tint = table[n]
        extra = (236, 232, 224) if n == "red_mushroom" else ((250, 160, 40) if n == "crimson_fungus" else None)
        f = lambda R, rng, st: plant(R, rng, kind, col, extra, tint=tint)
        f.tint = tint
        return f
    for big in ("lilac", "peony", "rose_bush", "sunflower"):
        if n == f"{big}_bottom":
            return lambda R, rng, st: plant(R, rng, "grass", GREEN)
        if n == f"{big}_top" and big != "sunflower":
            col = {"lilac": (200, 150, 220), "peony": (240, 180, 210), "rose_bush": (200, 30, 40)}[big]
            return lambda R, rng, st, c=col: plant(R, rng, "flower", c, (lighten(c, 0.3), "ball"))
    return None


SKIP_PREFIX = ("destroy_", "debug", "test_", "structure_block", "jigsaw", "command_block", "chain_command_block",
               "repeating_command_block", "fire_", "soul_fire", "campfire", "soul_campfire", "respawn_anchor",
               "trial_spawner", "vault", "creaking_heart", "sculk_", "calibrated_sculk", "dried_ghast",
               "sniffer_egg", "turtle_egg", "comparator", "repeater", "daylight_detector", "crafter",
               "enchanting_table", "end_portal_frame", "beacon", "conduit", "loom", "cartography", "fletching",
               "smithing", "stonecutter", "lectern", "grindstone", "brewing_stand", "composter", "bee_nest",
               "beehive", "chiseled_bookshelf", "item_frame", "glow_item_frame", "spawner", "bell", "cake",
               "cactus", "kelp", "seagrass", "tall_seagrass", "chorus", "pitcher", "big_dripleaf", "small_dripleaf",
               "pointed_dripstone", "sulfur_spike", "icicle", "amethyst_cluster", "large_amethyst_bud",
               "medium_amethyst_bud", "small_amethyst_bud", "redstone_dust", "redstone_torch", "torch",
               "copper_torch", "soul_torch", "lantern", "soul_lantern", "rail", "activator_rail", "detector_rail",
               "powered_rail", "tripwire", "lever", "ladder", "scaffolding", "iron_bars", "iron_chain", "end_rod",
               "flower_pot", "potted_", "cocoa", "sweet_berry", "cave_vines", "twisting", "weeping", "vine",
               "glow_lichen", "sculk", "spore_blossom", "hanging_roots", "mangrove_roots", "mangrove_propagule",
               "pink_petals", "wildflowers", "leaf_litter", "frogspawn", "sea_pickle", "resin_clump", "heavy_core",
               "lightning_rod", "exposed_lightning_rod", "weathered_lightning_rod", "oxidized_lightning_rod",
               "cobweb", "firefly_bush", "pale_hanging_moss", "pale_moss_carpet_side", "anvil_top",
               "chipped_anvil", "damaged_anvil", "hopper_top", "cauldron_top", "cauldron_bottom", "grindstone",
               "shelf_mushroom", "straw_bed", "candle", "attached_", "melon_stem", "pumpkin_stem", "azalea_",
               "bamboo_stage", "bamboo_large", "bamboo_small", "bamboo_single", "bamboo_fence", "bamboo_stalk",
               "end_portal", "ice_crystal", "tripwire_hook", "dirt_path_side", "enchanting",
               "sunflower_front", "sunflower_back", "sunflower_top")
SKIP_SUFFIX = ("_bed_foot_up", "_bed_head_up", "_bed_foot_east", "_bed_foot_west", "_bed_foot_south",
               "_bed_head_east", "_bed_head_west", "_sign", "_hanging_sign", "_shelf", "_candle", "_candle_lit",
               "_coral", "_coral_fan", "_bars", "_chain", "_lantern", "_particle", "_bed_down")


def classify(n):
    """Return a maker(R, rng, st) -> (rgb, alpha) for block texture n, or None to leave the game's own."""
    if n in BLOCKS:
        c, pat, amp = BLOCKS[n]

        def make(R, rng, st, c=c, pat=pat, amp=amp):
            out = special(pat, R, rng, c, st["A"] * amp, st)
            rgb, a = out if isinstance(out, tuple) else (out, None)
            if pat == "fringe":
                col = {"podzol_side": (92, 64, 26), "mycelium_side": (112, 100, 106),
                       "crimson_nylium_side": (140, 24, 24), "warped_nylium_side": (40, 120, 110)}[n]
                rgb = fringe(rgb, R, rng, col)
            if pat == "snow_side":
                rgb = fringe(rgb, R, rng, (244, 248, 250), 5)
            return rgb, a
        if n in TINTED:
            make.tint = True
        return make
    for f in (leaves, dyed, wood, copper):
        m = f(n)
        if m:
            return m
    if n.endswith("_ore"):
        return ore(n)
    if n.endswith("_froglight_side") or n.endswith("_froglight_top"):
        c = FROGLIGHTS.get(n.split("_froglight")[0])
        if c:
            top = n.endswith("_top")
            return lambda R, rng, st: ((p_rings(R, rng, c, st["A"]) if top else p_pillar(R, rng, c, st["A"])), None)
    if n.startswith("dead_") and n.endswith("_coral_block"):
        return lambda R, rng, st: (special("coral", R, rng, CORAL_DEAD, st["A"], st), None)
    if n.startswith("frosted_ice_") or n.startswith("brittle_ice_"):
        return lambda R, rng, st: special("ice", R, rng, (150, 186, 252), st["A"], st)
    if n.startswith("suspicious_sand_"):
        return lambda R, rng, st: (p_grain(R, rng, (218, 206, 162), st["A"] * 1.3), None)
    if n.startswith("suspicious_gravel_"):
        return lambda R, rng, st: (p_cobble(R, rng, (132, 126, 124), (90, 86, 84), st["A"], 22, 0.05), None)
    if n == "glass":
        return lambda R, rng, st: p_glass(R, rng, (220, 236, 250), a_border=st["glass_border"], a_fill=0)
    if n == "glass_pane_top":
        return lambda R, rng, st: (fill(R, (200, 220, 236)), np.full((R, R), float(st["glass_border"])))
    if any(n.startswith(p) for p in SKIP_PREFIX) or any(n.endswith(s) for s in SKIP_SUFFIX):
        return None
    m = plants(n)
    if m:
        return m
    return stone_like(n)


# =========================================================== pack styles

STYLES = {
    "Ember Realism": dict(res=64, A=1.0, bright=1.0, sat=1.0, outline=0.0, post=0, ore_outline=False,
                          glass_border=200, glass_fill=110, item_res=16),
    "Ember Flat": dict(res=16, A=0.3, bright=1.0, sat=1.08, outline=0.0, post=14, ore_outline=False,
                       glass_border=200, glass_fill=110),
    "Ember PvP": dict(res=16, A=0.5, bright=1.02, sat=1.0, outline=0.10, post=0, ore_outline=True,
                      glass_border=150, glass_fill=80),
    "Ember Dark UI": dict(res=16, A=0.7, bright=0.74, sat=0.85, outline=0.0, post=0, ore_outline=False,
                          glass_border=200, glass_fill=120),
    "Ember Clear View": dict(res=16, A=0.38, bright=1.07, sat=1.06, outline=0.0, post=0, ore_outline=True,
                             glass_border=90, glass_fill=40),
}


def adjust(rgb, st, tinted):
    if not tinted and st["sat"] != 1.0:
        g = rgb.mean(axis=2, keepdims=True)
        rgb = g + (rgb - g) * st["sat"]
    rgb = rgb * st["bright"]
    if st["post"]:
        rgb = np.round(rgb / st["post"]) * st["post"]
    return rgb


def to_img(rgb, alpha):
    rgb = np.clip(rgb, 0, 255)
    if alpha is None:
        alpha = np.full(rgb.shape[:2], 255.0)
    return Image.fromarray(np.dstack([rgb, np.clip(alpha, 0, 255)]).astype(np.uint8), "RGBA")


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def strip(frames):
    w, h = frames[0].size
    out = Image.new("RGBA", (w, h * len(frames)))
    for i, f in enumerate(frames):
        out.paste(f, (0, i * h))
    return out


def anim_meta(frametime, interpolate=True):
    return json.dumps({"animation": {"frametime": frametime, "interpolate": interpolate}}).encode()


def seed(pack, name):
    return int.from_bytes(hashlib.sha256((pack + "/" + name).encode()).digest()[:8], "little")


ANIMATED = {  # name: (frames, frametime, scale of one frame vs the block)
    "water_still": (32, 2, 1), "water_flow": (32, 2, 2), "lava_still": (20, 3, 1), "lava_flow": (16, 3, 2),
    "nether_portal": (32, 2, 1), "sea_lantern": (5, 8, 1),
}


def block_texture(pack, name, st, info):
    maker = classify(name)
    if maker is None:
        return None
    R = st["res"]
    if name in ANIMATED:
        frames, ft, scale = ANIMATED[name]
        R2 = min(R, 32) * scale
        rng = np.random.default_rng(seed(pack, name))
        if name.startswith("water"):
            gen = water_frame(R2, rng, frames, *((150, 215) if pack != "Ember Clear View" else (175, 215)))
            alpha = 175 if pack == "Ember Realism" else (90 if pack == "Ember Clear View" else 190)
            imgs = [to_img(gen(i) * st["bright"], np.full((R2, R2), float(alpha))) for i in range(frames)]
        elif name.startswith("lava"):
            gen = lava_frame(R2, rng, frames, (222, 96, 20))
            imgs = [to_img(adjust(gen(i), st, False), None) for i in range(frames)]
        elif name == "nether_portal":
            gen = portal_frame(R2, rng, frames, (120, 40, 220))
            imgs = [to_img(adjust(gen(i), st, False), np.full((R2, R2), 200.0)) for i in range(frames)]
        else:
            gen = lantern_glow_frame(R2, rng, frames, (176, 204, 196))
            imgs = [to_img(adjust(gen(i), st, False), None) for i in range(frames)]
        return {name + ".png": png(strip(imgs)), name + ".png.mcmeta": anim_meta(ft)}
    rng = np.random.default_rng(seed(pack, name))
    tinted = getattr(maker, "tint", False) or name in TINTED
    st2 = dict(st, tint_ok=True)
    rgb, alpha = maker(R, rng, st2)
    rgb = adjust(rgb, st, tinted)
    opaque = alpha is None or alpha.min() >= 255
    if st["outline"] and opaque and info.get("clear", 0) < 0.01 and not tinted:
        rgb = bevel(rgb, R, 0.0, st["outline"])
    return {name + ".png": png(to_img(rgb, alpha))}


# =========================================================== extras kept from the first Ember packs

def fire_frames(size, rng, low_rows, frames=32):
    tall = fbm(size, 4, 4, rng)
    out = []
    yy = np.arange(size)[:, None] / size
    height = np.clip((yy - low_rows / size) / (1 - low_rows / size + 1e-9), 0, 1)
    for f in range(frames):
        v = np.roll(tall, -(f * size) // frames, axis=0)
        heat = v * 0.9 + height * 0.55
        alpha = np.where((heat > 0.62) & (yy >= low_rows / size), 255, 0)
        rgb = colorize(np.clip((heat - 0.5) * 1.8, 0, 1), (200, 40, 10), (255, 230, 120))
        out.append(rgba(rgb, alpha))
    return strip(out)



def nine_slice_meta(w, h, border):
    return json.dumps({"gui": {"scaling": {"type": "nine_slice", "width": w, "height": h, "border": border}}}).encode()


def panel(w, h, fill, border, top_light=None, radius=0):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], fill=fill, outline=border)
    if top_light:
        d.line([1, 1, w - 2, 1], fill=top_light)
    return img


def crosshair():
    img = Image.new("RGBA", (15, 15), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    white = (255, 255, 255, 255)
    d.line([7, 2, 7, 5], fill=white)
    d.line([7, 9, 7, 12], fill=white)
    d.line([2, 7, 5, 7], fill=white)
    d.line([9, 7, 12, 7], fill=white)
    d.point([7, 7], fill=white)
    return img


def icon(kind):
    size = 64
    img = Image.new("RGBA", (size, size), (20, 20, 24, 255))
    d = ImageDraw.Draw(img)
    orange = (255, 138, 61, 255)
    light = (236, 236, 241, 255)
    d.rectangle([2, 2, size - 3, size - 3], outline=orange, width=2)
    if kind == "pvp":
        d.line([16, 48, 46, 18], fill=light, width=4)
        d.line([18, 18, 48, 48], fill=orange, width=4)
    elif kind == "realism":
        d.polygon([(8, 52), (26, 20), (36, 36), (44, 26), (58, 52)], fill=(120, 140, 110, 255))
        d.polygon([(22, 27), (26, 20), (30, 27)], fill=light)
        d.ellipse([42, 8, 54, 20], fill=orange)
    elif kind == "darkui":
        for i, y in enumerate([14, 28, 42]):
            d.rounded_rectangle([12, y, 52, y + 9], radius=2, fill=(36, 36, 44, 255),
                                outline=orange if i == 1 else (58, 58, 70, 255))
    elif kind == "clear":
        d.rectangle([14, 14, 50, 50], outline=(200, 230, 255, 255), width=2)
        d.line([20, 40, 30, 24], fill=(200, 230, 255, 160), width=2)
    elif kind == "flat":
        cols = [(110, 170, 80), (130, 130, 134), (150, 108, 74), (190, 150, 95)]
        for i, c in enumerate(cols):
            x, y = 12 + (i % 2) * 21, 12 + (i // 2) * 21
            d.rectangle([x, y, x + 18, y + 18], fill=c + (255,))
    return img



HANDHELD_SMALL = {
    "thirdperson_righthand": {"rotation": [0, -90, 55], "translation": [0, 3.0, 0.8], "scale": [0.72, 0.72, 0.72]},
    "thirdperson_lefthand": {"rotation": [0, 90, -55], "translation": [0, 3.0, 0.8], "scale": [0.72, 0.72, 0.72]},
    "firstperson_righthand": {"rotation": [0, -90, 25], "translation": [1.4, 1.4, 1.0], "scale": [0.48, 0.48, 0.48]},
    "firstperson_lefthand": {"rotation": [0, 90, -25], "translation": [1.4, 1.4, 1.0], "scale": [0.48, 0.48, 0.48]},
}




def rgba(rgb, alpha=None):
    return to_img(rgb, alpha)


def colorize(v, c0, c1):
    c0, c1 = C(c0), C(c1)
    return c0 + (c1 - c0) * v[..., None]


def extras(pack, rng):
    f = {}
    if pack == "Ember PvP":
        for mat in TIERS:
            for t in ("sword", "axe"):
                item = f"{mat}_{t}"
                model = {"parent": "minecraft:item/handheld", "textures": {"layer0": f"minecraft:item/{item}"},
                         "display": HANDHELD_SMALL}
                f[f"models/item/{item}.json"] = json.dumps(model, indent=2).encode()
        f["textures/gui/sprites/hud/crosshair.png"] = png(crosshair())
        for n in ("fire_0", "fire_1"):
            f[f"textures/block/{n}.png"] = png(fire_frames(16, rng, low_rows=7))
            f[f"textures/block/{n}.png.mcmeta"] = anim_meta(1)
    if pack == "Ember Dark UI":
        S = "textures/gui/sprites/"
        dark, mid, edge, orange = (28, 28, 34, 255), (40, 40, 48, 255), (58, 58, 70, 255), (255, 138, 61, 255)

        def add(name, img, b):
            f[S + name + ".png"] = png(img)
            f[S + name + ".png.mcmeta"] = nine_slice_meta(img.size[0], img.size[1], b)
        add("widget/button", panel(200, 20, mid, edge, top_light=(56, 56, 66, 255)), 3)
        add("widget/button_highlighted", panel(200, 20, (48, 48, 58, 255), orange, top_light=(70, 70, 82, 255)), 3)
        add("widget/button_disabled", panel(200, 20, (24, 24, 28, 255), (36, 36, 42, 255)), 3)
        add("widget/slider", panel(200, 20, dark, edge), 3)
        add("widget/slider_highlighted", panel(200, 20, dark, orange), 3)
        add("widget/slider_handle", panel(8, 20, (70, 70, 82, 255), edge), 2)
        add("widget/slider_handle_highlighted", panel(8, 20, orange, (255, 174, 115, 255)), 2)
        add("widget/text_field", panel(200, 20, (18, 18, 22, 255), edge), 1)
        add("widget/text_field_highlighted", panel(200, 20, (18, 18, 22, 255), orange), 1)
        hotbar = Image.new("RGBA", (182, 22), (0, 0, 0, 0))
        d = ImageDraw.Draw(hotbar)
        d.rectangle([0, 0, 181, 21], fill=(20, 20, 24, 200), outline=edge)
        for i in range(1, 9):
            d.line([1 + i * 20, 2, 1 + i * 20, 19], fill=(46, 46, 56, 255))
        f[S + "hud/hotbar.png"] = png(hotbar)
        sel = Image.new("RGBA", (24, 23), (0, 0, 0, 0))
        ImageDraw.Draw(sel).rectangle([0, 0, 23, 22], outline=orange, width=2)
        f[S + "hud/hotbar_selection.png"] = png(sel)
        f["textures/gui/menu_background.png"] = png(Image.new("RGBA", (16, 16), (18, 18, 22, 255)))
        f["textures/gui/menu_list_background.png"] = png(Image.new("RGBA", (16, 16), (24, 24, 30, 255)))
        sep = Image.new("RGBA", (32, 2), (0, 0, 0, 0))
        ImageDraw.Draw(sep).line([0, 0, 31, 0], fill=(255, 138, 61, 160))
        f["textures/gui/header_separator.png"] = png(sep)
        f["textures/gui/footer_separator.png"] = png(sep)
    if pack == "Ember Clear View":
        f["textures/misc/pumpkinblur.png"] = png(Image.new("RGBA", (16, 16), (0, 0, 0, 0)))
        f["textures/misc/vignette.png"] = png(Image.new("RGBA", (16, 16), (0, 0, 0, 0)))
    return f


DESCRIPTIONS = {
    "Ember PvP": ("pvp", "Ember PvP: clean blocks, ore outlines, small swords, low fire"),
    "Ember Realism": ("realism", "Ember Realism: detailed 64x blocks"),
    "Ember Dark UI": ("darkui", "Ember Dark UI: dark menus and a darker world"),
    "Ember Clear View": ("clear", "Ember Clear View: clear glass, bright ores, no vignette"),
    "Ember Flat": ("flat", "Ember Flat: clean, flat 16x colours"),
}


def build(index, out):
    tex = index["textures"]
    os.makedirs(out, exist_ok=True)
    report = {}
    blocks = sorted(k[len("block/"):-4] for k in tex if k.startswith("block/") and k.endswith(".png"))
    items = {k[len("item/"):-4] for k in tex if k.startswith("item/") and k.endswith(".png")}
    for pack, st in STYLES.items():
        files = {}
        done_blocks = 0
        for name in blocks:
            got = block_texture(pack, name, st, tex["block/" + name + ".png"])
            if got:
                done_blocks += 1
                for rel, data in got.items():
                    files["textures/block/" + rel] = data
        done_items = 0
        for tier in TIERS:
            for kind in ("sword", "pickaxe", "axe", "shovel", "hoe"):
                n = f"{tier}_{kind}"
                if n in items:
                    files[f"textures/item/{n}.png"] = png(tool(kind, tier))
                    done_items += 1
        for n, (kind, c) in ITEM_SIMPLE.items():
            if n in items:
                files[f"textures/item/{n}.png"] = png(simple_item(kind, c))
                done_items += 1
        for dye, c in DYES.items():
            n = f"{dye}_dye"
            if n in items:
                files[f"textures/item/{n}.png"] = png(simple_item("dye", c))
                done_items += 1
        sky = 0
        if "environment/celestial/sun.png" in tex:
            files["textures/environment/celestial/sun.png"] = png(to_img(sun_img(32), None))
            sky += 1
        for i, m in enumerate(MOONS):
            if f"environment/celestial/moon/{m}.png" in tex:
                files[f"textures/environment/celestial/moon/{m}.png"] = png(to_img(moon_img(32, i), None))
                sky += 1
        files.update(extras(pack, np.random.default_rng(seed(pack, "extras"))))
        kind, desc = DESCRIPTIONS[pack]
        path = os.path.join(out, pack.replace(" ", "-") + ".zip")
        meta = {"pack": {"description": desc, "min_format": MIN_FORMAT, "max_format": MAX_FORMAT}}
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("pack.mcmeta", json.dumps(meta, indent=2))
            z.writestr("pack.png", png(icon(kind)))
            for rel, data in sorted(files.items()):
                z.writestr("assets/minecraft/" + rel, data)
        report[pack] = {"blocks": done_blocks, "items": done_items, "sky": sky,
                        "files": len(files), "bytes": os.path.getsize(path)}
        print(pack, report[pack], flush=True)
    counts = {}
    for k in tex:
        d = k.split("/")[0]
        counts[d] = counts.get(d, 0) + 1
    return report, counts, len(blocks), len(items), len(tex)


def coverage_md(index, report, counts, nb, ni, total):
    any_pack = next(iter(report.values()))
    lines = [
        f"# What the Ember packs cover in Minecraft {index['version']}",
        "",
        f"Minecraft {index['version']} has {total} texture files. Every texture in the Ember packs is drawn by",
        "`tools/make_packs.py`; nothing is copied from Mojang or another pack. Anything a pack doesn't",
        "draw stays as the game's own texture.",
        "",
        "| Pack | Block textures | Item textures | Sun and moon | Zip size |",
        "|---|---|---|---|---|",
    ]
    for pack, r in report.items():
        lines.append(f"| {pack} | {r['blocks']} of {nb} | {r['items']} of {ni} | {r['sky']} | {r['bytes'] // 1024} KB |")
    lines += [
        "",
        "Not drawn yet: mobs and other entities, most items, particles, paintings, menus and",
        "inventories (Dark UI only restyles buttons, sliders, text boxes, the hotbar and menu",
        "backgrounds), and block textures whose shape matters, such as rails, torches, redstone parts,",
        "beds, signs and most plants with special models. Blocks that use those textures keep the",
        "game's look.",
        "",
        "| Folder | Textures in the game |",
        "|---|---|",
    ]
    for d, c in sorted(counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {d} | {c} |")
    return "\n".join(lines) + "\n"


def main():
    index = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    report, counts, nb, ni, total = build(index, out)
    md = coverage_md(index, report, counts, nb, ni, total)
    open(os.path.join(out, "COVERAGE.md"), "w").write(md)
    json.dump({p: r for p, r in report.items()}, open(os.path.join(out, "coverage.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
