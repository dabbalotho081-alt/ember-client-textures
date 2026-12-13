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


# =========================================================== second pass: model-shaped and special blocks
#
# These blocks show only parts of their texture in game. scan_jar.py records which
# rectangles the game's model files use (numbers from the model JSON, no pixels), so a
# drawing here paints its own material and keeps exactly those rectangles visible.

def uvm(info, R):
    """Alpha mask (0 or 255) of the rectangles the block models use, or None."""
    rects = info.get("uv") if info else None
    if not rects:
        return None
    m = np.zeros((R, R))
    k = R / 16.0
    for u0, v0, u1, v1 in rects:
        x0, y0 = int(math.floor(u0 * k)), int(math.floor(v0 * k))
        x1, y1 = int(math.ceil(u1 * k)), int(math.ceil(v1 * k))
        m[max(0, y0):min(R, max(y1, y0 + 1)), max(0, x0):min(R, max(x1, x0 + 1))] = 255.0
    return m


def rows(R, a, b):
    """Boolean mask of rows a..b in 0-16 units."""
    yy = np.arange(R)[:, None] * 16.0 / R + np.zeros((1, R))
    return (yy >= a) & (yy < b)


def cols(R, a, b):
    xx = np.arange(R)[None, :] * 16.0 / R + np.zeros((R, 1))
    return (xx >= a) & (xx < b)


def put(rgb, m, layer):
    out = rgb.copy()
    out[m] = layer[m]
    return out


def wood_of(n):
    for w in sorted(WOODS, key=len, reverse=True):
        if n.startswith(w + "_") or n == w:
            return WOODS[w]
    return WOODS["oak"]


def dye_of(n):
    for d in sorted(DYES, key=len, reverse=True):
        if n.startswith(d + "_"):
            return d, DYES[d]
    return None, None


IRON = (178, 180, 184)
DARK_IRON = (62, 62, 68)
GOLD = (236, 196, 64)
REDSTONE = (200, 20, 14)
COPPER_STAGES = {"": (196, 108, 80), "exposed_": (168, 126, 104), "weathered_": (108, 150, 116),
                 "oxidized_": (80, 168, 140)}


def copper_of(n):
    for p in ("exposed_", "weathered_", "oxidized_"):
        if n.startswith(p):
            return COPPER_STAGES[p]
    return COPPER_STAGES[""]


def glyph(rgb, R, ch, c, x0=4, y0=4, scale=1):
    """Draws a small 3x5 letter (8 units tall on a 16 face) for tech blocks."""
    font = {"S": ["111", "100", "111", "001", "111"], "C": ["111", "100", "100", "100", "111"],
            "L": ["100", "100", "100", "100", "111"], "D": ["110", "101", "101", "101", "110"],
            "T": ["111", "010", "010", "010", "010"], "J": ["001", "001", "001", "101", "111"],
            "X": ["101", "101", "010", "101", "101"], "+": ["000", "010", "111", "010", "000"],
            "?": ["111", "001", "011", "000", "010"], "!": ["010", "010", "010", "000", "010"],
            "O": ["111", "101", "101", "101", "111"], "A": ["010", "101", "111", "101", "101"]}
    pat = font.get(ch, font["?"])
    k = R / 16.0 * scale * 1.6
    out = rgb.copy()
    for j, row in enumerate(pat):
        for i, bit in enumerate(row):
            if bit == "1":
                ya, xa = int((y0 + j * 1.6 * scale) * R / 16), int((x0 + i * 1.6 * scale) * R / 16)
                out[ya:ya + max(1, int(k)), xa:xa + max(1, int(k))] = c
    return out


def arrow_up(rgb, R, c):
    out = rgb.copy()
    for y in range(4, 13):
        w = 4 - min(4, y - 4) if y < 8 else 1
        for x in range(8 - w, 8 + w):
            ys, xs = int(y * R / 16), int(x * R / 16)
            out[ys:ys + max(1, R // 16), xs:xs + max(1, R // 16)] = c
    return out


def tech_face(R, rng, A, base, accent, kind):
    rgb = p_metal(R, rng, base, A * 0.8)
    rgb = border(rgb, R, darken(base, 0.45), max(1, R // 8))
    inner = rows(R, 2, 14) & cols(R, 2, 14)
    rgb = put(rgb, inner, shade(darken(base, 0.18), nz(R, rng) * 0.08 * A))
    if kind == "front":
        rgb = glyph(rgb, R, "+", accent, 5.6, 4)
    elif kind == "back":
        rgb = glyph(rgb, R, "O", accent, 5.6, 4)
    elif kind == "conditional":
        rgb = arrow_up(rgb, R, lighten(accent, 0.2))
    else:
        rgb = arrow_up(rgb, R, accent)
    return rgb


def destroy_stage(R, rng, k):
    """Crack overlay: neutral grey (the game multiplies it in) with darker cracks."""
    rgb = fill(R, (128, 128, 128))
    n = 2 + k * 2
    for i in range(n):
        x, y = rng.random() * R, rng.random() * R
        ang = rng.random() * math.tau
        for _ in range(int(R * (0.25 + 0.06 * k))):
            xi, yi = int(x) % R, int(y) % R
            rgb[yi, xi] = (60, 60, 60)
            ang += (rng.random() - 0.5) * 0.9
            x += math.cos(ang)
            y += math.sin(ang)
    return rgb


def bed_face(n, R, rng, A, info):
    d, wool = dye_of(n)
    wood = WOODS["oak"][0]
    blanket = p_wool(R, rng, wool, A)
    frame = p_planks(R, rng, wood, A * 0.8)
    pillow = p_wool(R, rng, (236, 236, 232), A)
    if n.endswith("_up"):
        rgb = blanket
        if "_head_" in n:
            rgb = put(rgb, rows(R, 1, 7) & cols(R, 2, 14), pillow)
            rgb = put(rgb, rows(R, 0, 1), shade(darken(wool, 0.2), nz(R, rng) * 0.05))
        return bevel(rgb, R, 0.08, 0.12), None
    # sides: blanket over the top part of the band, wooden frame under it, legs below
    rgb = put(frame, rows(R, 0, 10), blanket)
    if "_head_" in n:
        rgb = put(rgb, rows(R, 7, 10) & cols(R, 11, 16), pillow)
    rgb = put(rgb, rows(R, 13, 16), shade(darken(wood, 0.25), nz(R, rng) * 0.08 * A))
    return rgb, uvm(info, R)


def candle(n, R, rng, A, info):
    d, wax = dye_of(n)
    wax = wax or (230, 214, 168)
    rgb = shade(wax, nz(R, rng) * 0.06 * A + 0.0)
    lit = n.endswith("_lit")
    wick = rows(R, 0, 8)
    rgb = put(rgb, wick, fill(R, (255, 214, 120) if lit else (40, 36, 34)))
    rgb = put(rgb, rows(R, 8, 9), fill(R, lighten(wax, 0.25)))
    return rgb, uvm(info, R)


def lantern(n, R, rng, A, info):
    if n.startswith("soul"):
        glow, frame = (130, 230, 236), DARK_IRON
    elif "copper" in n:
        glow, frame = (255, 206, 120), copper_of(n)
    else:
        glow, frame = (255, 206, 110), DARK_IRON
    rgb = p_metal(R, rng, frame, A)
    pane = rows(R, 3, 8) & cols(R, 1, 5) | rows(R, 10, 14) & cols(R, 1, 5)
    rgb = put(rgb, pane, shade(glow, nz(R, rng) * 0.12 * A))
    return rgb, uvm(info, R)


def wood_model(n, R, rng, A, info, dark=0.0):
    planks, bark, heart = wood_of(n)
    rgb = p_planks(R, rng, darken(planks, dark), A)
    return rgb, uvm(info, R)


def shelf(n, R, rng, A, info):
    planks, bark, heart = wood_of(n)
    rgb = p_planks(R, rng, planks, A)
    rgb = put(rgb, rows(R, 8, 16), shade(darken(planks, 0.35), nz(R, rng) * 0.08 * A))
    return rgb, uvm(info, R)


def rail(n, R, rng, A):
    img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = R / 16.0
    tie = (118, 86, 52, 255)
    steel = (150, 150, 156, 255) if not n.startswith(("powered", "golden")) else (226, 190, 70, 255)
    if n == "rail_corner":
        for y in (2, 6, 10, 14):
            d.rectangle([2 * s, y * s, 14 * s - 1, (y + 2) * s - 1], fill=tie)
        for r0 in (3, 12):
            d.arc([(16 - r0) * s, (16 - r0) * s, (16 + r0) * s, (16 + r0) * s], 180, 270, fill=steel, width=max(1, int(s)))
    else:
        for y in (1, 5, 9, 13):
            d.rectangle([1 * s, y * s, 15 * s - 1, (y + 2) * s - 1], fill=tie)
        for x in (2, 13):
            d.rectangle([x * s, 0, (x + 1) * s - 1, R - 1], fill=steel)
        if n.startswith(("powered", "activator", "detector")):
            on = n.endswith("_on")
            red = (255, 40, 30, 255) if on else (120, 20, 16, 255)
            if n.startswith("detector"):
                d.rectangle([5 * s, 5 * s, 11 * s - 1, 11 * s - 1], fill=(120, 116, 112, 255))
                d.rectangle([7 * s, 7 * s, 9 * s - 1, 9 * s - 1], fill=red)
            else:
                d.rectangle([7 * s, 0, 9 * s - 1, R - 1], fill=red)
    a = np.array(img, float)
    rgb = a[..., :3] * (1 + nz(R, rng) * 0.06 * A)[..., None]
    return rgb, a[..., 3]


def torch_like(n, R, rng, A, info):
    stick = (112, 82, 50)
    if n.startswith("soul"):
        head = (120, 220, 236)
    elif n.startswith("redstone_torch"):
        head = (255, 50, 30) if not n.endswith("_off") else (110, 30, 24)
    elif n.startswith("copper_torch"):
        head = (140, 230, 140)
    else:
        head = (255, 210, 90)
    rgb = shade(stick, nz(R, rng) * 0.08 * A)
    rgb = put(rgb, rows(R, 0, 8.5), shade(head, nz(R, rng) * 0.1 * A))
    m = uvm(info, R)
    if m is None:
        m = np.where(cols(R, 7, 9) & rows(R, 6, 16), 255.0, 0.0)
    return rgb, m


def rod(n, R, rng, A, info, c):
    rgb = p_metal(R, rng, c, A)
    if n.endswith("_on"):
        rgb = rgb * 1.25
    return rgb, uvm(info, R)


def bars(n, R, rng, A, c, chain=False):
    a = np.zeros((R, R))
    rgb = p_metal(R, rng, c, A)
    s = R / 16.0
    if chain:
        for y in range(0, 16, 4):
            a[int(y * s):int((y + 3) * s), int(6.5 * s):int(9.5 * s)] = 255
            a[int((y + 1) * s):int((y + 2) * s), int(7.5 * s):int(8.5 * s)] = 0
        return rgb, a
    for x in (1, 5, 9, 13):
        a[:, int(x * s):int((x + 2) * s)] = 255
    a[:int(s), :] = 255
    a[R - int(s):, :] = 255
    return bevel(rgb, R, 0.1, 0.2), a


def fire_anim(n, R, rng, soul):
    frames = 32
    size = 16
    tall = fbm(size, 4, 4, rng)
    out = []
    yy = np.arange(size)[:, None] / size
    lo, hi = ((40, 120, 200), (150, 240, 255)) if soul else ((200, 40, 10), (255, 230, 120))
    for f in range(frames):
        v = np.roll(tall, -(f * size) // frames, axis=0)
        heat = v * 0.9 + yy * 0.6
        alpha = np.where(heat > 0.66, 255, 0)
        rgb = colorize(np.clip((heat - 0.55) * 1.8, 0, 1), lo, hi)
        out.append(rgba(rgb, alpha))
    return {n + ".png": png(strip(out)), n + ".png.mcmeta": anim_meta(1, False)}


def table_face(n, R, rng, A, info, top_c, side_c, mark=None, mark_c=None):
    face = n.rsplit("_", 1)[-1]
    if face in ("top",):
        rgb = p_planks(R, rng, top_c, A)
    elif face == "bottom":
        rgb = p_planks(R, rng, darken(side_c, 0.2), A)
    else:
        rgb = p_planks(R, rng, side_c, A)
        rgb = put(rgb, rows(R, 0, 3), shade(top_c, nz(R, rng) * 0.08 * A))
    rgb = bevel(rgb, R, 0.06, 0.14)
    if mark is not None:
        rgb = put(rgb, mark(R), fill(R, mark_c))
    return rgb, uvm(info, R)


def box(R, a, b, c, d):
    return rows(R, b, d) & cols(R, a, c)


def ring_mask(R, r0, r1, cx=8, cy=8):
    yy, xx = np.mgrid[0:R, 0:R] * 16.0 / R
    d = np.sqrt((xx - cx + 0.5) ** 2 + (yy - cy + 0.5) ** 2)
    return (d >= r0) & (d < r1)


def stone_model(R, rng, A, info, c):
    return p_rough(R, rng, c, A), uvm(info, R)


def egg(R, rng, A, base, spots, crack):
    rgb = shade(base, nz(R, rng) * 0.08 * A)
    m = blobs(R, rng, 8, R / 10)
    rgb[m] = shade(spots, nz(R, rng) * 0.06)[m]
    for _ in range(crack):
        rgb = cracks(rgb, R, rng)
    return rgb


def coral_plant(n, R, rng, A, info):
    dead = n.startswith("dead_")
    core = n.replace("dead_", "").replace("_coral_fan", "").replace("_coral", "")
    col = {"tube": (52, 84, 210), "brain": (206, 90, 160), "bubble": (160, 40, 168),
           "fire": (200, 40, 50), "horn": (220, 200, 64)}.get(core, (200, 120, 120))
    if dead:
        col = CORAL_DEAD
    img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = R / 16.0
    c = tuple(int(v) for v in col) + (255,)
    if n.endswith("_fan"):
        for ang in range(200, 341, 20):
            a = math.radians(ang)
            d.line([8 * s, 15 * s, (8 + 7 * math.cos(a)) * s, (15 + 7 * math.sin(a)) * s], fill=c, width=max(1, int(s)))
    else:
        for x in (4, 8, 12):
            d.line([x * s, 16 * s, x * s, (4 + rng.random() * 4) * s], fill=c, width=max(1, int(1.5 * s)))
            d.line([x * s, 10 * s, (x - 2) * s, 6 * s], fill=c, width=max(1, int(s)))
            d.line([x * s, 9 * s, (x + 2) * s, 5 * s], fill=c, width=max(1, int(s)))
    a = np.array(img, float)
    return a[..., :3] * (1 + nz(R, rng) * 0.08 * A)[..., None], a[..., 3]


def strands(R, rng, A, col, n=4, hang=False, leaves=None, berries=None):
    img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = R / 16.0
    c = tuple(int(v) for v in col) + (255,)
    for i in range(n):
        x = 2 + i * (12.0 / max(1, n - 1)) + (rng.random() - 0.5)
        pts = [(x * s, 0 if hang else R)]
        y = 0
        while y < 16:
            y += 3
            x += (rng.random() - 0.5) * 2
            pts.append((x * s, (y if hang else 16 - y) * s))
        d.line(pts, fill=c, width=max(1, int(s)))
        for (px, py) in pts[1:]:
            if leaves and rng.random() < 0.7:
                d.ellipse([px - 1.5 * s, py - 1 * s, px + 1.5 * s, py + 1 * s], fill=tuple(int(v) for v in leaves) + (255,))
            if berries and rng.random() < 0.4:
                d.ellipse([px - 1 * s, py - 1 * s, px + 1 * s, py + 1 * s], fill=tuple(int(v) for v in berries) + (255,))
    a = np.array(img, float)
    return a[..., :3] * (1 + nz(R, rng) * 0.06 * A)[..., None], a[..., 3]


def spike(n, R, rng, A, info, col):
    img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = R / 16.0
    c = tuple(int(v) for v in col) + (255,)
    part = n.rsplit("_", 1)[-1] if not n.endswith("tip_merge") else "merge"
    down = "_down_" in n
    w = {"base": 6, "frustum": 5, "middle": 4, "tip": 2.5, "merge": 3, "side": 4, "top": 5}.get(part, 4)
    tipped = part in ("tip", "merge")
    pts = [((8 - w) * s, 0), ((8 + w) * s, 0)]
    pts += [(8 * s, R)] if tipped else [((8 + w * 0.8) * s, R), ((8 - w * 0.8) * s, R)]
    d.polygon(pts, fill=c)
    img2 = img.transpose(Image.FLIP_TOP_BOTTOM) if not down else img
    a = np.array(img2, float)
    return a[..., :3] * (1 + nz(R, rng) * 0.1 * A)[..., None], a[..., 3]


def crystal(n, R, rng, A, col, size):
    img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = R / 16.0
    for (x, h, w) in ((8, size, 2.2), (5, size * 0.7, 1.6), (11, size * 0.75, 1.6)):
        c = tuple(int(v) for v in lighten(col, rng.random() * 0.25)) + (255,)
        d.polygon([((x - w) * s, R), ((x + w) * s, R), ((x + w * 0.6) * s, (16 - h + 1.5) * s),
                   (x * s, (16 - h) * s), ((x - w * 0.6) * s, (16 - h + 1.5) * s)], fill=c)
    a = np.array(img, float)
    return a[..., :3], a[..., 3]


def classify2(n, info):
    """Second-pass drawings; returns maker(R, rng, st) -> (rgb, alpha), or None."""
    A = None  # set per call through st

    def mk(f):
        return lambda R, rng, st: f(R, rng, st["A"])

    if n.startswith(("destroy_stage_", "destroy_oit_stage_")):
        k = int(n.rsplit("_", 1)[1])
        return lambda R, rng, st: (destroy_stage(R, rng, k), None)
    for pre, base, acc in (("repeating_command_block", (96, 70, 150), (220, 200, 255)),
                           ("chain_command_block", (70, 130, 110), (200, 255, 230)),
                           ("command_block", (170, 120, 80), (255, 230, 190))):
        if n.startswith(pre + "_"):
            kind = n[len(pre) + 1:]
            return mk(lambda R, rng, A, b=base, a=acc, k=kind: (tech_face(R, rng, A, b, a, k), None))
    tech = {"structure_block": "S", "structure_block_corner": "C", "structure_block_data": "D",
            "structure_block_load": "L", "structure_block_save": "S", "jigsaw_bottom": "J",
            "jigsaw_lock": "J", "jigsaw_side": "J", "jigsaw_top": "J", "test_block_accept": "A",
            "test_block_fail": "X", "test_block_log": "L", "test_block_start": "!", "test_instance_block": "T",
            "debug": "?", "debug2": "?"}
    if n in tech:
        ch = tech[n]
        base = (74, 58, 84) if not n.startswith("test") else (58, 74, 84)
        return mk(lambda R, rng, A: (glyph(border(p_metal(R, rng, base, A * 0.6), R, (36, 28, 42), max(1, R // 8)),
                                           R, ch, (230, 220, 240), 5.6, 4), None))
    if n in ("bed_down", "bed_head_north"):
        return mk(lambda R, rng, A: (p_planks(R, rng, WOODS["oak"][0], A), uvm(info, R)))
    if "_bed_" in n and dye_of(n)[0]:
        return mk(lambda R, rng, A: bed_face(n, R, rng, A, info))
    if (n.endswith("_candle") or n.endswith("_candle_lit") or n in ("candle", "candle_lit")):
        return mk(lambda R, rng, A: candle(n, R, rng, A, info))
    if n.endswith("lantern"):
        return mk(lambda R, rng, A: lantern(n, R, rng, A, info))
    if n.endswith("_hanging_sign") or n.endswith("_sign"):
        return mk(lambda R, rng, A: wood_model(n, R, rng, A, info))
    if n.endswith("_shelf"):
        return mk(lambda R, rng, A: shelf(n, R, rng, A, info))
    if n.endswith("_fence_particle") or n.endswith("_fence_gate_particle") or n in ("bamboo_fence", "bamboo_fence_gate"):
        return mk(lambda R, rng, A: (p_planks(R, rng, WOODS["bamboo"][0], A), uvm(info, R)))
    if n in ("rail", "rail_corner") or n.startswith(("powered_rail", "activator_rail", "detector_rail")):
        return mk(lambda R, rng, A: rail(n, R, rng, A))
    if n in ("torch", "soul_torch", "copper_torch", "redstone_torch", "redstone_torch_off"):
        return mk(lambda R, rng, A: torch_like(n, R, rng, A, info))
    if n == "lever":
        return mk(lambda R, rng, A: (shade((112, 82, 50), nz(R, rng) * 0.08 * A), uvm(info, R)))
    if n == "end_rod":
        return mk(lambda R, rng, A: (put(fill(R, (246, 240, 230)), cols(R, 0, 2) | rows(R, 0, 2) & cols(R, 2, 6),
                                         fill(R, (200, 180, 170))), uvm(info, R)))
    if n.endswith("lightning_rod") or n.endswith("lightning_rod_on"):
        return mk(lambda R, rng, A: rod(n, R, rng, A, info, copper_of(n)))
    if n.endswith("_bars"):
        c = IRON if n.startswith("iron") else copper_of(n)
        return mk(lambda R, rng, A: bars(n, R, rng, A, c))
    if n.endswith("_chain"):
        c = DARK_IRON if n.startswith("iron") else copper_of(n)
        return mk(lambda R, rng, A: bars(n, R, rng, A, c, chain=True))
    if n in ("fire_0", "fire_1", "soul_fire_0", "soul_fire_1", "campfire_fire", "soul_campfire_fire"):
        return ("anim", n.startswith("soul"))
    if n in ("campfire_log", "campfire_log_lit", "soul_campfire_log_lit"):
        def f(R, rng, A):
            planks, bark, heart = WOODS["oak"]
            rgb = p_bark(R, rng, bark, darken(bark, 0.35), A)
            if n.endswith("_lit"):
                glow = (255, 140, 40) if not n.startswith("soul") else (90, 220, 236)
                m = blobs(R, rng, 6, R / 9)
                rgb[m] = shade(glow, nz(R, rng) * 0.15)[m]
            return rgb, uvm(info, R)
        return mk(f)
    tables = {
        "cartography_table": ((190, 170, 140), (112, 82, 50)), "fletching_table": ((214, 200, 150), (164, 132, 80)),
        "smithing_table": ((58, 58, 66), (90, 64, 44)), "loom": ((200, 184, 150), (150, 112, 70)),
        "lectern": ((164, 132, 80), (112, 82, 50)), "enchanting_table": ((140, 30, 40), (40, 30, 50)),
    }
    for t, (top_c, side_c) in tables.items():
        if n.startswith(t + "_"):
            mark = None
            if t == "cartography_table":
                mark = lambda R: box(R, 4, 4, 12, 12) & ~box(R, 5, 5, 11, 11)
            if t == "enchanting_table":
                mark = lambda R: box(R, 3, 3, 13, 5)
            return mk(lambda R, rng, A, a=top_c, b=side_c, m=mark: table_face(n, R, rng, A, info, a, b, m, (40, 160, 160)))
    if n.startswith(("bee_nest_", "beehive_")):
        def f(R, rng, A):
            nest = n.startswith("bee_nest")
            c = (210, 170, 70) if nest else (190, 150, 90)
            rgb = p_planks(R, rng, c, A) if not nest else p_grain(R, rng, c, A * 1.3)
            if "front" in n:
                rgb = put(rgb, box(R, 6, 9, 10, 12), fill(R, (40, 30, 20)))
                if n.endswith("_honey"):
                    rgb = put(rgb, rows(R, 12, 15) & cols(R, 4, 12), fill(R, (250, 180, 40)))
            return bevel(rgb, R, 0.06, 0.14), None
        return mk(f)
    if n.startswith("composter_"):
        def f(R, rng, A):
            planks = WOODS["oak"][0]
            if n in ("composter_compost", "composter_ready"):
                c = (90, 120, 40) if n == "composter_compost" else (230, 220, 200)
                return p_grain(R, rng, c, A * 1.3), None
            return p_planks(R, rng, planks, A), uvm(info, R)
        return mk(f)
    if n in ("cauldron_top", "cauldron_bottom", "hopper_top"):
        return mk(lambda R, rng, A: (bevel(p_metal(R, rng, (70, 70, 76), A), R, 0.1, 0.2), uvm(info, R)))
    if n.startswith("brewing_stand"):
        return mk(lambda R, rng, A: (p_rough(R, rng, (110, 106, 102), A) if n.endswith("base")
                                     else shade((200, 160, 60), nz(R, rng) * 0.1 * A), uvm(info, R)))
    if n.startswith("crafter_"):
        def f(R, rng, A):
            rgb = p_metal(R, rng, (94, 94, 100), A)
            rgb = border(rgb, R, (60, 60, 66), max(1, R // 8))
            face = n.split("_")[1]
            busy = n.endswith(("_crafting", "_triggered"))
            if face == "north":
                rgb = put(rgb, box(R, 4, 4, 12, 12), fill(R, (40, 40, 44)))
                rgb = put(rgb, box(R, 6, 6, 10, 10), fill(R, (240, 120, 40) if busy else (120, 70, 40)))
            elif face in ("east", "west", "south"):
                rgb = put(rgb, box(R, 5, 6, 11, 10), fill(R, (200, 60, 40) if busy else (90, 50, 40)))
            elif face == "top":
                rgb = put(rgb, box(R, 3, 3, 13, 13), p_planks(R, rng, WOODS["oak"][0], A))
            return rgb, None
        return mk(f)
    if n.startswith("daylight_detector"):
        def f(R, rng, A):
            if n.endswith("side"):
                return p_planks(R, rng, WOODS["oak"][0], A), uvm(info, R)
            inv = "inverted" in n
            rgb = p_glass(R, rng, (60, 90, 140) if inv else (230, 220, 160), 255, 255)[0]
            rgb = border(rgb, R, (110, 84, 52), max(1, R // 8))
            return rgb, None
        return mk(f)
    if n.startswith("respawn_anchor"):
        def f(R, rng, A):
            rgb = p_rough(R, rng, (30, 20, 44), A * 1.2)
            m = blobs(R, rng, 5, R / 12)
            rgb[m] = shade((120, 30, 210), nz(R, rng) * 0.1)[m]
            if "side" in n:
                k = int(n[-1])
                rgb = put(rgb, rows(R, 0, 4) & cols(R, 2, 2 + 3 * k), fill(R, (255, 150, 40)))
            if n == "respawn_anchor_top":
                rgb = put(rgb, box(R, 3, 3, 13, 13), shade((140, 40, 230), nz(R, rng) * 0.2))
            return rgb, None
        return mk(f)
    if n.startswith("end_portal_frame"):
        def f(R, rng, A):
            base = (210, 214, 160)
            if n.endswith("eye"):
                rgb = shade((40, 110, 90), nz(R, rng) * 0.2)
                rgb = put(rgb, box(R, 6, 6, 10, 10), fill(R, (10, 20, 20)))
                return rgb, uvm(info, R)
            rgb = p_rough(R, rng, base, A)
            if n.endswith("top"):
                rgb = put(rgb, box(R, 4, 4, 12, 12), shade((40, 90, 80), nz(R, rng) * 0.1))
            else:
                rgb = put(rgb, rows(R, 0, 3), shade((40, 90, 80), nz(R, rng) * 0.1))
            return rgb, uvm(info, R)
        return mk(f)
    if n in ("spawner", "trial_spawner_bottom") or n.startswith("trial_spawner"):
        def f(R, rng, A):
            ominous = "ominous" in n
            c = (40, 44, 52) if not ominous else (40, 50, 70)
            rgb = p_metal(R, rng, c, A)
            a = np.zeros((R, R))
            s = R / 16.0
            for x in (0, 5, 10, 14):
                a[:, int(x * s):int((x + 2) * s)] = 255
            for y in (0, 5, 10, 14):
                a[int(y * s):int((y + 2) * s), :] = 255
            if n.startswith("trial_spawner") and ("active" in n or "ejecting" in n):
                glow = (255, 160, 40) if not ominous else (80, 200, 255)
                rgb = put(rgb, box(R, 6, 6, 10, 10), fill(R, glow))
                a[int(6 * s):int(10 * s), int(6 * s):int(10 * s)] = 255
            if n.endswith("bottom"):
                a[:] = 255
            return rgb, a
        return mk(f)
    if n.startswith("vault_"):
        def f(R, rng, A):
            ominous = "ominous" in n
            c = (60, 64, 72) if not ominous else (50, 60, 80)
            rgb = border(p_metal(R, rng, c, A), R, darken(c, 0.4), max(1, R // 8))
            if "front" in n:
                on = n.split("_")[2] in ("on", "ejecting")
                glow = ((255, 170, 60) if not ominous else (90, 200, 255)) if on else (40, 40, 46)
                rgb = put(rgb, box(R, 4, 4, 12, 12), fill(R, glow))
                rgb = put(rgb, box(R, 6, 6, 10, 10), fill(R, darken(glow, 0.4)))
            return rgb, uvm(info, R)
        return mk(f)
    if n.startswith("creaking_heart"):
        def f(R, rng, A):
            rgb = p_bark(R, rng, (90, 82, 80), (50, 46, 44), A)
            if "awake" in n:
                rgb = put(rgb, box(R, 6, 4, 10, 12), shade((255, 140, 30), nz(R, rng) * 0.2))
            elif "dormant" in n:
                rgb = put(rgb, box(R, 6, 4, 10, 12), shade((120, 90, 60), nz(R, rng) * 0.2))
            return rgb, None
        return mk(f)
    if n.startswith("sniffer_egg"):
        k = 0 if "not_cracked" in n else (1 if "slightly" in n else 3)
        return mk(lambda R, rng, A: (egg(R, rng, A, (156, 60, 50), (80, 140, 110), k), uvm(info, R)))
    if n.startswith("turtle_egg"):
        k = 0 if n == "turtle_egg" else (1 if "slightly" in n else 3)
        return mk(lambda R, rng, A: (egg(R, rng, A, (232, 228, 200), (120, 170, 90), k), uvm(info, R)))
    if n.startswith("dried_ghast_hydration_"):
        k = int(n.split("_")[3])
        c = mix((150, 140, 136), (236, 236, 240), k / 3)
        return mk(lambda R, rng, A: (p_grain(R, rng, c, A * 1.2), uvm(info, R)))
    if n == "heavy_core":
        return mk(lambda R, rng, A: (bevel(p_metal(R, rng, (70, 74, 84), A), R, 0.12, 0.25), uvm(info, R)))
    if n.startswith("chiseled_bookshelf"):
        def f(R, rng, A):
            planks = WOODS["oak"][0]
            rgb = p_planks(R, rng, planks, A)
            if n.endswith(("empty", "occupied")):
                for (x, y) in ((1, 1), (6, 1), (11, 1), (1, 9), (6, 9), (11, 9)):
                    rgb = put(rgb, box(R, x, y, x + 4, y + 6), fill(R, (50, 36, 24)))
                    if n.endswith("occupied"):
                        for i, c in enumerate(((150, 40, 40), (40, 80, 150), (60, 120, 50), (180, 140, 60))):
                            rgb = put(rgb, box(R, x + i, y, x + i + 1, y + 6), fill(R, c))
            return bevel(rgb, R, 0.05, 0.15), None
        return mk(f)
    if n.startswith("cake_"):
        def f(R, rng, A):
            sponge = (220, 180, 120)
            icing = (246, 242, 236)
            if n in ("cake_top",):
                rgb = shade(icing, nz(R, rng) * 0.04)
                m = blobs(R, rng, 5, R / 16)
                rgb[m] = (200, 30, 40)
                return rgb, uvm(info, R)
            if n == "cake_bottom":
                return p_grain(R, rng, sponge, A), uvm(info, R)
            rgb = p_grain(R, rng, sponge, A)
            rgb = put(rgb, rows(R, 0, 11), shade(icing, nz(R, rng) * 0.04))
            if n == "cake_inner":
                rgb = put(rgb, rows(R, 11, 12), fill(R, (200, 40, 50)))
            return rgb, uvm(info, R)
        return mk(f)
    if n.startswith("cactus_"):
        def f(R, rng, A):
            c = (70, 130, 50)
            if n == "cactus_flower":
                return plant(R, rng, "flower", (240, 130, 170), ((250, 220, 120), "puff"))
            rgb = p_grain(R, rng, c, A)
            for x in (2, 6, 10, 14):
                rgb = put(rgb, cols(R, x, x + 0.5), fill(R, darken(c, 0.3)))
            if n == "cactus_side":
                m = blobs(R, rng, 10, R / 32)
                rgb[m] = (230, 230, 190)
            return rgb, uvm(info, R)
        return mk(f)
    if n.startswith("bell_"):
        return mk(lambda R, rng, A: (bevel(p_metal(R, rng, GOLD, A), R, 0.12, 0.2), uvm(info, R)))
    if n in ("anvil_top", "chipped_anvil_top", "damaged_anvil_top"):
        def f(R, rng, A):
            rgb = p_metal(R, rng, (66, 66, 70), A)
            k = {"anvil_top": 0, "chipped_anvil_top": 2, "damaged_anvil_top": 5}[n]
            for _ in range(k):
                rgb = cracks(rgb, R, rng)
            return bevel(rgb, R, 0.1, 0.2), uvm(info, R)
        return mk(f)
    if n.startswith(("stonecutter_", "grindstone_")):
        def f(R, rng, A):
            if n == "stonecutter_saw":
                rgb = p_metal(R, rng, (190, 190, 196), A)
                return rgb, uvm(info, R)
            if n.startswith("grindstone_") and n != "grindstone_pivot":
                return p_rough(R, rng, (150, 148, 144), A * 1.2), uvm(info, R)
            if n == "grindstone_pivot":
                return p_planks(R, rng, WOODS["dark_oak"][0], A), uvm(info, R)
            rgb = p_rough(R, rng, (124, 124, 126), A)
            if n.endswith("top"):
                rgb = put(rgb, box(R, 1, 7, 15, 9), fill(R, (60, 60, 64)))
            return rgb, uvm(info, R)
        return mk(f)
    if n.startswith("scaffolding_"):
        def f(R, rng, A):
            rgb = p_grain(R, rng, (210, 182, 100), A)
            a = np.zeros((R, R))
            s = R / 16.0
            a[:int(2 * s), :] = 255; a[R - int(2 * s):, :] = 255
            a[:, :int(2 * s)] = 255; a[:, R - int(2 * s):] = 255
            if n != "scaffolding_top":
                for i in range(R):
                    j = int(i)
                    a[i, max(0, j - int(s)):j + int(s)] = 255
            else:
                a[:] = 255
            return rgb, a
        return mk(f)
    if n == "flower_pot":
        return mk(lambda R, rng, A: (p_grain(R, rng, (150, 80, 56), A), uvm(info, R)))
    if n in ("item_frame", "glow_item_frame"):
        def f(R, rng, A):
            rgb = p_grain(R, rng, (140, 110, 80) if n == "item_frame" else (120, 200, 190), A)
            rgb = border(rgb, R, (100, 74, 46) if n == "item_frame" else (60, 150, 140), max(1, R // 8))
            return rgb, None
        return mk(f)
    if n == "beacon":
        return mk(lambda R, rng, A: (put(fill(R, (120, 230, 230)), box(R, 4, 4, 12, 12), fill(R, (230, 255, 255))), None))
    if n == "conduit":
        return mk(lambda R, rng, A: (p_planks(R, rng, (156, 130, 90), A), uvm(info, R)))
    if n == "ladder":
        def f(R, rng, A):
            planks = WOODS["oak"][0]
            rgb = p_planks(R, rng, planks, A)
            a = np.where(cols(R, 2, 4) | cols(R, 12, 14) | rows(R, 1, 2.5) | rows(R, 5, 6.5)
                         | rows(R, 9, 10.5) | rows(R, 13, 14.5), 255.0, 0.0)
            a = np.where(cols(R, 2, 14) | (a > 0), a, 0)
            return rgb, a
        return mk(f)
    if n in ("tripwire", "tripwire_hook"):
        def f(R, rng, A):
            if n == "tripwire":
                rgb = fill(R, (200, 200, 200))
                return rgb, np.where(rows(R, 7, 9), 255.0, 0.0)
            return p_planks(R, rng, WOODS["oak"][0], A), uvm(info, R)
        return mk(f)
    if n in ("repeater", "repeater_on", "comparator", "comparator_on"):
        def f(R, rng, A):
            rgb = p_smooth(R, rng, (160, 158, 154), A)
            on = n.endswith("_on")
            red = (255, 50, 30) if on else (110, 30, 24)
            rgb = put(rgb, cols(R, 7, 9) & rows(R, 2, 14), fill(R, red))
            if n.startswith("comparator"):
                for (x, y) in ((4, 3), (10, 3), (7, 11)):
                    rgb = put(rgb, box(R, x, y, x + 2, y + 2), fill(R, red))
            else:
                for (x, y) in ((7, 3), (7, 10)):
                    rgb = put(rgb, box(R, x, y, x + 2, y + 2), fill(R, red))
            return rgb, None
        return mk(f)
    if n.startswith("redstone_dust"):
        def f(R, rng, A):
            rgb = fill(R, (236, 236, 236))  # the game tints dust by power level
            if n == "redstone_dust_dot":
                a = np.where(ring_mask(R, 0, 3.2), 255.0, 0.0)
            elif n == "redstone_dust_overlay":
                return rgb, np.zeros((R, R))
            elif n == "redstone_dust_line0":
                a = np.where(cols(R, 6.5, 9.5), 255.0, 0.0)
            else:
                a = np.where(rows(R, 6.5, 9.5), 255.0, 0.0)
            a *= (rng.random((R, R)) > 0.15)
            return rgb, a
        return mk(f)
    if n in ("iron_door_top", "iron_trapdoor"):
        def f(R, rng, A):
            rgb = bevel(p_metal(R, rng, IRON, A), R, 0.1, 0.2)
            a = np.full((R, R), 255.0)
            for (x, y) in ((4, 3), (9, 3)) if n == "iron_door_top" else ((3, 3), (9, 3), (3, 9), (9, 9)):
                a[box(R, x, y, x + 4 if n == "iron_door_top" else x + 4, y + 4)] = 0
            return rgb, a
        return mk(f)
    if n == "dirt_path_side":
        def f(R, rng, A):
            rgb = p_grain(R, rng, (134, 96, 66), A)
            rgb = put(rgb, rows(R, 0, 3), shade((150, 122, 66), nz(R, rng) * 0.1 * A))
            return rgb, None
        return mk(f)
    if n == "water_overlay":
        return mk(lambda R, rng, A: (shade((170, 170, 176), nz(R, rng) * 0.08), np.full((R, R), 140.0)))
    if n.endswith("_coral") or n.endswith("_coral_fan"):
        return mk(lambda R, rng, A: coral_plant(n, R, rng, A, info))
    if n.startswith(("pointed_dripstone_", "sulfur_spike_", "icicle_")):
        col = (134, 108, 92) if n.startswith("pointed") else ((214, 200, 70) if n.startswith("sulfur") else (190, 220, 246))
        return mk(lambda R, rng, A: spike(n, R, rng, A, info, col))
    if n.endswith(("amethyst_cluster", "amethyst_bud")):
        size = {"small": 5, "medium": 8, "large": 11}.get(n.split("_")[0], 14)
        return mk(lambda R, rng, A: crystal(n, R, rng, A, (180, 120, 230), size))
    if n == "ice_crystal":
        return mk(lambda R, rng, A: crystal(n, R, rng, A, (200, 230, 255), 12))
    vines = {
        "vine": ((150, 150, 150), (150, 150, 150), None, False, True),
        "twisting_vines": ((30, 160, 150), None, None, False, False),
        "twisting_vines_plant": ((30, 160, 150), None, None, False, False),
        "weeping_vines": ((160, 30, 40), None, None, True, False),
        "weeping_vines_plant": ((160, 30, 40), None, None, True, False),
        "cave_vines": ((70, 110, 40), (90, 140, 50), (120, 90, 40), True, False),
        "cave_vines_lit": ((70, 110, 40), (90, 140, 50), (255, 190, 60), True, False),
        "cave_vines_plant": ((70, 110, 40), (90, 140, 50), None, True, False),
        "cave_vines_plant_lit": ((70, 110, 40), (90, 140, 50), (255, 190, 60), True, False),
        "kelp": ((60, 120, 40), (70, 140, 50), None, False, False),
        "kelp_plant": ((60, 120, 40), (70, 140, 50), None, False, False),
        "hanging_roots": ((160, 120, 90), None, None, True, False),
        "pale_hanging_moss": ((160, 166, 150), (176, 180, 166), None, True, False),
        "pale_hanging_moss_tip": ((160, 166, 150), (176, 180, 166), None, True, False),
        "seagrass": ((60, 140, 50), None, None, False, False),
        "tall_seagrass_bottom": ((60, 140, 50), None, None, False, False),
        "tall_seagrass_top": ((60, 140, 50), None, None, False, False),
        "glow_lichen": ((120, 160, 140), (150, 200, 180), None, False, False),
        "sculk_vein": ((20, 60, 70), (40, 140, 160), None, False, False),
        "mangrove_roots_side": ((96, 70, 46), None, None, True, False),
        "mangrove_roots_top": ((96, 70, 46), None, None, True, False),
        "pale_moss_carpet_side_small": ((150, 156, 140), None, None, False, False),
        "pale_moss_carpet_side_tall": ((150, 156, 140), None, None, False, False),
        "twisting": None,
    }
    if n in vines and vines[n]:
        col, leaf, berry, hang, tint = vines[n]
        f = lambda R, rng, st: strands(R, rng, st["A"], col, 5, hang, leaf, berry)
        f.tint = tint
        return f
    if n in ("cobweb",):
        def f(R, rng, A):
            img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            s = R / 16.0
            c = (236, 236, 240, 255)
            for ang in range(0, 360, 45):
                a = math.radians(ang)
                d.line([8 * s, 8 * s, (8 + 9 * math.cos(a)) * s, (8 + 9 * math.sin(a)) * s], fill=c)
            for r in (2.5, 5, 7.5):
                d.ellipse([(8 - r) * s, (8 - r) * s, (8 + r) * s, (8 + r) * s], outline=c)
            a = np.array(img, float)
            return a[..., :3], a[..., 3]
        return mk(f)
    small_plants = {
        "sweet_berry_bush_stage0": ("grass", (50, 96, 40)), "sweet_berry_bush_stage1": ("grass", (50, 96, 40)),
        "red_shrub": ("dead", (140, 40, 30)), "firefly_bush": ("grass", (80, 110, 40)),
        "azalea_plant": ("dead", (110, 90, 50)), "mangrove_propagule": ("sapling", (100, 150, 60)),
        "mangrove_propagule_hanging": ("sapling", (100, 150, 60)), "torchflower": ("flower", (240, 130, 30)),
        "pink_petals_stem": ("grass", GREEN), "wildflowers_stem": ("grass", GREEN),
        "bamboo_stage0": ("cane", None), "bamboo_singleleaf": ("grass", (100, 150, 40)),
        "bamboo_small_leaves": ("grass", (100, 150, 40)), "bamboo_large_leaves": ("grass", (100, 150, 40)),
        "pitcher_crop_bottom": ("grass", GREEN), "pitcher_crop_side": ("grass", GREEN),
        "spore_blossom_base": ("grass", (70, 120, 40)), "big_dripleaf_stem": ("cane", None),
        "small_dripleaf_stem_bottom": ("cane", None), "small_dripleaf_stem_top": ("cane", None),
        "melon_stem": ("grass", GREEN), "pumpkin_stem": ("grass", GREEN),
        "attached_melon_stem": ("grass", GREEN), "attached_pumpkin_stem": ("grass", GREEN),
        "shelf_mushroom_stage0": ("mushroom", (150, 110, 80)), "shelf_mushroom_stage1": ("mushroom", (150, 110, 80)),
        "shelf_mushroom_particle": ("mushroom", (150, 110, 80)),
    }
    if n in small_plants:
        kind, col = small_plants[n]
        if kind == "flower":
            return lambda R, rng, st: plant(R, rng, "flower", col, ((250, 220, 120), "star"))
        return lambda R, rng, st: plant(R, rng, kind, col)
    berries = {"sweet_berry_bush_stage2": (180, 30, 40), "sweet_berry_bush_stage3": (200, 20, 40)}
    if n in berries:
        return lambda R, rng, st: plant(R, rng, "flower", berries[n], ((120, 20, 30), "small"))
    if n.startswith(("pitcher_crop_", "torchflower_crop_stage")):
        k = int(n[-1]) if n[-1].isdigit() else 0
        return lambda R, rng, st: plant(R, rng, "crop", (90, 140, 220), "head", k, 5)
    leafy = {"big_dripleaf_top": (90, 150, 50), "big_dripleaf_tip": (90, 150, 50), "big_dripleaf_side": (90, 150, 50),
             "small_dripleaf_top": (90, 150, 50), "small_dripleaf_side": (90, 150, 50),
             "azalea_top": (100, 140, 50), "azalea_side": (100, 140, 50), "flowering_azalea_top": (100, 140, 50),
             "flowering_azalea_side": (100, 140, 50), "potted_azalea_bush_top": (100, 140, 50),
             "potted_azalea_bush_side": (100, 140, 50), "potted_flowering_azalea_bush_top": (100, 140, 50),
             "potted_flowering_azalea_bush_side": (100, 140, 50), "spore_blossom": (220, 110, 170),
             "leaf_litter": (150, 110, 50), "pink_petals": (240, 170, 200), "wildflowers": (240, 220, 90),
             "lily_pad_flower": (240, 170, 200), "frogspawn": (60, 60, 60), "sea_pickle": (110, 130, 40),
             "resin_clump": (230, 120, 40), "cave_vines_flower": (255, 190, 60), "sunflower_top": (90, 140, 50),
             "sunflower_front": (250, 200, 40), "sunflower_back": (90, 140, 50), "cocoa_stage0": (120, 140, 60),
             "cocoa_stage1": (170, 120, 60), "cocoa_stage2": (130, 70, 30), "bamboo_stalk": (120, 150, 50),
             "potted_azalea_bush_plant": (110, 90, 50), "potted_flowering_azalea_bush_plant": (110, 90, 50),
             "crimson_roots_pot": (170, 30, 40), "warped_roots_pot": (30, 160, 150),
             "open_eyeblossom_emissive": (250, 150, 40), "firefly_bush_emissive": (250, 240, 120),
             "creaking_heart_top": (90, 82, 80), "straw_bed": (210, 186, 100), "straw_bed_particle": (210, 186, 100)}
    if n in leafy:
        c = leafy[n]

        def f(R, rng, A):
            if n.endswith("_emissive"):
                a = np.where(blobs(R, rng, 4, R / 14), 255.0, 0.0)
                return fill(R, c), a
            if n.startswith("flowering_azalea") or n.startswith("potted_flowering"):
                rgb = np.asarray(p_leaves(R, rng, c, A)[0], float).copy()
                m = blobs(R, rng, 6, R / 14)
                rgb[m] = (220, 120, 200)
                return rgb, uvm(info, R)
            if n in ("pink_petals", "wildflowers", "leaf_litter"):
                a = np.where(blobs(R, rng, 12, R / 10), 255.0, 0.0)
                return shade(c, nz(R, rng) * 0.12 * A), a
            if n == "sunflower_front":
                rgb = fill(R, c)
                rgb = put(rgb, ring_mask(R, 0, 4), fill(R, (90, 60, 30)))
                return rgb, np.where(ring_mask(R, 0, 7.5), 255.0, 0.0)
            if n in ("frogspawn",):
                rgb = fill(R, (30, 30, 30))
                return rgb, np.where(blobs(R, rng, 14, R / 24), 255.0, 0.0)
            if n == "straw_bed" or n == "straw_bed_particle":
                return p_grain(R, rng, c, A * 1.4), uvm(info, R)
            rgb = p_leaves(R, rng, c, A)[0] if "azalea" in n else p_grain(R, rng, c, A)
            return rgb, uvm(info, R)
        return mk(f)
    if n.startswith(("sculk_sensor", "calibrated_sculk_sensor", "sculk_shrieker", "sculk_catalyst")):
        def f(R, rng, A):
            base = (14, 34, 44)
            rgb = p_rough(R, rng, base, A * 1.3)
            m = blobs(R, rng, 6, R / 12)
            rgb[m] = shade((40, 160, 180), nz(R, rng) * 0.15)[m]
            if "bloom" in n or "active" in n or "can_summon" in n:
                rgb = rgb * 1.3
            if "catalyst" in n and n.endswith(("side", "bottom", "side_bloom")):
                rgb = put(rgb, rows(R, 8, 16), p_rough(R, rng, (220, 220, 210), A))
            if "amethyst" in n:
                rgb = put(rgb, fill(R, 0)[..., 0] > -1, shade((180, 120, 230), nz(R, rng) * 0.1))
            return rgb, uvm(info, R)
        return mk(f)
    return None


# =========================================================== second pass: the rest of the items
#
# Every item here is a small drawing made of Ember's own shapes and colours, picked by
# the item's name. Layers the game tints (potion liquid, leather, tipped arrow heads,
# firework stars) are drawn in light grey so the game's colour shows through.

def rgba_t(c, a=255):
    return tuple(int(max(0, min(255, v))) for v in c[:3]) + (a,)


class Pen:
    """Tiny drawing helper on a square canvas in 16-unit coordinates."""

    def __init__(self, size=16):
        self.size = size
        self.s = size / 16.0
        self.img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)

    def P(self, pts):
        return [(x * self.s, y * self.s) for x, y in pts]

    def poly(self, pts, c):
        self.d.polygon(self.P(pts), fill=rgba_t(c))

    def rect(self, x0, y0, x1, y1, c):
        s = self.s
        self.d.rectangle([x0 * s, y0 * s, max(x0 * s, x1 * s - 1), max(y0 * s, y1 * s - 1)], fill=rgba_t(c))

    def ell(self, x0, y0, x1, y1, c):
        s = self.s
        self.d.ellipse([x0 * s, y0 * s, max(x0 * s, x1 * s - 1), max(y0 * s, y1 * s - 1)], fill=rgba_t(c))

    def line(self, pts, c, w=1):
        self.d.line(self.P(pts), fill=rgba_t(c), width=max(1, int(round(w * self.s))))

    def dot(self, x, y, c):
        self.rect(x, y, x + 1, y + 1, c)

    def done(self, outline=True):
        if outline and self.size == 16:
            return outlined(self.img)
        return self.img


MOB_EGG = {  # base, spots (Ember's own picks)
    "allay": ((70, 200, 240), (40, 150, 200)), "armadillo": ((170, 110, 100), (120, 70, 70)),
    "axolotl": ((240, 160, 200), (170, 70, 110)), "bat": ((80, 60, 40), (30, 26, 20)),
    "bee": ((240, 200, 60), (60, 40, 20)), "blaze": ((240, 170, 20), (255, 240, 120)),
    "bogged": ((110, 120, 80), (70, 90, 50)), "breeze": ((180, 190, 240), (120, 100, 200)),
    "camel": ((220, 170, 90), (160, 110, 50)), "camel_husk": ((200, 170, 120), (130, 100, 70)),
    "cat": ((230, 200, 140), (140, 90, 50)), "cave_spider": ((20, 60, 70), (160, 20, 20)),
    "chicken": ((230, 230, 230), (200, 30, 30)), "cod": ((190, 160, 110), (220, 200, 160)),
    "copper_golem": ((200, 110, 70), (80, 170, 140)), "cow": ((70, 50, 36), (200, 200, 200)),
    "creaking": ((90, 82, 80), (250, 140, 40)), "creeper": ((60, 170, 50), (20, 30, 20)),
    "dolphin": ((60, 80, 110), (240, 240, 240)), "donkey": ((110, 96, 84), (80, 70, 60)),
    "drowned": ((70, 160, 160), (110, 130, 60)), "elder_guardian": ((210, 210, 190), (120, 110, 150)),
    "ender_dragon": ((30, 30, 34), (200, 90, 220)), "enderman": ((26, 26, 26), (10, 10, 10)),
    "endermite": ((26, 26, 26), (110, 110, 110)), "evoker": ((150, 150, 150), (40, 40, 40)),
    "fox": ((220, 120, 40), (230, 230, 220)), "frog": ((210, 120, 70), (240, 200, 150)),
    "frostbite": ((200, 230, 250), (90, 140, 200)), "ghast": ((240, 240, 240), (190, 190, 190)),
    "glow_squid": ((20, 90, 100), (90, 230, 200)), "goat": ((220, 210, 190), (100, 90, 80)),
    "guardian": ((90, 140, 120), (240, 130, 40)), "happy_ghast": ((240, 240, 240), (240, 150, 180)),
    "hoglin": ((200, 120, 100), (90, 70, 60)), "horse": ((190, 140, 90), (240, 230, 200)),
    "husk": ((120, 110, 80), (220, 190, 130)), "iron_golem": ((210, 200, 190), (110, 150, 80)),
    "llama": ((200, 170, 120), (130, 100, 70)), "magma_cube": ((60, 20, 10), (250, 200, 30)),
    "mooshroom": ((160, 20, 20), (200, 200, 200)), "mule": ((50, 30, 20), (90, 60, 40)),
    "nautilus": ((230, 210, 180), (190, 120, 90)), "ocelot": ((240, 220, 130), (90, 70, 40)),
    "panda": ((240, 240, 240), (30, 30, 30)), "parched": ((210, 190, 150), (140, 110, 80)),
    "parrot": ((20, 180, 30), (240, 20, 10)), "phantom": ((60, 80, 150), (130, 240, 40)),
    "pig": ((240, 160, 160), (220, 120, 130)), "piglin": ((200, 140, 120), (240, 220, 140)),
    "piglin_brute": ((80, 60, 40), (240, 220, 140)), "pillager": ((80, 90, 80), (150, 150, 150)),
    "polar_bear": ((240, 240, 236), (150, 150, 140)), "pufferfish": ((240, 190, 40), (60, 170, 220)),
    "rabbit": ((150, 110, 80), (90, 60, 40)), "ravager": ((120, 116, 110), (80, 70, 60)),
    "salmon": ((160, 30, 30), (20, 100, 70)), "sheep": ((230, 230, 230), (240, 180, 180)),
    "shulker": ((150, 100, 150), (80, 60, 90)), "silverfish": ((110, 110, 110), (60, 60, 60)),
    "skeleton": ((190, 190, 190), (80, 80, 80)), "skeleton_horse": ((100, 100, 80), (220, 220, 210)),
    "slime": ((90, 190, 80), (120, 220, 110)), "sniffer": ((140, 40, 30), (40, 150, 120)),
    "snow_golem": ((220, 240, 250), (240, 140, 30)), "spider": ((50, 44, 40), (160, 20, 20)),
    "squid": ((30, 70, 100), (100, 120, 150)), "stray": ((100, 120, 120), (220, 240, 240)),
    "strider": ((150, 50, 50), (140, 140, 140)), "sulfur_cube": ((220, 210, 70), (150, 140, 40)),
    "tadpole": ((110, 80, 60), (30, 20, 20)), "trader_llama": ((230, 170, 60), (60, 80, 160)),
    "tropical_fish": ((240, 100, 30), (250, 240, 220)), "turtle": ((230, 230, 220), (40, 160, 160)),
    "vex": ((120, 140, 160), (230, 230, 240)), "villager": ((90, 60, 50), (190, 130, 110)),
    "vindicator": ((150, 150, 150), (30, 90, 90)), "wandering_trader": ((50, 90, 160), (230, 190, 100)),
    "warden": ((14, 60, 70), (40, 200, 220)), "witch": ((50, 20, 20), (80, 160, 50)),
    "wither": ((20, 20, 20), (70, 70, 70)), "wither_skeleton": ((30, 30, 30), (80, 80, 80)),
    "wolf": ((220, 210, 200), (200, 170, 130)), "zoglin": ((200, 120, 100), (230, 230, 230)),
    "zombie": ((0, 170, 170), (120, 160, 90)), "zombie_horse": ((50, 100, 50), (150, 200, 140)),
    "zombie_nautilus": ((90, 150, 120), (200, 190, 150)), "zombie_villager": ((90, 60, 50), (120, 160, 90)),
    "zombified_piglin": ((230, 150, 140), (80, 120, 50)), "cod_fish": ((190, 160, 110), (220, 200, 160)),
}

ARMOR_MAT = {"leather": (200, 200, 200), "chainmail": (150, 150, 156), "iron": (226, 226, 228),
             "golden": (250, 214, 70), "diamond": (100, 236, 226), "netherite": (80, 72, 80),
             "copper": (222, 126, 88), "turtle": (70, 170, 70)}
TOOL_MAT = {"wooden": (164, 132, 80), "stone": (130, 130, 130), "copper": (222, 126, 88),
            "iron": (226, 226, 228), "golden": (250, 214, 70), "diamond": (100, 236, 226),
            "netherite": (80, 72, 80)}
LIGHT_GREY = (226, 226, 226)
GLASS = (210, 230, 240)
CLAY = (176, 104, 74)
PAPER = (232, 224, 200)


def egg_icon(base, spots, rng):
    p = Pen()
    p.ell(4, 2, 12, 15, base)
    for _ in range(5):
        x, y = 4.5 + rng.random() * 6, 3 + rng.random() * 10
        p.ell(x, y, x + 2, y + 2, spots)
    p.dot(6, 4, lighten(base, 0.35))
    return p.done()


def bundle_icon(c, part=None):
    p = Pen()
    dk = darken(c, 0.3)
    if part == "open_back":
        p.poly([(3, 6), (13, 6), (12, 4), (4, 4)], dk)
        return p.done(False)
    if part == "open_front":
        p.poly([(2, 8), (14, 8), (13, 15), (3, 15)], c)
        p.line([(2, 8), (14, 8)], lighten(c, 0.3))
        return p.done()
    p.poly([(3, 7), (13, 7), (14, 14), (2, 14)], c)
    p.poly([(5, 4), (11, 4), (12, 7), (4, 7)], dk)
    p.line([(4, 7), (12, 7)], (120, 90, 60))
    p.dot(7, 10, lighten(c, 0.3))
    return p.done()


def candle_icon(c):
    p = Pen()
    p.rect(6, 5, 10, 15, c)
    p.rect(6, 5, 7, 15, lighten(c, 0.25))
    p.rect(7, 3, 8, 5, (40, 36, 34))
    return p.done()


def armor_icon(kind, c, overlay=False):
    p = Pen()
    lt, dk = lighten(c, 0.3), darken(c, 0.3)
    if overlay:  # untinted details on leather: buckles and trim
        if kind == "helmet":
            p.rect(3, 9, 13, 10, (110, 80, 50))
        elif kind == "chestplate":
            p.rect(7, 4, 9, 13, (110, 80, 50))
        elif kind == "leggings":
            p.rect(3, 3, 13, 4, (110, 80, 50))
        elif kind == "boots":
            p.rect(2, 13, 7, 14, (110, 80, 50)); p.rect(9, 13, 14, 14, (110, 80, 50))
        return p.done(False)
    if kind == "helmet":
        p.poly([(2, 10), (2, 5), (5, 2), (11, 2), (14, 5), (14, 10), (11, 10), (11, 7), (5, 7), (5, 10)], c)
        p.line([(3, 5), (5, 3), (11, 3)], lt)
    elif kind == "chestplate":
        p.poly([(1, 3), (5, 2), (8, 4), (11, 2), (15, 3), (15, 8), (12, 8), (12, 14), (4, 14), (4, 8), (1, 8)], c)
        p.line([(8, 5), (8, 13)], dk)
        p.line([(2, 4), (5, 3)], lt)
    elif kind == "leggings":
        p.poly([(3, 2), (13, 2), (13, 15), (9, 15), (8, 7), (7, 15), (3, 15)], c)
        p.line([(3, 4), (13, 4)], dk)
        p.line([(4, 5), (4, 14)], lt)
    elif kind == "boots":
        p.poly([(2, 6), (6, 6), (6, 12), (7, 15), (1, 15), (2, 12)], c)
        p.poly([(10, 6), (14, 6), (14, 12), (15, 15), (9, 15), (10, 12)], c)
        p.line([(3, 7), (3, 12)], lt); p.line([(11, 7), (11, 12)], lt)
    elif kind == "horse_armor":
        p.poly([(1, 6), (6, 3), (12, 3), (15, 6), (15, 11), (10, 13), (4, 13), (1, 10)], c)
        p.poly([(10, 3), (14, 1), (15, 5)], dk)
        p.line([(2, 7), (6, 4), (12, 4)], lt)
    elif kind == "nautilus_armor":
        p.ell(2, 3, 14, 14, c)
        p.ell(5, 6, 11, 12, dk)
        p.ell(7, 8, 9, 10, c)
    elif kind == "wolf_armor":
        p.poly([(2, 5), (14, 5), (14, 11), (11, 13), (5, 13), (2, 11)], c)
        p.line([(3, 6), (13, 6)], lt)
    return p.done()


def spear_icon(c, size=16):
    p = Pen(size)
    for i in range(10):
        p.dot(2 + i, 13 - i, HANDLE[0]); p.dot(3 + i, 13 - i, HANDLE[1])
    p.poly([(11, 5), (15, 1), (14, 6), (12, 6)], c)
    p.poly([(10, 4), (14, 1), (11, 5)], lighten(c, 0.3))
    return p.done(size == 16)


def door_icon(c, metal=False):
    p = Pen()
    p.rect(4, 1, 12, 15, c)
    p.rect(4, 1, 5, 15, lighten(c, 0.2))
    if metal:
        p.rect(6, 3, 10, 7, darken(c, 0.35))
    else:
        p.rect(6, 3, 10, 7, darken(c, 0.25)); p.rect(6, 9, 10, 13, darken(c, 0.25))
    p.dot(10, 8, (60, 60, 60))
    return p.done()


def sign_icon(c, hanging=False):
    p = Pen()
    if hanging:
        p.line([(4, 1), (4, 5)], (90, 90, 96)); p.line([(12, 1), (12, 5)], (90, 90, 96))
        p.rect(1, 5, 15, 13, c)
        p.rect(1, 5, 15, 6, lighten(c, 0.2))
    else:
        p.rect(1, 2, 15, 10, c)
        p.rect(1, 2, 15, 3, lighten(c, 0.2))
        p.rect(7, 10, 9, 15, darken(c, 0.3))
    for y in (7, 9) if hanging else (5, 7):
        p.line([(3, y), (13, y)], darken(c, 0.35))
    return p.done()


def boat_icon(c, chest=False, raft=False):
    p = Pen()
    dk = darken(c, 0.3)
    if raft:
        p.rect(1, 8, 15, 13, c)
        for x in (4, 8, 12):
            p.line([(x, 8), (x, 12)], dk)
    else:
        p.poly([(1, 7), (15, 7), (13, 13), (3, 13)], c)
        p.line([(1, 7), (15, 7)], lighten(c, 0.25))
        p.line([(3, 12), (13, 12)], dk)
    if chest:
        p.rect(5, 3, 11, 8, (160, 110, 50))
        p.rect(7, 5, 9, 6, (60, 60, 60))
    return p.done()


def dial_icon(frac, face, rim, hand, kind):
    p = Pen()
    p.ell(1, 1, 15, 15, rim)
    p.ell(2.5, 2.5, 13.5, 13.5, face)
    if kind == "clock":
        a = frac * math.tau
        # the face shows day (top) and night (bottom); it turns as the day goes by
        p.d.pieslice([3 * p.s, 3 * p.s, 13 * p.s - 1, 13 * p.s - 1], math.degrees(a) + 90, math.degrees(a) + 270,
                     fill=rgba_t((40, 50, 110)))
        p.ell(7, 4, 9, 6, (250, 220, 80))
        p.line([(8, 2.5), (8, 5)], (60, 40, 20))
    else:
        a = frac * math.tau - math.pi / 2
        x, y = 8 + 5 * math.cos(a), 8 + 5 * math.sin(a)
        p.line([(8, 8), (x, y)], hand, 1)
        p.line([(8, 8), (8 - 2.5 * math.cos(a), 8 - 2.5 * math.sin(a))], (200, 200, 200), 1)
    return p.done()


def light_icon(level):
    p = Pen()
    glow = mix((90, 90, 110), (255, 240, 150), level / 15)
    p.ell(4, 2, 12, 10, glow)
    p.rect(6, 10, 10, 13, (150, 150, 150))
    p.rect(7, 13, 9, 14, (110, 110, 110))
    for i in range(min(4, level // 4 + (1 if level else 0))):
        a = -math.pi / 2 + (i - 1.5) * 0.7
        p.line([(8 + 5 * math.cos(a), 6 + 5 * math.sin(a)), (8 + 7 * math.cos(a), 6 + 7 * math.sin(a))], glow)
    return p.done(False)


def sherd_icon(name, rng):
    p = Pen()
    p.poly([(2, 3), (13, 1), (15, 12), (4, 15), (1, 9)], CLAY)
    p.line([(2, 3), (13, 1)], lighten(CLAY, 0.2))
    mark = darken(CLAY, 0.55)
    h = int(hashlib.sha256(name.encode()).hexdigest(), 16)
    # a small pictogram of the sherd's name, drawn from simple strokes
    pics = {
        "angler": [((5, 10), (11, 4)), ((11, 4), (11, 8))], "archer": [((5, 5), (11, 11)), ((5, 11), (8, 8))],
        "arms_up": [((8, 5), (8, 11)), ((5, 5), (8, 8)), ((11, 5), (8, 8))], "blade": [((5, 11), (11, 5))],
        "brewer": [((6, 6), (10, 6)), ((6, 6), (6, 11)), ((10, 6), (10, 11)), ((6, 11), (10, 11))],
        "burn": [((8, 4), (6, 11)), ((8, 4), (10, 11))], "danger": [((8, 4), (8, 9)), ((8, 11), (8, 12))],
        "explorer": [((5, 8), (11, 8)), ((8, 5), (8, 11))], "flow": [((5, 6), (11, 6)), ((5, 9), (11, 9))],
        "friend": [((5, 7), (11, 7)), ((6, 10), (10, 10))], "guster": [((5, 5), (11, 11)), ((11, 5), (5, 11))],
        "heart": [((5, 6), (8, 10)), ((11, 6), (8, 10))], "heartbreak": [((5, 6), (8, 10)), ((11, 6), (9, 8))],
        "howl": [((5, 11), (8, 5)), ((8, 5), (11, 11))], "miner": [((5, 6), (11, 6)), ((8, 6), (8, 12))],
        "mourner": [((6, 5), (10, 5)), ((8, 5), (8, 12))], "plenty": [((5, 6), (11, 6)), ((5, 6), (8, 12)), ((11, 6), (8, 12))],
        "prize": [((8, 4), (11, 8)), ((11, 8), (8, 12)), ((8, 12), (5, 8)), ((5, 8), (8, 4))],
        "scrape": [((5, 5), (11, 5)), ((5, 8), (11, 8)), ((5, 11), (11, 11))], "sheaf": [((6, 5), (6, 11)), ((8, 4), (8, 11)), ((10, 5), (10, 11))],
        "shelter": [((5, 9), (8, 5)), ((8, 5), (11, 9)), ((6, 9), (6, 12)), ((10, 9), (10, 12))],
        "skull": [((6, 6), (10, 6)), ((6, 6), (6, 10)), ((10, 6), (10, 10)), ((7, 11), (9, 11))],
        "snort": [((5, 8), (11, 8)), ((7, 7), (7, 9)), ((9, 7), (9, 9))],
    }
    key = name.replace("_pottery_sherd", "")
    for a, b in pics.get(key, [((5, 5 + h % 6), (11, 11 - h % 5))]):
        p.line([a, b], mark)
    return p.done()


def template_icon(c):
    p = Pen()
    p.rect(2, 1, 14, 15, (60, 70, 90))
    p.rect(3, 2, 13, 14, (90, 104, 130))
    p.poly([(8, 4), (12, 8), (8, 12), (4, 8)], c)
    p.dot(8, 8, lighten(c, 0.4))
    return p.done()


def pattern_icon(c):
    p = Pen()
    p.rect(3, 1, 13, 15, PAPER)
    p.rect(3, 1, 13, 2, lighten(PAPER, 0.2))
    p.ell(5, 5, 11, 11, c)
    return p.done()


def disc_icon(label):
    p = Pen()
    p.ell(1, 1, 15, 15, (28, 28, 32))
    p.ell(3, 3, 13, 13, (44, 44, 50))
    p.ell(5, 5, 11, 11, label)
    p.dot(7.5, 7.5, (10, 10, 10))
    p.line([(4, 5), (6, 3)], (90, 90, 100))
    return p.done()


def map_icon(mark=None, filled=False):
    p = Pen()
    p.rect(1, 1, 15, 15, PAPER)
    p.rect(2, 2, 14, 14, (200, 188, 150) if filled or mark else (220, 210, 180))
    if filled or mark:
        p.poly([(3, 10), (6, 6), (9, 9), (13, 4), (13, 13), (3, 13)], (130, 170, 100))
    if mark:
        p.line([(7, 7), (10, 10)], mark, 1); p.line([(10, 7), (7, 10)], mark, 1)
    return p.done()


def bottle_icon(liquid=None, kind="potion", overlay=False):
    p = Pen()
    if overlay:
        p.ell(4, 7, 12, 15, LIGHT_GREY)
        return p.done(False)
    p.rect(7, 1, 9, 2, (140, 100, 60))
    p.rect(6.5, 2, 9.5, 6, GLASS)
    if kind == "splash":
        p.poly([(4, 7), (12, 7), (13, 15), (3, 15)], GLASS)
    elif kind == "lingering":
        p.ell(3, 6, 13, 15, GLASS); p.rect(5, 5, 11, 7, GLASS)
    else:
        p.ell(4, 6, 12, 15, GLASS)
    if liquid:
        p.ell(5, 8, 11, 14, liquid)
    p.dot(5, 8, (250, 250, 255))
    img = p.done()
    if not liquid and kind in ("potion", "splash", "lingering"):
        a = np.array(img)
        hole = np.zeros((16, 16), bool)
        hole[8:14, 5:11] = True  # the tinted overlay shows through here
        a[hole & (a[..., 3] > 0) & (a[..., 0] > 150)] = (0, 0, 0, 0)
        img = Image.fromarray(a, "RGBA")
    return img


def bucket_icon(contents=None, fish=None):
    p = Pen()
    p.poly([(3, 4), (13, 4), (12, 14), (4, 14)], (190, 190, 196))
    p.poly([(4, 5), (12, 5), (11, 13), (5, 13)], (150, 150, 158))
    p.line([(3, 4), (8, 1), (13, 4)], (110, 110, 116))
    if contents:
        p.ell(4, 3, 12, 7, contents)
    if fish:
        p.ell(5, 7, 11, 11, fish)
        p.poly([(10, 9), (12, 7), (12, 11)], fish)
    return p.done()


FOOD = {  # name: (shape, colour, second colour)
    "beef": ("meat", (200, 60, 60), (240, 200, 200)), "cooked_beef": ("meat", (120, 70, 40), (170, 110, 70)),
    "chicken": ("leg", (240, 200, 180), (250, 240, 230)), "cooked_chicken": ("leg", (200, 130, 60), (240, 230, 220)),
    "mutton": ("meat", (210, 80, 70), (240, 230, 220)), "cooked_mutton": ("meat", (140, 80, 50), (210, 190, 160)),
    "porkchop": ("meat", (240, 150, 150), (250, 220, 220)), "cooked_porkchop": ("meat", (200, 140, 80), (240, 210, 170)),
    "rabbit": ("leg", (230, 160, 150), (250, 230, 220)), "cooked_rabbit": ("leg", (190, 120, 70), (230, 210, 190)),
    "cod": ("fish", (190, 160, 110), (220, 200, 160)), "cooked_cod": ("fish", (220, 190, 140), (240, 230, 200)),
    "salmon": ("fish", (200, 70, 60), (240, 150, 130)), "cooked_salmon": ("fish", (210, 110, 80), (240, 170, 140)),
    "tropical_fish": ("fish", (240, 120, 40), (250, 250, 240)), "pufferfish": ("round", (240, 200, 60), (90, 170, 220)),
    "bread": ("loaf", (210, 150, 70), (240, 200, 120)), "baked_potato": ("round", (210, 160, 80), (240, 220, 140)),
    "potato": ("round", (210, 170, 100), (190, 150, 90)), "poisonous_potato": ("round", (170, 190, 90), (120, 150, 60)),
    "carrot": ("carrot", (250, 130, 30), (80, 170, 50)), "golden_carrot": ("carrot", (250, 210, 60), (250, 240, 150)),
    "beetroot": ("root", (170, 30, 50), (80, 150, 50)), "melon_slice": ("slice", (230, 60, 50), (90, 170, 60)),
    "glistering_melon_slice": ("slice", (250, 160, 60), (250, 220, 80)), "pumpkin_pie": ("pie", (220, 150, 60), (240, 210, 150)),
    "cookie": ("round", (200, 140, 70), (90, 50, 30)), "sweet_berries": ("berries", (200, 20, 40), (80, 130, 50)),
    "glow_berries": ("berries", (250, 190, 60), (80, 130, 50)), "chorus_fruit": ("round", (150, 100, 160), (210, 170, 220)),
    "popped_chorus_fruit": ("round", (190, 150, 200), (230, 210, 240)), "dried_kelp": ("leaf", (60, 80, 40), (90, 110, 60)),
    "rotten_flesh": ("meat", (140, 110, 70), (100, 130, 60)), "spider_eye": ("round", (140, 30, 50), (40, 10, 20)),
    "fermented_spider_eye": ("round", (150, 80, 70), (90, 30, 40)), "cake": ("pie", (246, 242, 236), (200, 30, 40)),
    "egg": ("egg", (240, 230, 200), (220, 200, 170)), "brown_egg": ("egg", (190, 130, 80), (160, 100, 60)),
    "blue_egg": ("egg", (140, 200, 230), (100, 160, 200)), "snowball": ("round", (246, 250, 252), (210, 230, 240)),
    "slime_ball": ("round", (110, 200, 90), (160, 240, 140)), "magma_cream": ("round", (230, 130, 40), (250, 220, 80)),
    "clay_ball": ("round", (170, 176, 190), (200, 206, 216)), "ice_ball": ("round", (200, 230, 255), (240, 250, 255)),
    "cocoa_beans": ("berries", (120, 70, 30), (90, 50, 20)), "nether_wart": ("berries", (150, 20, 30), (110, 10, 20)),
    "ender_eye": ("round", (50, 150, 120), (30, 60, 40)), "heart_of_the_sea": ("round", (40, 110, 200), (120, 220, 240)),
    "fire_charge": ("round", (60, 40, 30), (250, 150, 40)), "wind_charge": ("round", (190, 200, 240), (240, 240, 255)),
    "resin_clump": ("round", (230, 120, 40), (250, 180, 80)), "glowstone_dust": ("dust", (250, 220, 100), None),
    "gunpowder": ("dust", (90, 90, 90), None), "sugar": ("dust", (246, 246, 246), None),
    "blaze_powder": ("dust", (250, 160, 30), None), "bone_meal": ("dust", (230, 230, 220), None),
    "honeycomb": ("hex", (240, 180, 40), (250, 220, 100)), "turtle_scute": ("hex", (60, 160, 60), (110, 200, 100)),
    "armadillo_scute": ("hex", (170, 110, 100), (210, 150, 140)), "shulker_shell": ("shell", (150, 100, 150), (190, 150, 190)),
    "nautilus_shell": ("shell", (230, 210, 180), (190, 120, 90)), "phantom_membrane": ("leaf", (200, 200, 180), (230, 230, 210)),
    "rabbit_hide": ("leaf", (170, 130, 90), (200, 160, 120)), "leather": ("leaf", (160, 90, 50), (190, 120, 70)),
    "rabbit_foot": ("leg", (200, 170, 120), (240, 220, 190)), "ink_sac": ("round", (30, 30, 40), (70, 70, 90)),
    "glow_ink_sac": ("round", (30, 120, 120), (120, 240, 210)), "ghast_tear": ("tear", (220, 240, 250), (250, 255, 255)),
    "prismarine_crystals": ("dust", (200, 240, 220), None), "echo_shard": ("shard", (20, 80, 100), (60, 200, 220)),
    "prismarine_shard": ("shard", (90, 160, 150), (140, 210, 190)), "netherite_scrap": ("shard", (90, 70, 60), (130, 110, 100)),
    "disc_fragment_5": ("shard", (40, 40, 50), (90, 110, 120)), "nether_star": ("star", (240, 240, 250), (200, 220, 250)),
    "resin_brick": ("brick", (220, 110, 40), (250, 170, 80)), "beetroot_seeds": ("seeds", (200, 180, 130), None),
    "wheat_seeds": ("seeds", (80, 160, 50), None), "melon_seeds": ("seeds", (40, 40, 30), None),
    "pumpkin_seeds": ("seeds", (230, 220, 170), None), "torchflower_seeds": ("seeds", (120, 140, 60), None),
    "pitcher_pod": ("round", (90, 140, 200), (60, 110, 60)), "feather": ("feather", (240, 240, 240), (200, 200, 200)),
    "bone": ("bone", (236, 232, 216), (200, 196, 180)), "string": ("string", (240, 240, 240), None),
    "paper": ("paper", PAPER, None), "wheat": ("crop", (214, 186, 80), None),
}


def food_icon(shape, c, c2, rng):
    p = Pen()
    lt, dk = lighten(c, 0.3), darken(c, 0.3)
    c2 = c2 or lt
    if shape == "meat":
        p.poly([(2, 9), (4, 4), (10, 2), (14, 5), (13, 11), (7, 14), (3, 13)], c)
        p.line([(5, 6), (11, 5)], c2); p.line([(4, 10), (10, 11)], c2)
    elif shape == "leg":
        p.ell(2, 2, 11, 11, c)
        p.line([(10, 10), (14, 14)], c2, 2)
        p.dot(14, 14, c2)
    elif shape == "fish":
        p.ell(1, 5, 12, 11, c)
        p.poly([(11, 8), (15, 5), (15, 11)], dk)
        p.dot(3, 7, (20, 20, 20)); p.line([(4, 9), (10, 9)], c2)
    elif shape == "round":
        p.ell(3, 3, 13, 13, c)
        p.ell(5, 5, 8, 8, c2)
    elif shape == "egg":
        p.ell(4, 2, 12, 14, c); p.dot(6, 5, lighten(c, 0.4))
    elif shape == "loaf":
        p.ell(1, 5, 15, 13, c)
        for x in (4, 7, 10):
            p.line([(x, 7), (x + 2, 10)], c2)
    elif shape == "carrot":
        p.poly([(3, 13), (11, 4), (13, 6)], c)
        p.line([(11, 4), (14, 1)], c2); p.line([(12, 5), (15, 3)], c2)
    elif shape == "root":
        p.ell(3, 5, 12, 14, c); p.line([(8, 5), (8, 1)], c2); p.line([(8, 5), (11, 2)], c2)
    elif shape == "slice":
        p.poly([(2, 4), (14, 4), (8, 14)], c); p.line([(2, 4), (14, 4)], c2, 1.5)
        for x in (6, 8, 10):
            p.dot(x, 6, (30, 30, 30))
    elif shape == "pie":
        p.ell(1, 4, 15, 14, darken(c, 0.2)); p.ell(2, 4, 14, 11, c)
        p.dot(6, 7, c2); p.dot(9, 6, c2); p.dot(10, 8, c2)
    elif shape == "berries":
        for (x, y) in ((4, 7), (8, 5), (9, 9), (5, 11)):
            p.ell(x, y, x + 4, y + 4, c)
            p.dot(x + 1, y + 1, lighten(c, 0.4))
        p.line([(8, 5), (10, 1)], c2)
    elif shape == "leaf":
        p.poly([(2, 3), (13, 2), (14, 13), (3, 14)], c)
        p.line([(3, 4), (13, 13)], c2)
    elif shape == "dust":
        p.ell(3, 8, 13, 14, c); p.ell(5, 6, 11, 11, c)
        for _ in range(4):
            x, y = 4 + rng.random() * 8, 7 + rng.random() * 6
            p.dot(x, y, lighten(c, 0.35))
    elif shape == "hex":
        p.poly([(8, 2), (13, 5), (13, 11), (8, 14), (3, 11), (3, 5)], c)
        p.poly([(8, 5), (10.5, 6.5), (10.5, 9.5), (8, 11), (5.5, 9.5), (5.5, 6.5)], c2)
    elif shape == "shell":
        p.d.pieslice([2 * p.s, 3 * p.s, 14 * p.s - 1, 15 * p.s - 1], 180, 360, fill=rgba_t(c))
        p.rect(2, 9, 14, 12, c2)
    elif shape == "tear":
        p.poly([(8, 2), (12, 9), (8, 14), (4, 9)], c); p.dot(6, 9, c2)
    elif shape == "shard":
        p.poly([(4, 13), (6, 3), (12, 5), (11, 13)], c); p.line([(6, 3), (12, 5)], c2)
    elif shape == "star":
        p.poly([(8, 1), (10, 6), (15, 7), (11, 10), (12, 15), (8, 12), (4, 15), (5, 10), (1, 7), (6, 6)], c)
        p.ell(6, 6, 10, 10, c2)
    elif shape == "brick":
        p.poly([(2, 8), (8, 4), (14, 7), (8, 11)], c); p.poly([(2, 9), (8, 12), (14, 8), (14, 9), (8, 13), (2, 10)], dk)
    elif shape == "seeds":
        for _ in range(6):
            x, y = 3 + rng.random() * 9, 4 + rng.random() * 9
            p.ell(x, y, x + 2, y + 2.5, c)
        return p.done(False)
    elif shape == "feather":
        p.line([(3, 14), (13, 2)], (180, 180, 180))
        p.poly([(5, 11), (12, 2), (14, 4), (7, 13)], c)
    elif shape == "bone":
        p.line([(3, 13), (13, 3)], c, 2)
        for (x, y) in ((2, 12), (4, 14), (12, 2), (14, 4)):
            p.ell(x - 1.5, y - 1.5, x + 1.5, y + 1.5, c)
    elif shape == "string":
        p.line([(3, 13), (6, 6), (10, 10), (13, 3)], c)
        return p.done(False)
    elif shape == "paper":
        p.poly([(2, 3), (13, 2), (14, 13), (3, 14)], c)
    elif shape == "crop":
        for x in (5, 8, 11):
            p.line([(x, 15), (x, 4)], (190, 160, 70))
            p.ell(x - 1.5, 2, x + 1.5, 7, c)
    return p.done()


def bowl_icon(contents=None):
    p = Pen()
    p.d.pieslice([2 * p.s, 2 * p.s, 14 * p.s - 1, 14 * p.s - 1], 0, 180, fill=rgba_t((130, 90, 50)))
    if contents:
        p.ell(3, 6, 13, 10, contents)
    return p.done()


def book_icon(cover, glow=False, written=False, writable=False):
    p = Pen()
    p.rect(3, 2, 13, 15, cover)
    p.rect(3, 2, 5, 15, darken(cover, 0.3))
    p.rect(12, 3, 13, 14, PAPER)
    if glow:
        p.dot(8, 6, (230, 150, 255)); p.dot(10, 10, (230, 150, 255))
    if writable:
        p.line([(10, 12), (15, 3)], (30, 30, 30))
    if written:
        p.line([(7, 6), (11, 6)], (250, 220, 120))
    return p.done()


def stick_with(top, c):
    p = Pen()
    for i in range(10):
        p.dot(2 + i, 13 - i, HANDLE[0]); p.dot(3 + i, 13 - i, HANDLE[1])
    if top == "rod_line":
        p.line([(12, 3), (14, 12)], (230, 230, 230))
    elif top:
        p.ell(11, 1, 15, 6, c)
    return p.done()


def cart_icon(cargo=None):
    p = Pen()
    p.poly([(1, 6), (15, 6), (14, 12), (2, 12)], (120, 120, 126))
    p.rect(2, 7, 14, 8, (80, 80, 86))
    p.ell(3, 11, 6, 14, (50, 50, 54)); p.ell(10, 11, 13, 14, (50, 50, 54))
    if cargo:
        p.rect(4, 2, 12, 7, cargo)
        p.rect(4, 2, 12, 3, lighten(cargo, 0.25))
    return p.done()


def bow_icon(pull=-1, cross=False, loaded=None):
    p = Pen()
    wood = (130, 90, 50)
    if cross:
        p.line([(2, 14), (13, 3)], wood, 1.5)
        p.line([(4, 4), (14, 12)], (90, 90, 96), 1.5)
        p.line([(4, 4), (8, 8), (14, 12)], (230, 230, 230))
        if loaded == "arrow":
            p.line([(5, 11), (13, 3)], (200, 200, 200))
        elif loaded == "firework":
            p.rect(9, 3, 13, 7, (200, 40, 40))
        return p.done()
    bend = 0 if pull < 0 else pull + 1
    p.d.arc([(2 - bend) * p.s, (2 - bend) * p.s, (16 + bend) * p.s, (16 + bend) * p.s], 180, 270,
            fill=rgba_t(wood), width=max(1, int(1.5 * p.s)))
    p.line([(2, 9 + bend), (9 + bend, 2)], (230, 230, 230))
    if pull >= 0:
        p.line([(4 + bend, 12), (13, 3)], (200, 200, 200))
    return p.done()


def arrow_icon(head=(200, 200, 200), base=True, glow=None):
    p = Pen()
    if base:
        p.line([(3, 13), (12, 4)], (130, 90, 50))
        p.poly([(2, 12), (4, 14), (2, 15), (1, 13)], glow or (240, 240, 240))
    if head:
        p.poly([(11, 3), (15, 1), (13, 5)], head)
    return p.done()


def item2(n, info, rng):
    """Returns {rel_path: PIL image} for item n, or None to leave the game's own."""
    out = lambda img: {f"textures/item/{n}.png": img}
    if n.endswith("_spawn_egg"):
        mob = n[:-len("_spawn_egg")]
        base, spots = MOB_EGG.get(mob, (tuple(int(v) for v in rng.integers(60, 230, 3)),
                                        tuple(int(v) for v in rng.integers(20, 200, 3))))
        return out(egg_icon(base, spots, rng))
    if n.startswith("bundle") or n.endswith(("_bundle", "_bundle_open_back", "_bundle_open_front")):
        d, c = dye_of(n)
        c = c or (160, 110, 70)
        part = "open_back" if n.endswith("open_back") else ("open_front" if n.endswith("open_front") else None)
        return out(bundle_icon(c, part))
    if n == "candle" or n.endswith("_candle"):
        d, c = dye_of(n)
        return out(candle_icon(c or (230, 214, 168)))
    if n.endswith("_cushion"):
        d, c = dye_of(n)
        p = Pen(); p.ell(2, 5, 14, 13, c); p.ell(4, 6, 9, 9, lighten(c, 0.3))
        return out(p.done())
    if n.endswith("_harness"):
        d, c = dye_of(n)
        p = Pen(); p.rect(2, 4, 14, 7, (130, 90, 50)); p.rect(3, 7, 13, 12, c); p.rect(6, 12, 10, 14, (90, 90, 96))
        return out(p.done())
    for kind in ("helmet", "chestplate", "leggings", "boots"):
        if n.endswith("_" + kind) or n.endswith("_" + kind + "_overlay"):
            mat = n.split("_")[0]
            if mat in ARMOR_MAT:
                c = LIGHT_GREY if mat == "leather" else ARMOR_MAT[mat]
                return out(armor_icon(kind, c, n.endswith("_overlay")))
    if n.endswith("horse_armor") or n.endswith("horse_armor_overlay"):
        mat = n.split("_")[0]
        c = LIGHT_GREY if mat == "leather" else ARMOR_MAT.get(mat, IRON)
        return out(armor_icon("horse_armor", c, n.endswith("overlay")))
    if n.endswith("_nautilus_armor"):
        return out(armor_icon("nautilus_armor", ARMOR_MAT.get(n.split("_")[0], IRON)))
    if n in ("wolf_armor", "wolf_armor_overlay"):
        return out(armor_icon("wolf_armor", (190, 150, 120), n.endswith("overlay")))
    if n.endswith("_spear") or n.endswith("_spear_in_hand"):
        c = TOOL_MAT.get(n.split("_")[0], IRON)
        size = info.get("w", 16) if info else 16
        return out(spear_icon(c, size))
    if n.endswith("_door"):
        if "copper" in n:
            return out(door_icon(copper_of(n), True))
        if n == "iron_door":
            return out(door_icon(IRON, True))
        return out(door_icon(wood_of(n)[0]))
    if n.endswith("_hanging_sign") or n.endswith("_sign"):
        return out(sign_icon(wood_of(n)[0], n.endswith("_hanging_sign")))
    if n.endswith(("_boat", "_raft")):
        return out(boat_icon(wood_of(n)[0], "_chest_" in n, n.endswith("_raft")))
    if n.startswith("clock_"):
        return out(dial_icon(int(n[6:]) / 64.0, (250, 214, 70), (200, 160, 40), None, "clock"))
    if n.startswith("compass_"):
        return out(dial_icon(int(n[8:]) / 32.0, (210, 210, 214), (110, 110, 116), (220, 30, 30), "compass"))
    if n.startswith("recovery_compass_"):
        return out(dial_icon(int(n[17:]) / 32.0, (40, 60, 70), (30, 30, 36), (60, 220, 230), "compass"))
    if n.startswith("light_") and n[6:].isdigit():
        return out(light_icon(int(n[6:])))
    if n.endswith("_pottery_sherd"):
        return out(sherd_icon(n, rng))
    if n.endswith("_smithing_template"):
        h = int(hashlib.sha256(n.encode()).hexdigest()[:6], 16)
        c = (60 + h % 190, 60 + (h >> 8) % 190, 60 + (h >> 16) % 190)
        if n.startswith("netherite_upgrade"):
            c = (80, 72, 80)
        return out(template_icon(c))
    if n.endswith("_banner_pattern"):
        h = int(hashlib.sha256(n.encode()).hexdigest()[:6], 16)
        return out(pattern_icon((40 + h % 160, 40 + (h >> 8) % 160, 40 + (h >> 16) % 160)))
    if n.startswith("music_disc_"):
        h = int(hashlib.sha256(n.encode()).hexdigest()[:6], 16)
        return out(disc_icon((60 + h % 190, 60 + (h >> 8) % 190, 60 + (h >> 16) % 190)))
    if n.endswith("_map") or n in ("map", "filled_map"):
        if n == "map":
            return out(map_icon())
        if n == "filled_map":
            return out(map_icon(filled=True))
        h = int(hashlib.sha256(n.encode()).hexdigest()[:6], 16)
        return out(map_icon((150 + h % 100, 30 + (h >> 8) % 80, 30 + (h >> 16) % 80)))
    bottles = {"potion": ("potion", None), "splash_potion": ("splash", None), "lingering_potion": ("lingering", None),
               "glass_bottle": ("potion", None), "experience_bottle": ("potion", (120, 240, 60)),
               "honey_bottle": ("potion", (250, 180, 40)), "dragon_breath": ("potion", (230, 120, 200)),
               "ominous_bottle": ("potion", (60, 40, 80))}
    if n in bottles:
        kind, liquid = bottles[n]
        img = bottle_icon(liquid, kind)
        if n == "glass_bottle":
            img = bottle_icon(None, "potion")
            a = np.array(bottle_icon((1, 1, 1), "potion"))
            img = Image.fromarray(np.where((a[..., :3] == 1).all(-1)[..., None], (0, 0, 0, 0), a).astype(np.uint8), "RGBA")
        return out(img)
    if n == "potion_overlay":
        return out(bottle_icon(overlay=True))
    buckets = {"bucket": (None, None), "water_bucket": ((60, 90, 220), None), "lava_bucket": ((240, 110, 20), None),
               "milk_bucket": ((250, 250, 250), None), "powder_snow_bucket": ((240, 246, 250), None),
               "axolotl_bucket": ((60, 90, 220), (240, 160, 200)), "cod_bucket": ((60, 90, 220), (190, 160, 110)),
               "salmon_bucket": ((60, 90, 220), (200, 70, 60)), "pufferfish_bucket": ((60, 90, 220), (240, 200, 60)),
               "tropical_fish_bucket": ((60, 90, 220), (240, 120, 40)), "tadpole_bucket": ((60, 90, 220), (110, 80, 60)),
               "sulfur_cube_bucket": ((60, 90, 220), (220, 210, 70))}
    if n in buckets:
        return out(bucket_icon(*buckets[n]))
    if n in FOOD:
        shape, c, c2 = FOOD[n]
        return out(food_icon(shape, c, c2, rng))
    stews = {"bowl": None, "mushroom_stew": (170, 120, 80), "rabbit_stew": (180, 110, 60),
             "beetroot_soup": (170, 30, 50), "suspicious_stew": (150, 120, 70)}
    if n in stews:
        return out(bowl_icon(stews[n]))
    books = {"book": ((140, 80, 40), {}), "enchanted_book": ((120, 40, 160), {"glow": True}),
             "writable_book": ((140, 80, 40), {"writable": True}), "written_book": ((140, 80, 40), {"written": True}),
             "knowledge_book": ((180, 40, 40), {"glow": True})}
    if n in books:
        c, kw = books[n]
        return out(book_icon(c, **kw))
    sticks = {"fishing_rod": ("rod_line", None), "fishing_rod_cast": (None, None),
              "carrot_on_a_stick": (True, (250, 130, 30)), "warped_fungus_on_a_stick": (True, (30, 150, 130)),
              "blaze_rod": (None, None), "breeze_rod": (None, None)}
    if n in sticks:
        if n in ("blaze_rod", "breeze_rod"):
            c = (250, 190, 40) if n == "blaze_rod" else (170, 180, 240)
            p = Pen(); p.line([(3, 13), (13, 3)], c, 2); p.line([(4, 13), (13, 4)], lighten(c, 0.4))
            return out(p.done())
        top, c = sticks[n]
        return out(stick_with(top, c))
    carts = {"minecart": None, "chest_minecart": (160, 110, 50), "furnace_minecart": (110, 110, 110),
             "hopper_minecart": (70, 70, 76), "tnt_minecart": (200, 50, 40), "command_block_minecart": (170, 120, 80)}
    if n in carts:
        return out(cart_icon(carts[n]))
    if n == "bow":
        return out(bow_icon())
    if n.startswith("bow_pulling_"):
        return out(bow_icon(int(n[-1])))
    if n.startswith("crossbow"):
        loaded = "arrow" if n.endswith("_arrow") else ("firework" if n.endswith("_firework") else None)
        return out(bow_icon(cross=True, loaded=loaded))
    if n == "arrow":
        return out(arrow_icon())
    if n == "spectral_arrow":
        return out(arrow_icon((250, 220, 80), True, (250, 230, 120)))
    if n == "tipped_arrow_base":
        return out(arrow_icon(None))
    if n == "tipped_arrow_head":
        p = Pen(); p.poly([(11, 3), (15, 1), (13, 5)], LIGHT_GREY)
        return out(p.done(False))
    if n in ("firework_star", "firework_star_overlay"):
        p = Pen()
        if n.endswith("overlay"):
            p.ell(6, 6, 10, 10, LIGHT_GREY)
            return out(p.done(False))
        p.poly([(8, 2), (10, 6), (14, 7), (11, 10), (12, 14), (8, 12), (4, 14), (5, 10), (2, 7), (6, 6)], (110, 110, 110))
        return out(p.done())
    if n == "firework_rocket":
        p = Pen(); p.rect(6, 4, 10, 13, (200, 40, 40)); p.poly([(6, 4), (8, 1), (10, 4)], (230, 230, 230))
        p.line([(8, 13), (8, 15)], (150, 150, 150))
        return out(p.done())
    misc = {}

    def pen_draw(f):
        p = Pen(); f(p); return p.done()

    if n == "shears":
        return out(pen_draw(lambda p: (p.line([(3, 3), (12, 12)], IRON, 1.5), p.line([(12, 3), (3, 12)], IRON, 1.5),
                                       p.ell(1, 10, 5, 14, (180, 40, 40)), p.ell(10, 10, 14, 14, (180, 40, 40)))))
    if n == "flint_and_steel":
        return out(pen_draw(lambda p: (p.d.arc([2 * p.s, 3 * p.s, 10 * p.s, 11 * p.s], 90, 360, fill=rgba_t(IRON),
                                                 width=max(1, int(p.s))), p.poly([(9, 9), (14, 8), (13, 14)], (64, 62, 64)))))
    if n == "name_tag":
        return out(pen_draw(lambda p: (p.poly([(2, 5), (11, 5), (14, 8), (11, 11), (2, 11)], (230, 220, 190)),
                                       p.dot(11, 7.5, (60, 60, 60)), p.line([(3, 8), (9, 8)], (150, 140, 120)))))
    if n == "lead":
        return out(pen_draw(lambda p: (p.d.arc([2 * p.s, 2 * p.s, 14 * p.s, 14 * p.s], 0, 300, fill=rgba_t((150, 110, 70)),
                                                 width=max(1, int(1.5 * p.s))),)))
    if n == "saddle":
        return out(pen_draw(lambda p: (p.ell(2, 4, 14, 12, (140, 80, 40)), p.rect(4, 11, 6, 15, (90, 90, 96)),
                                       p.rect(10, 11, 12, 15, (90, 90, 96)))))
    if n == "elytra" or n == "elytra_broken":
        c = (150, 150, 180) if n == "elytra" else (110, 100, 110)
        return out(pen_draw(lambda p: (p.poly([(7, 2), (2, 6), (3, 14), (7, 9)], c),
                                       p.poly([(9, 2), (14, 6), (13, 14), (9, 9)], c))))
    if n == "totem_of_undying":
        return out(pen_draw(lambda p: (p.rect(5, 2, 11, 14, (240, 200, 60)), p.rect(2, 6, 14, 8, (240, 200, 60)),
                                       p.dot(6, 4, (40, 160, 60)), p.dot(9, 4, (40, 160, 60)))))
    if n == "trident":
        return out(pen_draw(lambda p: (p.line([(2, 14), (12, 4)], (60, 120, 110), 1.5), p.line([(10, 2), (14, 6)], (90, 170, 160)),
                                       p.line([(12, 4), (14, 1)], (90, 170, 160)), p.line([(12, 4), (15, 3)], (90, 170, 160)))))
    if n == "mace":
        return out(pen_draw(lambda p: (p.line([(3, 13), (10, 6)], (130, 90, 50), 1.5), p.ell(8, 1, 15, 8, (90, 90, 100)),
                                       p.dot(11, 3, (200, 200, 210)))))
    if n == "brush":
        return out(pen_draw(lambda p: (p.line([(3, 13), (9, 7)], (130, 90, 50), 1.5), p.rect(9, 3, 14, 8, (230, 210, 160)))))
    if n in ("spyglass", "spyglass_model"):
        img = pen_draw(lambda p: (p.line([(3, 13), (12, 4)], (200, 120, 80), 2), p.ell(10, 2, 14, 6, (120, 200, 230))))
        if n == "spyglass_model":
            a = np.array(img); a[..., 3] = uvm(info, 16) if uvm(info, 16) is not None else a[..., 3]
            rgb = shade((200, 120, 80), nz(16, rng) * 0.1)
            a[..., :3] = np.clip(rgb, 0, 255)
            img = Image.fromarray(a.astype(np.uint8), "RGBA")
        return out(img)
    if n == "goat_horn":
        return out(pen_draw(lambda p: p.poly([(2, 13), (5, 7), (10, 3), (14, 2), (11, 5), (7, 10), (5, 14)], (200, 190, 170))))
    if n in ("trial_key", "ominous_trial_key"):
        c = (200, 170, 90) if n == "trial_key" else (90, 170, 220)
        return out(pen_draw(lambda p: (p.ell(2, 2, 8, 8, c), p.line([(7, 7), (14, 14)], c, 1.5),
                                       p.line([(11, 11), (13, 9)], c))))
    if n == "armor_stand":
        return out(pen_draw(lambda p: (p.rect(7, 1, 9, 14, (164, 132, 80)), p.rect(3, 4, 13, 5, (164, 132, 80)),
                                       p.rect(4, 14, 12, 15, (130, 130, 130)))))
    if n == "painting":
        return out(pen_draw(lambda p: (p.rect(1, 2, 15, 14, (150, 110, 70)), p.rect(2, 3, 14, 13, (110, 170, 220)),
                                       p.poly([(2, 13), (7, 7), (11, 13)], (80, 140, 60)), p.ell(10, 4, 13, 7, (250, 220, 80)))))
    if n in ("item_frame", "glow_item_frame"):
        c = (140, 110, 80) if n == "item_frame" else (90, 190, 180)
        return out(pen_draw(lambda p: (p.rect(1, 1, 15, 15, c), p.rect(3, 3, 13, 13, (110, 80, 50)))))
    if n == "end_crystal":
        return out(pen_draw(lambda p: (p.rect(2, 12, 14, 15, (80, 70, 80)), p.poly([(8, 1), (13, 6), (8, 11), (3, 6)], (230, 180, 240)),
                                       p.poly([(8, 3), (11, 6), (8, 9), (5, 6)], (200, 60, 220)))))
    if n in ("barrier", "structure_void"):
        c = (220, 40, 40) if n == "barrier" else (160, 160, 240)
        return out(pen_draw(lambda p: (p.d.ellipse([2 * p.s, 2 * p.s, 14 * p.s, 14 * p.s], outline=rgba_t(c),
                                                     width=max(1, int(1.5 * p.s))),
                                       p.line([(4, 12), (12, 4)], c, 1.5))))
    blockish = {  # block items drawn as small icons
        "campfire": ((130, 90, 50), (250, 150, 40)), "soul_campfire": ((130, 90, 50), (100, 220, 236)),
        "lantern": (DARK_IRON, (255, 206, 110)), "soul_lantern": (DARK_IRON, (130, 230, 236)),
        "copper_lantern": (COPPER_STAGES[""], (255, 206, 120)), "exposed_copper_lantern": (COPPER_STAGES["exposed_"], (255, 206, 120)),
        "weathered_copper_lantern": (COPPER_STAGES["weathered_"], (255, 206, 120)),
        "oxidized_copper_lantern": (COPPER_STAGES["oxidized_"], (255, 206, 120)),
        "brewing_stand": ((110, 106, 102), (200, 160, 60)), "cauldron": ((70, 70, 76), (50, 50, 56)),
        "hopper": ((70, 70, 76), (50, 50, 56)), "comparator": ((160, 158, 154), (220, 40, 30)),
        "repeater": ((160, 158, 154), (220, 40, 30)), "bell": (GOLD, (200, 160, 40)),
        "flower_pot": ((150, 80, 56), (120, 60, 40)), "sniffer_egg": ((156, 60, 50), (80, 140, 110)),
        "turtle_egg": ((232, 228, 200), (120, 170, 90)),
    }
    if n in blockish:
        a, b = blockish[n]
        if n.endswith("lantern"):
            return out(pen_draw(lambda p: (p.rect(5, 4, 11, 14, a), p.rect(6, 6, 10, 12, b), p.rect(6, 1, 10, 4, a))))
        if "campfire" in n:
            return out(pen_draw(lambda p: (p.rect(1, 11, 15, 14, a), p.line([(2, 10), (14, 14)], darken(a, 0.3), 1.5),
                                           p.poly([(5, 11), (8, 3), (11, 11)], b))))
        if n.endswith("egg"):
            return out(egg_icon(a, b, rng))
        return out(pen_draw(lambda p: (p.rect(3, 5, 13, 14, a), p.rect(4, 6, 12, 8, b))))
    if n.endswith("_chain") or n == "iron_chain":
        c = DARK_IRON if n.startswith("iron") else copper_of(n)
        return out(pen_draw(lambda p: [p.rect(7, y, 9, y + 3, c) for y in (1, 5, 9, 13)]))
    plantish = {"bamboo": (120, 160, 50), "kelp": (60, 120, 40), "seagrass": (60, 140, 50), "sugar_cane": (140, 190, 90),
                "nether_sprouts": (30, 160, 150), "sea_pickle": (110, 130, 40), "mangrove_propagule": (100, 150, 60),
                "pink_petals": (240, 170, 200), "wildflowers": (240, 220, 90), "leaf_litter": (150, 110, 50),
                "firefly_bush": (80, 110, 40), "pitcher_plant": (90, 140, 200), "pointed_dripstone": (134, 108, 92),
                "sulfur_spike": (214, 200, 70), "icicle": (190, 220, 246), "ice_crystal": (200, 230, 255),
                "resin_clump": (230, 120, 40)}
    if n in plantish:
        c = plantish[n]
        if n in ("pointed_dripstone", "sulfur_spike", "icicle", "ice_crystal"):
            return out(pen_draw(lambda p: p.poly([(5, 1), (11, 1), (8, 15)], c)))
        return out(pen_draw(lambda p: [p.line([(x, 15), (x + rng.random() * 2 - 1, 3 + rng.random() * 4)], c, 1.2)
                                       for x in (5, 8, 11)]))
    return None


# =========================================================== third pass: particles, paintings, effects, sky, maps
#
# Particles the game colours itself (smoke, spells, notes, drips, splashes) are drawn in
# white or grey so the game's tint shows. Paintings are Ember's own landscapes.

TINTED_PARTICLES = ("generic_", "effect_", "glitter_", "spell_", "note", "drip_", "splash_", "explosion_",
                    "big_smoke_", "leaf_", "bubble_white", "flash", "glint", "glow", "dust_plume", "sweep_")


def canvas(w, h):
    return Image.new("RGBA", (w, h), (0, 0, 0, 0))


def frame_index(name):
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def particle_img(name, w, h, rng, frames_total):
    img = canvas(w, h)
    d = ImageDraw.Draw(img)
    k = frame_index(name)
    t = k / max(1, frames_total - 1)
    tinted = name.startswith(TINTED_PARTICLES)
    white = (240, 240, 240, 255)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    R = min(w, h) / 2

    def disc(r, c):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)

    if name.startswith(("generic_", "big_smoke_", "explosion_", "noxious_gas_", "geyser_poof_", "dust_plume",
                        "geyser_plume_", "geyser_base_", "poof", "cloud", "campfire_cosy", "campfire_signal")):
        grey = white if tinted else (150, 150, 150, 230)
        r = R * (0.9 - 0.55 * t) if not name.startswith("explosion_") else R * (0.4 + 0.55 * t)
        for _ in range(5):
            ox, oy = (rng.random() - 0.5) * r * 0.8, (rng.random() - 0.5) * r * 0.8
            rr = r * (0.45 + rng.random() * 0.35)
            d.ellipse([cx + ox - rr, cy + oy - rr, cx + ox + rr, cy + oy + rr], fill=grey)
    elif name.startswith(("effect_", "glitter_", "spell_", "glint", "glow", "flash", "enchanted_hit", "critical_hit",
                          "firefly", "spark", "end_rod", "trial_omen", "raid_omen", "ominous", "infested")):
        c = white if tinted or name.startswith(("effect_", "glitter_", "spell_")) else {
            "enchanted_hit": (150, 220, 255, 255), "critical_hit": (250, 250, 250, 255), "firefly": (250, 240, 120, 255),
            "trial_omen": (90, 200, 255, 255), "raid_omen": (180, 40, 60, 255), "ominous_spawning": (90, 200, 255, 255),
            "infested": (110, 110, 110, 255)}.get(name.split("_spawning")[0] if name.startswith("ominous") else name,
                                                   (250, 250, 250, 255))
        arm = max(1, R * (1.0 - 0.6 * t))
        d.line([cx - arm, cy, cx + arm, cy], fill=c)
        d.line([cx, cy - arm, cx, cy + arm], fill=c)
        if name.startswith(("flash",)):
            disc(R * 0.9, (255, 255, 255, 200))
    elif name.startswith(("heart", "goldheart")):
        c = (220, 30, 50, 255) if name.startswith("heart") else (250, 200, 60, 255)
        d.polygon([(cx, h - 1), (0, cy - 0.5), (0, 1), (cx * 0.55, 0), (cx, 1.5), (cx * 1.45, 0), (w - 1, 1),
                   (w - 1, cy - 0.5)], fill=c)
    elif name.startswith("angry"):
        c = (40, 40, 40, 255)
        d.line([1, 1, w - 2, h - 2], fill=c, width=2)
        d.line([w - 2, 1, 1, h - 2], fill=c, width=2)
    elif name.startswith("note"):
        d.ellipse([1, h - 4, 4, h - 1], fill=white)
        d.line([4, 1, 4, h - 3], fill=white)
        d.line([4, 1, w - 2, 2], fill=white)
    elif name.startswith(("bubble",)):
        if name.startswith("bubble_pop"):
            for a in range(0, 360, 60):
                r = R * (0.4 + 0.5 * t)
                x, y = cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))
                d.point((x, y), fill=(200, 220, 255, 255))
        else:
            c = white if name == "bubble_white" else (190, 220, 255, 255)
            d.ellipse([1, 1, w - 2, h - 2], outline=c)
            d.point((2, 2), fill=(255, 255, 255, 255))
    elif name.startswith(("drip_", "splash_", "rain")):
        d.ellipse([cx - 1.5, cy - 1, cx + 1.5, cy + 2.5], fill=white)
        if name == "drip_hang":
            d.line([cx, 0, cx, cy], fill=white)
    elif name.startswith(("flame", "soul_fire_flame", "copper_fire_flame", "small_flame", "lava")):
        c = {"soul_fire_flame": (90, 220, 236), "copper_fire_flame": (110, 230, 140)}.get(name, (255, 170, 40))
        d.polygon([(cx, 0), (w - 2, h - 2), (1, h - 2)], fill=tuple(c) + (255,))
        d.polygon([(cx, h * 0.4), (cx + 1.5, h - 2), (cx - 1.5, h - 2)], fill=(255, 240, 160, 255))
    elif name.startswith(("leaf_", "cherry_", "pale_oak_", "orange_poplar_", "red_poplar_", "petal")):
        c = {"cherry": (240, 170, 200), "pale": (200, 200, 190), "orange": (240, 140, 40),
             "red": (200, 50, 40)}.get(name.split("_")[0], (230, 230, 230))
        for y in range(h):
            for x in range(w):
                if abs(x - cx) + abs(y - cy) <= R * (0.7 + 0.3 * rng.random()):
                    img.putpixel((x, y), tuple(int(v) for v in lighten(c, rng.random() * 0.15)) + (255,))
    elif name.startswith(("sga_",)):
        for _ in range(3):
            x0, y0 = rng.integers(0, w), rng.integers(0, h)
            x1, y1 = rng.integers(0, w), rng.integers(0, h)
            d.line([x0, y0, x1, y1], fill=white)
    elif name.startswith(("sculk_soul", "soul")):
        r = R * (0.8 - 0.3 * t)
        d.ellipse([cx - r, cy - r, cx + r, cy + r * 0.6], fill=(120, 230, 236, 230))
        d.point((cx - 1, cy - 1), fill=(10, 40, 50, 255)); d.point((cx + 1, cy - 1), fill=(10, 40, 50, 255))
    elif name.startswith(("sculk_charge", "shriek", "sonic_boom", "vibration", "gust", "sweep_", "wind")):
        c = {"sculk": (40, 200, 220, 255), "shriek": (40, 200, 220, 255), "sonic": (60, 220, 240, 255),
             "vibration": (60, 220, 240, 255), "gust": (230, 236, 255, 230), "wind": (230, 236, 255, 230)}.get(
            name.split("_")[0], white)
        r = R * (0.3 + 0.65 * t)
        d.arc([cx - r, cy - r, cx + r, cy + r], 200, 340, fill=c, width=max(1, int(R / 6)))
    elif name.startswith(("damage",)):
        d.polygon([(cx, 0), (w - 1, cy), (cx, h - 1), (0, cy)], fill=(200, 30, 30, 255))
    elif name.startswith(("snowflake", "freezing_")):
        c = (240, 250, 255, 255)
        d.line([cx, 0, cx, h - 1], fill=c); d.line([0, cy, w - 1, cy], fill=c)
        d.point((1, 1), fill=c); d.point((w - 2, h - 2), fill=c)
    elif name.startswith(("nautilus",)):
        d.ellipse([1, 1, w - 2, h - 2], fill=(60, 140, 200, 255))
        d.ellipse([3, 3, w - 4, h - 4], fill=(150, 220, 240, 255))
    elif name.startswith(("vault_connection", "trial_spawner_detection", "pale_oak", "egg_crack", "copper")):
        disc(R * 0.6, (240, 200, 120, 255))
    else:
        disc(R * 0.6 * (1 - 0.4 * t), white if tinted else (220, 220, 220, 255))
    return img


def painting_img(name, w, h, rng):
    """A small landscape or abstract picture, different for every painting."""
    xx = np.arange(w)[None, :] / max(1, w - 1)
    yy = np.arange(h)[:, None] / max(1, h - 1)
    hue = rng.random()
    sky_top = np.array(colorsys_rgb(hue, 0.45, 0.95))
    sky_low = np.array(colorsys_rgb((hue + 0.08) % 1, 0.35, 1.0))
    img = sky_top[None, None, :] * (1 - yy[..., None]) + sky_low[None, None, :] * yy[..., None]
    img = np.broadcast_to(img, (h, w, 3)).copy()
    if name in ("void", "end", "endboss", "orb", "earth", "fire", "water", "wind"):
        c = {"fire": (220, 80, 30), "water": (40, 110, 200), "wind": (200, 220, 230), "earth": (110, 150, 60),
             "orb": (140, 60, 200), "void": (20, 20, 40), "endboss": (60, 30, 80)}.get(name, (90, 90, 120))
        n = fbm(max(w, h), 4, 4, rng)[:h, :w]
        img = np.array(c)[None, None, :] * (0.6 + 0.6 * n[..., None])
        r = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
        img = img * (1.15 - 0.6 * r[..., None])
    else:
        # sun
        sx, sy = 0.2 + rng.random() * 0.6, 0.15 + rng.random() * 0.2
        sun = np.sqrt(((xx - sx) * w) ** 2 + ((yy - sy) * h) ** 2) < max(1.5, min(w, h) * 0.08)
        img[sun] = (250, 230, 150)
        # hills in two layers
        for layer, (base_y, col) in enumerate(((0.55, colorsys_rgb((hue + 0.3) % 1, 0.4, 0.55)),
                                                 (0.72, colorsys_rgb((hue + 0.33) % 1, 0.55, 0.40)))):
            prof = base_y + 0.12 * np.sin(np.arange(w) / max(1, w) * math.tau * (1 + rng.random() * 2) + rng.random() * 6)
            prof += 0.05 * (fbm(max(w, 16), 4, 3, rng)[0, :w] - 0.5)
            m = yy >= prof[None, :]
            img[m] = (np.array(col)[None, None, :] * (0.9 + 0.2 * rng.random((h, w, 1))))[m]
        # a tree or a figure
        tx = int(w * (0.2 + rng.random() * 0.6))
        ty = int(h * 0.62)
        if 0 <= tx < w:
            img[max(0, ty - h // 6):ty + h // 10, tx:tx + max(1, w // 32)] = (80, 56, 34)
            r = max(1, min(w, h) // 10)
            cyy, cxx = np.ogrid[:h, :w]
            m = (cxx - tx) ** 2 + (cyy - (ty - h // 6)) ** 2 <= r * r
            img[m] = colorsys_rgb((hue + 0.32) % 1, 0.6, 0.35)
    # frame-like darker edge and a painterly grain
    img = img * (0.92 + 0.16 * rng.random((h, w, 1)))
    img[0, :] *= 0.7; img[-1, :] *= 0.7; img[:, 0] *= 0.7; img[:, -1] *= 0.7
    return to_img(img, None)


def colorsys_rgb(hh, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(hh, s, v)
    return (r * 255, g * 255, b * 255)


EFFECTS = {  # symbol, colour
    "absorption": ("heart", (250, 200, 60)), "bad_omen": ("skull", (60, 40, 60)), "blindness": ("eye_x", (40, 40, 40)),
    "breath_of_the_nautilus": ("bubble", (60, 140, 200)), "conduit_power": ("ring", (60, 180, 200)),
    "darkness": ("eye_x", (20, 30, 40)), "dolphins_grace": ("wave", (80, 140, 220)),
    "fire_resistance": ("flame", (230, 120, 40)), "freezing": ("flake", (180, 230, 250)),
    "glowing": ("ring", (250, 240, 160)), "haste": ("pick", (230, 200, 60)), "health_boost": ("heart", (240, 100, 60)),
    "hero_of_the_village": ("star", (80, 200, 80)), "hunger": ("drum", (110, 130, 60)),
    "infested": ("dots", (120, 120, 120)), "instant_damage": ("heart_x", (130, 30, 40)),
    "instant_health": ("heart", (240, 40, 60)), "invisibility": ("eye", (190, 200, 220)),
    "jump_boost": ("arrow_up", (60, 220, 120)), "levitation": ("arrow_up", (210, 240, 250)),
    "luck": ("clover", (60, 160, 50)), "mining_fatigue": ("pick", (80, 90, 100)), "nausea": ("swirl", (90, 130, 50)),
    "night_vision": ("eye", (40, 80, 230)), "oozing": ("drop", (110, 200, 90)), "poison": ("drop", (90, 150, 40)),
    "raid_omen": ("skull", (160, 30, 50)), "regeneration": ("heart", (230, 120, 190)),
    "resistance": ("shield", (150, 70, 70)), "saturation": ("drum", (240, 180, 60)),
    "slow_falling": ("feather", (240, 240, 220)), "slowness": ("arrow_down", (90, 110, 140)),
    "speed": ("arrow_right", (120, 200, 240)), "strength": ("sword", (200, 50, 40)),
    "trial_omen": ("skull", (60, 170, 200)), "unluck": ("clover_x", (120, 140, 60)),
    "water_breathing": ("bubble", (50, 100, 220)), "weakness": ("sword_x", (80, 90, 80)),
    "weaving": ("web", (220, 220, 220)), "wind_charged": ("swirl", (200, 210, 240)), "wither": ("skull", (40, 40, 40)),
}


def effect_icon(name):
    sym, c = EFFECTS.get(name, ("ring", (200, 200, 200)))
    p = Pen()
    lt, dk = lighten(c, 0.35), darken(c, 0.35)
    if sym in ("heart", "heart_x"):
        p.poly([(8, 14), (2, 8), (2, 4), (5, 2), (8, 4), (11, 2), (14, 4), (14, 8)], c)
        p.dot(4, 4, lt)
        if sym == "heart_x":
            p.line([(5, 5), (11, 11)], dk); p.line([(11, 5), (5, 11)], dk)
    elif sym == "skull":
        p.ell(3, 2, 13, 12, c); p.rect(5, 11, 11, 14, c)
        p.rect(5, 6, 7, 8, (230, 230, 230)); p.rect(9, 6, 11, 8, (230, 230, 230))
    elif sym in ("eye", "eye_x"):
        p.ell(1, 4, 15, 12, (240, 240, 240)); p.ell(5, 5, 11, 11, c); p.ell(7, 7, 9, 9, (10, 10, 10))
        if sym == "eye_x":
            p.line([(2, 2), (14, 14)], (200, 30, 30))
    elif sym == "bubble":
        for (x, y, r) in ((4, 9, 3), (10, 5, 2.5), (11, 11, 2)):
            p.ell(x - r, y - r, x + r, y + r, c); p.dot(x - 1, y - 1, lt)
    elif sym == "ring":
        p.d.ellipse([2 * p.s, 2 * p.s, 14 * p.s - 1, 14 * p.s - 1], outline=rgba_t(c), width=max(1, int(2 * p.s)))
    elif sym == "wave":
        p.line([(1, 9), (4, 6), (8, 9), (12, 6), (15, 9)], c, 2)
    elif sym == "flame":
        p.poly([(8, 1), (13, 9), (11, 14), (5, 14), (3, 9)], c); p.poly([(8, 7), (10, 12), (6, 12)], (250, 230, 120))
    elif sym == "flake":
        p.line([(8, 1), (8, 15)], c); p.line([(2, 4), (14, 12)], c); p.line([(2, 12), (14, 4)], c)
    elif sym == "pick":
        p.line([(3, 14), (11, 6)], (130, 90, 50), 1.5); p.line([(4, 3), (9, 2), (14, 7), (13, 12)], c, 2)
    elif sym == "star":
        p.poly([(8, 1), (10, 6), (15, 7), (11, 10), (12, 15), (8, 12), (4, 15), (5, 10), (1, 7), (6, 6)], c)
    elif sym == "drum":
        p.ell(3, 3, 13, 13, c); p.line([(4, 12), (12, 4)], dk)
    elif sym == "dots":
        for (x, y) in ((4, 4), (10, 5), (6, 10), (11, 11)):
            p.ell(x, y, x + 3, y + 3, c)
    elif sym in ("arrow_up", "arrow_down", "arrow_right"):
        pts = [(8, 1), (14, 8), (10, 8), (10, 15), (6, 15), (6, 8), (2, 8)]
        if sym == "arrow_down":
            pts = [(x, 16 - y) for x, y in pts]
        if sym == "arrow_right":
            pts = [(16 - y, x) for x, y in pts]
        p.poly(pts, c)
    elif sym in ("clover", "clover_x"):
        for (x, y) in ((5, 3), (9, 3), (5, 7), (9, 7)):
            p.ell(x - 1, y - 1, x + 4, y + 4, c)
        p.line([(8, 10), (9, 15)], dk)
        if sym == "clover_x":
            p.line([(2, 2), (14, 14)], (200, 30, 30))
    elif sym == "swirl":
        for r in (6, 4, 2):
            p.d.arc([(8 - r) * p.s, (8 - r) * p.s, (8 + r) * p.s, (8 + r) * p.s], r * 40, r * 40 + 260, fill=rgba_t(c))
    elif sym == "drop":
        p.poly([(8, 1), (13, 9), (11, 14), (5, 14), (3, 9)], c); p.dot(6, 9, lt)
    elif sym == "shield":
        p.poly([(2, 2), (14, 2), (14, 8), (8, 15), (2, 8)], c); p.line([(8, 3), (8, 13)], lt)
    elif sym == "feather":
        p.line([(3, 14), (13, 2)], (180, 180, 180)); p.poly([(5, 11), (12, 2), (14, 4), (7, 13)], c)
    elif sym in ("sword", "sword_x"):
        p.line([(3, 13), (13, 3)], (220, 220, 226), 2); p.line([(3, 9), (7, 13)], (130, 90, 50), 1.5)
        p.ell(1, 12, 5, 16, c)
        if sym == "sword_x":
            p.line([(2, 2), (14, 14)], c)
    elif sym == "web":
        p.line([(1, 1), (15, 15)], c); p.line([(15, 1), (1, 15)], c); p.line([(8, 1), (8, 15)], c)
        p.d.ellipse([4 * p.s, 4 * p.s, 12 * p.s, 12 * p.s], outline=rgba_t(c))
    img = outlined(p.img)
    out = canvas(18, 18)
    out.alpha_composite(img, (1, 1))
    return out


def map_decoration(name):
    p = Pen(8)
    s = 0.5  # Pen works in 16 units; this canvas is 8 px

    def poly(pts, c):
        p.poly(pts, c)
    if name.endswith("_banner"):
        d, c = dye_of(name)
        p.rect(3, 1, 4, 15, (90, 70, 50)); p.rect(4, 2, 13, 10, c)
    elif name in ("player", "player_off_map", "player_off_limits", "frame"):
        c = {"player": (250, 250, 250), "player_off_map": (250, 250, 250), "player_off_limits": (250, 250, 250),
             "frame": (60, 200, 60)}[name]
        if name == "player":
            poly([(8, 1), (14, 15), (8, 11), (2, 15)], c)
        else:
            p.ell(3, 3, 13, 13, c if name != "player_off_limits" else (220, 220, 220))
    elif name in ("red_marker", "blue_marker", "target_point"):
        c = {"red_marker": (220, 30, 30), "blue_marker": (40, 80, 220), "target_point": (220, 30, 30)}[name]
        poly([(8, 2), (14, 14), (2, 14)], c)
    elif name in ("red_x", "target_x"):
        p.line([(2, 2), (14, 14)], (200, 30, 30), 3); p.line([(14, 2), (2, 14)], (200, 30, 30), 3)
    else:
        h = int(hashlib.sha256(name.encode()).hexdigest()[:6], 16)
        c = (80 + h % 150, 60 + (h >> 8) % 150, 40 + (h >> 16) % 150)
        poly([(2, 8), (8, 2), (14, 8)], darken(c, 0.3))
        p.rect(3, 8, 13, 14, c)
        p.rect(7, 10, 9, 14, (40, 30, 20))
    return p.img


def colormap(kind):
    yy, xx = np.mgrid[0:256, 0:256] / 255.0
    temp = 1 - xx
    wet = np.clip((1 - yy) / np.maximum(temp, 1e-3), 0, 1)
    if kind == "grass":
        hot_wet, hot_dry, cold = (70, 170, 60), (190, 180, 80), (110, 160, 130)
    elif kind == "foliage":
        hot_wet, hot_dry, cold = (40, 140, 40), (170, 160, 60), (90, 130, 100)
    else:
        hot_wet, hot_dry, cold = (150, 120, 70), (190, 160, 100), (140, 130, 110)
    hot = np.array(hot_dry)[None, None, :] * (1 - wet[..., None]) + np.array(hot_wet)[None, None, :] * wet[..., None]
    rgb = hot * temp[..., None] + np.array(cold)[None, None, :] * (1 - temp[..., None])
    return to_img(rgb, None)


def misc_textures(tex, rng):
    """Everything in the third pass: returns {path under textures/: png bytes} and counts by folder."""
    files, counts = {}, {}

    def add(rel, img, folder):
        files["textures/" + rel] = png(img)
        counts[folder] = counts.get(folder, 0) + 1

    parts = [k for k in tex if k.startswith("particle/")]
    groups = {}
    for k in parts:
        base = k[9:-4]
        root = base.rsplit("_", 1)[0] if base.rsplit("_", 1)[-1].isdigit() else base
        groups[root] = groups.get(root, 0) + 1
    for k in sorted(parts):
        info = tex[k]
        name = k[9:-4]
        root = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name
        w, h = info["w"], info["h"] // max(1, info.get("frames", 1))
        add(k, particle_img(name, w, h, np.random.default_rng(seed("particle", name)), groups[root]), "particle")
    for k in sorted(t for t in tex if t.startswith("painting/")):
        info = tex[k]
        name = k[9:-4]
        if name == "back":
            img = to_img(p_planks(16, np.random.default_rng(1), WOODS["oak"][0], 0.6), None)
        else:
            img = painting_img(name, info["w"], info["h"], np.random.default_rng(seed("painting", name)))
        add(k, img, "painting")
    for k in sorted(t for t in tex if t.startswith("mob_effect/")):
        add(k, effect_icon(k[11:-4]), "mob_effect")
    for k in sorted(t for t in tex if t.startswith("map/decorations/")):
        add(k, map_decoration(k[16:-4]), "map")
    if "map/map_background.png" in tex:
        bg = to_img(p_grain(64, rng, PAPER, 0.8), None)
        bg = Image.fromarray(np.array(bg), "RGBA")
        d = ImageDraw.Draw(bg); d.rectangle([0, 0, 63, 63], outline=(150, 120, 80, 255), width=2)
        add("map/map_background.png", bg, "map")
    if "map/map_background_checkerboard.png" in tex:
        cb = np.where(((np.arange(128)[:, None] // 8 + np.arange(128)[None, :] // 8) % 2)[..., None] == 0,
                      np.array(PAPER), np.array(darken(PAPER, 0.08)))
        add("map/map_background_checkerboard.png", to_img(cb, None), "map")
    for kind in ("grass", "foliage", "dry_foliage"):
        if f"colormap/{kind}.png" in tex:
            add(f"colormap/{kind}.png", colormap(kind), "colormap")
    env = {}
    if "environment/clouds.png" in tex:
        m = (fbm(256, 16, 3, rng) > 0.55)
        a = np.where(m, 230.0, 0.0)
        env["environment/clouds.png"] = to_img(fill(256, (255, 255, 255)), a)
    if "environment/rain.png" in tex:
        a = np.zeros((256, 64))
        for _ in range(90):
            x, y = rng.integers(0, 64), rng.integers(0, 256)
            a[y:y + 6, x] = 160
        env["environment/rain.png"] = Image.fromarray(np.dstack([np.full((256, 64, 3), 200), a]).astype(np.uint8), "RGBA")
    if "environment/snow.png" in tex:
        a = np.zeros((256, 64))
        for _ in range(160):
            x, y = rng.integers(0, 63), rng.integers(0, 255)
            a[y:y + 2, x:x + 2] = 230
        env["environment/snow.png"] = Image.fromarray(np.dstack([np.full((256, 64, 3), 250), a]).astype(np.uint8), "RGBA")
    if "environment/end_sky.png" in tex:
        env["environment/end_sky.png"] = to_img(shade((40, 26, 50), nz(128, rng) * 0.35), None)
    if "environment/celestial/end_flash.png" in tex:
        yy, xx = np.mgrid[0:64, 0:64]
        r = np.sqrt((xx - 31.5) ** 2 + (yy - 31.5) ** 2) / 32
        env["environment/celestial/end_flash.png"] = to_img(fill(64, (240, 220, 255)), np.clip(1 - r, 0, 1) * 255)
    for rel, img in env.items():
        add(rel, img, "environment")
    return files, counts


# =========================================================== fourth pass: mobs and other entities
# Entity layouts live in the game's code, so the scan keeps only which rectangles of each
# texture are filled. The drawings fill those places with Ember's own colours and details:
# box faces are found from the shape, so each box gets lit faces, and a face where it has one.


def ent_mask(info):
    W, H = info["w"], info["h"]
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in info.get("rects", []):
        m[y0:y1, x0:x1] = True
    return m


def nz2(W, H, rng, base=None, octaves=3):
    R = max(W, H)
    return nz(R, rng, base=base or max(2, R // 8), octaves=octaves)[:H, :W]


def find_boxes(m):
    """Box nets (u, v, w, h, d) as the game lays them out: a top row of 2w x d, under it a side
    row of (2d + 2w) x h. Found from the filled shape alone."""
    H, W = m.shape
    pad = np.zeros((H + 1, W + 1), bool)
    pad[1:, 1:] = m
    integ = np.zeros((H + 1, W + 1), int)
    integ[1:, 1:] = m.cumsum(0).cumsum(1)

    def filled(x, y, w, h):
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
            return -1
        return integ[y + h, x + w] - integ[y, x + w] - integ[y + h, x] + integ[y, x]

    def full(x, y, w, h, k=1.0):
        f = filled(x, y, w, h)
        return f >= 0 and f >= k * w * h

    def empty(x, y, w, h):
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return True
        return filled(x0, y0, x1 - x0, y1 - y0) == 0

    boxes = []
    taken = np.zeros_like(m)
    ys, xs = np.nonzero(m & ~pad[1:, :-1])  # left is empty
    for cy, cx in sorted(zip(ys, xs)):
        if taken[cy, cx]:
            continue
        L = 0
        while cx + L < W and m[cy, cx + L]:
            L += 1
        best = None
        for w in range(max(1, L // 2), 0, -1):
            if 2 * w != L and best:
                break
            for d in range(1, cx + 1):
                u = cx - d
                if not empty(u, cy, d, d):
                    break
                if not full(cx, cy, 2 * w, d, 0.75):
                    break
                sw = 2 * d + 2 * w
                if not full(u, cy + d, sw, 1, 0.8):
                    continue
                if not (full(u, cy + d, d, 1, 0.6) and full(u + d + 2 * w, cy + d, d, 1, 0.6)):
                    continue
                h = 1
                while cy + d + h < H and full(u, cy + d + h, sw, 1, 0.85) and h < 64:
                    h += 1
                if not all(full(x0, cy + d, fw, h, 0.6) for x0, fw in
                           ((u, d), (u + d, w), (u + d + w, d), (u + 2 * d + w, w))):
                    continue
                score = 2 * (2 * w == L) + empty(cx + 2 * w, cy, d, d) + empty(u - 1, cy + d, 1, h) \
                    + empty(u + sw, cy + d, 1, h) + (d > 1) * 0.5
                if not best or score > best[0]:
                    best = (score, (u, cy, w, h, d))
        if best and best[0] >= 2.5:
            u, v, w, h, d = best[1]
            boxes.append(best[1])
            taken[v:v + d, u + d:u + d + 2 * w] = True
            taken[v + d:v + d + h, u:u + 2 * d + 2 * w] = True
    return boxes


TOP, BOTTOM, RIGHT, FRONT, LEFT, BACK = range(6)


def face_maps(W, H, boxes):
    face = np.full((H, W), -1)
    fx = np.zeros((H, W))
    fy = np.zeros((H, W))
    bid = np.full((H, W), -1)
    for i, (u, v, w, h, d) in enumerate(boxes):
        parts = [(TOP, u + d, v, w, d), (BOTTOM, u + d + w, v, w, d), (RIGHT, u, v + d, d, h),
                 (FRONT, u + d, v + d, w, h), (LEFT, u + d + w, v + d, d, h), (BACK, u + 2 * d + w, v + d, w, h)]
        for f, x, y, fw, fh in parts:
            sl = (slice(y, y + fh), slice(x, x + fw))
            face[sl] = f
            bid[sl] = i
            yy, xx = np.mgrid[0:fh, 0:fw]
            fx[sl] = (xx + 0.5) / fw
            fy[sl] = (yy + 0.5) / fh
    return face, fx, fy, bid


FACE_LIGHT = {TOP: 1.12, BOTTOM: 0.78, RIGHT: 0.92, FRONT: 1.0, LEFT: 0.92, BACK: 0.86}


def light_faces(rgb, face, fx, fy, A, edge=0.10):
    out = rgb.copy()
    for f, k in FACE_LIGHT.items():
        sel = face == f
        out[sel] *= k
    side = (face >= RIGHT)
    grad = 1.04 - 0.10 * fy
    out[side] *= grad[side][:, None]
    e = (face >= 0) & ((fx < 0.5 / 16) | (fy < 0.5 / 16))
    H, W = face.shape
    # one-pixel darker rim on every face, so the boxes read in game
    rim = np.zeros((H, W), bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        sh = np.full((H, W), -2)
        ys = slice(max(0, dy), H + min(0, dy))
        yd = slice(max(0, -dy), H + min(0, -dy))
        xs = slice(max(0, dx), W + min(0, dx))
        xd = slice(max(0, -dx), W + min(0, -dx))
        sh[yd, xd] = face[ys, xs]
        rim |= (face >= 0) & (sh != face)
    out[rim | e] *= 1 - edge
    return out


def head_box(boxes, prefer=None):
    if prefer:
        for b in boxes:
            if (b[0], b[1]) == prefer:
                return b
    cands = [b for b in boxes if b[2] >= 2 and b[3] >= 2]
    if not cands:
        return None
    return min(cands, key=lambda b: (b[1], b[0]))


def front_rect(b):
    u, v, w, h, d = b
    return u + d, v + d, w, h


def draw_eyes(rgb, alpha, b, style, col=(20, 20, 24), white=(236, 236, 230), row=0.42, gap=0.22, big=None):
    if not b:
        return
    x, y, w, h = front_rect(b)
    s = big or max(1, round(w / 8))
    ey = y + max(0, min(h - s, round(h * row) - s // 2))
    cx = x + w / 2
    for side in (-1, 1):
        ex = int(round(cx + side * w * gap - s / 2))
        if style == "glow":
            rgb[ey:ey + s, ex:ex + s] = col
        elif style == "big":
            rgb[ey:ey + s, ex:ex + s] = white
            px = ex + (s - 1 if side < 0 else 0) if s > 1 else ex
            rgb[ey:ey + s, px:px + 1] = col
            if s > 1:
                rgb[ey + s - 1:ey + s, px:px + 1] = col
        else:
            rgb[ey:ey + s, ex:ex + s] = col


def draw_snout(rgb, b, c, nostril=(60, 30, 30), wide=0.5, row=0.62, tall=0.28):
    if not b:
        return
    x, y, w, h = front_rect(b)
    sw = max(2, round(w * wide))
    sh = max(1, round(h * tall))
    sx = x + (w - sw) // 2
    sy = y + min(h - sh, round(h * row))
    rgb[sy:sy + sh, sx:sx + sw] = c
    if sw >= 3:
        rgb[sy + sh // 2, sx] = nostril
        rgb[sy + sh // 2, sx + sw - 1] = nostril


def draw_mouth(rgb, b, c, row=0.78, wide=0.5):
    if not b:
        return
    x, y, w, h = front_rect(b)
    mw = max(1, round(w * wide))
    my = y + min(h - 1, round(h * row))
    rgb[my, x + (w - mw) // 2:x + (w - mw) // 2 + mw] = c


def mat_fill(W, H, rng, mat, c, c2, A):
    """Base material over the whole canvas."""
    n = nz2(W, H, rng)
    fine = nz2(W, H, rng, base=max(2, max(W, H) // 2), octaves=2)
    c = C(c)
    if mat == "fur":
        s = n * 0.10 * A + fine * 0.10 * A
    elif mat == "wool":
        s = n * 0.06 * A + fine * 0.16 * A
    elif mat in ("skin", "smooth", "slime", "glow"):
        s = n * 0.06 * A + fine * 0.03 * A
    elif mat == "scale":
        R = max(W, H)
        _, d1, d2 = voronoi(R, max(8, R * R // 24), rng)
        s = (np.clip((d2 - d1)[:H, :W], 0, 1.5) - 0.6) * 0.12 * A + n * 0.05 * A
    elif mat == "stone":
        s = n * 0.12 * A + fine * 0.08 * A
    elif mat == "metal":
        s = n * 0.04 * A + fine * 0.03 * A
    elif mat == "bone":
        s = n * 0.05 * A + fine * 0.05 * A
    elif mat == "feather":
        yy = np.arange(H)[:, None] + np.zeros((1, W))
        s = ((yy % 3) == 0) * -0.06 * A + fine * 0.06 * A + n * 0.05 * A
    elif mat == "wood":
        yy = np.arange(H)[:, None] + np.zeros((1, W))
        s = streak(max(W, H), rng, vertical=False)[:H, :W] * 0.07 * A + ((yy % 4) == 3) * -0.18
    elif mat == "cloth":
        xx, yy = np.meshgrid(np.arange(W), np.arange(H))
        s = (((xx + yy) % 2) * 0.04 - 0.02) * A + n * 0.05 * A
    else:
        s = n * 0.06 * A
    rgb = C(c)[None, None, :] * (1 + s[..., None])
    if c2 is not None and mat in ("fur", "wool", "feather"):
        rgb = rgb * 1.0
    return rgb


def blob_mask(W, H, rng, count, radius):
    R = max(W, H)
    return blobs(R, rng, count, radius)[:H, :W]


# ---- what each mob is made of (Ember's own colour picks)

MOBS = {
    # key: (material, main colour, second colour, eye style, extras)
    "allay": ("glow", (120, 200, 250), (200, 240, 255), "big", ()),
    "armadillo": ("scale", (170, 110, 100), (120, 70, 66), "dot", ("bands",)),
    "axolotl_blue": ("skin", (90, 110, 200), (60, 80, 170), "dot", ()),
    "axolotl_cyan": ("skin", (170, 220, 230), (230, 160, 200), "dot", ()),
    "axolotl_gold": ("skin", (232, 196, 70), (240, 140, 60), "dot", ()),
    "axolotl_lucy": ("skin", (246, 190, 210), (220, 90, 150), "dot", ()),
    "axolotl_wild": ("skin", (120, 92, 70), (200, 170, 110), "dot", ("spots",)),
    "bat": ("fur", (70, 54, 44), (40, 30, 28), "dot", ()),
    "polarbear": ("fur", (238, 238, 230), (210, 210, 200), "dot", ("snout",)),
    "bee": ("fur", (240, 196, 50), (40, 32, 26), "big", ("stripes",)),
    "blaze": ("glow", (250, 200, 60), (220, 110, 20), "glow", ()),
    "breeze": ("glow", (190, 200, 240), (140, 140, 210), "glow", ()),
    "camel": ("fur", (210, 170, 110), (180, 140, 90), "dot", ()),
    "camel_husk": ("fur", (190, 170, 130), (130, 116, 90), "dot", ("spots",)),
    "cat_all_black": ("fur", (36, 34, 40), (60, 58, 66), "glow", ()),
    "cat_black": ("fur", (40, 38, 44), (236, 236, 236), "glow", ("belly",)),
    "cat_british_shorthair": ("fur", (150, 156, 166), (124, 130, 140), "glow", ()),
    "cat_calico": ("fur", (240, 236, 228), (210, 130, 60), "glow", ("patches",)),
    "cat_jellie": ("fur", (226, 226, 222), (90, 90, 96), "glow", ("patches",)),
    "cat_persian": ("fur", (236, 210, 160), (220, 190, 140), "glow", ()),
    "cat_ragdoll": ("fur", (240, 234, 220), (130, 110, 96), "glow", ("points",)),
    "cat_red": ("fur", (224, 140, 60), (240, 190, 120), "glow", ("stripes",)),
    "cat_siamese": ("fur", (236, 222, 196), (90, 70, 60), "glow", ("points",)),
    "cat_tabby": ("fur", (150, 120, 90), (90, 72, 56), "glow", ("stripes",)),
    "cat_white": ("fur", (244, 244, 240), (226, 226, 222), "glow", ()),
    "ocelot": ("fur", (232, 196, 110), (110, 80, 50), "glow", ("spots",)),
    "chicken_cold": ("feather", (200, 190, 180), (150, 130, 120), "dot", ("beak",)),
    "chicken_temperate": ("feather", (244, 244, 240), (230, 230, 226), "dot", ("beak",)),
    "chicken_warm": ("feather", (200, 120, 60), (150, 80, 40), "dot", ("beak",)),
    "copper_golem": ("metal", (196, 108, 80), (160, 80, 60), "none", ()),
    "copper_golem_exposed": ("metal", (168, 126, 104), (140, 100, 80), "none", ()),
    "copper_golem_weathered": ("metal", (108, 150, 116), (80, 120, 90), "none", ()),
    "copper_golem_oxidized": ("metal", (82, 168, 140), (60, 130, 110), "none", ()),
    "cow_cold": ("fur", (190, 150, 110), (240, 236, 226), "dot", ("patches", "snout_light")),
    "cow_temperate": ("fur", (90, 66, 50), (240, 236, 226), "dot", ("patches", "snout_light")),
    "cow_warm": ("fur", (170, 90, 50), (230, 200, 160), "dot", ("snout_light",)),
    "mooshroom_brown": ("fur", (150, 110, 80), (230, 220, 200), "dot", ("patches", "snout_light")),
    "mooshroom_red": ("fur", (170, 30, 30), (236, 230, 226), "dot", ("patches", "snout_light")),
    "creaking": ("wood", (90, 76, 70), (60, 50, 48), "none", ()),
    "creeper": ("skin", (80, 170, 70), (50, 120, 50), "creeper", ("patches",)),
    "dolphin": ("smooth", (130, 150, 170), (220, 226, 232), "dot", ("belly",)),
    "dragon": ("scale", (34, 30, 40), (60, 50, 70), "none", ()),
    "dragon_exploding": ("glow", (240, 220, 250), (200, 160, 230), "none", ()),
    "enderman": ("skin", (24, 22, 28), (36, 32, 42), "none", ()),
    "endermite": ("chitin", (60, 50, 70), (120, 90, 150), "dot", ()),
    "fox": ("fur", (226, 120, 50), (244, 236, 224), "dot", ("belly", "snout_light")),
    "fox_snow": ("fur", (240, 240, 244), (210, 214, 224), "dot", ("snout_light",)),
    "frog_cold": ("skin", (110, 160, 120), (210, 220, 200), "big", ("belly",)),
    "frog_temperate": ("skin", (200, 130, 70), (236, 210, 170), "big", ("belly",)),
    "frog_warm": ("skin", (210, 210, 200), (180, 120, 100), "big", ("belly",)),
    "ghast": ("smooth", (240, 240, 240), (200, 200, 204), "ghast", ()),
    "ghast_shooting": ("smooth", (240, 240, 240), (200, 200, 204), "ghast_open", ()),
    "happy_ghast": ("smooth", (246, 246, 246), (210, 210, 214), "happy", ()),
    "goat": ("fur", (236, 232, 222), (200, 192, 176), "dot", ("snout_light",)),
    "guardian": ("scale", (90, 140, 130), (220, 120, 60), "guardian", ()),
    "guardian_elder": ("scale", (200, 196, 180), (150, 130, 160), "guardian", ()),
    "hoglin": ("fur", (170, 110, 90), (120, 70, 60), "dot", ("snout",)),
    "zoglin": ("fur", (190, 140, 140), (120, 160, 110), "glow_red", ("snout",)),
    "horse_black": ("fur", (40, 36, 38), (60, 54, 56), "dot", ("mane",)),
    "horse_brown": ("fur", (120, 80, 50), (60, 40, 30), "dot", ("mane",)),
    "horse_chestnut": ("fur", (160, 90, 50), (120, 60, 30), "dot", ("mane",)),
    "horse_creamy": ("fur", (220, 190, 140), (190, 160, 110), "dot", ("mane",)),
    "horse_darkbrown": ("fur", (80, 54, 40), (40, 28, 22), "dot", ("mane",)),
    "horse_gray": ("fur", (130, 130, 134), (80, 80, 84), "dot", ("mane",)),
    "horse_white": ("fur", (236, 234, 228), (200, 196, 188), "dot", ("mane",)),
    "horse_skeleton": ("bone", (220, 216, 200), (150, 146, 136), "socket", ()),
    "horse_zombie": ("skin", (90, 130, 80), (60, 90, 56), "dot", ("patches",)),
    "donkey": ("fur", (130, 116, 104), (220, 214, 204), "dot", ("snout_light",)),
    "mule": ("fur", (100, 70, 50), (60, 40, 30), "dot", ("mane",)),
    "iron_golem": ("stone", (210, 206, 196), (110, 150, 80), "glow_red", ("vines",)),
    "llama_brown": ("fur", (150, 110, 80), (120, 84, 60), "dot", ()),
    "llama_creamy": ("fur", (230, 210, 170), (200, 180, 140), "dot", ()),
    "llama_gray": ("fur", (150, 146, 140), (120, 116, 110), "dot", ()),
    "llama_white": ("fur", (240, 238, 232), (214, 210, 204), "dot", ()),
    "magmacube": ("slime", (90, 30, 20), (250, 160, 40), "glow", ("cracks",)),
    "nautilus": ("smooth", (220, 210, 190), (190, 110, 70), "dot", ("stripes",)),
    "zombie_nautilus": ("smooth", (120, 150, 120), (80, 110, 90), "glow", ("patches",)),
    "zombie_nautilus_coral": ("smooth", (230, 110, 140), (240, 200, 80), "dot", ("spots",)),
    "panda": ("fur", (240, 240, 236), (34, 34, 38), "panda", ()),
    "panda_brown": ("fur", (230, 216, 196), (120, 84, 56), "panda", ()),
    "parrot_blue": ("feather", (60, 100, 220), (240, 200, 60), "dot", ("beak",)),
    "parrot_green": ("feather", (90, 190, 60), (240, 80, 60), "dot", ("beak",)),
    "parrot_grey": ("feather", (180, 180, 184), (220, 70, 60), "dot", ("beak",)),
    "parrot_red_blue": ("feather", (220, 40, 40), (60, 100, 220), "dot", ("beak",)),
    "parrot_yellow_blue": ("feather", (240, 210, 60), (60, 140, 220), "dot", ("beak",)),
    "phantom": ("skin", (70, 80, 120), (110, 130, 170), "none", ()),
    "pig_cold": ("skin", (220, 170, 160), (240, 210, 200), "dot", ("snout", "patches")),
    "pig_temperate": ("skin", (240, 166, 170), (230, 140, 150), "dot", ("snout",)),
    "pig_warm": ("skin", (180, 110, 90), (120, 70, 60), "dot", ("snout", "spots")),
    "piglin": ("skin", (226, 156, 150), (190, 110, 100), "dot", ("snout",)),
    "piglin_brute": ("skin", (216, 146, 140), (120, 100, 80), "dot", ("snout",)),
    "zombified_piglin": ("skin", (220, 150, 150), (120, 170, 100), "dot", ("snout", "patches")),
    "rabbit_black": ("fur", (40, 38, 40), (70, 66, 70), "dot", ()),
    "rabbit_brown": ("fur", (140, 100, 70), (200, 170, 140), "dot", ("belly",)),
    "rabbit_caerbannog": ("fur", (244, 244, 244), (200, 30, 30), "glow_red", ()),
    "rabbit_gold": ("fur", (230, 196, 120), (250, 230, 190), "dot", ("belly",)),
    "rabbit_salt": ("fur", (180, 160, 140), (240, 240, 236), "dot", ("patches",)),
    "rabbit_toast": ("fur", (240, 236, 230), (60, 50, 46), "dot", ("patches",)),
    "rabbit_white": ("fur", (246, 246, 244), (230, 226, 224), "glow_red", ()),
    "rabbit_white_splotched": ("fur", (246, 246, 244), (60, 56, 56), "dot", ("patches",)),
    "ravager": ("fur", (90, 86, 80), (60, 56, 52), "dot", ("snout",)),
    "sheep": ("skin", (220, 200, 190), (230, 214, 204), "dot", ()),
    "silverfish": ("chitin", (150, 150, 156), (110, 110, 116), "dot", ("bands",)),
    "slime": ("slime", (110, 190, 90), (70, 140, 60), "dot", ()),
    "sniffer": ("fur", (150, 60, 40), (80, 150, 80), "dot", ("snout",)),
    "snifflet": ("fur", (190, 90, 60), (110, 170, 90), "dot", ("snout",)),
    "snow_golem": ("wool", (246, 248, 250), (230, 120, 30), "coal", ()),
    "spider": ("fur", (60, 50, 46), (40, 32, 30), "none", ()),
    "cave_spider": ("fur", (30, 70, 80), (20, 50, 56), "none", ()),
    "squid": ("smooth", (50, 70, 110), (80, 100, 150), "big", ()),
    "glow_squid": ("glow", (40, 150, 150), (120, 240, 200), "big", ("spots",)),
    "strider": ("skin", (170, 50, 40), (110, 30, 30), "dot", ()),
    "strider_cold": ("skin", (120, 100, 140), (80, 66, 100), "dot", ()),
    "sulfur_cube": ("slime", (226, 214, 80), (180, 170, 50), "dot", ()),
    "tadpole": ("smooth", (80, 60, 50), (50, 40, 36), "dot", ()),
    "turtle": ("scale", (70, 140, 70), (150, 120, 70), "dot", ("shell",)),
    "warden": ("skin", (24, 50, 60), (60, 120, 130), "none", ("spots",)),
    "witch": ("skin", (140, 170, 110), (60, 40, 70), "dot", ()),
    "wither": ("bone", (40, 40, 44), (70, 70, 74), "glow_blue", ()),
    "wolf": ("fur", (210, 206, 200), (170, 160, 150), "dot", ("snout_dark",)),
    "wolf_ashen": ("fur", (170, 170, 176), (220, 220, 222), "dot", ("snout_dark",)),
    "wolf_black": ("fur", (40, 38, 40), (110, 100, 96), "dot", ()),
    "wolf_chestnut": ("fur", (150, 90, 60), (230, 210, 190), "dot", ("belly",)),
    "wolf_rusty": ("fur", (190, 100, 50), (220, 190, 150), "dot", ("belly",)),
    "wolf_snowy": ("fur", (246, 246, 248), (220, 222, 230), "dot", ("snout_dark",)),
    "wolf_spotted": ("fur", (220, 210, 190), (140, 100, 60), "dot", ("patches",)),
    "wolf_striped": ("fur", (190, 160, 110), (90, 70, 50), "dot", ("stripes",)),
    "wolf_woods": ("fur", (110, 84, 60), (200, 180, 150), "dot", ("belly",)),
    "vex": ("glow", (190, 210, 230), (150, 170, 200), "glow_red", ()),
    "evoker_fangs": ("bone", (200, 196, 180), (110, 100, 90), "none", ()),
    "endermite": ("chitin", (60, 50, 70), (120, 90, 150), "dot", ()),
    "fish_cod": ("scale", (170, 150, 110), (220, 210, 190), "dot", ("belly",)),
    "fish_salmon": ("scale", (170, 80, 70), (240, 160, 130), "dot", ("belly",)),
    "fish_pufferfish": ("skin", (230, 200, 70), (240, 240, 220), "big", ("spots",)),
    "fish_tropical": ("scale", (240, 240, 240), (220, 220, 220), "dot", ()),
    "bogged": ("bone", (190, 196, 170), (90, 120, 70), "socket", ("moss",)),
    "parched": ("bone", (226, 206, 160), (170, 140, 100), "socket", ()),
}


def mob_key(path):
    """entity/<folder>/<name>.png -> a MOBS key (without _baby, _angry, _tame and so on)."""
    parts = path[7:-4].split("/")
    name = parts[-1]
    for suf in ("_baby",):
        if name.endswith(suf):
            name = name[: -len(suf)]
    for suf in ("_angry_nectar", "_nectar", "_angry", "_tame", "_sleep", "_charging", "_shooting_b"):
        if name.endswith(suf) and name[: -len(suf)] in MOBS:
            return name[: -len(suf)]
    if name in MOBS:
        return name
    if parts[0] == "fish":
        return "fish_" + name.split("_")[0]
    if name.startswith("wolf") and "wolf_" + name[5:].split("_")[0] in MOBS:
        return "wolf_" + name[5:].split("_")[0]
    if name.startswith("wolf"):
        return "wolf"
    for k in sorted(MOBS, key=len, reverse=True):
        if name.startswith(k):
            return k
    return parts[0] if parts[0] in MOBS else None


def paint_mob(path, info, rng, A, tex):
    key = mob_key(path)
    spec = MOBS.get(key)
    if not spec:
        return None
    mat, c, c2, eyes, extras = spec
    W, H = info["w"], info["h"]
    m = ent_mask(info)
    boxes = find_boxes(m)
    face, fx, fy, bid = face_maps(W, H, boxes)
    rgb = mat_fill(W, H, rng, "fur" if mat == "chitin" else mat, c, c2, A)
    name = path.split("/")[-1][:-4]
    if "patches" in extras:
        pm = blob_mask(W, H, rng, max(3, W * H // 500), max(2, W / 14))
        rgb[pm] = (rgb[pm] / C(c)) * C(c2)
    if "spots" in extras:
        pm = blob_mask(W, H, rng, max(6, W * H // 160), max(1, W / 40))
        rgb[pm] = (rgb[pm] / C(c)) * C(c2)
    if "stripes" in extras or "bands" in extras:
        xx, yy = np.meshgrid(np.arange(W), np.arange(H))
        period = max(3, W // 16)
        sel = (face >= RIGHT) & (((yy - 0) // max(1, period // 2)) % 2 == 1) if "bands" in extras \
            else (face >= 0) & (((xx + (fy * 4).astype(int)) // period) % 2 == 1) & (fy > 0.2)
        rgb[sel] = (rgb[sel] / C(c)) * C(c2)
    if "belly" in extras:
        sel = (face == BOTTOM) | ((face >= RIGHT) & (fy > 0.72))
        rgb[sel] = mix_arr(rgb[sel], C(c2), 0.75)
    if "points" in extras:
        hb = head_box(boxes)
        sel = (face >= 0) & (fy > 0.75)
        rgb[sel] = mix_arr(rgb[sel], C(c2), 0.7)
        if hb:
            x, y, w, h = front_rect(hb)
            rgb[y + h // 2:y + h, x:x + w] = mix_arr(rgb[y + h // 2:y + h, x:x + w], C(c2), 0.6)
    if eyes == "panda":
        hb1 = head_box(boxes)
        for b in boxes:
            if b is not hb1 and (b[3] >= 1.2 * b[2] and b[2] <= W // 8 or max(b[2], b[3], b[4]) <= 2):
                u, v, w, h, d = b
                rgb[v:v + d + h, u:u + 2 * d + 2 * w] = (rgb[v:v + d + h, u:u + 2 * d + 2 * w] / C(c)) * C(c2)
    if "mane" in extras:
        sel = (face == TOP) & (bid >= 0)
        rgb[sel] = mix_arr(rgb[sel], C(c2), 0.6)
    if "moss" in extras:
        pm = blob_mask(W, H, rng, max(4, W * H // 300), max(1, W / 30))
        rgb[pm] = mix_arr(rgb[pm], C(c2), 0.8)
    if "vines" in extras:
        xx, yy = np.meshgrid(np.arange(W), np.arange(H))
        vine = (np.abs(np.sin(xx * 0.7 + rng.random() * 6) * 3 + 6 - (yy % 24)) < 0.9) & (rng.random((H, W)) < 0.7)
        rgb[vine] = C(c2)
    if "cracks" in extras:
        cr = cracks_mask(W, H, rng, max(4, W * H // 200))
        rgb[cr] = C(c2)
    if mat == "bone":
        sel = (face >= RIGHT) & ((np.round(fy * 12) % 4) == 0)
        rgb[sel] *= 0.82
    hb0 = head_box(boxes, {"spider": (32, 4), "cave_spider": (32, 4)}.get(key))
    for b in boxes:
        u, v, w, h, d = b
        if b is hb0 or max(w, h, d) > 4 or w * h * d > 16:
            continue
        near = hb0 and v <= hb0[1] + hb0[4] + hb0[3] + 2
        if "beak" in extras and near:
            col = (236, 170, 40) if w >= 3 or d >= 2 and h <= 2 else (210, 50, 40)
            rgb[v:v + d + h, u:u + 2 * d + 2 * w] = col
        elif ("snout" in extras or "snout_light" in extras) and d <= 2 and w >= 3 and h <= 4:
            rgb[v:v + d + h, u:u + 2 * d + 2 * w] = lighten(c2, 0.1) if "snout_light" in extras else darken(c, 0.1)
            if w >= 3:
                rgb[v + d + h // 2, u + d] = darken(c, 0.6)
                rgb[v + d + h // 2, u + d + w - 1] = darken(c, 0.6)
    rgb = light_faces(rgb, face, fx, fy, A, edge=0.10)
    # face details
    prefer = {"spider": (32, 4), "cave_spider": (32, 4)}.get(key)
    hb = head_box(boxes, prefer)
    lid = None
    for f in (path[:-4] + "_eyes.png", os.path.dirname(path) + "/" + key + "_eyes.png",
              os.path.dirname(path) + "/spider_eyes.png" if "spider" in key else None,
              "entity/enderdragon/dragon_eyes.png" if key == "dragon" else None):
        if f and f in tex and f != path and "rects" in tex[f]:
            lid = tex[f]
            break
    if lid and lid["w"] == W and lid["h"] == H:
        em = ent_mask(lid)
        rgb[em] = C((200, 80, 210)) if key in ("enderman", "dragon") else C((220, 40, 40)) \
            if "spider" in key else C((140, 220, 240))
    elif hb:
        if "snout" in extras:
            draw_snout(rgb, hb, darken(c, 0.12) if mat != "skin" else lighten(c2, 0.1), nostril=darken(c, 0.6))
        if "snout_light" in extras:
            draw_snout(rgb, hb, lighten(c2, 0.05), nostril=darken(c2, 0.6), wide=0.6, tall=0.32)
        if "snout_dark" in extras:
            draw_snout(rgb, hb, darken(c, 0.35), nostril=(20, 20, 20), wide=0.3, row=0.58, tall=0.2)
        if "beak" in extras:
            draw_snout(rgb, hb, (236, 170, 40), nostril=(150, 90, 20), wide=0.5, row=0.55, tall=0.2)
        angry = "angry" in name
        if eyes == "dot":
            draw_eyes(rgb, None, hb, "dot", (200, 40, 30) if angry else (24, 22, 24))
        elif eyes == "big":
            draw_eyes(rgb, None, hb, "big", (200, 40, 30) if angry else (24, 22, 24))
        elif eyes == "glow":
            draw_eyes(rgb, None, hb, "glow", (120, 230, 90) if mat == "fur" else (250, 200, 60))
        elif eyes == "glow_red":
            draw_eyes(rgb, None, hb, "glow", (230, 50, 40))
        elif eyes == "glow_blue":
            draw_eyes(rgb, None, hb, "glow", (120, 200, 250))
        elif eyes == "socket":
            draw_eyes(rgb, None, hb, "dot", (30, 30, 34), gap=0.2, big=max(1, round(hb[2] / 4)))
        elif eyes == "coal":
            draw_eyes(rgb, None, hb, "dot", (30, 30, 34))
            draw_mouth(rgb, hb, (30, 30, 34))
        elif eyes == "creeper":
            draw_eyes(rgb, None, hb, "dot", (24, 30, 24), row=0.38, gap=0.22, big=max(1, hb[2] // 4))
            x, y, w, h = front_rect(hb)
            s = max(1, w // 8)
            rgb[y + round(h * 0.55):y + round(h * 0.9), x + w // 2 - s:x + w // 2 + s] = (24, 30, 24)
        elif eyes in ("ghast", "ghast_open", "happy"):
            x, y, w, h = front_rect(hb)
            s = max(1, w // 8)
            for sx in (x + w // 4 - s // 2, x + 3 * w // 4 - s // 2):
                rgb[y + h // 3:y + h // 3 + (2 * s if eyes == "ghast_open" else s), sx:sx + s] = (40, 40, 44)
            mh = 3 * s if eyes == "ghast_open" else s
            if eyes == "happy":
                rgb[y + 2 * h // 3, x + w // 3:x + 2 * w // 3] = (40, 40, 44)
                rgb[y + h // 2:y + h // 2 + s, x + w // 8:x + w // 8 + 2 * s] = (240, 160, 170)
                rgb[y + h // 2:y + h // 2 + s, x + 7 * w // 8 - 2 * s:x + 7 * w // 8] = (240, 160, 170)
            else:
                rgb[y + 3 * h // 5:y + 3 * h // 5 + mh, x + w // 3:x + 2 * w // 3] = (40, 40, 44)
        elif eyes == "panda":
            x, y, w, h = front_rect(hb)
            s = max(2, w // 4)
            for sx in (x + w // 4 - s // 2, x + 3 * w // 4 - s // 2):
                rgb[y + h // 3:y + h // 3 + s, sx:sx + s] = darken(c2, 0.1)
            draw_eyes(rgb, None, hb, "dot", (236, 236, 236) if c2[0] < 100 else (20, 20, 20), row=0.42)
            draw_snout(rgb, hb, lighten(c, 0.05), nostril=(20, 20, 20), wide=0.3, row=0.62, tall=0.2)
        elif eyes == "guardian":
            x, y, w, h = front_rect(hb)
            s = max(2, w // 4)
            rgb[y + h // 2 - s // 2:y + h // 2 + s - s // 2, x + w // 2 - s // 2:x + w // 2 + s - s // 2] = (240, 236, 220)
            rgb[y + h // 2 - 1:y + h // 2 + 1, x + w // 2 - 1:x + w // 2 + 1] = (200, 60, 50)
    alpha = np.where(m, 255.0, 0.0)
    if mat == "slime" and info.get("soft", 0) > 0.3:
        alpha = np.where(m, 170.0, 0.0)
    if mat == "glow" and info.get("soft", 0) > 0.3:
        alpha = np.where(m, 200.0, 0.0)
    return rgb, alpha


def mix_arr(a, c, t):
    return a * (1 - t) + c * t


def cracks_mask(W, H, rng, n):
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    for _ in range(n):
        x, y = rng.random() * W, rng.random() * H
        pts = [(x, y)]
        for _ in range(int(rng.integers(2, 5))):
            x += (rng.random() - 0.5) * W / 8
            y += (rng.random() - 0.5) * H / 8
            pts.append((x, y))
        d.line(pts, fill=255, width=1)
    return np.array(img) > 0


# ---- people-shaped models: the player, zombies, skeletons, armour

PEOPLE = {  # skin, hair, shirt, trousers, shoes (Ember's own characters)
    "steve": ((200, 150, 110), (60, 40, 26), (50, 120, 170), (60, 60, 120), (60, 50, 44)),
    "alex": ((236, 196, 160), (210, 110, 40), (90, 150, 70), (110, 80, 50), (70, 54, 40)),
    "ari": ((220, 170, 130), (40, 30, 26), (220, 190, 70), (70, 90, 140), (40, 40, 44)),
    "efe": ((120, 80, 56), (30, 24, 22), (200, 80, 70), (60, 60, 66), (230, 230, 230)),
    "kai": ((210, 160, 120), (24, 24, 26), (70, 70, 80), (40, 90, 120), (200, 60, 50)),
    "makena": ((100, 66, 48), (40, 30, 28), (240, 150, 50), (90, 60, 120), (60, 40, 30)),
    "noor": ((180, 130, 96), (34, 26, 24), (120, 60, 130), (50, 50, 60), (110, 80, 60)),
    "sunny": ((240, 210, 180), (240, 200, 100), (250, 220, 120), (70, 130, 190), (240, 240, 240)),
    "zuri": ((90, 60, 44), (20, 18, 20), (60, 170, 150), (230, 220, 200), (180, 120, 60)),
    "zombie": ((90, 140, 90), (60, 100, 64), (40, 130, 150), (70, 60, 110), (60, 60, 66)),
    "husk": ((190, 170, 120), (140, 120, 80), (150, 130, 90), (110, 96, 70), (90, 80, 60)),
    "drowned": ((80, 150, 150), (50, 110, 110), (90, 120, 110), (60, 90, 100), (50, 70, 70)),
    "frostbite": ((160, 200, 220), (110, 150, 180), (100, 130, 160), (70, 90, 120), (60, 70, 90)),
    "armorstand": ((164, 132, 80),) * 5,
}


def humanoid_regions(W, H):
    """Name each pixel of the standard 64-wide people layout (64x32 or 64x64)."""
    s = W / 64.0
    reg = np.full((H, W), "", dtype=object)

    def put_(x, y, w, h, n):
        reg[int(y * s):int((y + h) * s), int(x * s):int((x + w) * s)] = n
    put_(0, 0, 32, 16, "head")
    put_(32, 0, 32, 16, "hat")
    put_(16, 16, 24, 16, "body")
    put_(0, 16, 16, 16, "leg")
    put_(40, 16, 16, 16, "arm")
    if H >= W:
        put_(16, 32, 24, 16, "jacket")
        put_(0, 32, 16, 16, "legx")
        put_(40, 32, 16, 16, "armx")
        put_(16, 48, 16, 16, "leg")
        put_(0, 48, 16, 16, "legx")
        put_(32, 48, 16, 16, "arm")
        put_(48, 48, 16, 16, "armx")
    return reg


def person_boxes(W, H, slim=False, thin=False):
    s = W // 64
    a = 3 if slim else 2 if thin else 4
    lim = 2 if thin else 4
    bx = [(0, 0, 8, 8, 8), (32, 0, 8, 8, 8), (16, 16, 8, 12, 4), (40, 16, a, 12, lim), (0, 16, lim, 12, lim)]
    if H >= W:
        bx += [(16, 32, 8, 12, 4), (40, 32, a, 12, 4), (0, 32, 4, 12, 4), (16, 48, 4, 12, 4),
               (0, 48, 4, 12, 4), (32, 48, a, 12, 4), (48, 48, a, 12, 4)]
    return [tuple(v * s for v in b) for b in bx]


def paint_person(path, info, rng, A, look, skeleton=False):
    W, H = info["w"], info["h"]
    m = ent_mask(info)
    boxes = person_boxes(W, H, slim="/slim/" in path, thin=skeleton and H < W)
    face, fx, fy, bid = face_maps(W, H, boxes)
    reg = humanoid_regions(W, H)
    skin, hair, shirt, pants, shoes = [C(x) for x in look]
    rgb = np.zeros((H, W, 3)) + skin
    n = nz2(W, H, rng)[..., None]
    if skeleton:
        rgb = rgb * (1 + n * 0.05 * A)
        sel = (face >= RIGHT) & ((np.round(fy * 12) % 4) == 0)
        rgb[sel] *= 0.8
    else:
        isbody = (reg == "body") | (reg == "jacket")
        rgb[isbody] = shirt
        rgb[(reg == "arm") | (reg == "armx")] = skin
        sleeve = ((reg == "arm") | (reg == "armx")) & (face >= RIGHT) & (fy < 0.3)
        rgb[sleeve] = shirt
        top_arm = ((reg == "arm") | (reg == "armx")) & (face == TOP)
        rgb[top_arm] = shirt
        legs = (reg == "leg") | (reg == "legx")
        rgb[legs] = pants
        rgb[legs & (((face >= RIGHT) & (fy > 0.8)) | (face == BOTTOM))] = shoes
        head = (reg == "head") | (reg == "hat")
        rgb[head & ((face == TOP) | (face == BACK) | ((face >= RIGHT) & (fy < 0.25)))] = hair
        rgb[(reg == "hat") & (face == FRONT) & (fy >= 0.25)] = hair
        rgb = rgb * (1 + n * 0.05 * A)
        # a belt and a collar
        rgb[isbody & (face >= RIGHT) & (np.abs(fy - 0.68) < 0.04)] = pants * 0.6
    rgb = light_faces(rgb, face, fx, fy, A, edge=0.08)
    hb = head_box(boxes, (0, 0))
    if hb and (reg[hb[1] + hb[4], hb[0] + hb[4]] == "head"):
        x, y, w, h = front_rect(hb)
        if skeleton:
            draw_eyes(rgb, None, hb, "dot", (34, 32, 34), row=0.45, gap=0.22, big=max(1, w // 4))
            rgb[y + round(h * 0.62), x + w // 2] = (50, 46, 46)
            rgb[y + round(h * 0.8), x + w // 4:x + 3 * w // 4] = (80, 76, 72)
        else:
            draw_eyes(rgb, None, hb, "big", (40, 60, 110), row=0.52, gap=0.22)
            draw_mouth(rgb, hb, darken(tuple(skin), 0.35), row=0.78, wide=0.3)
            rgb[y:y + max(1, h // 8 + 1), x:x + w] = hair
    alpha = np.where(m, 255.0, 0.0)
    return rgb, alpha


ARMOR_C = {"leather": (200, 200, 200), "chainmail": (160, 162, 168), "iron": (220, 222, 226),
           "gold": (240, 200, 70), "diamond": (90, 220, 210), "netherite": (70, 64, 70), "copper": (214, 124, 90),
           "turtle_scute": (90, 160, 80), "armadillo_scute": (180, 120, 110)}


def paint_armor(path, info, rng, A):
    name = path.split("/")[-1][:-4]
    W, H = info["w"], info["h"]
    m = ent_mask(info)
    boxes = find_boxes(m)
    face, fx, fy, bid = face_maps(W, H, boxes)
    overlay = name.endswith("_overlay")
    base = name.replace("_overlay", "")
    c = ARMOR_C.get(base, (180, 180, 180))
    if overlay:
        c = (120, 84, 54) if base == "leather" else lighten(c, 0.3)
    rgb = mat_fill(W, H, rng, "metal", c, None, A)
    alpha = np.where(m, 255.0, 0.0)
    if base == "chainmail":
        xx, yy = np.meshgrid(np.arange(W), np.arange(H))
        holes = ((xx % 2) == 1) & ((yy % 2) == 1)
        alpha[holes & m] = 0
    if base in ("leather",) and not overlay:
        rgb = mat_fill(W, H, rng, "cloth", c, None, A)
    if base in ("turtle_scute", "armadillo_scute"):
        rgb = mat_fill(W, H, rng, "scale", c, None, A)
    # plates: a lighter rim at the top of every side face and rivets at the corners
    sel = (face >= RIGHT) & (fy < 0.12)
    rgb[sel] *= 1.12
    sel = (face >= RIGHT) & (fy > 0.9)
    rgb[sel] *= 0.85
    rgb = light_faces(rgb, face, fx, fy, A, edge=0.14)
    return rgb, alpha


# ---- villagers and illagers (head 8x10x8 at the top left)

VILLAGER_TYPE = {"desert": (214, 186, 120), "jungle": (90, 120, 60), "plains": (130, 96, 64),
                 "savanna": (190, 110, 60), "snow": (230, 236, 244), "swamp": (70, 100, 80), "taiga": (80, 60, 50)}
PROFESSION = {"armorer": (60, 60, 66), "butcher": (240, 240, 240), "cartographer": (220, 210, 170),
              "cleric": (130, 60, 140), "farmer": (220, 180, 90), "fisherman": (220, 190, 120),
              "fletcher": (110, 140, 70), "leatherworker": (150, 90, 50), "librarian": (240, 236, 220),
              "mason": (110, 110, 116), "nitwit": (60, 130, 60), "shepherd": (240, 240, 240),
              "toolsmith": (40, 40, 44), "weaponsmith": (50, 50, 54)}
LEVEL = {"stone": (130, 130, 134), "iron": (230, 230, 232), "gold": (246, 206, 60),
         "emerald": (60, 210, 110), "diamond": (90, 230, 230)}
ILLAGER = {"evoker": ((150, 156, 156), (30, 30, 36), (230, 200, 60)),
           "illusioner": ((150, 156, 156), (40, 70, 140), (200, 200, 210)),
           "pillager": ((150, 156, 156), (90, 70, 60), (60, 60, 66)),
           "vindicator": ((150, 156, 156), (60, 60, 70), (120, 30, 30)),
           "wandering_trader": ((210, 160, 120), (40, 90, 170), (220, 190, 80)),
           "witch": ((140, 170, 110), (70, 40, 90), (60, 100, 50)),
           "villager": ((190, 140, 100), (130, 96, 64), (110, 80, 50)),
           "zombie_villager": ((90, 140, 90), (80, 100, 70), (60, 80, 60))}


def paint_villager(path, info, rng, A, tex):
    parts = path[7:-4].split("/")
    name = parts[-1]
    W, H = info["w"], info["h"]
    m = ent_mask(info)
    boxes = find_boxes(m)
    face, fx, fy, bid = face_maps(W, H, boxes)
    zombie = parts[0] == "zombie_villager"
    folder = parts[1] if len(parts) > 2 else ""
    if folder in ("type", "baby") or folder == "":
        if folder == "type":
            c = VILLAGER_TYPE.get(name, (130, 96, 64))
            mat = "cloth"
        elif folder == "baby":
            c = VILLAGER_TYPE.get(name, (130, 96, 64))
            mat = "cloth"
        else:
            key = parts[0] if parts[0] in ILLAGER else name if name in ILLAGER else \
                ("zombie_villager" if zombie else "villager")
            skin, robe, accent = ILLAGER.get(key, ILLAGER["villager"])
            rgb = mat_fill(W, H, rng, "cloth", robe, None, A)
            hb = head_box(boxes, (0, 0))
            if hb:
                u, v, w, h, d = hb
                rgb[v:v + d + h, u:u + 2 * d + 2 * w] = skin
                # nose: the small box just right of the head
                for b in boxes:
                    if b is not hb and b[1] == 0 and b[0] > u + 2 * d + 2 * w - 1 and b[2] <= 3:
                        bu, bv, bw, bh, bd = b
                        rgb[bv:bv + bd + bh, bu:bu + 2 * bd + 2 * bw] = darken(skin, 0.08)
            sel = (face >= RIGHT) & (fy > 0.9) & (bid >= 0)
            rgb[sel] = mix_arr(rgb[sel], C(accent), 0.8)
            rgb = rgb * (1 + nz2(W, H, rng)[..., None] * 0.05 * A)
            rgb = light_faces(rgb, face, fx, fy, A, edge=0.09)
            if hb:
                draw_eyes(rgb, None, hb, "big", (60, 140, 70) if not zombie else (200, 60, 40), row=0.48, gap=0.2)
                x, y, w, h = front_rect(hb)
                rgb[y + round(h * 0.25), x + 1:x + w - 1] = darken(skin, 0.4)  # brow
            return rgb, np.where(m, 255.0, 0.0)
    elif folder == "profession":
        c = PROFESSION.get(name, (120, 120, 120))
        mat = "cloth"
    elif folder == "profession_level":
        c = LEVEL.get(name, (200, 200, 200))
        mat = "metal"
    else:
        c, mat = (130, 100, 70), "cloth"
    if zombie:
        c = mix(c, (90, 120, 80), 0.25)
    rgb = mat_fill(W, H, rng, mat, c, None, A)
    rgb = light_faces(rgb, face, fx, fy, A, edge=0.12)
    return rgb, np.where(m, 255.0, 0.0)


# ---- things that aren't animals

def paint_material(info, rng, A, mat, c, c2=None, edge=0.14, alpha_v=255.0):
    W, H = info["w"], info["h"]
    m = ent_mask(info)
    boxes = find_boxes(m)
    face, fx, fy, bid = face_maps(W, H, boxes)
    if mat == "planks":
        rgb = mat_fill(W, H, rng, "wood", c, None, A)
    else:
        rgb = mat_fill(W, H, rng, mat, c, c2, A)
    rgb = light_faces(rgb, face, fx, fy, A, edge=edge)
    return rgb, np.where(m, alpha_v, 0.0), (m, boxes, face, fx, fy)


def chest_colours(name):
    if name.startswith("copper"):
        st = name.split("_")[1] if "_" in name and name.split("_")[1] in ("exposed", "weathered", "oxidized") else ""
        c = COPPER_STAGES.get(st + "_" if st else "", COPPER_STAGES[""])
        return "metal", c, darken(c, 0.4)
    if name.startswith("christmas"):
        return "wood", (180, 40, 40), (240, 230, 220)
    if name.startswith("ender"):
        return "stone", (30, 44, 44), (60, 160, 140)
    if name.startswith("trapped"):
        return "wood", (150, 110, 64), (200, 60, 50)
    return "wood", (160, 120, 70), (200, 200, 206)


def unit_pattern(name, w, h):
    """Ember's own banner and shield patterns as a 0/1 mask of w x h."""
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx + 0.5) / w
    v = (yy + 0.5) / h
    t = 1.0 / 3
    f = {
        "base": u >= 0,
        "border": (u < 0.1) | (u > 0.9) | (v < 0.06) | (v > 0.94),
        "curly_border": ((u < 0.12) | (u > 0.88) | (v < 0.07) | (v > 0.93)) & (((xx + yy) % 4) < 2),
        "bricks": ((yy % 4) == 0) | (((xx + (yy // 4) % 2 * 3) % 6) == 0),
        "circle": ((u - 0.5) ** 2 * (w / h) ** 2 * 4 + (v - 0.5) ** 2 * 4) < 0.08,
        "cross": (np.abs(u - v * w / h * (h / w)) < 0.1) | (np.abs(u - (1 - v)) < 0.1),
        "straight_cross": (np.abs(u - 0.5) < 0.1) | (np.abs(v - 0.5) < 0.06),
        "diagonal_left": u + v < 1,
        "diagonal_right": u > v,
        "diagonal_up_left": u < v,
        "diagonal_up_right": u + v > 1,
        "gradient": (np.random.default_rng(1).random((h, w)) < (1 - v)),
        "gradient_up": (np.random.default_rng(2).random((h, w)) < v),
        "half_horizontal": v < 0.5,
        "half_horizontal_bottom": v >= 0.5,
        "half_vertical": u < 0.5,
        "half_vertical_right": u >= 0.5,
        "rhombus": (np.abs(u - 0.5) * 2 + np.abs(v - 0.5) * 2) < 0.55,
        "small_stripes": (((xx * 8) // w) % 2 == 1),
        "square_bottom_left": (u < t) & (v > 1 - t * w / h * 1.0),
        "square_bottom_right": (u > 1 - t) & (v > 1 - t * w / h),
        "square_top_left": (u < t) & (v < t * w / h),
        "square_top_right": (u > 1 - t) & (v < t * w / h),
        "stripe_bottom": v > 1 - t,
        "stripe_top": v < t,
        "stripe_left": u < t,
        "stripe_right": u > 1 - t,
        "stripe_center": np.abs(u - 0.5) < t / 2,
        "stripe_middle": np.abs(v - 0.5) < t / 2,
        "stripe_downleft": np.abs(u - (1 - v)) < 0.12,
        "stripe_downright": np.abs(u - v) < 0.12,
        "triangle_bottom": v > 1 - (0.5 - np.abs(u - 0.5)) * 0.8,
        "triangle_top": v < (0.5 - np.abs(u - 0.5)) * 0.8,
        "triangles_bottom": v > 1 - ((u * 4) % 1 < 0.5) * 0.08 - 0.04 * ((u * 8) % 1),
        "triangles_top": v < ((u * 4) % 1 < 0.5) * 0.08 + 0.04 * ((u * 8) % 1),
    }.get(name)
    if f is not None:
        return f
    cx, cy = 0.5, 0.42
    r2 = (u - cx) ** 2 * (w / h) ** 2 + (v - cy) ** 2
    if name == "creeper":  # a grumpy face
        return (((np.abs(u - 0.32) < 0.09) | (np.abs(u - 0.68) < 0.09)) & (np.abs(v - 0.36) < 0.04)) | \
               ((np.abs(u - 0.5) < 0.22) & (np.abs(v - 0.55) < 0.025))
    if name == "skull":
        return ((r2 < 0.03) & ~(((np.abs(u - 0.4) < 0.06) | (np.abs(u - 0.6) < 0.06)) & (np.abs(v - 0.4) < 0.03))) | \
               ((np.abs(u - 0.5) < 0.14) & (np.abs(v - 0.55) < 0.03))
    if name == "flower":
        ang = np.arctan2(v - cy, (u - cx) * w / h)
        rr = np.sqrt(r2)
        return (rr < 0.04) | ((rr < 0.14 + 0.05 * np.cos(ang * 5)) & (rr > 0.07))
    if name == "globe":
        rr = np.sqrt(r2)
        return (rr < 0.17) & ~(((v - cy + 0.2) * 40).astype(int) % 3 == 0)
    if name == "mojang":  # Ember's flame
        rr = np.sqrt(((u - 0.5) * w / h) ** 2 + (v - 0.5) ** 2 * 0.5)
        return (rr < 0.13 - (0.5 - v) * 0.12) & (v > 0.3) & (v < 0.62)
    if name == "piglin":
        return ((np.abs(u - 0.5) < 0.2) & (np.abs(v - 0.5) < 0.06) &
                ~((np.abs(u - 0.43) < 0.03) | (np.abs(u - 0.57) < 0.03))) | \
               (((np.abs(u - 0.3) < 0.05) | (np.abs(u - 0.7) < 0.05)) & (np.abs(v - 0.38) < 0.03))
    if name in ("flow", "guster"):
        ang = np.arctan2(v - 0.5, (u - 0.5) * w / h)
        rr = np.sqrt(((u - 0.5) * w / h) ** 2 + (v - 0.5) ** 2)
        k = 3 if name == "flow" else 2
        return (np.abs(((rr * 30 - ang * k) % (2 * np.pi)) - np.pi) < 0.9) & (rr < 0.22)
    return np.zeros((h, w), bool)


tex_shield_face = None


def paint_pattern(path, info, kind):
    name = path.split("/")[-1][:-4]
    W, H = info["w"], info["h"]
    rgb = np.zeros((H, W, 3)) + 250.0
    alpha = np.zeros((H, W))
    if kind == "banner":
        faces = [(1, 1, 20, 40, False), (22, 1, 20, 40, True)]
    else:
        x0, y0, x1, y1 = (tex_shield_face or [2, 2, 12, 22])
        faces = [(x0, y0, x1 - x0, y1 - y0, False)]
    for x, y, w, h, flip in faces:
        pm = unit_pattern(name, w, h)
        if flip:
            pm = pm[:, ::-1]
        alpha[y:y + h, x:x + w] = np.where(pm, 255.0, 0.0)
    if name == "base":
        alpha = np.where(ent_mask(info), 255.0, 0.0)
    return rgb, alpha


def paint_special(path, info, rng, A, tex):
    """Entities that aren't creatures. Returns (rgb, alpha) or None."""
    parts = path[7:-4].split("/")
    folder, name = parts[0], parts[-1]
    W, H = info["w"], info["h"]
    if folder in ("banner", "shield") and name not in ("banner_base", "shield_base", "shield_base_nopattern"):
        return paint_pattern(path, info, folder)
    if folder == "banner" and name == "banner_base":
        rgb, a, (m, *_r) = paint_material(info, rng, A, "planks", (160, 120, 70))
        cloth = mat_fill(W, H, rng, "cloth", (236, 236, 232), None, A)
        rgb[:41, :42] = cloth[:41, :42]
        return rgb, a
    if folder == "shield":
        rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "planks", (150, 112, 70))
        if name == "shield_base_nopattern":
            rim = (face == FRONT) & ((fx < 0.12) | (fx > 0.88) | (fy < 0.06) | (fy > 0.94))
            rgb[rim] = (150, 150, 156)
        return rgb, a
    if folder in ("boat", "chest_boat"):
        c = WOODS.get(name, WOODS["oak"])[0]
        rgb, a, _ = paint_material(info, rng, A, "planks", c)
        return rgb, a
    if folder == "chest":
        mat, c, c2 = chest_colours(name)
        rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "planks" if mat == "wood" else mat, c)
        # a darker band round the lid and a latch
        sel = (face >= RIGHT) & ((fy > 0.86) | (fy < 0.1))
        rgb[sel] *= 0.75
        for b in boxes:
            u, v, w, h, d = b
            if w <= 3 and h <= 5:
                rgb[v:v + d + h, u:u + 2 * d + 2 * w] = c2
        return rgb, a
    if folder == "shulker":
        if name == "spark":
            rgb, a, _ = paint_material(info, rng, A, "glow", (240, 220, 250))
            return rgb, a
        dye = name[8:] if name.startswith("shulker_") else "purple"
        c = DYES.get(dye, (150, 100, 160))
        rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "scale", c)
        hb = head_box([b for b in boxes if b[1] >= H * 0.6])
        if hb:
            u, v, w, h, d = hb
            rgb[v:v + d + h, u:u + 2 * d + 2 * w] = lighten(c, 0.55)
            draw_eyes(rgb, None, hb, "dot", (30, 30, 34))
        return rgb, a
    if folder == "cushion":
        dye = name[:-8]
        rgb, a, _ = paint_material(info, rng, A, "wool", DYES.get(dye, (200, 200, 200)))
        return rgb, a
    if folder == "decorated_pot":
        clay = (160, 96, 70)
        if "pattern" in name:
            rgb = mat_fill(W, H, rng, "stone", clay, None, A)
            img = np.array(sherd_icon(name.replace("_pottery_pattern", "_pottery_sherd"), rng)).astype(int)
            want = np.array(darken(CLAY, 0.55)).astype(int)
            mark = (np.abs(img[..., :3] - want).sum(axis=2) <= 3) & (img[..., 3] > 0)
            rgb[mark] = darken(clay, 0.55)
            rgb[[0, -1], :] *= 0.8
            return rgb, np.full((H, W), 255.0)
        rgb, a, _ = paint_material(info, rng, A, "stone", clay)
        if name == "decorated_pot_side":
            return rgb, np.full((H, W), 255.0)
        return rgb, a
    if folder == "equipment":
        sub = parts[1]
        if sub.startswith("humanoid") or sub == "horse_body" or sub == "nautilus_body" or sub == "wolf_body":
            return paint_armor(path, info, rng, A)
        if sub == "llama_body":
            dye = name
            c = DYES.get(dye, (60, 90, 170) if name.startswith("trader") else (200, 200, 200))
            rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "wool", c)
            band = (face >= 0) & ((np.round(fy * 10) % 4) == 0)
            rgb[band] = lighten(c, 0.3) if dye != "white" else (200, 60, 50)
            return rgb, a
        if sub == "happy_ghast_body":
            dye = name[:-8]
            c = DYES.get(dye, (200, 200, 200))
            rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "cloth", c)
            strap = (face >= 0) & ((np.abs(fx - 0.5) < 0.08) | (np.abs(fy - 0.5) < 0.06))
            rgb[strap] = (110, 74, 44)
            return rgb, a
        if sub == "wings":
            rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "feather", (130, 120, 150))
            return rgb, a
        # saddles
        rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "cloth", (120, 70, 40))
        rgb[(face >= 0) & (fy > 0.85)] = (180, 180, 186)
        return rgb, a
    if folder == "projectiles" or folder == "trident":
        m = ent_mask(info)
        xx = np.arange(W)[None, :] + np.zeros((H, 1))
        if "arrow" in name:
            shaft = (200, 180, 60) if "spectral" in name else (130, 100, 64)
            rgb = np.zeros((H, W, 3)) + shaft
            rgb[xx < W * 0.16] = (240, 240, 240) if "tipped" in name else (150, 150, 156)
            rgb[xx > W * 0.38] = (236, 236, 230)
            return rgb, np.where(m, 255.0, 0.0)
        if name == "wind_charge":
            rgb, a, _ = paint_material(info, rng, A, "glow", (200, 210, 250))
            return rgb, np.where(m, 200.0, 0.0)
        rgb, a, _ = paint_material(info, rng, A, "metal", (70, 160, 150))
        if name == "trident_riptide":
            return rgb, np.where(m, 180.0, 0.0)
        return rgb, a
    if folder == "experience":
        rgb = np.zeros((H, W, 3)) + (240, 250, 200)
        alpha = np.zeros((H, W))
        cell = W // 4
        yy, xx = np.mgrid[0:cell, 0:cell]
        for i in range(16):
            r = 1.5 + i * (cell / 2 - 2) / 15
            cx, cy = (i % 4) * cell, (i // 4) * cell
            d = np.sqrt((xx + 0.5 - cell / 2) ** 2 + (yy + 0.5 - cell / 2) ** 2)
            alpha[cy:cy + cell, cx:cx + cell] = np.where(d < r, 255.0, 0.0)
            rgb[cy:cy + cell, cx:cx + cell][d < r * 0.5] = (255, 255, 240)
        return rgb, alpha
    if folder in ("beacon", "end_portal") and "beam" in name or folder == "end_crystal" and "beam" in name:
        xx = np.arange(W)[None, :] + np.zeros((H, 1))
        col = nz2(W, H, rng, base=2) * 0.5 + 0.5
        rgb = np.zeros((H, W, 3)) + ((250, 250, 250) if folder == "beacon" else (230, 200, 250))
        alpha = 150 + 100 * col
        return rgb, alpha
    if folder == "end_portal":
        rgb = np.zeros((H, W, 3)) + (6, 8, 16)
        stars = rng.random((H, W)) < 0.015
        hue = rng.random((H, W))
        rgb[stars] = np.stack([150 + 100 * hue, 200 * (1 - hue) + 50, 250 - 40 * hue], -1)[stars]
        return rgb, np.full((H, W), 255.0)
    if folder == "end_crystal":
        rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "glow", (220, 180, 240))
        for b in boxes:
            u, v, w, h, d = b
            if w >= 10:
                rgb[v:v + d + h, u:u + 2 * d + 2 * w] = (50, 40, 60)
                a[v:v + d + h, u:u + 2 * d + 2 * w] = 255
            else:
                frame = (fx < 0.15) | (fx > 0.85) | (fy < 0.15) | (fy > 0.85)
                sel = (np.arange(H)[:, None] >= v) & (np.arange(H)[:, None] < v + d + h) & \
                      (np.arange(W)[None, :] >= u) & (np.arange(W)[None, :] < u + 2 * d + 2 * w)
                a[sel & m] = np.where(frame[sel & m], 230.0, 110.0)
        return rgb, a
    if folder == "conduit":
        if name in ("wind", "wind_vertical"):
            return None
        if "eye" in name:
            rgb, a, _ = paint_material(info, rng, A, "smooth", (230, 220, 190))
            if name == "open_eye":
                m = ent_mask(info)
                ys, xs = np.nonzero(m)
                if len(ys):
                    cy, cx = int(ys.mean()), int(xs.mean())
                    rgb[cy - 1:cy + 1, cx - 1:cx + 1] = (40, 140, 170)
            else:
                rgb[:] = (150, 130, 110)
            return rgb, a
        rgb, a, _ = paint_material(info, rng, A, "stone", (150, 120, 80) if name == "cage" else (100, 160, 150))
        return rgb, a
    if folder == "bell":
        rgb, a, _ = paint_material(info, rng, A, "metal", (236, 196, 64))
        return rgb, a
    if folder == "enchantment":
        rgb, a, (m, boxes, face, fx, fy) = paint_material(info, rng, A, "cloth", (120, 40, 40))
        yy = np.arange(H)[:, None] + np.zeros((1, W))
        rgb[(yy >= 10) & m] = (236, 230, 210)
        return rgb, a
    if folder == "minecart":
        rgb, a, _ = paint_material(info, rng, A, "metal", (150, 152, 158))
        return rgb, a
    if folder == "armorstand":
        rgb, a, _ = paint_material(info, rng, A, "planks", (170, 136, 84))
        return rgb, a
    if folder in ("lead_knot", "fishing"):
        rgb, a, _ = paint_material(info, rng, A, "cloth", (150, 110, 70) if folder == "lead_knot" else (200, 200, 206))
        return rgb, a
    if folder == "guardian" and "beam" in name:
        rgb, a, _ = paint_material(info, rng, A, "glow", (250, 230, 240))
        return rgb, a
    if folder == "illager" and name == "evoker_fangs":
        rgb, a, _ = paint_material(info, rng, A, "bone", (210, 206, 190))
        return rgb, a
    if folder == "llama" and name == "llama_spit" or folder == "enderdragon" and name == "dragon_fireball":
        rgb, a, _ = paint_material(info, rng, A, "glow", (230, 230, 210) if "spit" in name else (200, 80, 220))
        return rgb, a
    if folder == "bee" and name == "bee_stinger":
        rgb, a, _ = paint_material(info, rng, A, "smooth", (40, 36, 30))
        return rgb, a
    return None


EYES_LAYER = {"spider_eyes": (230, 40, 40), "enderman_eyes": (210, 100, 240), "phantom_eyes": (120, 240, 120),
              "dragon_eyes": (210, 100, 240), "creaking_eyes": (250, 160, 60), "breeze_eyes": (200, 230, 255)}


def paint_layer(path, info, rng, A, tex):
    """Overlay layers: eyes, collars, wool, markings, cracks and clothes."""
    parts = path[7:-4].split("/")
    folder, name = parts[0], parts[-1]
    W, H = info["w"], info["h"]
    m = ent_mask(info)
    if name in EYES_LAYER or name.startswith("copper_golem_eyes"):
        c = EYES_LAYER.get(name, (120, 230, 240))
        rgb = np.zeros((H, W, 3)) + c
        return rgb, np.where(m, 255.0, 0.0)
    if name.endswith("_collar") or name.startswith("cat_collar") or name.startswith("wolf_collar"):
        rgb, a, _ = paint_material(info, rng, A, "cloth", (236, 236, 236))
        return rgb, a
    if folder == "sheep" and "wool" in name:
        rgb, a, _ = paint_material(info, rng, A, "wool", (244, 244, 244), edge=0.06)
        return rgb, a
    if folder == "horse" and "markings" in name:
        base = tex.get("entity/horse/horse_brown" + ("_baby" if "baby" in name else "") + ".png")
        if not base or "rects" not in base:
            return None
        bm = ent_mask(base)
        kind = name.replace("horse_markings_", "").replace("_baby", "")
        alpha = np.zeros((H, W))
        col = (245, 245, 245) if kind != "blackdots" else (30, 28, 30)
        if kind in ("whitedots", "blackdots"):
            sel = blob_mask(W, H, rng, W * H // 90, max(1, W / 40))
        elif kind == "whitefield":
            sel = blob_mask(W, H, rng, W * H // 400, max(2, W / 10))
        else:  # white socks and a blaze
            yy = np.arange(H)[:, None] + np.zeros((1, W))
            sel = (yy > H * 0.8)
        alpha[sel & bm] = 255
        return np.zeros((H, W, 3)) + col, alpha
    if folder == "fish" and "pattern" in name:
        base = tex.get("entity/fish/" + name.split("_pattern")[0] + ".png")
        if not base or "rects" not in base:
            return None
        bm = ent_mask(base)
        k = int(name[-1])
        xx, yy = np.meshgrid(np.arange(W), np.arange(H))
        pats = [(xx // 3) % 2 == 0, (yy // 2) % 2 == 0, blob_mask(W, H, rng, 30, 1.2),
                (xx + yy) % 4 < 2, xx > W * 0.5, blob_mask(W, H, rng, 8, 3)]
        sel = pats[(k - 1) % 6] & bm
        return np.zeros((H, W, 3)) + 245, np.where(sel, 255.0, 0.0)
    if "crackiness" in name:
        base_p = "entity/iron_golem/iron_golem.png" if folder == "iron_golem" else \
            "entity/equipment/wolf_body/armadillo_scute.png"
        base = tex.get(base_p)
        if not base or "rects" not in base or (base["w"], base["h"]) != (W, H):
            return None
        bm = ent_mask(base)
        n = {"low": 6, "medium": 14, "high": 26}[name.split("_")[-1]] * max(1, W * H // 4096)
        cr = cracks_mask(W, H, rng, n) & bm
        return np.zeros((H, W, 3)) + (50, 46, 44), np.where(cr, 255.0, 0.0)
    if folder == "warden" and name != "warden":
        base = tex.get("entity/warden/warden.png")
        if name == "warden_heart" or not base or "rects" not in base:
            rgb = np.zeros((H, W, 3)) + (60, 230, 230)
            return rgb, np.where(m, 255.0, 0.0)
        bm = ent_mask(base)
        sel = blob_mask(W, H, rng, 40 if "bioluminescent" in name else 24, 2.5) & bm
        return np.zeros((H, W, 3)) + (80, 240, 230), np.where(sel, 255.0, 0.0)
    if name.endswith("_overlay") or name.endswith("_outer_layer") or name.endswith("_outer_layer_baby"):
        c = {"bogged": (80, 120, 60), "stray": (140, 150, 160), "drowned": (60, 140, 110),
             "frostbite": (200, 230, 250)}.get(name.split("_")[0], (130, 130, 130))
        rgb, a, _ = paint_material(info, rng, A, "cloth", c)
        return rgb, a
    if name in ("creeper_armor", "wither_armor"):
        xx, yy = np.meshgrid(np.arange(W), np.arange(H))
        sw = ((xx + yy) // 3) % 4 == 0
        rgb = np.zeros((H, W, 3)) + ((120, 180, 250) if "creeper" in name else (200, 170, 250))
        return rgb, np.where(sw, 220.0, 0.0)
    if name == "happy_ghast_ropes":
        rgb, a, _ = paint_material(info, rng, A, "cloth", (150, 110, 70))
        return rgb, a
    if name == "breeze_wind":
        rgb, a, _ = paint_material(info, rng, A, "glow", (220, 230, 250))
        return rgb, np.where(m, 140.0, 0.0)
    return None


SKELETONS = {"skeleton": (226, 224, 214), "stray": (200, 214, 220), "wither_skeleton": (52, 52, 56),
             "bogged": (190, 196, 170), "parched": (226, 206, 160)}


def entity_texture(path, info, rng, A, tex):
    parts = path[7:-4].split("/")
    folder, name = parts[0], parts[-1]
    if "rects" not in info:
        got = paint_special(path, info, rng, A, tex)
        return got
    got = paint_layer(path, info, rng, A, tex)
    if got:
        return got
    got = paint_special(path, info, rng, A, tex)
    if got:
        return got
    if folder == "player":
        return paint_person(path, info, rng, A, PEOPLE.get(name, PEOPLE["steve"]))
    if folder == "zombie":
        key = name.replace("_baby", "")
        return paint_person(path, info, rng, A, PEOPLE.get(key, PEOPLE["zombie"]))
    if folder == "skeleton" and name in SKELETONS:
        c = SKELETONS[name]
        return paint_person(path, info, rng, A, (c,) * 5, skeleton=True)
    if folder in ("villager", "zombie_villager", "wandering_trader", "witch") or \
            folder == "illager" and name in ILLAGER:
        return paint_villager(path, info, rng, A, tex)
    if folder == "armorstand":
        return paint_person(path, info, rng, A, PEOPLE["armorstand"])
    return paint_mob(path, info, rng, A, tex)


def entity_textures(tex, pack, st):
    global tex_shield_face
    sb = tex.get("entity/shield/base.png", {}).get("rects")
    if sb:
        tex_shield_face = [min(r[0] for r in sb), min(r[1] for r in sb), max(r[2] for r in sb), max(r[3] for r in sb)]
    files, done = {}, 0
    A = st["A"]
    for k in sorted(t for t in tex if t.startswith("entity/")):
        info = tex[k]
        if info.get("frames", 1) > 1:
            continue
        rng = np.random.default_rng(seed(pack, k))
        got = entity_texture(k, info, rng, A, tex)
        if not got:
            continue
        rgb, alpha = got
        tinted = any(s in k for s in ("/banner/", "/shield/", "sheep_wool", "_collar", "leather", "/experience/",
                                      "beam", "tropical", "llama_body/white"))
        rgb = adjust(rgb, st, tinted)
        files["textures/" + k] = png(to_img(rgb, alpha))
        done += 1
    return files, done


# =========================================================== fifth pass: menus, inventories and the HUD
# Menu backgrounds keep the game's shape and slot positions (read by the scan as rectangles
# only); everything else is Ember's own drawing in each pack's colours.

THEMES = {  # panel, rim dark, rim light, slot, accent, menu backdrop
    "Ember Realism": dict(panel=(196, 186, 170), dark=(74, 60, 48), light=(236, 228, 214), slot=(126, 116, 104),
                          accent=(240, 122, 42), back=(36, 30, 28), bevel=True),
    "Ember Flat": dict(panel=(208, 208, 212), dark=(112, 112, 120), light=(232, 232, 236), slot=(160, 160, 166),
                       accent=(70, 140, 230), back=(40, 40, 46), bevel=False),
    "Ember PvP": dict(panel=(172, 166, 170), dark=(40, 36, 40), light=(214, 208, 212), slot=(112, 106, 110),
                      accent=(224, 52, 52), back=(26, 22, 26), bevel=True),
    "Ember Dark UI": dict(panel=(128, 126, 136), dark=(30, 30, 36), light=(160, 158, 170), slot=(74, 74, 84),
                          accent=(255, 138, 61), back=(18, 18, 22), bevel=True),
    "Ember Clear View": dict(panel=(222, 226, 232), dark=(60, 70, 90), light=(246, 248, 252), slot=(174, 180, 190),
                             accent=(40, 160, 220), back=(30, 34, 42), bevel=False),
}


def edge_maps(m):
    """Pixels of a shape that touch the outside on each side."""
    H, W = m.shape
    p = np.pad(m, 1)
    up = m & ~p[:-2, 1:-1]
    down = m & ~p[2:, 1:-1]
    left = m & ~p[1:-1, :-2]
    right = m & ~p[1:-1, 2:]
    return up, down, left, right


def shrink(m, k=1):
    out = m.copy()
    for _ in range(k):
        p = np.pad(out, 1)
        out = out & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


def rgba_arr(rgb, a):
    return np.dstack([np.clip(rgb, 0, 255), np.clip(a, 0, 255)]).astype(np.uint8)


def themed_panel(m, th, fill=None, rim=None, sunken=False, rng=None, grain=0.03):
    """Fill a shape as a raised (or sunken) panel: outline, inner light and shadow."""
    H, W = m.shape
    fill = C(fill or th["panel"])
    rgb = np.zeros((H, W, 3)) + fill
    if rng is not None and grain:
        rgb *= 1 + nz2(W, H, rng, base=max(2, max(W, H) // 4), octaves=2)[..., None] * grain
    up, down, left, right = edge_maps(m)
    outline = up | down | left | right
    inner = shrink(m)
    iu, idn, il, ir = edge_maps(inner)
    hi, lo = C(th["light"]), C(th["dark"]) * 0.6 + fill * 0.4
    if sunken:
        hi, lo = lo, hi
    if th.get("bevel", True):
        rgb[iu | il] = hi
        rgb[idn | ir] = lo
    rgb[outline] = C(rim or th["dark"])
    return rgb


def slot_box(rgb, x, y, w, h, th, fill=None):
    fill = C(fill or th["slot"])
    rgb[y:y + h, x:x + w] = fill
    dk = C(th["dark"]) * 0.7 + fill * 0.3
    lt = C(th["light"])
    rgb[y, x:x + w - 1] = dk
    rgb[y:y + h - 1, x] = dk
    rgb[y + h - 1, x + 1:x + w] = lt if th.get("bevel", True) else dk
    rgb[y + 1:y + h, x + w - 1] = lt if th.get("bevel", True) else dk


def container_img(info, th, rng):
    W, H = info["w"], info["h"]
    m = ent_mask(info)
    rgb = themed_panel(m, th, rng=rng)
    marks = info.get("marks", [])
    if sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in marks) > 0.3 * m.sum():
        marks = []  # the scan mistook the panel itself for marks
    for x0, y0, x1, y1 in marks:
        rgb[y0:y1, x0:x1] = C(th["slot"]) * 0.85 + C(th["dark"]) * 0.15
    for x, y, w, h in info.get("insets", []):
        if x + w <= W and y + h <= H:
            slot_box(rgb, x, y, w, h, th)
    return rgb_img(rgb, np.where(m, 255.0, 0.0))


def rgb_img(rgb, a):
    return Image.fromarray(rgba_arr(rgb, a), "RGBA")


# ---- little drawings

HEART = ["011000110", "111101111", "111111111", "111111111", "011111110", "001111100", "000111000",
         "000010000", "000000000"]
DRUM = ["000000111", "000001111", "000011111", "000111110", "001111100", "011111000", "110110000",
        "111000000", "010000000"]
CHEST = ["110000011", "111111111", "111111111", "011111110", "011111110", "011111110", "011111110",
         "011111110", "000000000"]
BUBBLE = ["001111100", "011000110", "110000011", "110000011", "110000111", "110001111", "011011110",
          "001111100", "000000000"]


def bits(rows, W=9, H=9):
    m = np.zeros((H, W), bool)
    for y, r in enumerate(rows[:H]):
        for x, ch in enumerate(r[:W]):
            m[y, x] = ch == "1"
    return m


def icon9(shape, col, outline=(30, 26, 30), half=False, empty=False, shine=True, crest=None):
    m = bits(shape)
    rgb = np.zeros((9, 9, 3)) + C(col)
    a = np.where(m, 255.0, 0.0)
    up, down, left, right = edge_maps(m)
    rim = up | down | left | right
    inner = m & ~rim
    if empty:
        a[inner] = 0
    if half:
        cols = np.arange(9)[None, :] >= 5
        a[inner & cols] = 0 if empty else 0
    rgb[rim] = C(outline)
    if shine and not empty:
        ys, xs = np.nonzero(inner)
        if len(ys):
            y0, x0 = ys.min(), xs.min()
            rgb[y0, x0 + 1:x0 + 2] = lighten(col, 0.6)
            rgb[y0 + 1, x0] = lighten(col, 0.4)
            low = inner & (np.arange(9)[:, None] >= ys.max())
            rgb[low] = darken(col, 0.25)
    if crest is not None:
        rgb[1:3, 4] = crest
    if half:
        a[rim & (np.arange(9)[None, :] >= 5)] = 0
        a[:, 4] = np.where(m[:, 4], 255.0, a[:, 4])
        rgb[m[:, 4], 4] = C(outline)
    return rgb_img(rgb, a)


HEART_C = {"": (220, 40, 46), "poisoned": (130, 170, 40), "withered": (52, 46, 50), "frozen": (130, 200, 240),
           "absorbing": (240, 200, 60), "vehicle": (230, 120, 60)}


def heart_sprite(name):
    parts = name.split("_")
    kind = parts[0] if parts[0] in HEART_C else ""
    if name.startswith("container") or name == "vehicle_container":
        img = icon9(HEART, (40, 36, 40), empty=True, outline=(40, 34, 38))
        if "blinking" in name:
            img = icon9(HEART, (240, 240, 240), empty=True, outline=(240, 240, 240))
        return img
    col = HEART_C[kind]
    if "blinking" in name:
        col = lighten(col, 0.45)
    return icon9(HEART, col, half="half" in parts, crest=(240, 240, 240) if "hardcore" in parts else None)


def bar_sprite(W, H, col, th, progress=True, notches=0):
    rgb = np.zeros((H, W, 3)) + (C(col) if progress else C(th["back"]) * 0.8 + C(col) * 0.2)
    a = np.full((H, W), 255.0)
    if progress:
        rgb[0] = lighten(col, 0.35)
        rgb[-1] = darken(col, 0.3)
    else:
        rgb[0, :] = rgb[-1, :] = C(th["back"]) * 0.6
        rgb[:, 0] = rgb[:, -1] = C(th["back"]) * 0.6
    if notches:
        for i in range(1, notches):
            x = int(round(i * (W - 1) / notches))
            rgb[1:-1, x] = C(th["back"]) * 0.5 if not progress else darken(col, 0.4)
    return rgb_img(rgb, a)


def ping_sprite(level, W, H, col=(90, 220, 90), off=(60, 60, 64), dot=None):
    rgb = np.zeros((H, W, 3))
    a = np.zeros((H, W))
    for i in range(5):
        h = 2 + i * (H - 2) // 4
        x = i * 2
        on = level > i if level >= 0 else False
        rgb[H - h:H, x:x + 1] = col if on else off
        a[H - h:H, x:x + 1] = 255
    if level < 0:
        rgb[0:H, W - 2:W - 1] = (220, 60, 50)
    return rgb_img(rgb, a)


def text_img(text, W, H, col, scale, shadow=(0, 0, 0)):
    """Ember's own blocky letters."""
    font = {
        "E": ["11111", "10000", "11110", "10000", "10000", "11111"], "M": ["10001", "11011", "10101", "10001", "10001", "10001"],
        "B": ["11110", "10001", "11110", "10001", "10001", "11110"], "R": ["11110", "10001", "11110", "10100", "10010", "10001"],
        "J": ["00111", "00010", "00010", "00010", "10010", "01100"], "A": ["01110", "10001", "10001", "11111", "10001", "10001"],
        "V": ["10001", "10001", "10001", "01010", "01010", "00100"], "D": ["11110", "10001", "10001", "10001", "10001", "11110"],
        "I": ["111", "010", "010", "010", "010", "111"], "T": ["11111", "00100", "00100", "00100", "00100", "00100"],
        "O": ["01110", "10001", "10001", "10001", "10001", "01110"], "N": ["10001", "11001", "10101", "10011", "10001", "10001"],
        "L": ["10000", "10000", "10000", "10000", "10000", "11111"], "S": ["01111", "10000", "01110", "00001", "00001", "11110"],
        "C": ["01111", "10000", "10000", "10000", "10000", "01111"], " ": ["000", "000", "000", "000", "000", "000"],
    }
    rows = 6
    gl = [font.get(ch, font[" "]) for ch in text]
    tw = sum(len(g[0]) + 1 for g in gl) - 1
    scale = max(1, min(scale, W // (tw + 2), H // (rows + 2)))
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x0 = (W - tw * scale) // 2
    y0 = (H - rows * scale) // 2
    for pass_, colr, off in ((0, shadow, max(1, scale // 5)), (1, col, 0)):
        x = x0
        for g in gl:
            for j, r in enumerate(g):
                for i, b in enumerate(r):
                    if b == "1":
                        if pass_ == 1 and isinstance(col, list):
                            t = j / (rows - 1)
                            colr = tuple(int(col[0][k] * (1 - t) + col[1][k] * t) for k in range(3))
                        d.rectangle([x + i * scale + off, y0 + j * scale + off,
                                     x + (i + 1) * scale - 1 + off, y0 + (j + 1) * scale - 1 + off],
                                    fill=tuple(colr) + (255,))
            x += (len(g[0]) + 1) * scale
    return img


# ---- the sprite sheet: one function per kind of sprite

def gui_sprite(name, info, th, rng):
    """name is the path under gui/sprites/ without .png. Returns an image or None."""
    W, H = info["w"], info["h"]
    m = ent_mask(info) if "rects" in info else np.ones((H, W), bool)
    base = name.split("/")[-1]
    group = name.split("/")[0]
    hl = "highlighted" in base or "focused" in base
    dis = "disabled" in base or "unobtained" in base or "unselected" in base
    sel = "selected" in base and "unselected" not in base
    acc = th["accent"]
    if name.startswith("hud/heart/"):
        return heart_sprite(base)
    if name.startswith("hud/food"):
        col = (150, 190, 60) if "hunger" in base else (190, 120, 60)
        return icon9(DRUM, col, half="half" in base, empty="empty" in base)
    if name.startswith("hud/armor"):
        return icon9(CHEST, (200, 204, 212), half="half" in base, empty="empty" in base)
    if name.startswith("hud/air"):
        img = icon9(BUBBLE, (120, 190, 240), empty="empty" in base)
        if "bursting" in base:
            img = icon9(BUBBLE, (200, 230, 250), empty=True, outline=(200, 230, 250))
        return img
    if name.startswith(("hud/experience_bar", "hud/jump_bar", "boss_bar/", "container/villager/experience_bar")):
        col = (110, 220, 60)
        for k, v in {"blue": (60, 140, 240), "green": (90, 220, 80), "pink": (240, 120, 200), "purple": (170, 80, 230),
                     "red": (230, 50, 50), "white": (236, 236, 236), "yellow": (240, 210, 60)}.items():
            if base.startswith(k):
                col = v
        if "jump" in name:
            col = (240, 160, 60) if "cooldown" not in base else (150, 150, 150)
        if base == "experience_bar_result":
            col = (60, 200, 230)
        notch = int(base.split("_")[1]) if base.startswith("notched_") else 0
        return bar_sprite(W, H, col, th, progress="background" not in base, notches=notch)
    if name == "hud/hotbar":
        rgb = np.zeros((H, W, 3)) + C(th["back"])
        a = np.full((H, W), 200.0)
        for i in range(9):
            slot_box(rgb, 1 + i * 20, 1, 20, 20, dict(th, slot=th["back"]))
            a[1:21, 1 + i * 20:21 + i * 20] = 215
        rgb[0, :] = rgb[-1, :] = C(th["dark"]) * 0.5
        rgb[:, 0] = rgb[:, -1] = C(th["dark"]) * 0.5
        a[0, :] = a[-1, :] = a[:, 0] = a[:, -1] = 255
        return rgb_img(rgb, a)
    if name == "hud/hotbar_selection":
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W - 1, H - 1], outline=acc + (255,), width=2)
        d.rectangle([2, 2, W - 3, H - 3], outline=tuple(int(v) for v in lighten(acc, 0.5)) + (120,), width=1)
        return img
    if name.startswith("hud/hotbar_offhand"):
        rgb = np.zeros((H, W, 3)) + C(th["back"])
        a = np.where(m, 210.0, 0.0)
        up, down, left, right = edge_maps(m)
        rgb[up | down | left | right] = C(th["dark"]) * 0.5
        return rgb_img(rgb, a)
    if name == "hud/crosshair":
        return crosshair()
    if "attack_indicator" in name:
        col = (240, 240, 240) if "progress" in base or "full" in base else (90, 90, 96)
        rgb = np.zeros((H, W, 3)) + col
        return rgb_img(rgb, np.where(m, 230.0, 0.0))
    if name.startswith("hud/locator_bar"):
        rgb = np.zeros((H, W, 3)) + (240, 240, 240)
        return rgb_img(rgb, np.where(m, 255.0, 0.0))
    if base.startswith("effect_background"):
        rgb = themed_panel(m, th, fill=th["back"] if "hud" in name else th["panel"],
                           rim=acc if "ambient" in base else None, rng=rng)
        return rgb_img(rgb, np.where(m, 230.0 if "hud" in name else 255.0, 0.0))
    if group == "icon" and base.startswith("ping") or group == "server_list" and ("ping" in base or base == "unreachable"):
        if base == "unreachable" or base == "ping_unknown":
            return ping_sprite(-1, W, H)
        n = int(base.split("_")[-1])
        if "pinging" in base:
            return ping_sprite(n, W, H, col=(120, 170, 240))
        return ping_sprite(n, W, H, col=(90, 220, 90) if n >= 4 else (230, 200, 60) if n >= 2 else (230, 80, 60))
    # recognisable colours for small icons by what they mean
    meaning = None
    for keys, col in (
            (("accept", "confirm", "checkmark", "join", "open", "select", "craftable", "powered_redstone"), (80, 200, 90)),
            (("reject", "cancel", "cross", "error", "close", "remove", "unselect", "expired", "closed",
              "incompatible", "out_of_stock", "report", "uncraftable", "strikethrough", "unpowered"), (220, 70, 60)),
            (("warning", "expires_soon", "draft", "bug", "notification"), (240, 190, 50)),
            (("info", "link", "news", "invite", "language", "accessibility", "search", "music", "trial", "profile",
              "friends", "presence", "sort", "move", "scroll", "teleport", "feedback", "other_players"), (90, 160, 230)),
            (("locked", "unlocked"), (200, 200, 206))):
        if any(k in base for k in keys):
            meaning = col
            break
    # stretchy pieces: buttons, tabs, fields, frames, toasts, tooltips, boxes
    stretchy = info.get("gui", {}).get("scaling", {}).get("type") in ("nine_slice", "stretch", "tile") or \
        any(k in base for k in ("button", "tab", "field", "frame", "box", "background", "slider", "scroller",
                                "toast", "slot", "checkbox", "enchantment_slot", "overlay", "filter", "recipe",
                                "pattern", "preedit", "popup", "selection"))
    if group == "tooltip":
        if base == "background":
            rgb = np.zeros((H, W, 3)) + C(th["back"])
            return rgb_img(rgb, np.where(m, 236.0, 0.0))
        rgb = np.zeros((H, W, 3)) + C(acc)
        return rgb_img(rgb, np.where(m, 200.0, 0.0))
    if any(k in base for k in ("scroller", "slider", "button")) and min(W, H) >= 4 and meaning is None or \
            "scroller" in base and min(W, H) >= 4:
        stretchy, W12 = True, True
    else:
        W12 = W >= 12 and H >= 12
    if stretchy and W12 or name.startswith(("widget/", "advancements/")) and W >= 12 and H >= 12:
        fill = th["panel"]
        if "slot" in base or "text_field" in base or "scroller_background" in base or "background" in base and \
                group in ("friends", "social_interactions", "popup"):
            fill = th["slot"] if "text_field" not in base else darken(th["back"], 0.1)
        if group in ("toast", "friends") and "background" in base or group == "toast":
            fill = th["back"]
        if sel:
            fill = lighten(fill, 0.12)
        if dis:
            fill = mix(fill, th["back"], 0.35)
        if "obtained" in base and "unobtained" not in base:
            fill = mix(fill, acc, 0.35)
        sunken = "slot" in base or "text_field" in base or "scroller_background" in base
        rgb = themed_panel(m, th, fill=fill, rim=acc if hl else None, sunken=sunken, rng=rng, grain=0.02)
        if "scroller" in base and "background" not in base:
            rgb = themed_panel(m, th, fill=lighten(th["panel"], 0.15) if not dis else th["slot"], rim=acc if hl else None)
        if "checkbox" in base and "selected" in base:
            rgb[H // 2 - 1:H // 2 + 2, 4:W - 4] = acc
            rgb[4:H - 4, W // 2 - 1:W // 2 + 2] = acc if False else rgb[4:H - 4, W // 2 - 1:W // 2 + 2]
            d = np.zeros((H, W), bool)
            for i in range(4, W - 4):
                j = int(H * 0.55 + (i - W * 0.4) * (0.8 if i > W * 0.4 else -0.8))
                if 2 <= j < H - 2:
                    d[j - 1:j + 1, i] = True
            rgb[d] = acc
        a = np.where(m, 255.0, 0.0)
        if group == "toast" or "background" in base and group in ("friends", "popup", "social_interactions"):
            a = np.where(m, 240.0, 0.0)
        return rgb_img(rgb, a)
    # a plain square that means yes or no gets Ember's own tick or cross
    if meaning in ((80, 200, 90), (220, 70, 60)) and m.mean() > 0.9 and min(W, H) >= 7:
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        c = tuple(int(v) for v in meaning) + (255,)
        lw = max(2, min(W, H) // 6)
        if meaning[0] > 200:
            d.line([2, 2, W - 3, H - 3], fill=c, width=lw)
            d.line([2, H - 3, W - 3, 2], fill=c, width=lw)
        else:
            d.line([2, H // 2, W // 3 + 1, H - 3, W - 3, 2], fill=c, width=lw)
        return img
    # everything else: the shape filled with Ember colours and a little light
    col = meaning or (th["light"] if group in ("container", "statistics", "spectator", "player_list") else acc)
    if name.startswith("container/slot/"):
        col = darken(th["slot"], 0.25)
    if group == "container" and ("progress" in base or "bubbles" in base or "fuel" in base):
        col = (250, 160, 40) if "lit" in base else (240, 240, 240) if "burn" in base else (120, 200, 240) \
            if "brew" in base or "bubbles" in base else acc
    if dis:
        col = mix(col, (128, 128, 128), 0.6)
    if hl:
        col = lighten(col, 0.25)
    rgb = np.zeros((H, W, 3)) + C(col)
    up, down, left, right = edge_maps(m)
    if min(W, H) >= 8 and not name.startswith("container/slot/"):
        rgb[up | left] = lighten(col, 0.3)
        rgb[down | right] = darken(col, 0.35)
    return rgb_img(rgb, np.where(m, 255.0, 0.0))


def gui_other(rel, info, th, rng, pack):
    """Files directly under gui/ (not sprites). rel is under gui/."""
    W, H = info["w"], info["h"]
    name = rel[:-4]
    if name.startswith("container/") or name in ("recipe_book", "advancements/window", "book"):
        if name == "book":
            img = container_img(info, dict(th, panel=(236, 226, 200), slot=(210, 196, 166)), rng)
            return img
        return container_img(info, th, rng)
    if name.startswith(("signs/", "hanging_signs/")):
        w = WOODS.get(name.split("/")[1], WOODS["oak"])[0]
        m = ent_mask(info)
        rgb = p_planks(max(W, H), rng, w, 0.6)[:H, :W]
        up, down, left, right = edge_maps(m)
        rgb[up | down | left | right] *= 0.7
        return rgb_img(rgb, np.where(m, 255.0, 0.0))
    if name.startswith("advancements/backgrounds/"):
        c = {"adventure": (120, 90, 60), "end": (220, 220, 170), "husbandry": (200, 170, 60),
             "nether": (110, 40, 40), "stone": (120, 120, 124)}.get(name.split("/")[-1], (120, 120, 120))
        return to_img(p_rough(16, rng, c, 0.8), None)
    if name in ("menu_background", "menu_list_background", "inworld_menu_background", "inworld_menu_list_background"):
        c = C(th["back"]) * (1.25 if "list" in name else 1.0)
        rgb = shade(tuple(c), nz(16, rng, base=4) * 0.06)
        a = 255.0
        return to_img(rgb, np.full((16, 16), a))
    if name.endswith("separator"):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(img).line([0, 0, W - 1, 0], fill=th["accent"] + (200,))
        if H > 1:
            ImageDraw.Draw(img).line([0, 1, W - 1, 1], fill=(0, 0, 0, 120))
        return img
    if name.startswith("realms/") and W >= 128 or name == "presets/isles":
        return painting_img(name.split("/")[-1], W, H, rng)
    if name.startswith("realms/"):
        m = ent_mask(info)
        rgb = themed_panel(m, th, fill=th["slot"], rng=rng)
        return rgb_img(rgb, np.where(m, 255.0, 0.0))
    if name in ("title/minecraft", "title/minceraft"):
        return text_img("EMBER", W, H, [(255, 214, 120), (226, 82, 24)], scale=W // 36, shadow=(40, 14, 6))
    if name == "title/edition":
        return text_img("JAVA EDITION", W, H, (236, 236, 236), scale=H // 8, shadow=(50, 50, 50))
    if name == "title/realms":
        return text_img("REALMS", W, H, (236, 236, 236), scale=W // 40, shadow=(50, 50, 50))
    if name == "title/mojangstudios":
        full = text_img("EMBER", W * 2, H // 2, (255, 255, 255), scale=64, shadow=(255, 255, 255))
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        img.paste(full.crop((0, 0, W, H // 2)), (0, 0))
        img.paste(full.crop((W, 0, 2 * W, H // 2)), (0, H // 2))
        return img
    return None


def gui_textures(tex, pack, st):
    th = THEMES[pack]
    files, done = {}, 0
    for k in sorted(t for t in tex if t.startswith("gui/")):
        info = tex[k]
        if info.get("frames", 1) > 1 or info.get("clear", 0) >= 0.999 or k.startswith("gui/title/background/"):
            continue
        rng = np.random.default_rng(seed(pack, k))
        if k.startswith("gui/sprites/"):
            img = gui_sprite(k[12:-4], info, th, rng)
        else:
            img = gui_other(k[4:], info, th, rng, pack)
        if img is None:
            continue
        if img.size != (info["w"], info["h"]) and not k.startswith("gui/title/"):
            img = img.resize((info["w"], info["h"]), Image.NEAREST)
        files["textures/" + k] = png(img)
        if "gui" in info:
            files["textures/" + k + ".mcmeta"] = json.dumps({"gui": info["gui"]}).encode()
        done += 1
    return files, done


# =========================================================== sixth pass: armour trims
# A trim texture is drawn only in the colours of the game's palette key, because the game
# swaps exactly those colours for the trim material. The patterns are Ember's own, one per
# trim name, drawn on the boxes of the armour layout that the scan read from the armour.

def _tri(t):
    return 1 - np.abs((t % 1.0) * 2 - 1)


def trim_pattern(name, fx, fy, side):
    """Strength 0..1 of the trim at each pixel of one face (fx, fy in 0..1)."""
    cx, cy = fx - 0.5, fy - 0.5
    r = np.hypot(cx, cy)
    ang = np.arctan2(cy, cx)
    two = np.pi * 2
    if name == "bolt":
        x = 0.5 + 0.28 * (_tri(fy * 2.5) * 2 - 1)
        return (np.abs(fx - x) < 0.16).astype(float)
    if name == "coast":
        a = np.abs(fy - (0.3 + 0.07 * np.sin(fx * two * 2))) < 0.09
        b = np.abs(fy - (0.7 + 0.07 * np.sin(fx * two * 2 + 1))) < 0.09
        return (a | b).astype(float)
    if name == "dune":
        return ((((fx + fy) * 2.5) % 1 < 0.3) & (fy > 0.45)).astype(float)
    if name == "eye":
        return ((np.abs(r - 0.3) < 0.09) | (r < 0.1)).astype(float)
    if name == "flow":
        return (((r * 5 + ang / two) % 1) < 0.35).astype(float) * (r < 0.48)
    if name == "host":
        return ((fx < 0.17) | (fx > 0.83) | (fy < 0.12)).astype(float)
    if name == "raiser":
        return ((np.abs(((fx * 3) % 1) - 0.5) < 0.18) & (fy > 0.4)).astype(float)
    if name == "rib":
        return ((((fy * 4.5) % 1) < 0.38) & (np.abs(cx) < 0.32)).astype(float)
    if name == "sentry":
        d = np.abs(cx) + np.abs(((fy * 2.5) % 1) - 0.5)
        return (np.abs(d - 0.3) < 0.1).astype(float)
    if name == "shaper":
        c1 = ((fx < 0.3) | (fx > 0.7)) & ((fy < 0.12) | (fy > 0.88))
        c2 = ((fy < 0.3) | (fy > 0.7)) & ((fx < 0.17) | (fx > 0.83))
        return (c1 | c2).astype(float)
    if name == "silence":
        d = np.hypot(cx, fy * 1.0)
        return ((((d * 4) % 1) < 0.28) & (d < 0.95)).astype(float)
    if name == "snout":
        dots = (np.hypot(fx - 0.35, fy - 0.72) < 0.12) | (np.hypot(fx - 0.65, fy - 0.72) < 0.12)
        return (dots | (np.abs(fy - 0.45) < 0.07) & (np.abs(cx) < 0.35)).astype(float)
    if name == "spire":
        k = (fx * 2) % 1
        return (fy > 1 - 1.6 * (0.5 - np.abs(k - 0.5)) - 0.1).astype(float) * (fy > 0.25)
    if name == "tide":
        return ((((fy * 3.5 + 0.12 * np.sin(fx * two * 2)) % 1) < 0.33)).astype(float)
    if name == "vex":
        return ((((fy + np.abs(cx)) * 2.6) % 1) < 0.3).astype(float)
    if name == "ward":
        d = np.abs(((fx * 2) % 1) - 0.5) + np.abs(((fy * 2.5) % 1) - 0.5)
        return (d < 0.28).astype(float)
    if name == "wayfinder":
        star = ((np.abs(cx) < 0.09) | (np.abs(cy) < 0.07)) & (r < 0.45)
        diag = (np.abs(np.abs(cx) - np.abs(cy)) < 0.08) & (r < 0.28)
        return (star | diag).astype(float)
    if name == "wild":
        x = 0.5 + 0.28 * np.sin(fy * two * 1.3)
        leaf = (np.hypot(fx - (x + 0.2), ((fy * 3) % 1) - 0.5) < 0.14)
        return ((np.abs(fx - x) < 0.12) | leaf).astype(float)
    # any trim added later: a simple band
    return (np.abs(fy - 0.5) < 0.12).astype(float)


# Ember's own palette key (eight greys, light to dark) and material colours. The packs ship
# the key with the trims, so the game swaps these greys for the material's colours.
TRIM_KEY = [[240 - 30 * i] * 3 for i in range(8)]
TRIM_MATERIALS = {"amethyst": (154, 92, 198), "copper": (184, 106, 74), "diamond": (96, 226, 206),
                  "emerald": (24, 168, 70), "gold": (226, 180, 46), "iron": (200, 200, 204),
                  "lapis": (60, 104, 196), "netherite": (96, 86, 94), "quartz": (230, 220, 206),
                  "redstone": (196, 34, 20), "resin": (246, 128, 34)}


def trim_palette(name, st):
    dark = name.endswith("_darker")
    base = TRIM_MATERIALS.get(name.replace("_darker", ""), (180, 180, 180))
    if dark:
        base = darken(base, 0.22)
    hi, lo = lighten(base, 0.45), darken(base, 0.62)
    row = np.array([[mix(hi, lo, i / 7) for i in range(8)]], float)
    if st.get("sat", 1.0) != 1.0 or st.get("bright", 1.0) != 1.0:
        g = row.mean(-1, keepdims=True)
        row = (g + (row - g) * st.get("sat", 1.0)) * st.get("bright", 1.0)
    return to_img(row, None)


def keyed(level, keys, mask):
    """Paint levels (0 bright .. 1 dark) in the key colours only."""
    H, W = level.shape
    idx = np.clip(np.round(level * (len(keys) - 1)), 0, len(keys) - 1).astype(int)
    rgb = np.array(keys, float)[idx]
    return to_img(rgb, np.where(mask, 255.0, 0.0))


def trim_entity(name, layout, keys, A):
    W, H = layout["w"], layout["h"]
    m = ent_mask(layout)
    boxes = find_boxes(m)
    face, fx, fy, bid = face_maps(W, H, boxes)
    s = np.zeros((H, W))
    for f in (RIGHT, FRONT, LEFT, BACK, TOP):
        sel = face == f
        if sel.any():
            s[sel] = trim_pattern(name, fx[sel], fy[sel], f)
    on = (s > 0.5) & m & (face >= 0)
    # shading: light top-left of each stroke, dark rim below, flat middle (A sets contrast)
    up = np.zeros_like(on)
    up[1:] = on[:-1]
    down = np.zeros_like(on)
    down[:-1] = on[1:]
    level = np.full((H, W), 0.35)
    level[on & ~up] = 0.35 - 0.3 * A
    level[on & ~down] = 0.35 + 0.45 * A
    level[(face == BACK) | (face == RIGHT) | (face == LEFT)] += 0.12
    return keyed(np.clip(level, 0, 1), keys, on)


TRIM_ITEMS = {"helmet_trim": ("iron_helmet", (0.62, 0.78)), "chestplate_trim": ("iron_chestplate", (0.42, 0.56)),
              "leggings_trim": ("iron_leggings", (0.0, 0.18)), "boots_trim": ("iron_boots", (0.35, 0.5))}


def trim_item(name, files, keys, info, A):
    base, (a0, a1) = TRIM_ITEMS[name]
    data = files.get("textures/item/" + base + ".png")
    if data is None:
        return None
    sil = np.array(Image.open(io.BytesIO(data)).convert("RGBA"))[..., 3] > 0
    H, W = sil.shape
    rows = np.nonzero(sil.any(1))[0]
    if not len(rows):
        return None
    top, bot = rows.min(), rows.max() + 1
    y0 = top + int(round(a0 * (bot - top)))
    y1 = max(y0 + max(1, H // 16), top + int(round(a1 * (bot - top))))
    band = np.zeros_like(sil)
    band[y0:y1] = True
    inner = sil.copy()
    p = np.pad(sil, 1)
    inner &= p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    on = band & (inner if inner[y0:y1].any() else sil)
    yy, xx = np.mgrid[0:H, 0:W]
    level = np.full((H, W), 0.3)
    level[yy == y0] = 0.3 - 0.25 * A
    level[yy == y1 - 1] = 0.3 + 0.45 * A
    stud = on & (((xx // max(1, W // 8)) % 2) == 0) & (yy == (y0 + y1) // 2)
    level[stud] = 0.15
    return keyed(np.clip(level, 0, 1), keys, on)


def trim_textures(tex, pack, st, files, palettes=None):
    out, done = {}, 0
    keys = TRIM_KEY
    A = min(1.0, 0.45 + st["A"] * 0.55)
    trims = sorted(t for t in tex if t.startswith("trims/"))
    for k in trims:
        name = k.split("/")[-1][:-4]
        img = None
        if k.startswith("trims/entity/"):
            kind = k.split("/")[2]
            layout = tex.get(f"entity/equipment/{kind}/iron.png")
            if layout and "rects" in layout and (layout["w"], layout["h"]) == (tex[k]["w"], tex[k]["h"]):
                img = trim_entity(name, layout, keys, A)
        elif k.startswith("trims/items/") and name in TRIM_ITEMS:
            img = trim_item(name, files, keys, tex[k], A)
        if img is None:
            continue
        out["textures/" + k] = png(img)
        done += 1
    if done < len(trims):
        return {}, 0  # a game trim left in the game's greys would no longer match the key
    for k in sorted(t for t in tex if t.startswith("palettes/")):
        if k == "palettes/trim_base.png":
            img = to_img(np.array([TRIM_KEY], float), None)
        elif k.startswith("palettes/trim/"):
            img = trim_palette(k.split("/")[-1][:-4], st)
        else:
            continue
        out["textures/" + k] = png(img)
        done += 1
    return out, done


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
    maker = classify(name) or classify2(name, info)
    if maker is None:
        return None
    R = st["res"]
    if isinstance(maker, tuple) and maker[0] == "anim":
        return fire_anim(name, R, np.random.default_rng(seed(pack, name)), maker[1])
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
        irng = np.random.default_rng(seed(pack, "items"))
        for n in sorted(items):
            rel = f"textures/item/{n}.png"
            if rel in files:
                continue
            got = item2(n, tex["item/" + n + ".png"], irng)
            if got:
                for r, img in got.items():
                    files[r] = png(img)
                done_items += 1
        sky = 0
        if "environment/celestial/sun.png" in tex:
            files["textures/environment/celestial/sun.png"] = png(to_img(sun_img(32), None))
            sky += 1
        for i, m in enumerate(MOONS):
            if f"environment/celestial/moon/{m}.png" in tex:
                files[f"textures/environment/celestial/moon/{m}.png"] = png(to_img(moon_img(32, i), None))
                sky += 1
        mfiles, mcounts = misc_textures(tex, np.random.default_rng(seed(pack, "misc")))
        for rel, data in mfiles.items():
            files.setdefault(rel, data)
        efiles, done_ent = entity_textures(tex, pack, STYLES[pack])
        files.update(efiles)
        gfiles, done_gui = gui_textures(tex, pack, STYLES[pack])
        files.update(gfiles)
        tfiles, done_trim = trim_textures(tex, pack, STYLES[pack], files)
        files.update(tfiles)
        files.update(extras(pack, np.random.default_rng(seed(pack, "extras"))))
        kind, desc = DESCRIPTIONS[pack]
        path = os.path.join(out, pack.replace(" ", "-") + ".zip")
        meta = {"pack": {"description": desc, "min_format": MIN_FORMAT, "max_format": MAX_FORMAT}}
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("pack.mcmeta", json.dumps(meta, indent=2))
            z.writestr("pack.png", png(icon(kind)))
            for rel, data in sorted(files.items()):
                z.writestr("assets/minecraft/" + rel, data)
        report[pack] = {"blocks": done_blocks, "items": done_items, "sky": sky, "other": mcounts, "entities": done_ent, "gui": done_gui, "trims": done_trim,
                        "drawn": sum(1 for r in files if r.startswith("textures/") and r.endswith(".png")),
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
        "| Pack | All textures drawn | Blocks | Items | Mobs and entities | Menus and HUD | Armour trims | Particles | Paintings | Effect icons | Zip size |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pack, r in report.items():
        o = r["other"]
        lines.append(f"| {pack} | {r['drawn']} of {total} | {r['blocks']} of {nb} | {r['items']} of {ni} | "
                     f"{r.get('entities', 0)} of {counts.get('entity', 0)} | {r.get('gui', 0)} of {counts.get('gui', 0)} | "
                     f"{r.get('trims', 0)} of {counts.get('trims', 0) + counts.get('palettes', 0)} | "
                     f"{o.get('particle', 0)} of {counts.get('particle', 0)} | {o.get('painting', 0)} of {counts.get('painting', 0)} | "
                     f"{o.get('mob_effect', 0)} of {counts.get('mob_effect', 0)} | {r['bytes'] // 1024} KB |")
    lines += [
        "",
        "Blocks and items are drawn from the name of each texture. For blocks that show only part of",
        "their texture (beds, candles, lanterns, signs, workstations), the packs fill exactly the parts",
        "the game's models use, read from the model files. Particles, paintings, effect icons, map",
        "icons, the sky, rain, snow, clouds and the grass and leaf colour maps are drawn too.",
        "Mobs and other entities (chests, boats, banners, shields, worn armour) are drawn in the same",
        "places as the game's own: the scan keeps only which rectangles of each texture are filled, and",
        "the drawing finds the boxes of the model from that shape, so each box gets lit faces and a",
        "face where it has one. They are simpler than the block textures. The conduit's wind is left",
        "as the game's own.",
        "Menus, inventories and the HUD are redrawn in each pack's colours: container backgrounds keep",
        "the game's outline and slot positions (read by the scan as rectangles only), and buttons, tabs,",
        "hearts, bars, icons, signs and the title are Ember's own drawing. The title says EMBER, not the",
        "game's name. Animated menu sprites and the title panorama keep the game's look.",
        "Armour trims are Ember's own patterns, one per trim, with Ember's own palette key and",
        "material colours, so the game recolours them for each trim material as usual.",
        "Not drawn yet: fonts, which keep the game's look.",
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
