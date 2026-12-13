"""Read the list of texture files in a Minecraft client jar.

Only metadata is kept: each texture's path, size, frame count, how much of it
is see-through, and which parts of it the game's block models use (from the
model files, not the pictures). No pixels are copied; the packs are drawn from
scratch. For mob and other entity textures, whose layout lives in the game's
code, and for menus, the scan keeps the rectangles of the texture that are not
empty, where menu backgrounds put their sunken slots and boxes, and how menu
pieces stretch, so the drawings can fill the same places. For armour trims it keeps
the few key colours the game swaps for each trim material.
Usage: python3 -I tools/scan_jar.py <version> <out.json>
"""
import hashlib, io, json, sys, urllib.request, zipfile
from PIL import Image

VERSION, OUT = sys.argv[1], sys.argv[2]

def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()

manifest = json.loads(get("https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"))
entry = next(v for v in manifest["versions"] if v["id"] == VERSION)
version = json.loads(get(entry["url"]))
client = version["downloads"]["client"]
jar = get(client["url"])
if hashlib.sha1(jar).hexdigest() != client["sha1"]:
    sys.exit("client jar checksum mismatch")

def cover(mask):
    """Rectangles (x0, y0, x1, y1) covering the True cells of a list of rows."""
    h = len(mask)
    w = len(mask[0]) if h else 0
    rects, open_ = [], {}
    for y in range(h + 1):
        runs = []
        if y < h:
            row = mask[y]
            x = 0
            while x < w:
                if row[x]:
                    x0 = x
                    while x < w and row[x]:
                        x += 1
                    runs.append((x0, x))
                else:
                    x += 1
        nxt = {}
        for r in runs:
            nxt[r] = open_.pop(r, y)
        for (x0, x1), y0 in open_.items():
            rects.append([x0, y0, x1, y])
        open_ = nxt
    return rects


def panel_layout(im):
    """Where a menu background puts its sunken boxes (slots, fields) and its other
    marks (arrows, outlines): positions only, as rectangles."""
    rgba = im.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    L = [[(0.3 * px[x, y][0] + 0.59 * px[x, y][1] + 0.11 * px[x, y][2]) if px[x, y][3] > 200 else -1
          for x in range(w)] for y in range(h)]
    insets = []
    inside = [[False] * w for _ in range(h)]
    for y in range(1, h - 2):
        for x in range(1, w - 2):
            v = L[y][x]
            if v < 0 or inside[y][x] or L[y + 1][x + 1] < v + 25:
                continue
            if abs(L[y][x - 1] - v) <= 10 or abs(L[y - 1][x] - v) <= 10:
                continue
            rw = 0
            while x + rw < w and L[y][x + rw] >= 0 and abs(L[y][x + rw] - v) <= 10:
                rw += 1
            rh = 0
            while y + rh < h and L[y + rh][x] >= 0 and abs(L[y + rh][x] - v) <= 10:
                rh += 1
            if rw < 6 or rh < 6 or y + rh >= h or x + rw >= w:
                continue
            inner = [L[j][i] for j in range(y + 1, y + rh) for i in range(x + 1, x + rw)]
            if not inner or min(inner) < 0:
                continue
            im_ = sum(inner) / len(inner)
            bot = [L[y + rh - 1 + 1][i] for i in range(x + 1, x + rw)]
            rgt = [L[j][x + rw] for j in range(y + 1, y + rh)]
            if min(bot + rgt) < 0 or sum(bot) / len(bot) < im_ + 15 or sum(rgt) / len(rgt) < im_ + 15:
                continue
            insets.append([x, y, rw + 1, rh + 1])
            for j in range(y, y + rh + 1):
                for i in range(x, x + rw + 1):
                    inside[j][i] = True
    # the panel's own bevelled rim: within 4 pixels of an empty pixel
    import numpy as np
    empty = np.pad(np.array(L) < 0, 4, constant_values=True)
    rim = np.zeros((h, w), bool)
    for j in range(9):
        for i in range(9):
            rim |= empty[j:j + h, i:i + w]
    # the panel's own colour: the commonest shade outside the boxes and the rim
    hist = {}
    for y in range(h):
        for x in range(w):
            v = L[y][x]
            if v >= 0 and not inside[y][x] and not rim[y][x]:
                hist[int(v) // 8] = hist.get(int(v) // 8, 0) + 1
    base = (max(hist, key=hist.get) * 8 + 4) if hist else 128
    marks = [[L[y][x] >= 0 and not inside[y][x] and not rim[y][x] and abs(L[y][x] - base) > 25
              for x in range(w)] for y in range(h)]
    return insets, cover(marks)


def shape(im):
    """Rectangles (x0, y0, x1, y1) covering the non-empty pixels, and the share
    of those that are partly see-through."""
    a = im.convert("RGBA").getchannel("A")
    w, h = im.size
    px = a.load()
    rects, open_ = [], {}
    soft = solid = 0
    for y in range(h + 1):
        runs = []
        if y < h:
            x = 0
            while x < w:
                if px[x, y] > 0:
                    x0 = x
                    while x < w and px[x, y] > 0:
                        if px[x, y] < 250:
                            soft += 1
                        solid += 1
                        x += 1
                    runs.append((x0, x))
                else:
                    x += 1
        nxt = {}
        for r in runs:
            nxt[r] = open_.pop(r, y)
        for (x0, x1), y0 in open_.items():
            rects.append([x0, y0, x1, y])
        open_ = nxt
    return rects, round(soft / solid, 3) if solid else 0.0

index = {}
with zipfile.ZipFile(io.BytesIO(jar)) as z:
    names = set(z.namelist())
    for n in sorted(names):
        if not (n.startswith("assets/minecraft/textures/") and n.endswith(".png")):
            continue
        rel = n[len("assets/minecraft/textures/"):]
        im = Image.open(io.BytesIO(z.read(n)))
        w, h = im.size
        frames = 1
        if n + ".mcmeta" in names:
            meta = json.loads(z.read(n + ".mcmeta"))
            if "animation" in meta:
                fw = meta["animation"].get("width", w)
                fh = meta["animation"].get("height", fw)
                frames = max(1, h // fh) if fh else 1
        clear = 0.0
        if im.mode in ("RGBA", "LA", "P"):
            a = im.convert("RGBA").getchannel("A")
            hist = a.histogram()
            clear = hist[0] / float(w * h)
        index[rel] = {"w": w, "h": h, "frames": frames, "clear": round(clear, 3)}
        if rel.startswith(("entity/", "gui/", "trims/")) and w <= 512 and h <= 512:
            index[rel]["rects"], index[rel]["soft"] = shape(im)
        if n + ".mcmeta" in names:
            meta = json.loads(z.read(n + ".mcmeta"))
            if "gui" in meta:
                index[rel]["gui"] = meta["gui"]
        if rel.startswith("gui/") and w >= 128 and h >= 128 and w <= 512 and not rel.startswith("gui/title/"):
            index[rel]["insets"], index[rel]["marks"] = panel_layout(im)

# Which rectangles of each texture the block and item models use (0-16 units),
# so a drawing can fill exactly the parts that show in game.
def load_model(z, names, ref, cache):
    ref = ref.split(":")[-1]
    if ref in cache:
        return cache[ref]
    p = "assets/minecraft/models/" + ref + ".json"
    m = json.loads(z.read(p)) if p in names else {}
    tex, elems = {}, None
    if "parent" in m and not m["parent"].startswith("builtin/"):
        ptex, pel = load_model(z, names, m["parent"], cache)
        tex.update(ptex); elems = pel
    tex.update(m.get("textures", {}))
    if "elements" in m:
        elems = m["elements"]
    cache[ref] = (tex, elems)
    return cache[ref]

def resolve(tex, v, depth=0):
    while isinstance(v, str) and v.startswith("#") and depth < 10:
        v = tex.get(v[1:]); depth += 1
    return v.split(":")[-1] if isinstance(v, str) else None

def face_uv(el, side):
    (x0, y0, z0), (x1, y1, z1) = el["from"], el["to"]
    if side in ("north", "south"):
        return [x0, 16 - y1, x1, 16 - y0]
    if side in ("east", "west"):
        return [z0, 16 - y1, z1, 16 - y0]
    return [x0, z0, x1, z1]

uses = {}
with zipfile.ZipFile(io.BytesIO(jar)) as z:
    names = set(z.namelist()); cache = {}
    for n in sorted(names):
        if not (n.startswith("assets/minecraft/models/") and n.endswith(".json")):
            continue
        ref = n[len("assets/minecraft/models/"):-5]
        try:
            tex, elems = load_model(z, names, ref, cache)
        except Exception:
            continue
        for el in elems or []:
            for side, f in el.get("faces", {}).items():
                t = resolve(tex, f.get("texture"))
                if not t:
                    continue
                uv = f.get("uv") or face_uv(el, side)
                r = [round(min(uv[0], uv[2]), 2), round(min(uv[1], uv[3]), 2),
                     round(max(uv[0], uv[2]), 2), round(max(uv[1], uv[3]), 2)]
                u = uses.setdefault(t + ".png", [])
                if r not in u:
                    u.append(r)
        if ref.startswith("item/") and not elems:
            l0 = resolve(tex, "#layer0")
            if l0:
                index.get(l0 + ".png", {}).setdefault("sprite", True)
for rel, rects in uses.items():
    if rel in index:
        index[rel]["uv"] = rects

# Paletted textures (armour trims): which atlas recolours which textures, and the few
# key colours of each palette key, so a drawing can use the colours the game swaps.
palettes = {}
with zipfile.ZipFile(io.BytesIO(jar)) as z:
    names = sorted(z.namelist())
    for n in names:
        if not (n.startswith("assets/minecraft/atlases/") and n.endswith(".json")):
            continue
        try:
            atlas = json.loads(z.read(n))
        except Exception:
            continue
        for src in atlas.get("sources", []):
            key = src.get("palette_key")
            if not key:
                continue
            key = key.split(":")[-1]
            colours = []
            for kp in ("assets/minecraft/textures/" + key + ".png",):
                if kp in names:
                    im = Image.open(io.BytesIO(z.read(kp))).convert("RGBA")
                    for c in im.getdata():
                        if c[3] and list(c[:3]) not in colours:
                            colours.append(list(c[:3]))
            palettes.setdefault(n.split("/")[-1][:-5], []).append({
                "key": key, "key_colours": colours,
                "textures": [t.split(":")[-1] for t in src.get("textures", [])],
                "permutations": sorted(src.get("permutations", {}))})
    extra = [n for n in names if ("trim" in n or "palette" in n) and not n.endswith(".class")]

json.dump({"version": VERSION, "pack_format_hint": version.get("pack_version"), "textures": index,
           "palettes": palettes, "trim_files": extra[:300]},
          open(OUT, "w"), indent=0)
by_dir = {}
for rel in index:
    d = rel.split("/")[0]
    by_dir[d] = by_dir.get(d, 0) + 1
print("total", len(index))
for d, c in sorted(by_dir.items(), key=lambda x: -x[1]):
    print(" ", d, c)
