"""Read the list of texture files in a Minecraft client jar.

Only metadata is kept: each texture's path, size, frame count, how much of it
is see-through, and which parts of it the game's block models use (from the
model files, not the pictures). No pixels are copied; the packs are drawn from
scratch.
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

json.dump({"version": VERSION, "pack_format_hint": version.get("pack_version"), "textures": index},
          open(OUT, "w"), indent=0)
by_dir = {}
for rel in index:
    d = rel.split("/")[0]
    by_dir[d] = by_dir.get(d, 0) + 1
print("total", len(index))
for d, c in sorted(by_dir.items(), key=lambda x: -x[1]):
    print(" ", d, c)
