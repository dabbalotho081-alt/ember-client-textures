"""Read the list of texture files in a Minecraft client jar.

Only metadata is kept: each texture's path, size, frame count and how much of
it is see-through. No pixels are copied; the packs are drawn from scratch.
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

json.dump({"version": VERSION, "pack_format_hint": version.get("pack_version"), "textures": index},
          open(OUT, "w"), indent=0)
by_dir = {}
for rel in index:
    d = rel.split("/")[0]
    by_dir[d] = by_dir.get(d, 0) + 1
print("total", len(index))
for d, c in sorted(by_dir.items(), key=lambda x: -x[1]):
    print(" ", d, c)
