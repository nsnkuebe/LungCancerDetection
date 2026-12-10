from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

root = (
    Path(__file__).resolve().parent.parent
    / "Dataset"
    / "The IQ-OTHNCCD lung cancer dataset"
)
stats = defaultdict(lambda: defaultdict(Counter))

for f in root.rglob("*"):
    if f.suffix.lower() not in (".jpg", ".jpeg"):
        continue
    with Image.open(f) as im:
        s = stats[f.parent.name]
        s["n"]["n"] += 1
        s["dim"][f"{im.width}x{im.height}"] += 1
        s["dpi"][f"{im.info.get('dpi', (0, 0))[0]:g} DPI"] += 1
        s["bits"][f"{8 * len(im.getbands())}-bit/pixel"] += 1
        s["color"][im.mode] += 1

def fmt(c):
    return ", ".join(f"{k} ({n})" for k, n in c.most_common())

print("Class folder | Images | Dimensions | Resolution | Bit depth | Color representation")
for cls, s in sorted(stats.items()):
    print(f"{cls} | {s['n']['n']} | {fmt(s['dim'])} | {fmt(s['dpi'])} | {fmt(s['bits'])} | {fmt(s['color'])}")