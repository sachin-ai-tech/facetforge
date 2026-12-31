#!/usr/bin/env python3
"""Make the README banner: minimal, off-white, one accent, real render."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFont
from render_demo import render, scene_tris

W, H = 1280, 640
BG = (244, 241, 234)
INK = (28, 26, 23)
MUTED = (107, 101, 92)
ACCENT = (181, 83, 60)

def font(size, bold=False):
    name = "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"
    return ImageFont.truetype("/usr/share/fonts/truetype/liberation/" + name, size)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
d.rectangle([0, 0, W - 1, H - 1], outline=(216, 210, 198), width=2)

scene = render(scene_tris(), size=(760, 560), bg=BG)
img.paste(scene, (500, 40))

x = 64
d.rectangle([x, 108, x + 44, 114], fill=ACCENT)
d.text((x, 136), "FacetForge", font=font(64, bold=True), fill=INK)
lines = ["One line in. A low-poly 3D",
         "asset pack out — as .glb files."]
for i, line in enumerate(lines):
    d.text((x, 228 + i * 40), line, font=font(29), fill=INK)
sub = ["Textured. No Blender. No image model.",
       "Zero-dependency Python.",
       "Godot · Unity · Unreal · three.js"]
for i, line in enumerate(sub):
    d.text((x, 336 + i * 32), line, font=font(21), fill=MUTED)
d.text((x, 478), "npx skills add sachin-ai-tech/facetforge",
       font=font(19), fill=ACCENT)

out = sys.argv[1] if len(sys.argv) > 1 else "assets/banner.png"
img.save(out)
print("wrote", out)
