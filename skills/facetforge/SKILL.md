---
name: facetforge
description: Turn one line ("medieval village pack") into a coherent low-poly 3D game asset pack of .glb files, composed from primitives by a zero-dependency Python toolkit. No Blender, no Node, no image model. Use when the user wants game assets, a themed prop pack, or low-poly models for Godot, Unity, Unreal or three.js.
---

# FacetForge

You compose low-poly 3D assets from primitives. A small Python toolkit
turns your composition into binary glTF (`.glb`) files with flat shading,
vertex colours, embedded procedural textures (wood, stone, shingles,
plaster, foliage, fabric, straw, grass, dirt, metal, crystal, water),
world-scale UVs, PBR materials and emissive glow parts, plus a browser
preview the user can orbit.

Requirements: Python 3.9+ only. Nothing to install.

## Workflow

1. **Pick a pack or compose.** Built-in themed packs are the fastest path:

   ```bash
   python3 tools/facetforge.py list
   python3 tools/facetforge.py pack medieval-village --out out/medieval-village
   ```

   Packs: `medieval-village` (17 assets), `forest` (11), `desert` (11),
   `sci-fi-base` (8). Each run writes one `.glb` per asset, a
   `pack.json` manifest (names, triangle counts, sizes in metres) and a
   self-contained `preview.html`.

2. **Show the preview.** Tell the user to open `preview.html` — drag to
   orbit, scroll to zoom. Never claim an asset looks right without the
   preview or a render; check proportions against `pack.json` sizes.

3. **Custom assets** when the pack does not cover the request. Write a
   JSON spec and build it:

   ```json
   {"name": "hut", "parts": [
     {"shape": "box",   "size": [2, 1.5, 2], "pos": [0, 0.75, 0], "color": "#e8dcc3", "mat": "plaster"},
     {"shape": "prism", "width": 2.6, "height": 1.1, "depth": 2.6,
      "pos": [0, 1.5, 0], "color": "#b5533c", "mat": "shingles"}]}
   ```

   ```bash
   python3 tools/facetforge.py build hut.json --out out
   ```

4. **Single built-in asset** in another palette:

   ```bash
   python3 tools/facetforge.py asset windmill --palette desert --out out
   ```

## Composition rules

- Units are **metres**, origin on the **ground**, front facing **+Z**.
  A house is ~3.8 m wide, a door ~1.5 m tall, a pine ~4.2 m.
- Shapes: `box` (`size`), `cylinder` (`radius`, `height`, optional
  `sides`, `top_radius`), `cone`, `sphere` (`radius`, optional
  `rings`/`sides`), `prism` (gable roof: `width`, `height`, `depth`),
  `pyramid`. Every part takes `pos`, `rot` (degrees, XYZ), `scale`,
  and `color` (`#rrggbb`).
- Keep it low-poly: cylinders/cones at 6–10 sides, spheres at
  4–6 rings. Flat shading is automatic; colour plus material does
  the styling.
- Every part takes an optional `mat`: `plaster`, `shingles`, `wood`,
  `stone`, `foliage`, `fabric`, `stripes`, `straw`, `grass`, `dirt`,
  `metal`, `glass`, `crystal`, `water`, `glow` (emissive), `flame`
  (emissive) or `plain`. Textures are luminance maps — the part
  colour carries the hue, so pick colour and material together
  (red + `shingles` for a roof, brown + `wood` for planks, warm
  yellow + `glow` for a lit window). UVs are world-scale automatic;
  texture detail repeats every 1.7 m on every shape.
- Use **one palette per pack** so assets match. Palette keys:
  `wall`, `roof`, `wood`, `trim`, `stone`, `leaf`, `glass`, `accent`,
  `glow` (lit windows/lanterns), `dark` (iron, openings).
  Built-in palettes: `medieval`, `forest`, `desert`, `scifi` — or
  define the same keys with your own hex values in a spec.
- Build silhouettes first: big shapes, then trim (door, windows, bands).
  Detail in layers: silhouette, structure (posts, beams, bands),
  then life (glowing windows, knobs, cargo, vines). Built-in
  recipes run 20–80 parts; keep custom assets in that spirit.
- Roofs are `prism` or `cone`, never a rotated box. Trunks and posts
  are 6-sided cylinders. Rocks are squashed spheres (`scale` y < 1).

## Honest limits — say these plainly

- Low-poly and stylised-realistic, not AAA and not photographic:
  procedural 192×192 textures and PBR materials over simple shapes.
  No normal maps, rigs, animation or colliders yet.
- Vertex colours multiply the textures; engines must keep vertex
  colours enabled (Godot/Unity/Unreal/three.js all do by default
  for glTF).
- The preview loads three.js from a CDN, so it needs internet once;
  the `.glb` files themselves work fully offline.

## Verify before you report

```bash
python3 -m unittest discover -s tests -v
```

Report: pack name, asset count, total triangles, output folder, and
the preview path. Do not invent star counts or claim this is the
first/only tool of its kind — similar skills exist; the angle here is
zero dependencies (no Node, no Chrome, no Blender) and one-line packs.
