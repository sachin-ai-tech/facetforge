#!/usr/bin/env python3
"""Render a FacetForge pack to a PNG (software rasteriser).

Dev/demo tool only — needs numpy + Pillow. The toolkit itself has no
dependencies. Scene: the medieval village on a grass disc with a stone
plaza, dirt path, pond, distant hills and clouds. Real generated
geometry only: z-buffered triangles, procedural textures sampled
per-pixel, a sun shadow map with PCF, hemisphere ambient, fog and
ACES tone mapping, 2x supersampling for clean edges.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facetforge as ff
import numpy as np
from PIL import Image, ImageFilter

LAYOUT = {  # name: (x, z, rot_y)
    "house": (-7.3, -2.7, 22), "tower": (7.4, -5.0, -14),
    "windmill": (-1.6, -6.6, 10), "forge": (6.3, -1.5, 24),
    "market-stall": (-5.3, 3.5, 28), "well": (0.4, 0.2, 0),
    "cart": (5.3, 5.7, -18), "lamp": (-2.2, 3.6, 0),
    "lamp2": (2.6, -2.2, 0), "signpost": (2.5, 3.3, -20),
    "fence": (-8.4, 4.8, 30), "hay-bale": (-7.1, 6.7, 15),
    "barrel": (-3.1, 1.3, 0), "crate": (-3.8, 1.9, 18),
    "tree": (-9.5, 0.6, 0), "tree2": (9.1, 3.5, 40),
    "pine": (3.4, -6.4, 0), "pine2": (-9.2, -4.6, 0),
    "pine3": (9.4, -3.4, 0), "rock": (-1.4, 5.4, 0),
    "bridge": (0.6, 7.6, -8),
}

def _add(tris, parts, x=0.0, z=0.0, ry=0.0):
    rad = math.radians(ry)
    for part in parts:
        part = dict(part)
        px, py, pz = part.get("pos", [0, 0, 0])
        part["pos"] = [px * math.cos(rad) + pz * math.sin(rad) + x, py,
                       -px * math.sin(rad) + pz * math.cos(rad) + z]
        rot = list(part.get("rot", [0, 0, 0]))
        rot[1] += ry
        part["rot"] = rot
        tris.extend(ff.build_part(part))

def scene_tris(pack="medieval-village"):
    palette_name, _names = ff.PACKS[pack]
    tris = []
    # clouds drifting behind the village
    for x, y, z, s_ in ((-11, 8.6, -15, 1.35), (8, 9.6, -17, 1.6),
                        (16, 7.8, -12, 1.1)):
        for dx, r in ((-1.4, 0.85), (0, 1.15), (1.45, 0.8)):
            _add(tris, [{"shape": "sphere", "radius": r * s_, "rings": 5,
                         "sides": 9, "color": "#fdfbf6",
                         "pos": [dx * s_, y, 0], "scale": [1.25, 0.52, 0.8]}], x, z)
    # ground: layered grass discs for a soft rim
    for radius, height, y, col in ((13.2, 0.5, -0.42, "#93ad6d"),
                                   (12.6, 0.42, -0.22, "#a3ba7a"),
                                   (11.9, 0.3, -0.08, "#b2c488")):
        _add(tris, [{"shape": "cylinder", "radius": radius, "height": height,
                     "sides": 48, "color": col, "mat": "grass",
                     "pos": [0, y, 0]}])
    # stone plaza around the well + dirt path to the bridge
    _add(tris, [{"shape": "cylinder", "radius": 3.6, "height": 0.09,
                 "sides": 26, "color": "#cfc4a8", "mat": "stone",
                 "pos": [0.3, 0.13, 0.7]}])
    _add(tris, [{"shape": "cylinder", "radius": 2.9, "height": 0.11,
                 "sides": 22, "color": "#dccfae", "mat": "stone",
                 "pos": [0.3, 0.17, 0.7]}])
    for i in range(7):
        t = i / 8.0
        x = 0.5 + 0.5 * math.sin(t * 2.4)
        z = 3.6 + t * 4.6
        _add(tris, [{"shape": "cylinder", "radius": 1.05 - 0.25 * t,
                     "height": 0.07, "sides": 12, "color": "#c2a878",
                     "mat": "dirt", "pos": [x, 0.12, z],
                     "scale": [1.25, 1, 0.85]}])
    # pond glinting at the bridge end
    _add(tris, [{"shape": "cylinder", "radius": 3.1, "height": 0.08,
                 "sides": 22, "color": "#7fb2c4", "mat": "water",
                 "pos": [0.7, 0.11, 10.6], "scale": [1.5, 1, 0.62]}])
    # grass tufts + flower dots scattered deterministically
    seed = 7
    for i in range(46):
        seed = (seed * 1103515245 + 12345) % (2 ** 31)
        a = (seed % 628) / 100.0
        r = 4.2 + (seed >> 8) % 72 / 10.0
        x, z = r * math.cos(a), r * math.sin(a) * 0.92
        if abs(x) < 4.4 and -1 < z < 9:
            continue
        col = "#7d9c5c" if i % 3 else "#6e8f52"
        _add(tris, [{"shape": "cone", "radius": 0.2, "height": 0.42,
                     "sides": 5, "color": col, "mat": "foliage",
                     "pos": [x, 0.2, z]}])
        if i % 4 == 0:
            _add(tris, [{"shape": "sphere", "radius": 0.09, "rings": 3,
                         "sides": 6, "color": "#e88ca0" if i % 8 else "#f2d06b",
                         "pos": [x + 0.18, 0.34, z + 0.1]}])
    for key, (x, z, ry) in LAYOUT.items():
        name = key.rstrip("23")
        palette = ff.varied_palette(
            palette_name, name + key[-1] if key[-1].isdigit() else name)
        _add(tris, ff.RECIPES[name](palette), x, z, ry)
    return tris

# ---------------------------------------------------------------- rasteriser

SUN = np.array([-0.52, 0.86, 0.44], dtype=np.float64)
SUN = SUN / np.linalg.norm(SUN)
SUN_COL = np.array([1.0, 0.90, 0.76]) * 2.75
SKY_COL = np.array([0.62, 0.74, 0.92]) * 0.78
GND_COL = np.array([0.55, 0.48, 0.36]) * 0.42
FOG_COL = np.array([0.93, 0.89, 0.80])

def _srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def _lin_to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92,
                    1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)

def _look_at(eye, target, up=np.array([0.0, 1.0, 0.0])):
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    return right, up2, fwd

_tex_np = {}

def _texture_np(name):
    if name not in _tex_np:
        rows = ff.texture_rows(name)
        arr = np.array(rows, dtype=np.float64) / 255.0
        _tex_np[name] = _srgb_to_lin(arr)
    return _tex_np[name]

def _shadow_map(pos, size=2048, extent=17.0):
    """Orthographic depth from the sun over the village disc."""
    right, up, fwd = _look_at(SUN * 40, np.array([0.0, 0.0, 0.0]))
    rel = pos - SUN * 40
    lx = rel @ right
    ly = rel @ up
    lz = rel @ fwd
    sx = (lx / extent * 0.5 + 0.5) * size
    sy = (0.5 - ly / extent * 0.5) * size
    depth = np.full((size, size), 1e9, dtype=np.float64)
    for t in range(len(pos)):
        xs, ys, zs = sx[t], sy[t], lz[t]
        x0, x1 = max(0, int(xs.min())), min(size - 1, int(xs.max()) + 1)
        y0, y1 = max(0, int(ys.min())), min(size - 1, int(ys.max()) + 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                             np.arange(y0, y1 + 1) + 0.5)
        den = ((ys[1] - ys[2]) * (xs[0] - xs[2])
               + (xs[2] - xs[1]) * (ys[0] - ys[2]))
        if abs(den) < 1e-9:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2])
              + (xs[2] - xs[1]) * (gy - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (gx - xs[2])
              + (xs[0] - xs[2]) * (gy - ys[2])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
        sub = depth[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z < sub)
        sub[upd] = z[upd]
    return depth, (right, up, fwd, extent, size)

def render(tris, size=(1400, 1000), bg=None, fit=None):
    ss = 2  # supersample, then downscale
    W, H = size[0] * ss, size[1] * ss
    pos = np.array([[t[0], t[1], t[2]] for t in tris], dtype=np.float64)
    col = _srgb_to_lin(np.array([t[3] for t in tris], dtype=np.float64))
    mats = [t[4] or "plain" for t in tris]
    uv = np.array([t[5] for t in tris], dtype=np.float64)
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)

    shadow, (sright, sup, sfwd, sextent, ssize) = _shadow_map(pos)

    eye = np.array([16.5, 14.5, 21.5])
    target = np.array([0.0, 0.6, 0.4])
    right, up, fwd = _look_at(eye, target)
    rel = pos - eye
    cx, cy, cz = rel @ right, rel @ up, rel @ fwd
    focal = (H / 2) / math.tan(math.radians(19))
    sx = W / 2 + cx / np.maximum(cz, 0.1) * focal
    sy = H / 2 - cy / np.maximum(cz, 0.1) * focal
    inv_z = 1.0 / np.maximum(cz, 0.1)

    # sky gradient background (warm horizon to pale blue)
    horizon = _srgb_to_lin(np.array([0.965, 0.929, 0.851]))
    zenith = _srgb_to_lin(np.array([0.639, 0.761, 0.859]))
    tt = np.clip(1.15 - np.arange(H) / H * 1.5, 0, 1) ** 0.8
    img = (horizon[None, None, :] * (1 - tt[:, None, None])
           + zenith[None, None, :] * tt[:, None, None])
    img = np.repeat(img, W, axis=1).astype(np.float64)
    zbuf = np.full((H, W), 1e9)

    view_dir = -fwd
    for t in range(len(pos)):
        if (cz[t] < 0.5).any():
            continue
        xs, ys = sx[t], sy[t]
        x0, x1 = max(0, int(xs.min())), min(W - 1, int(xs.max()) + 1)
        y0, y1 = max(0, int(ys.min())), min(H - 1, int(ys.max()) + 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                             np.arange(y0, y1 + 1) + 0.5)
        den = ((ys[1] - ys[2]) * (xs[0] - xs[2])
               + (xs[2] - xs[1]) * (ys[0] - ys[2]))
        if abs(den) < 1e-9:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2])
              + (xs[2] - xs[1]) * (gy - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (gx - xs[2])
              + (xs[0] - xs[2]) * (gy - ys[2])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        iz = w0 * inv_z[t, 0] + w1 * inv_z[t, 1] + w2 * inv_z[t, 2]
        depth = 1.0 / np.maximum(iz, 1e-9)
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (depth < sub_z)
        if not upd.any():
            continue
        # perspective-correct interpolation weights
        pw = np.stack([w0 * inv_z[t, 0], w1 * inv_z[t, 1],
                       w2 * inv_z[t, 2]]) / np.maximum(iz, 1e-9)
        mat = mats[t]
        tex_name, _rough, _metal, emissive = ff.MATERIALS[mat]
        base = np.broadcast_to(col[t], gx.shape + (3,)).copy()
        if tex_name:
            u = pw[0] * uv[t, 0, 0] + pw[1] * uv[t, 1, 0] + pw[2] * uv[t, 2, 0]
            v = pw[0] * uv[t, 0, 1] + pw[1] * uv[t, 1, 1] + pw[2] * uv[t, 2, 1]
            tex = _texture_np(tex_name)
            th, tw = tex.shape[:2]
            tx = (u * tw).astype(np.int64) % tw
            ty = (v * th).astype(np.int64) % th
            base = base * tex[ty, tx]
        n = nrm[t]
        if np.dot(n, view_dir) > 0:
            n = -n  # double-sided lighting
        diff = max(0.0, float(np.dot(n, SUN)))
        hemi = SKY_COL * (0.5 + 0.5 * n[1]) + GND_COL * (0.5 - 0.5 * n[1])
        light = np.broadcast_to(hemi, gx.shape + (3,)).copy()
        if diff > 0:
            # world position per pixel -> shadow map lookup (3x3 PCF)
            wp = (pw[0][..., None] * pos[t, 0] + pw[1][..., None] * pos[t, 1]
                  + pw[2][..., None] * pos[t, 2])
            srel = wp - SUN * 40
            lx = srel @ sright
            ly = srel @ sup
            lz = srel @ sfwd
            px = ((lx / sextent * 0.5 + 0.5) * ssize).astype(np.int64)
            py = ((0.5 - ly / sextent * 0.5) * ssize).astype(np.int64)
            bias = 0.035 + 0.05 * (1 - diff)
            lit = np.zeros(gx.shape)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    qx = np.clip(px + dx, 0, ssize - 1)
                    qy = np.clip(py + dy, 0, ssize - 1)
                    lit += (lz - bias <= shadow[qy, qx])
            lit /= 9.0
            # outside the shadow camera: fully lit
            outside = (np.abs(lx) > sextent / 2) | (np.abs(ly) > sextent / 2)
            lit = np.where(outside, 1.0, lit)
            light = light + SUN_COL * (diff * lit)[..., None]
        shaded = base * light
        if emissive:
            shaded = shaded + col[t] * np.array(emissive) * 1.35
        fog_f = np.clip((depth - 40) / 60, 0, 1) ** 1.4
        shaded = shaded * (1 - fog_f[..., None]) \
            + _srgb_to_lin(FOG_COL) * fog_f[..., None]
        sub = img[y0:y1 + 1, x0:x1 + 1]
        sub[upd] = shaded[upd]
        sub_z[upd] = depth[upd]

    # ACES tone mapping + sRGB, then downscale
    x = img * 1.22
    img = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    img = _lin_to_srgb(img)
    img = img.reshape(size[1], ss, size[0], ss, 3).mean(axis=(1, 3))
    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=38,
                                              threshold=2))

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "assets/demo-village.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    render(scene_tris()).save(out)
    print("wrote", out)
