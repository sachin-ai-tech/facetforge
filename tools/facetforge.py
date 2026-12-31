#!/usr/bin/env python3
"""FacetForge — low-poly 3D game asset packs as code.

Zero dependencies. Python 3.9+ standard library only.
Composes flat-shaded primitives (box / cylinder / cone / sphere / prism /
pyramid) into binary glTF (.glb) files with vertex colours, procedural
textures (wood, stone, shingles, plaster, foliage, ...) generated in
pure Python and embedded in the .glb, world-scale UVs, PBR materials
and emissive glow parts. No Blender, no Node, no image model, no account.
"""
import argparse
import base64
import json
import math
import os
import struct
import sys
import zlib

VERSION = "0.3.0"

# ---------------------------------------------------------------- colours

def hex_to_rgb(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

def shade(rgb, f):
    return tuple(min(1.0, max(0.0, c * f)) for c in rgb)

class MatColor(str):
    """A hex colour that remembers which palette key it came from,
    so the part automatically gets that key's material (wall ->
    plaster, roof -> shingles, wood/trim -> wood, stone -> stone,
    leaf -> foliage, glass -> glass, accent -> fabric, glow ->
    emissive, dark -> metal). Plain hex strings stay untextured
    unless the part sets "mat" explicitly."""
    def __new__(cls, value, key=None):
        obj = super().__new__(cls, value)
        obj.key = key
        return obj

# ---------------------------------------------------------------- materials
# Textures are near-white luminance maps: the vertex colour carries the
# hue (palette + per-asset tint), the texture carries the surface detail.
# That keeps one small texture set working for every palette.

MATERIALS = {
    # name:      texture,    roughness, metallic, emissive (linear-ish rgb)
    "plaster":  ("plaster",  0.95, 0.0, None),
    "shingles": ("shingles", 0.90, 0.0, None),
    "wood":     ("wood",     0.82, 0.0, None),
    "stone":    ("stone",    0.96, 0.0, None),
    "foliage":  ("foliage",  1.00, 0.0, None),
    "fabric":   ("fabric",   0.95, 0.0, None),
    "stripes":  ("stripes",  0.95, 0.0, None),
    "straw":    ("straw",    0.95, 0.0, None),
    "grass":    ("grass",    1.00, 0.0, None),
    "dirt":     ("dirt",     1.00, 0.0, None),
    "metal":    ("metal",    0.45, 0.65, None),
    "glass":    (None,       0.12, 0.15, None),
    "crystal":  ("crystal",  0.18, 0.10, (0.10, 0.10, 0.12)),
    "water":    ("water",    0.08, 0.20, None),
    "glow":     (None,       0.50, 0.0, (1.00, 0.78, 0.42)),
    "flame":    (None,       0.60, 0.0, (1.00, 0.52, 0.16)),
    "plain":    (None,       0.90, 0.0, None),
}

KEY_MATERIAL = {
    "wall": "plaster", "roof": "shingles", "wood": "wood",
    "trim": "wood", "stone": "stone", "leaf": "foliage",
    "glass": "glass", "accent": "fabric", "glow": "glow",
    "dark": "metal",
}

# Hard-coded recipe colours that deserve a material of their own.
HEX_MATERIAL = {
    "#e8643c": "flame", "#f28c3c": "flame", "#ffb347": "flame",
    "#ff5a4b": "flame", "#7dd87d": "glow", "#4a7a96": "water",
}

def part_material(part):
    mat = part.get("mat")
    if mat:
        if mat not in MATERIALS:
            raise ValueError("unknown mat %r (use %s)"
                             % (mat, ", ".join(sorted(MATERIALS))))
        return mat
    col = part.get("color", "#cccccc")
    key = getattr(col, "key", None)
    if key in KEY_MATERIAL:
        return KEY_MATERIAL[key]
    return HEX_MATERIAL.get(str(col).lower(), "plain")

# ------------------------------------------------------- procedural textures
# Deterministic, tileable, pure stdlib. Each painter returns rows of
# (r, g, b) 0..255 at TEX_SIZE; values are quantised so PNGs stay small.

TEX_SIZE = 192
TEX_TILE_M = 1.7  # metres of surface per texture repeat (UV scale)

def _hash2(ix, iy, seed):
    n = (ix * 374761393 + iy * 668265263 + seed * 974634211) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0

def _vnoise(x, y, cells, seed):
    """Tileable value noise; x, y in [0, 1)."""
    gx, gy = x * cells, y * cells
    ix, iy = int(gx), int(gy)
    fx, fy = gx - ix, gy - iy
    sx = fx * fx * (3 - 2 * fx)
    sy = fy * fy * (3 - 2 * fy)
    a = _hash2(ix % cells, iy % cells, seed)
    b = _hash2((ix + 1) % cells, iy % cells, seed)
    c = _hash2(ix % cells, (iy + 1) % cells, seed)
    d = _hash2((ix + 1) % cells, (iy + 1) % cells, seed)
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy

def _fbm(x, y, cells, seed, octaves=4):
    total, amp, norm = 0.0, 0.55, 0.0
    for o in range(octaves):
        total += amp * _vnoise(x, y, cells * (2 ** o), seed + o * 131)
        norm += amp
        amp *= 0.55
    return total / norm

def _lum_table(seed, cells, octaves=4, size=128):
    """Low-res fbm table, bilinearly sampled by painters (fast)."""
    return [[_fbm(i / size, j / size, cells, seed, octaves)
             for i in range(size)] for j in range(size)]

def _sample(table, x, y):
    n = len(table)
    gx, gy = (x % 1.0) * n, (y % 1.0) * n
    ix, iy = int(gx), int(gy)
    fx, fy = gx - ix, gy - iy
    a = table[iy % n][ix % n]
    b = table[iy % n][(ix + 1) % n]
    c = table[(iy + 1) % n][ix % n]
    d = table[(iy + 1) % n][(ix + 1) % n]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy

def _px(lum, tint=(1.0, 1.0, 1.0)):
    return tuple(max(0, min(255, int(round(255 * lum * t / 5.0)) * 5))
                 for t in tint)

def _paint(fn):
    s = TEX_SIZE
    return [[fn(i / s, j / s, i, j) for i in range(s)] for j in range(s)]

def _tex_wood():
    grain = _lum_table(11, 4, 3)
    fine = _lum_table(23, 24, 2)
    def fn(x, y, i, j):
        plank = (j // 32) % 6
        seam = 0.55 if j % 32 < 2 else 1.0
        streak = 0.5 + 0.5 * math.sin((x * 58 + _sample(grain, x, y) * 14
                                       + plank * 2.7) * math.pi)
        lum = (0.86 + 0.14 * streak) * (0.92 + 0.16 * _sample(fine, x, y))
        lum *= 0.94 + 0.1 * _hash2(plank, 3, 7)
        return _px(lum * seam, (1.0, 0.97, 0.92))
    return _paint(fn)

def _tex_stone():
    blotch = _lum_table(31, 5, 4)
    fine = _lum_table(41, 32, 2)
    def fn(x, y, i, j):
        row = j // 24
        off = 32 if row % 2 else 0
        col = (i + off) // 64
        mortar = (j % 24 < 2) or ((i + off) % 64 < 2)
        if mortar:
            return _px(0.58 + 0.08 * _sample(fine, x, y), (0.96, 0.95, 0.93))
        lum = 0.9 + 0.16 * (_sample(blotch, x, y) - 0.5)
        lum *= 0.93 + 0.12 * _hash2(col, row, 5)
        lum *= 0.94 + 0.12 * _sample(fine, x, y)
        return _px(lum, (0.99, 0.98, 0.96))
    return _paint(fn)

def _tex_shingles():
    fine = _lum_table(53, 28, 2)
    def fn(x, y, i, j):
        row = j // 28
        off = 24 if row % 2 else 0
        col = (i + off) // 48
        edge = j % 28
        shadow = 0.52 if edge > 24 else (0.78 if edge > 22 else 1.0)
        seam = 0.72 if (i + off) % 48 < 2 else 1.0
        lum = (0.9 + 0.14 * _hash2(col, row, 9)) * shadow * seam
        lum *= 0.95 + 0.1 * _sample(fine, x, y)
        return _px(lum, (1.0, 0.97, 0.94))
    return _paint(fn)

def _tex_plaster():
    blotch = _lum_table(61, 4, 4)
    fine = _lum_table(67, 36, 2)
    def fn(x, y, i, j):
        lum = 0.94 + 0.11 * (_sample(blotch, x, y) - 0.5)
        lum *= 0.97 + 0.06 * _sample(fine, x, y)
        return _px(lum, (1.0, 0.99, 0.96))
    return _paint(fn)

def _tex_foliage():
    blobs = _lum_table(71, 9, 3)
    fine = _lum_table(73, 40, 2)
    def fn(x, y, i, j):
        b = _sample(blobs, x, y)
        lum = 0.8 + 0.32 * b * b
        lum *= 0.9 + 0.2 * _sample(fine, x, y)
        return _px(lum, (0.94, 1.0, 0.9))
    return _paint(fn)

def _tex_grass():
    patch = _lum_table(79, 6, 4)
    fine = _lum_table(83, 48, 2)
    def fn(x, y, i, j):
        blade = 0.5 + 0.5 * math.sin((x * 140 + _sample(fine, x, y) * 30)
                                     * math.pi)
        lum = 0.8 + 0.3 * (_sample(patch, x, y) - 0.5) + 0.1 * blade
        lum *= 0.92 + 0.16 * _sample(fine, x, y)
        return _px(lum, (0.92, 1.0, 0.88))
    return _paint(fn)

def _tex_dirt():
    blotch = _lum_table(89, 7, 4)
    fine = _lum_table(97, 40, 2)
    def fn(x, y, i, j):
        lum = 0.86 + 0.24 * (_sample(blotch, x, y) - 0.5)
        lum *= 0.92 + 0.16 * _sample(fine, x, y)
        if _hash2(i // 3, j // 3, 13) > 0.965:  # pebbles
            lum *= 1.18
        return _px(lum, (1.0, 0.96, 0.9))
    return _paint(fn)

def _tex_metal():
    fine = _lum_table(101, 8, 2)
    def fn(x, y, i, j):
        brush = 0.5 + 0.5 * math.sin((y * 300 + _sample(fine, x, y) * 8)
                                     * math.pi)
        lum = 0.9 + 0.1 * brush + 0.08 * (_sample(fine, x, y) - 0.5)
        return _px(lum, (0.97, 0.99, 1.0))
    return _paint(fn)

def _tex_fabric():
    folds = _lum_table(103, 3, 2)
    def fn(x, y, i, j):
        weave = 0.96 if (i // 2 + j // 2) % 2 else 1.0
        lum = (0.93 + 0.12 * (_sample(folds, x, y) - 0.5)) * weave
        return _px(lum, (1.0, 0.99, 0.97))
    return _paint(fn)

def _tex_stripes():
    folds = _lum_table(107, 3, 2)
    def fn(x, y, i, j):
        band = (i // 24) % 2
        seam = 0.8 if i % 24 < 2 else 1.0
        weave = 0.96 if (i // 2 + j // 2) % 2 else 1.0
        lum = (1.0 if band == 0 else 0.6) * seam * weave
        lum *= 0.94 + 0.1 * (_sample(folds, x, y) - 0.5)
        return _px(lum, (1.0, 0.99, 0.97))
    return _paint(fn)

def _tex_straw():
    fine = _lum_table(109, 20, 2)
    def fn(x, y, i, j):
        stalk = 0.5 + 0.5 * math.sin(((x + y * 0.35) * 105
                                      + _sample(fine, x, y) * 24) * math.pi)
        lum = 0.82 + 0.24 * stalk
        lum *= 0.94 + 0.12 * _sample(fine, x, y)
        return _px(lum, (1.0, 0.98, 0.9))
    return _paint(fn)

def _tex_crystal():
    pts = [(_hash2(k, 1, 113), _hash2(k, 2, 127)) for k in range(26)]
    def fn(x, y, i, j):
        best, second, bi = 9.0, 9.0, 0
        for k, (px_, py_) in enumerate(pts):
            dx = abs(x - px_); dx = min(dx, 1 - dx)
            dy = abs(y - py_); dy = min(dy, 1 - dy)
            d = dx * dx + dy * dy
            if d < best:
                best, second, bi = d, best, k
            elif d < second:
                second = d
        edge = 0.72 if second - best < 0.0016 else 1.0
        lum = (0.82 + 0.3 * _hash2(bi, 7, 131)) * edge
        return _px(lum, (0.96, 0.99, 1.0))
    return _paint(fn)

def _tex_water():
    waves = _lum_table(137, 5, 3)
    def fn(x, y, i, j):
        w = 0.5 + 0.5 * math.sin((y * 46 + _sample(waves, x, y) * 7)
                                 * math.pi)
        lum = 0.93 + 0.09 * w
        return _px(lum, (0.94, 0.99, 1.0))
    return _paint(fn)

TEXTURE_PAINTERS = {
    "wood": _tex_wood, "stone": _tex_stone, "shingles": _tex_shingles,
    "plaster": _tex_plaster, "foliage": _tex_foliage, "grass": _tex_grass,
    "dirt": _tex_dirt, "metal": _tex_metal, "fabric": _tex_fabric,
    "stripes": _tex_stripes, "straw": _tex_straw, "crystal": _tex_crystal,
    "water": _tex_water,
}

_tex_cache = {}

def texture_rows(name):
    """Rows of (r, g, b) for a texture name, generated once per process."""
    if name not in _tex_cache:
        _tex_cache[name] = TEXTURE_PAINTERS[name]()
    return _tex_cache[name]

def _png_bytes(rows):
    """Encode RGB rows as PNG with stdlib zlib (filter 0 per row)."""
    h, w = len(rows), len(rows[0])
    raw = bytearray()
    for row in rows:
        raw.append(0)
        for r, g, b in row:
            raw += bytes((r, g, b))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))

def texture_png(name):
    key = "png:" + name
    if key not in _tex_cache:
        _tex_cache[key] = _png_bytes(texture_rows(name))
    return _tex_cache[key]

# ---------------------------------------------------------------- geometry
# A triangle is (a, b, c, colour, material, uvs) where a/b/c are (x, y, z),
# colour is (r, g, b) 0..1, material a MATERIALS key, and uvs holds one
# (u, v) per vertex in texture-repeat units (world metres / TEX_TILE_M).

def _rot(p, rot):
    x, y, z = p
    rx, ry, rz = (math.radians(a) for a in rot)
    if rx:
        y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
    if ry:
        x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
    if rz:
        x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
    return (x, y, z)

def _place(tris, pos, rot, scale):
    out = []
    for a, b, c, col, mat, uvs in tris:
        pts = []
        for p in (a, b, c):
            p = (p[0] * scale[0], p[1] * scale[1], p[2] * scale[2])
            p = _rot(p, rot)
            pts.append((p[0] + pos[0], p[1] + pos[1], p[2] + pos[2]))
        out.append((pts[0], pts[1], pts[2], col, mat, uvs))
    return out

def _uv(w_m, h_m):
    return (w_m / TEX_TILE_M, h_m / TEX_TILE_M)

def _quad(tris, a, b, c, d, col, uv4):
    tris.append((a, b, c, col, None, (uv4[0], uv4[1], uv4[2])))
    tris.append((a, c, d, col, None, (uv4[0], uv4[2], uv4[3])))

def _face_uv(w_m, h_m):
    u, v = _uv(w_m, h_m)
    return ((0, 0), (u, 0), (u, v), (0, v))

def prim_box(size, col):
    w, h, d = (s / 2.0 for s in size)
    v = [(-w, -h, -d), (w, -h, -d), (w, h, -d), (-w, h, -d),
         (-w, -h, d), (w, -h, d), (w, h, d), (-w, h, d)]
    # (corner indices, face width m, face height m) — UV density is
    # world-scale on every face, so textures never stretch on big walls.
    faces = [((0, 1, 2, 3), size[0], size[1]),   # back
             ((5, 4, 7, 6), size[0], size[1]),   # front
             ((4, 0, 3, 7), size[2], size[1]),   # left
             ((1, 5, 6, 2), size[2], size[1]),   # right
             ((3, 2, 6, 7), size[0], size[2]),   # top
             ((4, 5, 1, 0), size[0], size[2])]   # bottom
    tris = []
    for f, fw, fh in faces:
        _quad(tris, v[f[0]], v[f[1]], v[f[2]], v[f[3]], col, _face_uv(fw, fh))
    return tris

def prim_cylinder(radius, height, col, sides=8, top_radius=None):
    rt = radius if top_radius is None else top_radius
    h = height / 2.0
    tris = []
    bot = [(radius * math.cos(2 * math.pi * i / sides), -h,
            radius * math.sin(2 * math.pi * i / sides)) for i in range(sides)]
    top = [(rt * math.cos(2 * math.pi * i / sides), h,
            rt * math.sin(2 * math.pi * i / sides)) for i in range(sides)]
    arc = 2 * math.pi * max(radius, rt) / sides
    for i in range(sides):
        j = (i + 1) % sides
        u0, u1 = _uv(i * arc, 0)[0], _uv((i + 1) * arc, 0)[0]
        v0, v1 = 0.0, _uv(0, height)[1]
        _quad(tris, bot[i], bot[j], top[j], top[i], col,
              ((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
        # caps: planar UV from local XZ so stone/wood grain lies flat
        def cap(p):
            return _uv(p[0] + radius, p[2] + radius)
        tris.append(((0, h, 0), top[j], top[i], col, None,
                     (cap((0, h, 0)), cap(top[j]), cap(top[i]))))
        tris.append(((0, -h, 0), bot[i], bot[j], col, None,
                     (cap((0, -h, 0)), cap(bot[i]), cap(bot[j]))))
    return tris

def prim_cone(radius, height, col, sides=8):
    return prim_cylinder(radius, height, col, sides=sides, top_radius=0.0)

def prim_sphere(radius, col, rings=5, sides=8):
    tris = []
    pts = []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        row = []
        for s in range(sides):
            th = 2 * math.pi * s / sides
            row.append((radius * math.sin(phi) * math.cos(th),
                        radius * math.cos(phi),
                        radius * math.sin(phi) * math.sin(th)))
        pts.append(row)
    circ = 2 * math.pi * radius
    for r in range(rings):
        for s in range(sides):
            j = (s + 1) % sides
            u0 = s / sides * circ / TEX_TILE_M
            u1 = (s + 1) / sides * circ / TEX_TILE_M
            v0 = r / rings * math.pi * radius / TEX_TILE_M
            v1 = (r + 1) / rings * math.pi * radius / TEX_TILE_M
            _quad(tris, pts[r][s], pts[r][j], pts[r + 1][j], pts[r + 1][s],
                  col, ((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
    return tris

def prim_prism(width, height, depth, col):
    """Gable prism: triangular cross-section in XY, extruded along Z."""
    w, d = width / 2.0, depth / 2.0
    a, b, c = (-w, 0, -d), (w, 0, -d), (0, height, -d)
    a2, b2, c2 = (-w, 0, d), (w, 0, d), (0, height, d)
    def plan(p):  # gable-end UV: local XY, world scale
        return _uv(p[0] + w, p[1])
    tris = [(a, b, c, col, None, (plan(a), plan(b), plan(c))),
            (b2, a2, c2, col, None, (plan(b2), plan(a2), plan(c2)))]
    slope = math.hypot(w, height)
    u, v = _uv(depth, slope)
    roof_uv = ((0, 0), (u, 0), (u, v), (0, v))
    _quad(tris, b, b2, c2, c, col, roof_uv)
    _quad(tris, a2, a, c, c2, col, roof_uv)
    _quad(tris, a, a2, b2, b, col, _face_uv(depth, width))
    return tris

def prim_pyramid(width, height, depth, col):
    w, d = width / 2.0, depth / 2.0
    base = [(-w, 0, -d), (w, 0, -d), (w, 0, d), (-w, 0, d)]
    apex = (0, height, 0)
    tris = []
    for i in range(4):
        edge = width if i % 2 == 0 else depth
        slant = math.hypot(height, (depth if i % 2 == 0 else width) / 2)
        u, v = _uv(edge, slant)
        tris.append((base[i], base[(i + 1) % 4], apex, col, None,
                     ((0, 0), (u, 0), (u / 2, v))))
    _quad(tris, base[3], base[2], base[1], base[0], col,
          _face_uv(width, depth))
    return tris

PRIMITIVES = ("box", "cylinder", "cone", "sphere", "prism", "pyramid")

def build_part(part):
    shape = part["shape"]
    col = hex_to_rgb(part.get("color", "#cccccc"))
    if shape == "box":
        tris = prim_box(part["size"], col)
    elif shape == "cylinder":
        tris = prim_cylinder(part["radius"], part["height"], col,
                             sides=int(part.get("sides", 8)),
                             top_radius=part.get("top_radius"))
    elif shape == "cone":
        tris = prim_cone(part["radius"], part["height"], col,
                         sides=int(part.get("sides", 8)))
    elif shape == "sphere":
        tris = prim_sphere(part["radius"], col,
                           rings=int(part.get("rings", 5)),
                           sides=int(part.get("sides", 8)))
    elif shape == "prism":
        tris = prim_prism(part["width"], part["height"], part["depth"], col)
    elif shape == "pyramid":
        tris = prim_pyramid(part["width"], part["height"], part["depth"], col)
    else:
        raise ValueError("unknown shape %r (use %s)" % (shape, ", ".join(PRIMITIVES)))
    mat = part_material(part)
    tris = [(a, b, c, cc, mat, uvs) for a, b, c, cc, _m, uvs in tris]
    return _place(tris, part.get("pos", [0, 0, 0]),
                  part.get("rot", [0, 0, 0]), part.get("scale", [1, 1, 1]))

def build_mesh(parts):
    tris = []
    for part in parts:
        tris.extend(build_part(part))
    return tris

def mesh_bounds(tris):
    xs = [p[0] for t in tris for p in t[:3]]
    ys = [p[1] for t in tris for p in t[:3]]
    zs = [p[2] for t in tris for p in t[:3]]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]

# ---------------------------------------------------------------- GLB writer

def _normal(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    return (nx / ln, ny / ln, nz / ln)

def write_glb(tris, name, path):
    """Write a binary glTF 2.0 file: flat shading, vertex colours,
    embedded procedural textures, one primitive per material."""
    positions, normals, colours, texcoords = [], [], [], []
    by_mat = {}
    for i, (a, b, c, col, mat, uvs) in enumerate(tris):
        n = _normal(a, b, c)
        for k, p in enumerate((a, b, c)):
            positions.extend(p)
            normals.extend(n)
            colours.extend((round(col[0] * 255), round(col[1] * 255),
                            round(col[2] * 255), 255))
            texcoords.extend(uvs[k])
        by_mat.setdefault(mat or "plain", []).extend(
            (i * 3, i * 3 + 1, i * 3 + 2))
    lo, hi = mesh_bounds(tris)
    blobs = [struct.pack("<%df" % len(positions), *positions),
             struct.pack("<%df" % len(normals), *normals),
             struct.pack("<%dB" % len(colours), *colours),
             struct.pack("<%df" % len(texcoords), *texcoords)]
    mat_names = sorted(by_mat)
    idx_fmt = "H" if len(positions) // 3 <= 65535 else "I"
    for mat in mat_names:
        idx = by_mat[mat]
        blobs.append(struct.pack("<%d%s" % (len(idx), idx_fmt), *idx))
    tex_names = []
    for mat in mat_names:
        tex = MATERIALS[mat][0]
        if tex and tex not in tex_names:
            tex_names.append(tex)
    for tex in tex_names:
        blobs.append(texture_png(tex))
    views, offset = [], 0
    for blob in blobs:
        views.append({"buffer": 0, "byteOffset": offset,
                      "byteLength": len(blob)})
        offset += len(blob) + ((4 - len(blob) % 4) % 4)
    nv = len(positions) // 3
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": nv,
         "type": "VEC3", "min": lo, "max": hi},
        {"bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5121, "count": nv, "type": "VEC4",
         "normalized": True},
        {"bufferView": 3, "componentType": 5126, "count": nv, "type": "VEC2"},
    ]
    materials, primitives = [], []
    for mi, mat in enumerate(mat_names):
        tex, rough, metal, emissive = MATERIALS[mat]
        pbr = {"baseColorFactor": [1, 1, 1, 1],
               "metallicFactor": metal, "roughnessFactor": rough}
        if tex:
            pbr["baseColorTexture"] = {"index": tex_names.index(tex)}
        material = {"name": "facetforge-" + mat,
                    "pbrMetallicRoughness": pbr, "doubleSided": True}
        if emissive:
            material["emissiveFactor"] = list(emissive)
        materials.append(material)
        accessors.append({"bufferView": 4 + mi,
                          "componentType": 5123 if idx_fmt == "H" else 5125,
                          "count": len(by_mat[mat]), "type": "SCALAR"})
        primitives.append({
            "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2,
                           "TEXCOORD_0": 3},
            "indices": 4 + mi, "material": mi, "mode": 4})
    gltf = {
        "asset": {"version": "2.0", "generator": "FacetForge " + VERSION},
        "scene": 0,
        "scenes": [{"nodes": [0], "name": name}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": primitives}],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    if tex_names:
        img_base = 4 + len(mat_names)
        gltf["images"] = [{"bufferView": img_base + i,
                           "mimeType": "image/png", "name": tex}
                          for i, tex in enumerate(tex_names)]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987,
                             "wrapS": 10497, "wrapT": 10497}]
        gltf["textures"] = [{"source": i, "sampler": 0, "name": tex}
                            for i, tex in enumerate(tex_names)]
    json_b = json.dumps(gltf, separators=(",", ":")).encode()
    json_b += b" " * ((4 - len(json_b) % 4) % 4)
    bin_b = b"".join(blob + b"\x00" * ((4 - len(blob) % 4) % 4)
                     for blob in blobs)
    total = 12 + 8 + len(json_b) + 8 + len(bin_b)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(json_b), 0x4E4F534A))
        f.write(json_b)
        f.write(struct.pack("<II", len(bin_b), 0x004E4942))
        f.write(bin_b)
    return {"name": name, "file": os.path.basename(path),
            "triangles": len(tris),
            "materials": mat_names,
            "size_m": [round(hi[i] - lo[i], 2) for i in range(3)]}


# ---------------------------------------------------------------- recipes
# Each recipe takes a palette dict and returns a list of parts.
# Units are metres, origin on the ground, front facing +Z.
# Detail rule: silhouette first, then structure (posts, beams, bands),
# then life (glowing windows, knobs, cargo, vines, smoke).

def P(shape, color, pos, **kw):
    d = {"shape": shape, "color": color, "pos": pos}
    d.update(kw)
    return d

def sh(hexcol, f):
    """Shade a hex colour by factor f, return hex. For derived tones."""
    rgb = shade(hex_to_rgb(hexcol), f)
    return MatColor("#%02x%02x%02x" % tuple(int(round(c * 255)) for c in rgb),
                    getattr(hexcol, "key", None))

def window(p, x, y, z, ry=0, w=0.62, h=0.72, shutters=False, glow=True):
    """Framed window: trim frame, warm pane, cross bars, sill, shutters.
    Faces +Z, rotated ry degrees around Y. Sits proud of the wall at z."""
    rad = math.radians(ry)
    def at(dx, dy, dz):
        return [x + dx * math.cos(rad) + dz * math.sin(rad), y + dy,
                z - dx * math.sin(rad) + dz * math.cos(rad)]
    pane = p["glow"] if glow else p["glass"]
    parts = [
        P("box", p["trim"], at(0, 0, 0.0), size=[w + 0.16, h + 0.16, 0.09],
          rot=[0, ry, 0]),
        P("box", pane, at(0, 0, 0.035), size=[w, h, 0.05], rot=[0, ry, 0]),
        P("box", p["trim"], at(0, 0, 0.065), size=[0.055, h, 0.03],
          rot=[0, ry, 0]),
        P("box", p["trim"], at(0, 0, 0.065), size=[w, 0.055, 0.03],
          rot=[0, ry, 0]),
        P("box", sh(p["stone"], 1.08), at(0, -h / 2 - 0.11, 0.06),
          size=[w + 0.28, 0.09, 0.2], rot=[0, ry, 0]),
    ]
    if shutters:
        for s in (-1, 1):
            parts.append(P("box", sh(p["leaf"], 0.92),
                           at(s * (w / 2 + 0.24), 0, 0.02),
                           size=[0.3, h + 0.08, 0.05], rot=[0, ry, 0]))
            parts.append(P("box", sh(p["leaf"], 0.75),
                           at(s * (w / 2 + 0.24), 0, 0.055),
                           size=[0.3, 0.07, 0.02], rot=[0, ry, 0]))
    return parts

def door(p, x, y, z, ry=0, w=0.82, h=1.55):
    """Plank door: frame, lintel, vertical planks, iron bands, knob, step.
    y is the ground level the door stands on."""
    rad = math.radians(ry)
    def at(dx, dy, dz):
        return [x + dx * math.cos(rad) + dz * math.sin(rad), y + dy,
                z - dx * math.sin(rad) + dz * math.cos(rad)]
    parts = [
        P("box", p["trim"], at(0, h / 2 + 0.04, 0), size=[w + 0.22, h + 0.14, 0.1],
          rot=[0, ry, 0]),
        P("box", sh(p["wood"], 0.88), at(0, h / 2, 0.04), size=[w, h, 0.07],
          rot=[0, ry, 0]),
        P("box", p["trim"], at(0, h + 0.16, 0.05), size=[w + 0.4, 0.14, 0.18],
          rot=[0, ry, 0]),
        P("box", sh(p["stone"], 1.05), at(0, 0.05, 0.22),
          size=[w + 0.36, 0.1, 0.42], rot=[0, ry, 0]),
    ]
    for dx in (-w / 6, w / 6):  # plank grooves
        parts.append(P("box", sh(p["wood"], 0.7), at(dx, h / 2, 0.082),
                       size=[0.035, h - 0.06, 0.015], rot=[0, ry, 0]))
    for dy in (h * 0.22, h * 0.78):  # iron bands + studs
        parts.append(P("box", p["dark"], at(0, dy, 0.085),
                       size=[w - 0.04, 0.09, 0.02], rot=[0, ry, 0]))
        for dx in (-w / 3, 0, w / 3):
            parts.append(P("sphere", sh(p["dark"], 1.7), at(dx, dy, 0.1),
                           radius=0.032, rings=3, sides=6))
    parts.append(P("sphere", p["accent"], at(w / 2 - 0.14, h * 0.5, 0.12),
                   radius=0.06, rings=4, sides=7))
    parts.append(P("box", p["dark"], at(w / 2 - 0.14, h * 0.5 - 0.16, 0.09),
                   size=[0.07, 0.14, 0.02], rot=[0, ry, 0]))  # keyhole plate
    return parts

def beam_frame(p, w, h, d, y0=0.0):
    """Timber corner posts + top/bottom rails around a w x d footprint."""
    parts = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(P("box", p["trim"],
                           [sx * (w / 2 - 0.02), y0 + h / 2, sz * (d / 2 - 0.02)],
                           size=[0.17, h, 0.17]))
    for yy in (y0 + 0.12, y0 + h - 0.12):
        parts.append(P("box", p["trim"], [0, yy, d / 2 - 0.01],
                       size=[w + 0.04, 0.16, 0.1]))
        parts.append(P("box", p["trim"], [0, yy, -d / 2 + 0.01],
                       size=[w + 0.04, 0.16, 0.1]))
        parts.append(P("box", p["trim"], [w / 2 - 0.01, yy, 0],
                       size=[0.1, 0.16, d + 0.04]))
        parts.append(P("box", p["trim"], [-w / 2 + 0.01, yy, 0],
                       size=[0.1, 0.16, d + 0.04]))
    return parts

def r_house(p):
    parts = [
        # stone foundation with a lighter cap course
        P("box", sh(p["stone"], 0.92), [0, 0.2, 0], size=[3.45, 0.4, 3.05]),
        P("box", sh(p["stone"], 1.1), [0, 0.44, 0], size=[3.5, 0.1, 3.1]),
        # plaster walls
        P("box", p["wall"], [0, 1.45, 0], size=[3.2, 2.0, 2.8]),
        # gable infill under the roof ends
        P("prism", sh(p["wall"], 0.96), [0, 2.45, 0], width=3.2, height=1.28,
          depth=2.8),
    ]
    parts += beam_frame(p, 3.2, 2.0, 2.8, y0=0.45)
    # diagonal braces on the front corners
    for sx in (-1, 1):
        parts.append(P("box", p["trim"], [sx * 1.32, 2.12, 1.42],
                       size=[0.13, 0.85, 0.09], rot=[0, 0, sx * 42]))
    # roof: main prism, shingle bands on both slopes, ridge roll, barge trim
    parts.append(P("prism", p["roof"], [0, 2.45, 0], width=3.95, height=1.55,
                   depth=3.55))
    slope = math.degrees(math.atan2(1.55, 1.975))
    for sx in (-1, 1):
        for t, f in ((0.32, 0.86), (0.62, 0.93)):
            cx = sx * 1.975 * (1 - t)
            cy = 2.45 + 1.55 * t + 0.035
            parts.append(P("box", sh(p["roof"], f), [cx, cy, 0],
                           size=[1.05, 0.07, 3.58], rot=[0, 0, -sx * slope]))
        parts.append(P("box", p["trim"], [sx * 1.99, 2.42, 0],
                       size=[0.14, 0.16, 3.6]))  # eave board
    parts.append(P("cylinder", sh(p["roof"], 0.8), [0, 4.02, 0], radius=0.11,
                   height=3.6, sides=7, rot=[90, 0, 0]))
    for sz in (-1, 1):  # gable bargeboards
        for sx in (-1, 1):
            parts.append(P("box", p["trim"],
                           [sx * 0.99, 3.24, sz * 1.79],
                           size=[2.55, 0.11, 0.07], rot=[0, 0, -sx * slope]))
    # chimney with cap, pot and two smoke puffs
    parts += [
        P("box", sh(p["stone"], 0.95), [1.12, 3.55, -0.55], size=[0.46, 1.5, 0.46]),
        P("box", sh(p["stone"], 1.12), [1.12, 4.32, -0.55], size=[0.6, 0.12, 0.6]),
        P("cylinder", sh(p["roof"], 0.9), [1.12, 4.52, -0.55], radius=0.15,
          height=0.3, sides=8, top_radius=0.12),
        P("sphere", "#e9e6df", [1.2, 4.92, -0.55], radius=0.2, rings=4, sides=7),
        P("sphere", "#f2efe8", [1.38, 5.22, -0.5], radius=0.27, rings=4, sides=7),
    ]
    parts += door(p, 0, 0.45, 1.4)
    # porch: two posts, little pitched canopy, hanging lantern
    for sx in (-1, 1):
        parts.append(P("box", p["trim"], [sx * 0.72, 1.32, 2.02],
                       size=[0.13, 1.75, 0.13]))
    parts.append(P("prism", sh(p["roof"], 0.94), [0, 2.2, 1.78], width=1.85,
                   height=0.42, depth=1.05))
    parts.append(P("box", p["dark"], [0.55, 1.98, 2.02], size=[0.04, 0.22, 0.04]))
    parts.append(P("box", p["glow"], [0.55, 1.78, 2.02], size=[0.17, 0.22, 0.17]))
    parts.append(P("pyramid", p["dark"], [0.55, 1.89, 2.02], width=0.27,
                   height=0.14, depth=0.27))
    # windows: front pair with shutters + flower boxes, sides, attic round
    for sx in (-1, 1):
        parts += window(p, sx * 1.08, 1.62, 1.4, shutters=True)
        parts.append(P("box", sh(p["wood"], 0.9), [sx * 1.08, 1.08, 1.56],
                       size=[0.85, 0.16, 0.24]))
        for i, dx in enumerate((-0.28, 0.0, 0.28)):
            parts.append(P("sphere", sh(p["leaf"], 1.1),
                           [sx * 1.08 + dx, 1.2, 1.58], radius=0.11,
                           rings=3, sides=6))
            parts.append(P("sphere", p["accent"] if i != 1 else "#d95f4b",
                           [sx * 1.08 + dx, 1.3, 1.62], radius=0.06,
                           rings=3, sides=6))
    parts += window(p, 1.6, 1.62, -0.4, ry=90)
    parts += window(p, -1.6, 1.62, 0.3, ry=-90)
    parts += window(p, -0.8, 1.62, -1.4, ry=180)
    parts.append(P("cylinder", p["trim"], [0, 3.05, 1.42], radius=0.3,
                   height=0.09, sides=12, rot=[90, 0, 0]))
    parts.append(P("cylinder", p["glow"], [0, 3.05, 1.46], radius=0.23,
                   height=0.06, sides=12, rot=[90, 0, 0]))
    parts.append(P("box", p["trim"], [0, 3.05, 1.5], size=[0.05, 0.46, 0.03]))
    parts.append(P("box", p["trim"], [0, 3.05, 1.5], size=[0.46, 0.05, 0.03]))
    # stepping stones to the door + a wood pile at the side
    for i, z in enumerate((2.45, 3.05, 3.65)):
        parts.append(P("cylinder", sh(p["stone"], 1.02 - i * 0.05),
                       [0.08 * (i - 1), 0.045, z], radius=0.34, height=0.09,
                       sides=8))
    for i in range(3):
        for j in range(2):
            parts.append(P("cylinder", sh(p["wood"], 0.9 + 0.08 * j),
                           [1.95, 0.16 + 0.27 * j, -0.9 + 0.34 * i],
                           radius=0.14, height=0.85, sides=7, rot=[0, 0, 90]))
    return parts

def r_tower(p):
    parts = [
        P("cylinder", sh(p["stone"], 0.9), [0, 0.3, 0], radius=1.48, height=0.6,
          sides=12),
        P("cylinder", p["stone"], [0, 2.5, 0], radius=1.28, height=4.4,
          sides=12, top_radius=1.06),
    ]
    # stone course bands following the taper
    for y, r in ((1.45, 1.27), (2.75, 1.2), (4.0, 1.13)):
        parts.append(P("cylinder", sh(p["stone"], 0.82), [0, y, 0], radius=r,
                       height=0.16, sides=12))
    # corbelled platform + battlements
    parts.append(P("cylinder", sh(p["stone"], 0.95), [0, 4.78, 0], radius=1.42,
                   height=0.34, sides=12))
    for i in range(10):
        a = 2 * math.pi * i / 10
        parts.append(P("box", sh(p["stone"], 1.0),
                       [1.3 * math.cos(a), 5.18, 1.3 * math.sin(a)],
                       size=[0.42, 0.46, 0.2], rot=[0, -math.degrees(a), 0]))
    # conical roof inside the battlements, finial + pennant
    parts.append(P("cone", p["roof"], [0, 5.75, 0], radius=1.28, height=1.75,
                   sides=12))
    parts.append(P("cylinder", p["trim"], [0, 6.85, 0], radius=0.045,
                   height=0.55, sides=6))
    parts.append(P("sphere", p["accent"], [0, 6.72, 0], radius=0.11,
                   rings=4, sides=7))
    parts.append(P("box", "#d95f4b", [0.3, 6.98, 0], size=[0.58, 0.2, 0.03],
                   rot=[0, 0, -7]))
    # door with arched top, windows spiralling up, banner, vines
    parts += door(p, 0, 0.55, 1.24, w=0.72, h=1.5)
    parts.append(P("cylinder", p["trim"], [0, 2.18, 1.2], radius=0.48,
                   height=0.1, sides=10, rot=[90, 0, 0]))
    parts += window(p, 0, 3.35, 1.13, w=0.42, h=0.62)
    parts += window(p, 1.02, 2.35, 0.55, ry=62, w=0.38, h=0.55)
    parts += window(p, -0.98, 4.05, 0.5, ry=-63, w=0.38, h=0.55)
    parts.append(P("box", p["trim"], [0, 4.52, 1.16], size=[0.72, 0.08, 0.08]))
    parts.append(P("box", "#b5533c", [0, 4.02, 1.18], size=[0.56, 0.95, 0.04]))
    parts.append(P("box", p["accent"], [0, 4.02, 1.21], size=[0.2, 0.5, 0.02]))
    parts.append(P("pyramid", "#b5533c", [0, 3.32, 1.18], width=0.56,
                   height=0.24, depth=0.04, rot=[180, 0, 0]))
    for i in range(7):  # ivy climbing the shaded side
        a = math.radians(140 + i * 9)
        r = 1.3 - i * 0.035
        parts.append(P("sphere", sh(p["leaf"], 0.85 + 0.05 * (i % 3)),
                       [r * math.cos(a), 0.55 + i * 0.42, r * math.sin(a)],
                       radius=0.24 - i * 0.012, rings=3, sides=6))
    return parts

def r_windmill(p):
    parts = [
        P("cylinder", sh(p["stone"], 0.92), [0, 0.28, 0], radius=1.55,
          height=0.56, sides=12),
        P("cylinder", p["wall"], [0, 2.35, 0], radius=1.34, height=4.15,
          sides=12, top_radius=0.98),
        P("cylinder", sh(p["wall"], 0.9), [0, 1.6, 0], radius=1.27,
          height=0.18, sides=12),
        # gallery deck with railing posts
        P("cylinder", p["wood"], [0, 3.42, 0], radius=1.42, height=0.14,
          sides=12),
        P("cone", p["roof"], [0, 4.95, 0], radius=1.32, height=1.35, sides=12),
        P("sphere", p["accent"], [0, 5.72, 0], radius=0.13, rings=4, sides=7),
        P("cylinder", p["trim"], [0, 5.86, 0], radius=0.04, height=0.34,
          sides=6),
    ]
    for i in range(12):  # railing
        a = 2 * math.pi * i / 12
        parts.append(P("box", p["trim"],
                       [1.36 * math.cos(a), 3.78, 1.36 * math.sin(a)],
                       size=[0.07, 0.6, 0.07]))
    parts.append(P("cylinder", p["trim"], [0, 4.06, 0], radius=1.38,
                   height=0.07, sides=12, top_radius=1.38))
    parts += door(p, 0, 0.5, 1.3, w=0.74, h=1.5)
    parts += window(p, 0, 2.55, 1.16, w=0.46, h=0.6)
    parts += window(p, 1.08, 1.75, 0.5, ry=65, w=0.4, h=0.52)
    # hub + four lattice sails
    hub = (0, 4.55, 1.28)
    parts.append(P("cylinder", p["trim"], list(hub), radius=0.3, height=0.42,
                   sides=10, rot=[90, 0, 0]))
    parts.append(P("sphere", p["accent"], [0, 4.55, 1.52], radius=0.16,
                   rings=4, sides=8))
    for i in range(4):
        ang = 38 + i * 90
        rad = math.radians(ang)
        dx, dy = math.cos(rad), math.sin(rad)
        px, py = -dy, dx  # perpendicular
        # spar
        parts.append(P("box", p["trim"],
                       [hub[0] + 1.62 * dx, hub[1] + 1.62 * dy, 1.3],
                       size=[0.13, 3.35, 0.09], rot=[0, 0, ang - 90]))
        # sail cloth panel offset to one side of the spar
        cx = hub[0] + 1.95 * dx + 0.42 * px
        cy = hub[1] + 1.95 * dy + 0.42 * py
        parts.append(P("box", sh(p["wall"], 1.04), [cx, cy, 1.24],
                       size=[0.78, 2.35, 0.045], rot=[0, 0, ang - 90]))
        # lattice bars across the cloth
        for t in (1.15, 1.95, 2.75):
            bx = hub[0] + t * dx + 0.42 * px
            by = hub[1] + t * dy + 0.42 * py
            parts.append(P("box", p["trim"], [bx, by, 1.29],
                           size=[0.84, 0.07, 0.03], rot=[0, 0, ang - 90]))
        # tip cap
        parts.append(P("box", p["accent"],
                       [hub[0] + 3.18 * dx + 0.42 * px,
                        hub[1] + 3.18 * dy + 0.42 * py, 1.27],
                       size=[0.8, 0.16, 0.05], rot=[0, 0, ang - 90]))
    # sacks of grain by the door
    for x, z, s in ((-1.15, 1.05, 0.34), (-0.82, 1.3, 0.28)):
        parts.append(P("sphere", sh(p["accent"], 1.12), [x, s * 0.78, z],
                       radius=s, rings=4, sides=7, scale=[1, 0.82, 1]))
        parts.append(P("cone", sh(p["accent"], 0.95), [x, s * 1.62, z],
                       radius=s * 0.42, height=0.2, sides=7))
    return parts

def r_pine(p):
    parts = [
        P("cylinder", sh(p["wood"], 0.85), [0, 0.55, 0], radius=0.24,
          height=1.1, sides=7, top_radius=0.15),
        P("cone", sh(p["wood"], 0.8), [0, 0.16, 0], radius=0.42, height=0.34,
          sides=7),
    ]
    layers = [(1.28, 1.55, 1.35), (1.02, 1.45, 2.25), (0.76, 1.3, 3.1),
              (0.5, 1.15, 3.9), (0.27, 0.85, 4.62)]
    for i, (r, h, y) in enumerate(layers):
        parts.append(P("cone", sh(p["leaf"], 0.88 + 0.09 * i), [0, y, 0],
                       radius=r, height=h, sides=9, rot=[0, i * 18, 0]))
        # drooping skirt disc under each layer
        parts.append(P("cone", sh(p["leaf"], 0.78 + 0.09 * i),
                       [0, y - h / 2 + 0.16, 0], radius=r * 1.04, height=0.34,
                       sides=9, rot=[0, i * 18 + 10, 0]))
    for a_deg, y, r in ((30, 1.5, 0.95), (150, 2.3, 0.72), (265, 1.75, 0.85),
                        (95, 3.15, 0.5)):
        a = math.radians(a_deg)  # pinecones
        parts.append(P("sphere", sh(p["wood"], 1.15),
                       [r * math.cos(a), y, r * math.sin(a)], radius=0.11,
                       rings=3, sides=6, scale=[1, 1.45, 1]))
    return parts

def r_tree(p):
    parts = [
        P("cone", sh(p["wood"], 0.82), [0, 0.22, 0], radius=0.48, height=0.46,
          sides=8),
        P("cylinder", p["wood"], [0, 1.05, 0], radius=0.27, height=1.9,
          sides=7, top_radius=0.16),
    ]
    for ang, tilt, ln in ((25, 38, 1.25), (155, 45, 1.1), (275, 34, 1.35)):
        a = math.radians(ang)
        parts.append(P("cylinder", sh(p["wood"], 0.94),
                       [0.42 * math.cos(a), 2.15, 0.42 * math.sin(a)],
                       radius=0.11, height=ln, sides=6,
                       rot=[tilt * math.sin(a), 0, -tilt * math.cos(a)]))
    blobs = [(0, 3.15, 0, 1.35, 1.0), (0.95, 2.6, 0.35, 0.88, 1.08),
             (-0.9, 2.7, -0.3, 0.8, 0.92), (0.25, 2.45, 0.85, 0.72, 1.14),
             (-0.35, 3.75, 0.45, 0.78, 1.18), (0.55, 3.8, -0.5, 0.66, 0.96)]
    for x, y, z, r, f in blobs:
        parts.append(P("sphere", sh(p["leaf"], f), [x, y, z], radius=r,
                       rings=5, sides=8))
    for a_deg, y, r in ((15, 2.7, 1.25), (80, 3.3, 1.3), (140, 2.55, 1.15),
                        (205, 3.1, 1.28), (290, 2.8, 1.2), (335, 3.55, 1.05)):
        a = math.radians(a_deg)  # fruit dots
        parts.append(P("sphere", "#d95f4b",
                       [r * math.cos(a), y, r * math.sin(a)], radius=0.1,
                       rings=3, sides=6))
    for i in range(5):  # fallen leaves / grass tufts at the base
        a = math.radians(i * 72 + 20)
        parts.append(P("cone", sh(p["leaf"], 1.15),
                       [0.75 * math.cos(a), 0.14, 0.75 * math.sin(a)],
                       radius=0.17, height=0.3, sides=5))
    return parts

def r_rock(p):
    parts = [
        P("sphere", sh(p["stone"], 0.94), [0, 0.5, 0], radius=0.92, rings=5,
          sides=8, scale=[1.25, 0.78, 1.02], rot=[0, 24, 4]),
        P("sphere", sh(p["stone"], 1.06), [0.85, 0.34, 0.42], radius=0.55,
          rings=4, sides=7, scale=[1.05, 0.72, 0.95], rot=[0, -15, 0]),
        P("sphere", sh(p["stone"], 0.86), [-0.8, 0.26, -0.3], radius=0.44,
          rings=4, sides=7, scale=[1.0, 0.68, 1.0]),
        # moss cap + grass tufts + pebbles
        P("sphere", sh(p["leaf"], 1.02), [-0.15, 1.06, 0.1], radius=0.62,
          rings=4, sides=8, scale=[1.15, 0.32, 0.95], rot=[0, 30, 0]),
        P("sphere", sh(p["leaf"], 1.12), [0.85, 0.66, 0.42], radius=0.36,
          rings=3, sides=7, scale=[1.0, 0.3, 0.9]),
    ]
    for x, z in ((1.35, -0.2), (-1.25, 0.45), (0.3, 1.05)):
        parts.append(P("sphere", sh(p["stone"], 1.12), [x, 0.13, z],
                       radius=0.2, rings=3, sides=6, scale=[1.15, 0.62, 1]))
    for x, z in ((-1.05, 0.75), (1.15, 0.8)):
        parts.append(P("cone", sh(p["leaf"], 1.18), [x, 0.16, z], radius=0.16,
                       height=0.34, sides=5))
    return parts

def r_barrel(p):
    parts = [
        P("cylinder", sh(p["wood"], 0.94), [0, 0.17, 0], radius=0.4,
          height=0.34, sides=12, top_radius=0.455),
        P("cylinder", p["wood"], [0, 0.52, 0], radius=0.475, height=0.38,
          sides=12),
        P("cylinder", sh(p["wood"], 0.97), [0, 0.87, 0], radius=0.455,
          height=0.32, sides=12, top_radius=0.4),
        P("cylinder", sh(p["wood"], 1.14), [0, 1.04, 0], radius=0.39,
          height=0.05, sides=12),
    ]
    for y, r in ((0.14, 0.435), (0.52, 0.49), (0.9, 0.445)):  # iron hoops
        parts.append(P("cylinder", p["dark"], [0, y, 0], radius=r,
                       height=0.085, sides=12))
    for i in range(10):  # stave grooves
        a = 2 * math.pi * i / 10 + 0.31
        parts.append(P("box", sh(p["wood"], 0.76),
                       [0.468 * math.cos(a), 0.52, 0.468 * math.sin(a)],
                       size=[0.035, 0.86, 0.02], rot=[0, -math.degrees(a), 0]))
    parts.append(P("sphere", sh(p["accent"], 1.1), [0.14, 1.12, 0.1],
                   radius=0.13, rings=3, sides=6, scale=[1, 0.75, 1]))  # apples
    parts.append(P("sphere", "#d95f4b", [-0.13, 1.12, -0.06], radius=0.12,
                   rings=3, sides=6, scale=[1, 0.75, 1]))
    return parts

def r_crate(p):
    parts = [P("box", sh(p["wood"], 1.04), [0, 0.45, 0], size=[0.9, 0.9, 0.9])]
    # plank lines on every face
    for ry in (0, 90, 180, 270):
        rad = math.radians(ry)
        for dy in (-0.22, 0.22):
            parts.append(P("box", sh(p["wood"], 0.82),
                           [0.456 * math.sin(rad), 0.45 + dy,
                            0.456 * math.cos(rad)],
                           size=[0.86, 0.04, 0.02], rot=[0, ry, 0]))
        # diagonal brace
        parts.append(P("box", sh(p["wood"], 0.9),
                       [0.46 * math.sin(rad), 0.45, 0.46 * math.cos(rad)],
                       size=[1.18, 0.15, 0.035], rot=[0, ry, 45]))
    for sx in (-1, 1):  # corner posts + top rim
        for sz in (-1, 1):
            parts.append(P("box", p["trim"], [sx * 0.43, 0.45, sz * 0.43],
                           size=[0.13, 0.94, 0.13]))
    for sz in (-1, 1):
        parts.append(P("box", p["trim"], [0, 0.9, sz * 0.43],
                       size=[0.98, 0.11, 0.13]))
        parts.append(P("box", p["trim"], [sz * 0.43, 0.9, 0],
                       size=[0.13, 0.11, 0.98]))
        parts.append(P("box", p["trim"], [0, 0.05, sz * 0.43],
                       size=[0.98, 0.11, 0.13]))
    # stencilled star-ish mark + straw spilling from the top
    parts.append(P("box", sh(p["accent"], 1.05), [0, 0.45, 0.475],
                   size=[0.3, 0.3, 0.02], rot=[0, 0, 45]))
    for dx, dz in ((-0.2, 0.12), (0.16, -0.14), (0.05, 0.22)):
        parts.append(P("sphere", sh(p["accent"], 1.25), [dx, 0.95, dz],
                       radius=0.17, rings=3, sides=6, scale=[1.2, 0.45, 1]))
    return parts

def r_lamp(p):
    parts = [
        P("cylinder", sh(p["stone"], 0.95), [0, 0.1, 0], radius=0.42,
          height=0.2, sides=10),
        P("cylinder", p["dark"], [0, 0.32, 0], radius=0.24, height=0.28,
          sides=10, top_radius=0.15),
        P("cylinder", p["dark"], [0, 1.62, 0], radius=0.065, height=2.45,
          sides=8),
    ]
    for y in (0.75, 1.55, 2.35):  # collar rings
        parts.append(P("cylinder", sh(p["dark"], 1.5), [0, y, 0], radius=0.11,
                       height=0.09, sides=8))
    # ladder rest bar
    parts.append(P("box", p["dark"], [0, 2.62, 0], size=[0.72, 0.06, 0.06]))
    # lantern: base tray, corner posts, glowing core, cap, finial
    parts.append(P("box", p["dark"], [0, 2.88, 0], size=[0.52, 0.08, 0.52]))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(P("box", p["dark"], [sx * 0.21, 3.2, sz * 0.21],
                           size=[0.07, 0.58, 0.07]))
    parts.append(P("box", p["glow"], [0, 3.2, 0], size=[0.36, 0.5, 0.36]))
    parts.append(P("sphere", "#fff3c4", [0, 3.2, 0], radius=0.15, rings=4,
                   sides=8))
    for ry in (0, 90, 180, 270):  # pane cross bars
        rad = math.radians(ry)
        parts.append(P("box", p["dark"],
                       [0.195 * math.sin(rad), 3.2, 0.195 * math.cos(rad)],
                       size=[0.045, 0.5, 0.03], rot=[0, ry, 0]))
    parts.append(P("pyramid", p["dark"], [0, 3.5, 0], width=0.72, height=0.42,
                   depth=0.72))
    parts.append(P("sphere", p["accent"], [0, 3.98, 0], radius=0.08, rings=3,
                   sides=6))
    # warm light pool disc on the ground
    parts.append(P("cylinder", sh(p["glow"], 0.92), [0, 0.025, 0], radius=0.85,
                   height=0.05, sides=16))
    return parts

def r_fence(p):
    parts = []
    for x in (-1.6, 1.6):  # end posts with ball caps
        parts.append(P("box", sh(p["wood"], 0.9), [x, 0.62, 0],
                       size=[0.18, 1.24, 0.18]))
        parts.append(P("sphere", p["trim"], [x, 1.32, 0], radius=0.13,
                       rings=4, sides=7))
        parts.append(P("box", sh(p["stone"], 0.95), [x, 0.09, 0],
                       size=[0.34, 0.18, 0.34]))
    for i in range(9):  # pickets, alternating heights, pointed tips
        x = -1.28 + i * 0.32
        h = 1.02 if i % 2 == 0 else 0.9
        parts.append(P("box", sh(p["wood"], 0.96 + 0.05 * (i % 3)),
                       [x, h / 2 + 0.04, 0], size=[0.17, h, 0.06]))
        parts.append(P("pyramid", sh(p["wood"], 0.96 + 0.05 * (i % 3)),
                       [x, h + 0.04, 0], width=0.17, height=0.16, depth=0.06))
    for y in (0.82, 0.38):  # rails behind the pickets
        parts.append(P("box", sh(p["wood"], 0.84), [0, y, -0.07],
                       size=[3.35, 0.13, 0.06]))
    for x in (-1.6, 1.6):  # nail heads on rails
        for y in (0.82, 0.38):
            parts.append(P("sphere", p["dark"], [x, y, 0.11], radius=0.035,
                           rings=3, sides=6))
    for x in (-0.95, 0.15, 1.05):  # flowers along the fence
        parts.append(P("cone", sh(p["leaf"], 1.12), [x, 0.15, 0.28],
                       radius=0.15, height=0.32, sides=5))
        parts.append(P("sphere", "#d95f4b" if x < 0 else p["accent"],
                       [x, 0.36, 0.3], radius=0.07, rings=3, sides=6))
    return parts

def r_well(p):
    parts = [
        P("cylinder", sh(p["stone"], 0.92), [0, 0.5, 0], radius=0.92,
          height=1.0, sides=12, top_radius=0.86),
        P("cylinder", sh(p["stone"], 1.08), [0, 1.04, 0], radius=0.97,
          height=0.14, sides=12),
        P("cylinder", p["dark"], [0, 1.02, 0], radius=0.74, height=0.08,
          sides=12),
        P("cylinder", "#4a7a96", [0, 0.98, 0], radius=0.68, height=0.05,
          sides=12),  # water
        P("cylinder", sh(p["stone"], 0.85), [0, 0.09, 0], radius=1.12,
          height=0.18, sides=12),
    ]
    for i in range(8):  # stone block seams around the drum
        a = 2 * math.pi * i / 8 + 0.2
        parts.append(P("box", sh(p["stone"], 0.78),
                       [0.9 * math.cos(a), 0.52, 0.9 * math.sin(a)],
                       size=[0.04, 0.8, 0.03], rot=[0, -math.degrees(a), 0]))
    for sx in (-1, 1):  # posts with braces
        parts.append(P("box", p["wood"], [sx * 0.88, 1.55, 0],
                       size=[0.16, 2.2, 0.16]))
        parts.append(P("box", p["trim"], [sx * 0.72, 2.32, 0],
                       size=[0.1, 0.75, 0.1], rot=[0, 0, sx * 38]))
        parts.append(P("box", sh(p["stone"], 0.95), [sx * 0.88, 0.42, 0],
                       size=[0.3, 0.3, 0.3]))
    # roof with shingle bands + ridge
    parts.append(P("prism", p["roof"], [0, 2.62, 0], width=2.35, height=0.78,
                   depth=1.7))
    slope = math.degrees(math.atan2(0.78, 1.175))
    for sx in (-1, 1):
        parts.append(P("box", sh(p["roof"], 0.88), [sx * 0.62, 2.98, 0],
                       size=[0.85, 0.06, 1.74], rot=[0, 0, -sx * slope]))
    parts.append(P("cylinder", sh(p["roof"], 0.8), [0, 3.42, 0], radius=0.09,
                   height=1.74, sides=7, rot=[90, 0, 0]))
    # windlass drum, crank, rope, bucket
    parts.append(P("cylinder", sh(p["wood"], 0.92), [0, 2.38, 0], radius=0.13,
                   height=1.85, sides=9, rot=[0, 0, 90]))
    for x in (-0.35, 0, 0.35):
        parts.append(P("cylinder", sh(p["accent"], 0.9), [x, 2.38, 0],
                       radius=0.155, height=0.14, sides=9, rot=[0, 0, 90]))
    parts.append(P("box", p["trim"], [1.06, 2.2, 0], size=[0.07, 0.42, 0.07]))
    parts.append(P("cylinder", p["wood"], [1.06, 2.0, 0.14], radius=0.05,
                   height=0.34, sides=6, rot=[90, 0, 0]))
    parts.append(P("cylinder", sh(p["accent"], 0.85), [0, 1.92, 0], radius=0.028,
                   height=0.85, sides=5))
    parts.append(P("cylinder", sh(p["wood"], 1.02), [0, 1.32, 0], radius=0.21,
                   height=0.36, sides=10, top_radius=0.26))
    parts.append(P("cylinder", p["dark"], [0, 1.44, 0], radius=0.265,
                   height=0.06, sides=10))
    parts.append(P("cylinder", "#4a7a96", [0, 1.5, 0], radius=0.23,
                   height=0.04, sides=10))
    for sx in (-1, 1):  # bucket handle uprights
        parts.append(P("box", p["dark"], [sx * 0.24, 1.62, 0],
                       size=[0.035, 0.3, 0.035], rot=[0, 0, -sx * 24]))
    # moss + flowers at the base
    for x, z in ((-0.95, 0.55), (0.8, 0.72), (0.15, 1.05)):
        parts.append(P("cone", sh(p["leaf"], 1.1), [x, 0.15, z], radius=0.16,
                       height=0.32, sides=5))
    parts.append(P("sphere", "#d95f4b", [0.8, 0.36, 0.74], radius=0.07,
                   rings=3, sides=6))
    return parts

def _wheel(p, x, y, z, r):
    """Spoked cart wheel in the XY plane, axle along Z."""
    parts = [
        P("cylinder", p["dark"], [x, y, z], radius=r, height=0.09, sides=14,
          rot=[90, 0, 0]),
        P("cylinder", sh(p["wood"], 1.05), [x, y, z], radius=r * 0.86,
          height=0.11, sides=14, rot=[90, 0, 0]),
        P("cylinder", p["trim"], [x, y, z], radius=r * 0.24, height=0.2,
          sides=8, rot=[90, 0, 0]),
        P("sphere", p["accent"], [x, y, z + (0.11 if z > 0 else -0.11)],
          radius=0.07, rings=3, sides=6),
    ]
    for i in range(4):
        parts.append(P("box", sh(p["wood"], 0.88), [x, y, z],
                       size=[0.075, r * 1.62, 0.13], rot=[0, 0, i * 45]))
    return parts

def r_cart(p):
    parts = []
    for i in range(5):  # bed planks
        parts.append(P("box", sh(p["wood"], 0.94 + 0.05 * (i % 2)),
                       [0, 0.98, -0.52 + i * 0.26], size=[2.25, 0.13, 0.24]))
    for sz in (-1, 1):  # side boards with posts + top rail
        parts.append(P("box", sh(p["wood"], 1.0), [0, 1.32, sz * 0.64],
                       size=[2.25, 0.5, 0.07]))
        parts.append(P("box", p["trim"], [0, 1.6, sz * 0.64],
                       size=[2.32, 0.1, 0.11]))
        for x in (-1.05, -0.35, 0.35, 1.05):
            parts.append(P("box", p["trim"], [x, 1.32, sz * 0.66],
                           size=[0.1, 0.62, 0.06]))
    for sx in (-1, 1):  # end boards
        parts.append(P("box", sh(p["wood"], 0.97), [sx * 1.1, 1.32, 0],
                       size=[0.07, 0.5, 1.3]))
    parts.append(P("box", p["trim"], [0, 0.82, 0], size=[1.7, 0.16, 0.24]))
    parts.append(P("cylinder", p["trim"], [-0.15, 0.58, 0], radius=0.08,
                   height=1.7, sides=7, rot=[90, 0, 0]))  # axle
    parts += _wheel(p, -0.15, 0.58, 0.78, 0.58)
    parts += _wheel(p, -0.15, 0.58, -0.78, 0.58)
    for sz in (-1, 1):  # shafts / handles with grips
        parts.append(P("box", sh(p["wood"], 0.92), [1.85, 0.72, sz * 0.42],
                       size=[1.65, 0.09, 0.09], rot=[0, 0, -13]))
        parts.append(P("cylinder", p["trim"], [2.62, 0.55, sz * 0.42],
                       radius=0.06, height=0.3, sides=6, rot=[0, 0, 77]))
    parts.append(P("box", p["trim"], [2.62, 0.55, 0], size=[0.08, 0.08, 0.92]))
    for sz in (-1, 1):  # support legs at the front
        parts.append(P("box", p["trim"], [0.95, 0.45, sz * 0.5],
                       size=[0.11, 0.9, 0.11], rot=[0, 0, 6]))
    # cargo: hay mound, sacks, a small barrel, pumpkins
    parts.append(P("sphere", sh(p["accent"], 1.28), [-0.55, 1.62, -0.1],
                   radius=0.55, rings=4, sides=8, scale=[1.25, 0.62, 1.0]))
    for x, z, s in ((0.45, 0.28, 0.36), (0.82, -0.25, 0.3)):
        parts.append(P("sphere", sh(p["accent"], 1.05), [x, 1.5, z], radius=s,
                       rings=4, sides=7, scale=[1, 0.85, 1]))
        parts.append(P("cone", sh(p["accent"], 0.9), [x, 1.5 + s * 0.92, z],
                       radius=s * 0.4, height=0.18, sides=7))
    parts.append(P("cylinder", sh(p["wood"], 0.95), [-0.05, 1.42, -0.38],
                   radius=0.27, height=0.62, sides=10))
    parts.append(P("cylinder", p["dark"], [-0.05, 1.55, -0.38], radius=0.29,
                   height=0.06, sides=10))
    for x, z in ((0.15, 0.42), (-0.85, 0.35)):
        parts.append(P("sphere", "#d9764b", [x, 1.42, z], radius=0.21,
                       rings=4, sides=8, scale=[1, 0.82, 1]))
        parts.append(P("cylinder", sh(p["leaf"], 0.9), [x, 1.62, z],
                       radius=0.04, height=0.12, sides=5))
    # lantern hanging off the back corner
    parts.append(P("box", p["dark"], [-1.22, 1.62, 0.64], size=[0.3, 0.05, 0.05]))
    parts.append(P("box", p["glow"], [-1.36, 1.38, 0.64], size=[0.16, 0.2, 0.16]))
    parts.append(P("pyramid", p["dark"], [-1.36, 1.48, 0.64], width=0.24,
                   height=0.13, depth=0.24))
    return parts

def r_bridge(p):
    parts = []
    def deck_y(x):
        return 0.62 + 0.85 * (1 - (x / 3.6) ** 2)
    for i in range(11):  # arched deck planks, tilted to the curve
        x = -3.3 + i * 0.66
        slope = math.degrees(math.atan(-2 * 0.85 * x / 3.6 ** 2))
        parts.append(P("box", sh(p["wood"], 0.95 + 0.06 * (i % 2)),
                       [x, deck_y(x), 0], size=[0.62, 0.14, 2.1],
                       rot=[0, 0, slope]))
    for sz in (-1, 1):  # stringers under the deck
        for i in range(6):
            x = -2.75 + i * 1.1
            slope = math.degrees(math.atan(-2 * 0.85 * x / 3.6 ** 2))
            parts.append(P("box", p["trim"], [x, deck_y(x) - 0.22, sz * 0.92],
                           size=[1.15, 0.2, 0.14], rot=[0, 0, slope]))
    for sz in (-1, 1):  # posts + double rails following the arc
        xs = [-3.3 + i * 1.1 for i in range(7)]
        for x in xs:
            parts.append(P("box", p["trim"], [x, deck_y(x) + 0.48, sz * 0.98],
                           size=[0.13, 0.95, 0.13]))
            parts.append(P("sphere", sh(p["trim"], 1.25),
                           [x, deck_y(x) + 1.0, sz * 0.98], radius=0.09,
                           rings=3, sides=6))
        for i in range(6):
            x0, x1 = xs[i], xs[i + 1]
            xm = (x0 + x1) / 2
            ang = math.degrees(math.atan2(deck_y(x1) - deck_y(x0), x1 - x0))
            for dy in (0.92, 0.5):
                parts.append(P("box", sh(p["wood"], 1.02),
                               [xm, deck_y(xm) + dy, sz * 0.98],
                               size=[1.16, 0.09, 0.09], rot=[0, 0, ang]))
    for sx in (-1, 1):  # stone abutments + end lanterns
        parts.append(P("box", sh(p["stone"], 0.92), [sx * 3.55, 0.32, 0],
                       size=[0.85, 0.65, 2.3]))
        parts.append(P("box", sh(p["stone"], 1.06), [sx * 3.55, 0.7, 0],
                       size=[0.95, 0.14, 2.4]))
        for sz in (-1, 1):
            parts.append(P("box", p["dark"], [sx * 3.45, 1.45, sz * 0.98],
                           size=[0.1, 1.35, 0.1]))
            parts.append(P("box", p["glow"], [sx * 3.45, 2.28, sz * 0.98],
                           size=[0.24, 0.3, 0.24]))
            parts.append(P("pyramid", p["dark"], [sx * 3.45, 2.43, sz * 0.98],
                           width=0.38, height=0.22, depth=0.38))
    # support piers in the middle
    for sz in (-1, 1):
        parts.append(P("box", sh(p["stone"], 0.88), [0, 0.55, sz * 0.8],
                       size=[0.4, 1.1, 0.4]))
    return parts

def r_mushroom(p):
    parts = [
        P("cylinder", sh(p["wall"], 1.02), [0, 0.5, 0], radius=0.36,
          height=1.0, sides=9, top_radius=0.26),
        P("cylinder", sh(p["wall"], 0.92), [0, 0.86, 0], radius=0.4,
          height=0.1, sides=9),  # ring skirt
        P("sphere", p["accent"], [0, 1.02, 0], radius=0.92, rings=5, sides=10,
          scale=[1, 0.58, 1]),
        P("cylinder", sh(p["wall"], 0.95), [0, 0.98, 0], radius=0.8,
          height=0.09, sides=10),  # gills
    ]
    for x, y, z, r in ((0.38, 1.42, 0.32, 0.16), (-0.44, 1.34, -0.18, 0.13),
                       (0.05, 1.55, -0.4, 0.11), (-0.2, 1.5, 0.48, 0.1),
                       (0.62, 1.22, -0.3, 0.09)):
        parts.append(P("sphere", sh(p["wall"], 1.06), [x, y, z], radius=r,
                       rings=3, sides=6, scale=[1, 0.55, 1]))
    for x, z, s in ((0.85, 0.45, 0.5), (-0.75, 0.6, 0.38), (0.3, -0.85, 0.3)):
        parts.append(P("cylinder", sh(p["wall"], 1.0), [x, 0.28 * s / 0.5, z],
                       radius=0.2 * s / 0.5, height=0.56 * s / 0.5, sides=7,
                       top_radius=0.15 * s / 0.5))
        parts.append(P("sphere", sh(p["accent"], 1.08),
                       [x, 0.62 * s / 0.5, z], radius=s, rings=4, sides=8,
                       scale=[1, 0.58, 1]))
        parts.append(P("sphere", sh(p["wall"], 1.06),
                       [x + 0.14, 0.62 * s / 0.5 + s * 0.42, z + 0.1],
                       radius=0.08, rings=3, sides=6, scale=[1, 0.55, 1]))
    for x, z in ((-0.55, -0.7), (1.05, -0.35), (-1.0, 0.1)):
        parts.append(P("cone", sh(p["leaf"], 1.12), [x, 0.16, z], radius=0.17,
                       height=0.34, sides=5))
    return parts

def r_cactus(p):
    parts = [
        P("sphere", sh(p["stone"], 1.05), [0, 0.1, 0], radius=0.85, rings=4,
          sides=9, scale=[1.2, 0.32, 1.1]),  # sand mound
        P("cylinder", p["leaf"], [0, 1.25, 0], radius=0.36, height=2.5,
          sides=10),
        P("sphere", p["leaf"], [0, 2.5, 0], radius=0.36, rings=4, sides=10),
    ]
    for i in range(8):  # ribs
        a = 2 * math.pi * i / 8 + 0.2
        parts.append(P("box", sh(p["leaf"], 0.82),
                       [0.355 * math.cos(a), 1.3, 0.355 * math.sin(a)],
                       size=[0.045, 2.3, 0.03], rot=[0, -math.degrees(a), 0]))
    def arm(sx, y, h):
        return [
            P("cylinder", sh(p["leaf"], 0.96), [sx * 0.42, y, 0], radius=0.17,
              height=0.6, sides=8, rot=[0, 0, 90]),
            P("sphere", sh(p["leaf"], 0.96), [sx * 0.68, y, 0], radius=0.19,
              rings=4, sides=8),
            P("cylinder", sh(p["leaf"], 0.99), [sx * 0.68, y + h / 2, 0],
              radius=0.19, height=h, sides=8),
            P("sphere", sh(p["leaf"], 0.99), [sx * 0.68, y + h, 0],
              radius=0.19, rings=4, sides=8),
        ]
    parts += arm(1, 1.25, 1.0)
    parts += arm(-1, 1.65, 0.75)
    # flower crown + buds + spines dots
    parts.append(P("cone", "#d95f7a", [0, 2.92, 0], radius=0.17, height=0.24,
                   sides=7))
    parts.append(P("sphere", p["accent"], [0, 3.02, 0], radius=0.08, rings=3,
                   sides=6))
    for sx, y in ((0.68, 2.42), (-0.68, 2.57)):
        parts.append(P("sphere", "#d95f7a", [sx, y, 0], radius=0.09, rings=3,
                       sides=6))
    for x, z in ((0.75, 0.55), (-0.7, -0.5), (0.2, 0.9)):
        parts.append(P("sphere", sh(p["stone"], 1.1), [x, 0.14, z],
                       radius=0.2, rings=3, sides=6, scale=[1.15, 0.6, 1]))
    parts.append(P("cylinder", sh(p["leaf"], 1.05), [1.0, 0.32, -0.45],
                   radius=0.16, height=0.64, sides=7))
    parts.append(P("sphere", sh(p["leaf"], 1.05), [1.0, 0.64, -0.45],
                   radius=0.16, rings=3, sides=7))
    return parts

def r_tent(p):
    parts = [
        P("box", sh(p["accent"], 0.82), [0, 0.05, 0], size=[3.1, 0.1, 3.5]),
        P("prism", p["accent"], [0, 0.08, 0], width=2.7, height=2.0, depth=3.1,
          mat="stripes"),
    ]
    slope = math.degrees(math.atan2(2.0, 1.35))
    for sx in (-1, 1):  # canvas seam bands
        for t in (0.35, 0.68):
            parts.append(P("box", sh(p["accent"], 0.9),
                           [sx * 1.35 * (1 - t), 0.08 + 2.0 * t + 0.03, 0],
                           size=[0.62, 0.05, 3.14], rot=[0, 0, -sx * slope]))
    # door: dark opening, rolled flap, toggles
    parts.append(P("prism", p["dark"], [0, 0.1, 1.52], width=1.15, height=1.3,
                   depth=0.14))
    parts.append(P("prism", sh(p["accent"], 1.1), [0.62, 0.1, 1.56], width=0.62,
                   height=1.28, depth=0.1, rot=[0, -16, 0]))
    parts.append(P("cylinder", sh(p["wood"], 1.05), [0, 2.14, 0], radius=0.055,
                   height=3.7, sides=6, rot=[90, 0, 0]))
    for sz in (-1, 1):  # upright poles + finials
        parts.append(P("cylinder", p["wood"], [0, 1.05, sz * 1.72],
                       radius=0.06, height=2.1, sides=6))
        parts.append(P("sphere", p["trim"], [0, 2.16, sz * 1.72], radius=0.09,
                       rings=3, sides=6))
    # pennant flag
    parts.append(P("box", "#d95f4b", [0.34, 2.32, 1.72], size=[0.66, 0.2, 0.03],
                   rot=[0, 0, -6]))
    parts.append(P("cylinder", p["trim"], [0, 2.3, 1.72], radius=0.03,
                   height=0.42, sides=5))
    # guy ropes + pegs
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(P("cylinder", sh(p["wall"], 0.9),
                           [sx * 1.72, 0.62, sz * 1.35], radius=0.022,
                           height=1.65, sides=4, rot=[sz * 18, 0, sx * 52]))
            parts.append(P("cone", p["trim"], [sx * 2.12, 0.12, sz * 1.62],
                           radius=0.06, height=0.26, sides=5, rot=[180, 0, 0]))
    # campfire-side props: lantern, bedroll, mug crate
    parts.append(P("box", p["glow"], [1.35, 0.22, 1.85], size=[0.2, 0.26, 0.2]))
    parts.append(P("pyramid", p["dark"], [1.35, 0.35, 1.85], width=0.3,
                   height=0.16, depth=0.3))
    parts.append(P("cylinder", sh(p["leaf"], 0.95), [-1.45, 0.2, 1.7],
                   radius=0.2, height=1.0, sides=8, rot=[90, 0, 0]))
    parts.append(P("cylinder", sh(p["accent"], 1.05), [-1.45, 0.2, 1.7],
                   radius=0.21, height=0.16, sides=8, rot=[90, 0, 0]))
    return parts

def r_crystal(p):
    parts = [
        P("sphere", sh(p["stone"], 0.9), [0, 0.18, 0], radius=0.85, rings=4,
          sides=8, scale=[1.3, 0.42, 1.1]),
        P("sphere", sh(p["stone"], 1.0), [0.7, 0.14, 0.45], radius=0.45,
          rings=3, sides=7, scale=[1.1, 0.45, 1]),
    ]
    shards = [(0, 1.15, 0, 0.46, 2.3, 5, p["accent"]),
              (0.62, 0.72, 0.3, 0.32, 1.45, -17, p["glass"]),
              (-0.58, 0.55, -0.25, 0.27, 1.1, 15, sh(p["accent"], 1.12)),
              (0.35, 0.42, -0.55, 0.22, 0.85, -9, p["glass"]),
              (-0.4, 0.36, 0.5, 0.19, 0.72, 22, sh(p["glass"], 1.1)),
              (0.95, 0.3, -0.15, 0.16, 0.6, -26, p["accent"]),
              (-0.9, 0.24, 0.15, 0.14, 0.48, 30, p["glass"])]
    for x, y, z, r, h, tilt, col in shards:
        parts.append(P("cone", col, [x, y, z], radius=r, height=h, sides=6,
                       rot=[tilt * 0.4, x * 40, tilt], mat="crystal"))
        # bright inner core sliver
        parts.append(P("cone", sh(col, 1.35), [x, y - h * 0.12, z],
                       radius=r * 0.45, height=h * 0.7, sides=6,
                       rot=[tilt * 0.4, x * 40, tilt], mat="crystal"))
    parts.append(P("sphere", p["glow"], [0, 0.55, 0.55], radius=0.14, rings=4,
                   sides=7))
    for x, z in ((1.15, 0.6), (-1.1, -0.45), (0.45, 0.95)):
        parts.append(P("cone", sh(p["glass"], 1.05), [x, 0.2, z], radius=0.11,
                       height=0.42, sides=5, rot=[8, 0, -12]))
    return parts

def r_habitat(p):
    parts = [
        P("cylinder", sh(p["stone"], 0.95), [0, 0.14, 0], radius=2.45,
          height=0.28, sides=16),  # landing pad
        P("cylinder", p["accent"], [0, 0.3, 0], radius=2.2, height=0.06,
          sides=16),
        P("sphere", p["wall"], [0, 0.28, 0], radius=2.05, rings=7, sides=14,
          scale=[1, 0.74, 1]),
        P("cylinder", p["trim"], [0, 0.42, 0], radius=2.12, height=0.3,
          sides=14),
    ]
    # dome panel seams (latitude rings)
    for y, r in ((0.95, 1.92), (1.45, 1.62)):
        parts.append(P("cylinder", sh(p["wall"], 0.88), [0, y, 0], radius=r,
                       height=0.07, sides=14))
    # airlock tunnel + round door + porthole
    parts.append(P("cylinder", sh(p["wall"], 0.94), [0, 0.95, 2.0], radius=0.72,
                   height=1.0, sides=12, rot=[90, 0, 0]))
    parts.append(P("cylinder", p["trim"], [0, 0.95, 2.52], radius=0.78,
                   height=0.14, sides=12, rot=[90, 0, 0]))
    parts.append(P("cylinder", sh(p["trim"], 1.35), [0, 0.95, 2.6], radius=0.58,
                   height=0.08, sides=12, rot=[90, 0, 0]))
    parts.append(P("cylinder", p["glass"], [0, 1.22, 2.66], radius=0.2,
                   height=0.06, sides=10, rot=[90, 0, 0]))
    parts.append(P("box", p["accent"], [0.34, 0.82, 2.66], size=[0.3, 0.07, 0.05],
                   rot=[0, 0, 0]))
    parts.append(P("box", sh(p["stone"], 1.0), [0, 0.18, 2.95],
                   size=[1.3, 0.36, 0.8]))  # step
    # window band around the dome
    for a_deg in (-58, -32, 32, 58, 120, -120, 180):
        a = math.radians(a_deg)
        x, z = 1.86 * math.sin(a), 1.86 * math.cos(a)
        parts.append(P("box", p["trim"], [x, 1.18, z], size=[0.58, 0.46, 0.14],
                       rot=[0, a_deg, 0]))
        parts.append(P("box", p["glass"], [x * 1.03, 1.18, z * 1.03],
                       size=[0.46, 0.34, 0.1], rot=[0, a_deg, 0]))
    # roof beacon, vent stack, antenna stub, side tanks + pipes
    parts.append(P("cylinder", p["trim"], [0, 1.86, 0], radius=0.34,
                   height=0.24, sides=10))
    parts.append(P("sphere", "#ff5a4b", [0, 2.08, 0], radius=0.13, rings=4,
                   sides=8))
    parts.append(P("cylinder", sh(p["trim"], 1.2), [-1.15, 1.62, -0.7],
                   radius=0.17, height=0.7, sides=8))
    parts.append(P("cone", p["accent"], [-1.15, 2.06, -0.7], radius=0.26,
                   height=0.22, sides=8))
    for sx in (-1, 1):
        parts.append(P("cylinder", sh(p["wall"], 0.9), [sx * 2.35, 0.75, -0.9],
                       radius=0.42, height=1.5, sides=10))
        parts.append(P("sphere", sh(p["wall"], 0.9), [sx * 2.35, 1.5, -0.9],
                       radius=0.42, rings=4, sides=10, scale=[1, 0.6, 1]))
        parts.append(P("cylinder", p["accent"], [sx * 2.35, 0.95, -0.9],
                       radius=0.44, height=0.14, sides=10))
        parts.append(P("cylinder", p["trim"], [sx * 1.95, 0.55, -0.9],
                       radius=0.09, height=0.85, sides=6, rot=[0, 0, 90]))
    return parts

def r_antenna(p):
    parts = [
        P("box", sh(p["stone"], 0.95), [0, 0.16, 0], size=[1.5, 0.32, 1.5]),
        P("box", p["trim"], [0, 0.62, 0], size=[0.95, 0.62, 0.95]),
        P("box", sh(p["trim"], 1.3), [0, 0.62, 0.49], size=[0.7, 0.42, 0.04]),
        P("box", p["glass"], [-0.18, 0.72, 0.52], size=[0.3, 0.18, 0.03]),
    ]
    for i, col in enumerate(("#ff5a4b", p["accent"], "#7dd87d")):
        parts.append(P("sphere", col, [0.16 + i * 0.14, 0.52, 0.52],
                       radius=0.04, rings=3, sides=6))
    # lattice mast: 4 legs converging + cross braces
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(P("box", p["trim"], [sx * 0.3, 2.55, sz * 0.3],
                           size=[0.09, 3.4, 0.09],
                           rot=[sz * 5.5, 0, -sx * 5.5]))
    for y, w in ((1.5, 0.78), (2.4, 0.66), (3.3, 0.54), (4.05, 0.46)):
        parts.append(P("box", sh(p["trim"], 1.15), [0, y, w / 2],
                       size=[w, 0.07, 0.07]))
        parts.append(P("box", sh(p["trim"], 1.15), [0, y, -w / 2],
                       size=[w, 0.07, 0.07]))
        parts.append(P("box", sh(p["trim"], 1.15), [w / 2, y, 0],
                       size=[0.07, 0.07, w]))
        parts.append(P("box", sh(p["trim"], 1.15), [-w / 2, y, 0],
                       size=[0.07, 0.07, w]))
    # dish on a side arm with feed horn
    parts.append(P("box", p["trim"], [0.55, 3.35, 0], size=[0.85, 0.1, 0.1]))
    parts.append(P("sphere", sh(p["wall"], 1.0), [1.05, 3.62, 0], radius=0.95,
                   rings=6, sides=12, scale=[0.34, 1, 1], rot=[0, 0, -32]))
    parts.append(P("sphere", sh(p["wall"], 0.86), [1.0, 3.6, 0], radius=0.9,
                   rings=6, sides=12, scale=[0.3, 0.94, 0.94], rot=[0, 0, -32]))
    parts.append(P("cylinder", p["trim"], [1.42, 3.85, 0], radius=0.035,
                   height=0.85, sides=5, rot=[0, 0, 58]))
    parts.append(P("cone", p["accent"], [1.68, 4.02, 0], radius=0.13,
                   height=0.26, sides=7, rot=[0, 0, 122]))
    # top beacon + whip aerials + cable down to the box
    parts.append(P("cylinder", p["trim"], [0, 4.55, 0], radius=0.05,
                   height=0.75, sides=6))
    parts.append(P("sphere", "#ff5a4b", [0, 5.0, 0], radius=0.14, rings=4,
                   sides=8))
    for sx in (-1, 1):
        parts.append(P("cylinder", sh(p["trim"], 1.2), [sx * 0.42, 4.35, 0],
                       radius=0.025, height=1.0, sides=4, rot=[0, 0, sx * 9]))
        parts.append(P("sphere", p["accent"], [sx * 0.5, 4.86, 0], radius=0.05,
                       rings=3, sides=6))
    parts.append(P("cylinder", p["dark"], [0.3, 2.2, 0.36], radius=0.035,
                   height=3.0, sides=5, rot=[3, 0, -4]))
    return parts

def r_solar(p):
    parts = [
        P("box", sh(p["stone"], 0.95), [0, 0.12, 0], size=[1.1, 0.24, 0.9]),
    ]
    for sx in (-1, 1):
        parts.append(P("box", p["trim"], [sx * 0.95, 0.72, -0.55],
                       size=[0.14, 1.45, 0.14]))
        parts.append(P("box", p["trim"], [sx * 0.95, 0.31, 0.62],
                       size=[0.14, 0.62, 0.14]))
        parts.append(P("box", sh(p["trim"], 1.15), [sx * 0.95, 0.98, 0.03],
                       size=[0.09, 0.09, 1.35], rot=[28, 0, 0]))
    tilt = 28
    # panel frame + cells grid
    parts.append(P("box", p["trim"], [0, 1.05, 0], size=[2.75, 0.09, 1.75],
                   rot=[tilt, 0, 0]))
    for ix in range(4):
        for iz in range(2):
            dx = -0.99 + ix * 0.66
            dz = -0.42 + iz * 0.84
            rad = math.radians(tilt)
            y = 1.05 - dz * math.sin(rad) + 0.055
            z = dz * math.cos(rad)
            parts.append(P("box", sh(p["glass"], 0.82 + 0.07 * ((ix + iz) % 3)),
                           [dx, y, z], size=[0.6, 0.045, 0.78], rot=[tilt, 0, 0]))
    parts.append(P("box", p["accent"], [0, 1.11, 0], size=[2.78, 0.05, 0.1],
                   rot=[tilt, 0, 0]))
    # battery / inverter box with charge lights + cable
    parts.append(P("box", sh(p["trim"], 1.25), [1.55, 0.38, 0.55],
                   size=[0.75, 0.76, 0.55]))
    parts.append(P("box", p["dark"], [1.55, 0.55, 0.84], size=[0.55, 0.3, 0.03]))
    for i in range(4):
        parts.append(P("box", "#7dd87d" if i < 3 else p["dark"],
                       [1.38 + i * 0.12, 0.55, 0.86], size=[0.08, 0.16, 0.02]))
    parts.append(P("cylinder", p["dark"], [1.05, 0.3, 0.35], radius=0.04,
                   height=0.95, sides=5, rot=[55, 0, 62]))
    return parts

def r_rover(p):
    parts = [
        P("box", sh(p["trim"], 1.1), [0, 0.72, 0], size=[2.3, 0.34, 1.35]),
        P("box", p["wall"], [0, 1.08, 0], size=[2.2, 0.42, 1.3]),
        P("box", p["accent"], [0, 0.92, 0.67], size=[2.22, 0.12, 0.04]),
        P("box", p["accent"], [0, 0.92, -0.67], size=[2.22, 0.12, 0.04]),
        # cabin with wraparound glass + roof kit
        P("box", sh(p["wall"], 0.94), [0.52, 1.52, 0], size=[1.05, 0.5, 1.14]),
        P("box", p["glass"], [0.58, 1.56, 0], size=[0.95, 0.34, 1.18]),
        P("box", p["trim"], [0.52, 1.82, 0], size=[1.12, 0.09, 1.22]),
        P("box", sh(p["glass"], 0.85), [-0.72, 1.42, 0], size=[1.15, 0.06, 1.05],
          rot=[0, 0, 4]),  # rear solar deck
        P("box", p["trim"], [-0.72, 1.34, 0], size=[1.2, 0.07, 1.1]),
        # headlights + grille + bumper
        P("box", p["trim"], [1.18, 0.78, 0], size=[0.14, 0.42, 1.3]),
    ]
    for sz in (-1, 1):
        parts.append(P("sphere", p["glow"], [1.27, 0.92, sz * 0.42],
                       radius=0.11, rings=4, sides=7))
        parts.append(P("sphere", "#ff5a4b", [-1.18, 0.92, sz * 0.45],
                       radius=0.08, rings=3, sides=6))
    # camera mast with twin eyes
    parts.append(P("cylinder", p["trim"], [1.02, 1.85, -0.42], radius=0.05,
                   height=1.15, sides=6))
    parts.append(P("box", sh(p["wall"], 0.96), [1.02, 2.5, -0.42],
                   size=[0.42, 0.24, 0.3]))
    for dz in (-0.09, 0.09):
        parts.append(P("cylinder", p["glass"], [1.25, 2.52, -0.42 + dz],
                       radius=0.065, height=0.06, sides=8, rot=[0, 0, 90]))
    parts.append(P("sphere", "#ff5a4b", [1.02, 2.7, -0.42], radius=0.06,
                   rings=3, sides=6))
    # dish + robotic arm
    parts.append(P("sphere", sh(p["wall"], 1.0), [-1.15, 1.85, 0.45],
                   radius=0.42, rings=5, sides=10, scale=[0.35, 1, 1],
                   rot=[0, 0, 38]))
    parts.append(P("cylinder", p["trim"], [-1.02, 1.55, 0.45], radius=0.04,
                   height=0.55, sides=5, rot=[0, 0, 18]))
    parts.append(P("box", p["accent"], [1.25, 1.15, 0.62], size=[0.55, 0.13, 0.13],
                   rot=[0, -18, -24]))
    parts.append(P("box", sh(p["accent"], 0.9), [1.58, 0.88, 0.78],
                   size=[0.5, 0.11, 0.11], rot=[0, -18, 38]))
    parts.append(P("sphere", p["trim"], [1.42, 1.02, 0.7], radius=0.1,
                   rings=3, sides=6))
    for dz in (-0.07, 0.07):  # claw fingers
        parts.append(P("box", p["trim"], [1.78, 0.68, 0.86 + dz],
                       size=[0.22, 0.05, 0.05], rot=[0, 0, -32]))
    # six wheels: tyre, hub, tread blocks, suspension arms
    for x in (-0.88, 0, 0.88):
        for sz in (-1, 1):
            z = sz * 0.82
            parts.append(P("box", p["trim"], [x * 0.82, 0.68, sz * 0.62],
                           size=[0.12, 0.12, 0.5], rot=[sz * 24, 0, 0]))
            parts.append(P("cylinder", p["dark"], [x, 0.44, z], radius=0.44,
                           height=0.26, sides=12, rot=[90, 0, 0]))
            parts.append(P("cylinder", sh(p["trim"], 1.3), [x, 0.44, z],
                           radius=0.2, height=0.3, sides=8, rot=[90, 0, 0]))
            parts.append(P("sphere", p["accent"], [x, 0.44, z + sz * 0.16],
                           radius=0.08, rings=3, sides=6))
            for i in range(8):
                a = 2 * math.pi * i / 8
                parts.append(P("box", sh(p["dark"], 1.35),
                               [x + 0.44 * math.cos(a), 0.44 + 0.44 * math.sin(a), z],
                               size=[0.16, 0.1, 0.28], rot=[0, 0, math.degrees(a)]))
    return parts

def r_market_stall(p):
    parts = [
        P("box", sh(p["wood"], 0.95), [0, 0.55, 0.25], size=[2.6, 1.1, 1.15]),
        P("box", sh(p["wood"], 1.12), [0, 1.14, 0.25], size=[2.75, 0.1, 1.35]),
    ]
    for i in range(6):  # counter plank grooves
        parts.append(P("box", sh(p["wood"], 0.78), [-1.08 + i * 0.43, 0.55, 0.84],
                       size=[0.04, 0.95, 0.02]))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(P("box", p["trim"], [sx * 1.32, 1.45, sz * 0.72],
                           size=[0.13, 2.9, 0.13]))
    # striped slanted canopy
    for i in range(7):
        col = "#d95f4b" if i % 2 == 0 else sh(p["wall"], 1.05)
        parts.append(P("box", col, [-1.44 + i * 0.48, 3.02, 0],
                       size=[0.5, 0.07, 2.15], rot=[16, 0, 0]))
    parts.append(P("box", p["trim"], [0, 2.72, 1.02], size=[3.1, 0.1, 0.1]))
    # scalloped valance along the front
    for i in range(8):
        col = sh(p["wall"], 1.05) if i % 2 == 0 else "#d95f4b"
        parts.append(P("sphere", col, [-1.4 + i * 0.4, 2.66, 1.04], radius=0.21,
                       rings=3, sides=7, scale=[1, 0.62, 0.4]))
    # goods: fruit pyramids, bread, jars, hanging herbs
    for cx, col in ((-0.85, "#d95f4b"), (-0.1, p["accent"]), (0.65, "#a8c256")):
        parts.append(P("box", sh(p["wood"], 0.88), [cx, 1.26, 0.45],
                       size=[0.62, 0.14, 0.55]))
        for dx, dz in ((-0.16, -0.1), (0.16, -0.1), (-0.16, 0.16), (0.16, 0.16)):
            parts.append(P("sphere", col, [cx + dx, 1.42, 0.45 + dz],
                           radius=0.13, rings=4, sides=7))
        parts.append(P("sphere", sh(col, 1.12), [cx, 1.6, 0.48], radius=0.13,
                       rings=4, sides=7))
    for i in range(3):  # bread loaves
        parts.append(P("sphere", sh(p["accent"], 1.18), [1.08, 1.3, -0.05 + i * 0.3],
                       radius=0.17, rings=4, sides=7, scale=[1.5, 0.72, 0.9]))
    for i, col in enumerate((p["glass"], "#d95f7a", p["leaf"])):  # jars
        parts.append(P("cylinder", col, [-1.12 + i * 0.3, 1.38, -0.28],
                       radius=0.11, height=0.38, sides=8))
        parts.append(P("cylinder", p["trim"], [-1.12 + i * 0.3, 1.6, -0.28],
                       radius=0.12, height=0.06, sides=8))
    for x in (-1.1, 1.1):  # hanging lantern + herb bundle
        parts.append(P("box", p["dark"], [x, 2.55, 0.95], size=[0.04, 0.24, 0.04]))
        parts.append(P("box", p["glow"], [x, 2.32, 0.95], size=[0.17, 0.22, 0.17]))
        parts.append(P("pyramid", p["dark"], [x, 2.43, 0.95], width=0.27,
                       height=0.14, depth=0.27))
    parts.append(P("cone", sh(p["leaf"], 1.05), [0, 2.38, 0.95], radius=0.17,
                   height=0.5, sides=7, rot=[180, 0, 0]))
    # crates + sack beside the stall
    parts.append(P("box", sh(p["wood"], 1.0), [1.75, 0.32, 0.55],
                   size=[0.64, 0.64, 0.64], rot=[0, 14, 0]))
    parts.append(P("sphere", sh(p["accent"], 1.08), [-1.78, 0.3, 0.6],
                   radius=0.36, rings=4, sides=7, scale=[1, 0.85, 1]))
    return parts

def r_forge(p):
    parts = [
        P("box", sh(p["stone"], 0.9), [0, 0.55, -0.3], size=[2.5, 1.1, 1.7]),
        P("box", sh(p["stone"], 1.02), [0, 1.16, -0.3], size=[2.65, 0.14, 1.85]),
        # firebox mouth with glowing coals + flame cones
        P("box", p["dark"], [-0.55, 0.62, 0.58], size=[1.05, 0.95, 0.12]),
        P("cylinder", p["dark"], [-0.55, 1.1, 0.58], radius=0.53, height=0.12,
          sides=10, rot=[90, 0, 0]),
    ]
    for x, y, r, col in ((-0.8, 0.34, 0.2, "#e8643c"), (-0.45, 0.3, 0.24, "#f28c3c"),
                         (-0.15, 0.36, 0.17, "#e8643c"), (-0.6, 0.48, 0.16, "#ffb347")):
        parts.append(P("sphere", col, [x, y, 0.66], radius=r, rings=4, sides=7,
                       scale=[1, 0.7, 0.7]))
    for x, h, col in ((-0.72, 0.55, "#f28c3c"), (-0.45, 0.75, "#ffb347"),
                      (-0.2, 0.48, "#e8643c")):
        parts.append(P("cone", col, [x, 0.55 + h / 2, 0.64], radius=0.15,
                       height=h, sides=6))
    # chimney stack with cap + smoke
    parts.append(P("box", sh(p["stone"], 0.96), [-0.55, 2.35, -0.75],
                   size=[0.85, 2.5, 0.85]))
    parts.append(P("box", sh(p["stone"], 1.1), [-0.55, 3.66, -0.75],
                   size=[1.05, 0.16, 1.05]))
    parts.append(P("sphere", "#e9e6df", [-0.45, 4.05, -0.75], radius=0.24,
                   rings=4, sides=7))
    parts.append(P("sphere", "#f2efe8", [-0.25, 4.4, -0.7], radius=0.32,
                   rings=4, sides=7))
    # lean-to roof on posts
    for sx in (-1, 1):
        parts.append(P("box", p["trim"], [sx * 1.45, 1.5, 0.95],
                       size=[0.15, 3.0, 0.15]))
    parts.append(P("box", sh(p["roof"], 0.95), [0, 3.18, 0.15],
                   size=[3.3, 0.1, 2.6], rot=[13, 0, 0]))
    parts.append(P("box", sh(p["roof"], 0.85), [0, 3.3, -0.35],
                   size=[3.3, 0.08, 0.7], rot=[13, 0, 0]))
    # anvil on a stump: base, waist, face, horn
    parts.append(P("cylinder", sh(p["wood"], 0.9), [0.95, 0.32, 0.85],
                   radius=0.34, height=0.64, sides=9))
    parts.append(P("box", p["dark"], [0.95, 0.72, 0.85], size=[0.55, 0.16, 0.34]))
    parts.append(P("box", sh(p["dark"], 1.3), [0.95, 0.9, 0.85],
                   size=[0.34, 0.22, 0.26]))
    parts.append(P("box", sh(p["dark"], 1.7), [0.95, 1.06, 0.85],
                   size=[0.85, 0.13, 0.3]))
    parts.append(P("cone", sh(p["dark"], 1.55), [1.55, 1.06, 0.85], radius=0.14,
                   height=0.42, sides=8, rot=[0, 0, -90]))
    parts.append(P("box", "#ffb347", [0.85, 1.15, 0.85], size=[0.4, 0.045, 0.07],
                   rot=[0, 18, 0]))  # hot workpiece
    # bellows, quench barrel, tool rack with hammer + tongs
    parts.append(P("prism", sh(p["wood"], 1.02), [1.05, 0.78, -0.55],
                   width=0.85, height=0.4, depth=0.55, rot=[0, 90, 0]))
    parts.append(P("box", p["trim"], [1.05, 0.45, -0.55], size=[0.12, 0.9, 0.12]))
    parts.append(P("cylinder", sh(p["wood"], 0.94), [-1.55, 0.45, 0.8],
                   radius=0.36, height=0.9, sides=10))
    parts.append(P("cylinder", "#4a7a96", [-1.55, 0.92, 0.8], radius=0.31,
                   height=0.05, sides=10))
    parts.append(P("cylinder", p["dark"], [-1.55, 0.72, 0.8], radius=0.385,
                   height=0.07, sides=10))
    parts.append(P("box", p["trim"], [1.62, 1.15, -0.2], size=[0.08, 1.5, 0.08]))
    parts.append(P("box", p["trim"], [1.62, 1.82, 0.15], size=[0.08, 0.08, 0.85]))
    parts.append(P("cylinder", sh(p["wood"], 1.05), [1.62, 1.45, 0.05],
                   radius=0.035, height=0.62, sides=5))
    parts.append(P("box", p["dark"], [1.62, 1.78, 0.05], size=[0.24, 0.13, 0.13]))
    parts.append(P("box", sh(p["dark"], 1.4), [1.62, 1.42, 0.42],
                   size=[0.05, 0.7, 0.05], rot=[7, 0, 0]))
    # coal pile + horseshoe sign
    for x, z, r in ((-1.5, -0.75, 0.34), (-1.15, -0.95, 0.26), (-1.72, -0.35, 0.22)):
        parts.append(P("sphere", sh(p["dark"], 1.15), [x, r * 0.55, z], radius=r,
                       rings=4, sides=7, scale=[1.15, 0.65, 1]))
    return parts

def r_signpost(p):
    parts = [
        P("cylinder", sh(p["stone"], 0.95), [0, 0.12, 0], radius=0.42,
          height=0.24, sides=9),
        P("box", sh(p["wood"], 0.94), [0, 1.35, 0], size=[0.17, 2.7, 0.17]),
        P("sphere", p["trim"], [0, 2.8, 0], radius=0.14, rings=4, sides=7),
        P("pyramid", p["trim"], [0, 2.68, 0], width=0.3, height=0.2, depth=0.3),
    ]
    boards = [(2.38, 18, 1, p["accent"]), (1.98, -32, -1, sh(p["leaf"], 1.05)),
              (1.58, 140, 1, "#d95f4b")]
    for y, ry, s, col in boards:
        rad = math.radians(ry)
        cx = s * 0.62 * math.cos(rad)
        cz = -s * 0.62 * math.sin(rad)
        parts.append(P("box", sh(p["wood"], 1.06), [cx, y, cz],
                       size=[1.25, 0.3, 0.07], rot=[0, ry, 0]))
        tx = s * 1.32 * math.cos(rad)
        tz = -s * 1.32 * math.sin(rad)
        parts.append(P("pyramid", sh(p["wood"], 1.06), [tx, y - 0.15, tz],
                       width=0.34, height=0.3, depth=0.07,
                       rot=[0, ry, s * 90]))
        # painted stripe + nail
        parts.append(P("box", col, [cx, y, cz + 0.045 * math.cos(rad)],
                       size=[1.05, 0.09, 0.02], rot=[0, ry, 0]))
        parts.append(P("sphere", p["dark"], [0, y, 0.1], radius=0.04,
                       rings=3, sides=6))
    # hanging lantern from a side arm
    parts.append(P("box", p["trim"], [-0.42, 2.52, 0], size=[0.85, 0.08, 0.08]))
    parts.append(P("box", p["dark"], [-0.8, 2.38, 0], size=[0.04, 0.22, 0.04]))
    parts.append(P("box", p["glow"], [-0.8, 2.14, 0], size=[0.19, 0.26, 0.19]))
    parts.append(P("pyramid", p["dark"], [-0.8, 2.27, 0], width=0.3,
                   height=0.16, depth=0.3))
    for x, z in ((0.55, 0.4), (-0.5, 0.55), (0.15, -0.65)):
        parts.append(P("cone", sh(p["leaf"], 1.12), [x, 0.15, z], radius=0.16,
                       height=0.32, sides=5))
    parts.append(P("sphere", "#d95f4b", [0.55, 0.35, 0.42], radius=0.07,
                   rings=3, sides=6))
    return parts

def r_hay_bale(p):
    parts = [
        P("cylinder", sh(p["accent"], 1.22), [0, 0.62, 0], radius=0.62,
          height=1.05, sides=14, rot=[0, 0, 90], mat="straw"),
    ]
    for x in (-0.34, 0, 0.34):  # twine bands
        parts.append(P("cylinder", sh(p["accent"], 0.85), [x, 0.62, 0],
                       radius=0.635, height=0.07, sides=14, rot=[0, 0, 90]))
    for sx in (-1, 1):  # spiral end discs
        for r, f in ((0.5, 1.12), (0.36, 1.28), (0.22, 1.05), (0.1, 1.3)):
            parts.append(P("cylinder", sh(p["accent"], f),
                           [sx * (0.53 + (0.5 - r) * 0.03), 0.62, 0],
                           radius=r, height=0.04, sides=14, rot=[0, 0, 90]))
    for i in range(7):  # loose straw strands on top
        a = math.radians(35 + i * 18)
        parts.append(P("box", sh(p["accent"], 1.38),
                       [-0.4 + i * 0.13, 0.62 + 0.6 * math.sin(a),
                        0.6 * math.cos(a)],
                       size=[0.3, 0.035, 0.035], rot=[0, i * 24, 12]))
    # pitchfork leaning on the bale
    parts.append(P("cylinder", sh(p["wood"], 1.0), [0.85, 0.85, 0.35],
                   radius=0.04, height=1.9, sides=6, rot=[10, 0, -24]))
    for dz in (-0.11, 0, 0.11):
        parts.append(P("box", sh(p["dark"], 1.5), [1.28, 1.78, 0.18 + dz],
                       size=[0.05, 0.42, 0.04], rot=[10, 0, -24]))
    parts.append(P("box", sh(p["dark"], 1.4), [1.2, 1.6, 0.18],
                   size=[0.06, 0.08, 0.34], rot=[10, 0, -24]))
    return parts

def r_boat(p):
    parts = [
        # hull: tapered base, raised bow/stern, gunwale rails
        P("box", sh(p["wood"], 0.92), [0, 0.42, 0], size=[3.1, 0.62, 1.25]),
        P("box", sh(p["wood"], 0.98), [1.72, 0.62, 0], size=[0.85, 0.55, 0.95],
          rot=[0, 0, 16]),
        P("box", sh(p["wood"], 0.98), [-1.68, 0.58, 0], size=[0.7, 0.6, 1.1],
          rot=[0, 0, -10]),
        P("box", p["trim"], [0, 0.78, 0.64], size=[3.3, 0.12, 0.12]),
        P("box", p["trim"], [0, 0.78, -0.64], size=[3.3, 0.12, 0.12]),
        P("box", sh(p["accent"], 1.0), [0, 0.52, 0.64], size=[3.15, 0.16, 0.05]),
        P("box", sh(p["accent"], 1.0), [0, 0.52, -0.64], size=[3.15, 0.16, 0.05]),
        P("box", sh(p["wood"], 1.1), [0, 0.72, 0], size=[2.9, 0.08, 1.1]),
    ]
    for x in (-0.95, 0.15, 1.05):  # bench seats
        parts.append(P("box", sh(p["wood"], 1.06), [x, 0.86, 0],
                       size=[0.34, 0.08, 1.15]))
    # mast, boom, striped sail, pennant, rigging
    parts.append(P("cylinder", p["trim"], [0.25, 2.15, 0], radius=0.065,
                   height=3.1, sides=7))
    parts.append(P("cylinder", p["trim"], [-0.45, 1.18, 0], radius=0.05,
                   height=1.9, sides=6, rot=[0, 0, 84]))
    for i in range(4):
        col = sh(p["wall"], 1.06) if i % 2 == 0 else "#d95f4b"
        w = 1.62 - i * 0.34
        parts.append(P("box", col, [0.25 - w / 2 - 0.04, 1.62 + i * 0.52, 0.03],
                       size=[w, 0.5, 0.045], rot=[0, 0, -4]))
    parts.append(P("box", "#d95f4b", [0.58, 3.78, 0], size=[0.62, 0.18, 0.03],
                   rot=[0, 0, -6]))
    for x, tilt in ((1.95, 52), (-1.85, -55)):
        parts.append(P("cylinder", sh(p["wall"], 0.85), [x / 2 + 0.12, 2.2, 0],
                       radius=0.02, height=3.4, sides=4, rot=[0, 0, tilt]))
    # lantern on the stern, crates, coiled rope, oar
    parts.append(P("box", p["trim"], [-1.95, 1.25, 0], size=[0.09, 0.85, 0.09]))
    parts.append(P("box", p["glow"], [-1.95, 1.82, 0], size=[0.2, 0.26, 0.2]))
    parts.append(P("pyramid", p["dark"], [-1.95, 1.95, 0], width=0.32,
                   height=0.17, depth=0.32))
    parts.append(P("box", sh(p["wood"], 1.02), [-1.15, 1.02, 0.3],
                   size=[0.55, 0.55, 0.55], rot=[0, 12, 0]))
    parts.append(P("cylinder", sh(p["accent"], 0.92), [1.15, 0.82, -0.3],
                   radius=0.26, height=0.14, sides=10))
    parts.append(P("cylinder", sh(p["accent"], 1.05), [1.15, 0.9, -0.3],
                   radius=0.19, height=0.12, sides=10))
    parts.append(P("cylinder", sh(p["wood"], 1.04), [0.7, 0.95, 0.72],
                   radius=0.04, height=1.9, sides=6, rot=[78, 0, 18]))
    parts.append(P("box", sh(p["wood"], 1.04), [0.42, 0.55, 1.55],
                   size=[0.3, 0.05, 0.55], rot=[18, 0, 0]))
    return parts

RECIPES = {
    "house": r_house, "tower": r_tower, "windmill": r_windmill,
    "pine": r_pine, "tree": r_tree, "rock": r_rock, "barrel": r_barrel,
    "crate": r_crate, "lamp": r_lamp, "fence": r_fence, "well": r_well,
    "cart": r_cart, "bridge": r_bridge, "mushroom": r_mushroom,
    "cactus": r_cactus, "tent": r_tent, "crystal": r_crystal,
    "habitat": r_habitat, "antenna": r_antenna, "solar-panel": r_solar,
    "rover": r_rover, "market-stall": r_market_stall, "forge": r_forge,
    "signpost": r_signpost, "hay-bale": r_hay_bale, "boat": r_boat,
}

PALETTES = {
    "medieval": {"wall": "#eeddbe", "roof": "#b5533c", "wood": "#8a5a33",
                 "trim": "#5d4028", "stone": "#9d978b", "leaf": "#4e7a3a",
                 "glass": "#a8c8d8", "accent": "#c98a3d",
                 "glow": "#ffd97a", "dark": "#3a332c"},
    "forest": {"wall": "#dcc9a4", "roof": "#5d7a45", "wood": "#6e4a2a",
               "trim": "#46301c", "stone": "#8b8d84", "leaf": "#3f6e35",
               "glass": "#b8d8c8", "accent": "#d95f4b",
               "glow": "#ffe9a3", "dark": "#2f2b24"},
    "desert": {"wall": "#f0dcb2", "roof": "#c47b4a", "wood": "#9c6b3f",
               "trim": "#6e4a2a", "stone": "#c9a876", "leaf": "#5e8a4e",
               "glass": "#c4e0e8", "accent": "#d9764b",
               "glow": "#fff0b3", "dark": "#453729"},
    "scifi": {"wall": "#e9edf2", "roof": "#3d4a5c", "wood": "#7a8794",
              "trim": "#2e3742", "stone": "#aab4bf", "leaf": "#4e9a8a",
              "glass": "#6fd3e7", "accent": "#e8643c",
              "glow": "#bdf0ff", "dark": "#232a33"},
}

for _pn, _pal in PALETTES.items():
    PALETTES[_pn] = {k: MatColor(v, k) for k, v in _pal.items()}

def varied_palette(palette_name, asset_name):
    """Cohesive palette with a small deterministic per-asset tint shift,
    so a pack matches but no two assets are stamped from one swatch."""
    base = PALETTES[palette_name]
    seed = sum((i + 1) * ord(c) for i, c in enumerate(asset_name + palette_name))
    out = {}
    for i, (key, col) in enumerate(base.items()):
        if key in ("glow", "dark"):
            out[key] = col
            continue
        f = 0.95 + ((seed >> (i * 3)) % 9) * 0.0125  # 0.95 .. 1.05
        out[key] = sh(col, f)
    return out

PACKS = {
    "medieval-village": ("medieval",
                         ["house", "tower", "windmill", "well", "cart",
                          "lamp", "fence", "barrel", "crate", "tree",
                          "pine", "rock", "bridge", "market-stall",
                          "forge", "signpost", "hay-bale"]),
    "forest": ("forest",
               ["pine", "tree", "mushroom", "rock", "tent", "crystal",
                "fence", "crate", "lamp", "signpost", "boat"]),
    "desert": ("desert",
               ["house", "tower", "cactus", "rock", "tent", "cart",
                "barrel", "crate", "lamp", "market-stall", "hay-bale"]),
    "sci-fi-base": ("scifi",
                    ["habitat", "antenna", "solar-panel", "rover",
                     "crate", "lamp", "crystal", "rock"]),
}


# ---------------------------------------------------------------- preview

PREVIEW_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — FacetForge preview</title>
<style>
 body{margin:0;font-family:system-ui,sans-serif;background:#f4f1ea;color:#1c1a17}
 header{padding:14px 20px;display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
 h1{font-size:20px;margin:0} .sub{color:#6b655c;font-size:14px}
 #app{height:calc(100vh - 64px)} canvas{display:block}
 .hint{position:fixed;bottom:12px;left:20px;font-size:13px;color:#6b655c}
</style>
<script type="importmap">{"imports":{
 "three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
 "three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<header><h1>__TITLE__</h1><span class="sub">__COUNT__ assets · drag to orbit · scroll to zoom · built with FacetForge</span></header>
<div id="app"></div><div class="hint">Textured low-poly pack, metres, PBR materials with embedded procedural textures. Drop the .glb files into Godot, Unity, Unreal or three.js.</div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
const ASSETS = __ASSETS__;
const app = document.getElementById('app');
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0xe9e4d4, 46, 110);
const cam = new THREE.PerspectiveCamera(45, app.clientWidth/app.clientHeight, .1, 300);
cam.position.set(15, 11, 17);
const ren = new THREE.WebGLRenderer({antialias:true});
ren.setSize(app.clientWidth, app.clientHeight);
ren.setPixelRatio(Math.min(devicePixelRatio, 2));
ren.shadowMap.enabled = true;
ren.shadowMap.type = THREE.PCFSoftShadowMap;
ren.toneMapping = THREE.ACESFilmicToneMapping;
ren.toneMappingExposure = 1.12;
ren.outputColorSpace = THREE.SRGBColorSpace;
app.appendChild(ren.domElement);
const pmrem = new THREE.PMREMGenerator(ren);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
const controls = new OrbitControls(cam, ren.domElement);
controls.target.set(0, 1.2, 0); controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.495;
// gradient sky dome (warm horizon, pale blue top), fog-exempt
const sky = new THREE.Mesh(new THREE.SphereGeometry(140, 24, 12),
  new THREE.ShaderMaterial({side: THREE.BackSide, depthWrite:false, fog:false,
    vertexShader: 'varying vec3 vP; void main(){ vP = position;' +
      ' gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
    fragmentShader: 'varying vec3 vP; void main(){' +
      ' float t = clamp(normalize(vP).y * 1.6 + 0.22, 0.0, 1.0);' +
      ' vec3 horizon = vec3(0.965, 0.929, 0.851);' +
      ' vec3 zenith = vec3(0.639, 0.761, 0.859);' +
      ' gl_FragColor = vec4(mix(horizon, zenith, pow(t, 0.75)), 1.0); }'}));
scene.add(sky);
scene.add(new THREE.HemisphereLight(0xcfe4ff, 0x8a7a5c, 0.85));
const sun = new THREE.DirectionalLight(0xffe7c4, 2.9);
sun.position.set(16, 24, 10); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left=-24; sun.shadow.camera.right=24;
sun.shadow.camera.top=24; sun.shadow.camera.bottom=-24;
sun.shadow.camera.far=70; sun.shadow.bias=-0.0004; sun.shadow.normalBias=0.03;
scene.add(sun);
// procedural grass ground (canvas noise, tiled) with a soft dirt centre
function groundTexture(){
  const c = document.createElement('canvas'); c.width = c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#9db877'; g.fillRect(0, 0, 256, 256);
  let seed = 7;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  for (let i = 0; i < 5200; i++){
    const x = rnd() * 256, y = rnd() * 256, l = 3 + rnd() * 6;
    g.strokeStyle = ['#8aa866','#aec98a','#7d9c5c','#bcd29a'][i % 4];
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + (rnd() - .5) * 3, y - l); g.stroke();
  }
  for (let i = 0; i < 260; i++){
    g.fillStyle = i % 5 ? '#93ad6d' : '#c9bd93';
    g.fillRect(rnd() * 256, rnd() * 256, 3, 2);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(30, 30);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}
const ground = new THREE.Mesh(new THREE.CircleGeometry(60, 56),
  new THREE.MeshStandardMaterial({map: groundTexture(), roughness: 1}));
ground.rotation.x = -Math.PI/2; ground.receiveShadow = true; scene.add(ground);
const loader = new GLTFLoader();
const cols = Math.ceil(Math.sqrt(ASSETS.length));
ASSETS.forEach((a, i) => {
  const bin = atob(a.data); const buf = new Uint8Array(bin.length);
  for (let k=0;k<bin.length;k++) buf[k]=bin.charCodeAt(k);
  loader.parse(buf.buffer, '', g => {
    const o = g.scene;
    const x = (i % cols - (cols-1)/2) * 5.4;
    const z = (Math.floor(i/cols) - (cols-1)/2) * 5.4;
    o.position.set(x, 0, z); o.rotation.y = (i * 0.7) % 6.28;
    o.traverse(m => { if (m.isMesh) {
      m.castShadow = true; m.receiveShadow = true;
      const mats = Array.isArray(m.material) ? m.material : [m.material];
      mats.forEach(mt => {
        mt.envMapIntensity = 0.45;
        if (mt.emissive && mt.emissiveIntensity !== undefined &&
            (mt.name.includes('glow') || mt.name.includes('flame')))
          mt.emissiveIntensity = 1.7;
      });
    }});
    scene.add(o);
  });
});
addEventListener('resize', () => {
  cam.aspect = app.clientWidth/app.clientHeight; cam.updateProjectionMatrix();
  ren.setSize(app.clientWidth, app.clientHeight);
});
(function tick(){ requestAnimationFrame(tick); controls.update(); ren.render(scene, cam); })();
</script></body></html>
"""

def write_preview(title, glb_paths, out_path):
    assets = []
    for path in glb_paths:
        with open(path, "rb") as f:
            assets.append({"name": os.path.basename(path),
                           "data": base64.b64encode(f.read()).decode()})
    html = (PREVIEW_TEMPLATE.replace("__TITLE__", title)
            .replace("__COUNT__", str(len(assets)))
            .replace("__ASSETS__", json.dumps(assets)))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path

# ---------------------------------------------------------------- CLI

def make_asset(name, palette_name, out_dir):
    palette = varied_palette(palette_name, name)
    tris = build_mesh(RECIPES[name](palette))
    os.makedirs(out_dir, exist_ok=True)
    return write_glb(tris, name, os.path.join(out_dir, name + ".glb"))

def cmd_pack(args):
    if args.pack not in PACKS:
        print("unknown pack %r — choose: %s" % (args.pack, ", ".join(PACKS)))
        return 2
    palette_name, names = PACKS[args.pack]
    out = args.out or os.path.join("out", args.pack)
    infos = [make_asset(n, palette_name, out) for n in names]
    manifest = {"pack": args.pack, "palette": palette_name,
                "generator": "FacetForge " + VERSION, "assets": infos}
    with open(os.path.join(out, "pack.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    preview = write_preview(args.pack.replace("-", " ").title(),
                            [os.path.join(out, i["file"]) for i in infos],
                            os.path.join(out, "preview.html"))
    total = sum(i["triangles"] for i in infos)
    for i in infos:
        print("  %-14s %5d tris  %s m" % (i["name"], i["triangles"], i["size_m"]))
    print("%s: %d assets, %d triangles -> %s" % (args.pack, len(infos), total, out))
    print("preview: %s" % preview)
    return 0

def cmd_asset(args):
    if args.name not in RECIPES:
        print("unknown asset %r — choose: %s" % (args.name, ", ".join(sorted(RECIPES))))
        return 2
    info = make_asset(args.name, args.palette, args.out or "out")
    print("%s: %d triangles, %s m -> %s" % (info["name"], info["triangles"],
                                            info["size_m"], info["file"]))
    return 0

def cmd_build(args):
    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    name = spec.get("name", "custom")
    tris = build_mesh(spec["parts"])
    out = args.out or "out"
    os.makedirs(out, exist_ok=True)
    info = write_glb(tris, name, os.path.join(out, name + ".glb"))
    print("%s: %d triangles, %s m" % (name, info["triangles"], info["size_m"]))
    return 0

def cmd_list(args):
    print("packs:")
    for name, (pal, assets) in PACKS.items():
        print("  %-18s %2d assets  (%s palette)" % (name, len(assets), pal))
    print("assets:", ", ".join(sorted(RECIPES)))
    print("palettes:", ", ".join(PALETTES))
    print("shapes:", ", ".join(PRIMITIVES))
    print("materials:", ", ".join(sorted(MATERIALS)))
    return 0

def main(argv=None):
    ap = argparse.ArgumentParser(prog="facetforge",
                                 description="Low-poly 3D asset packs as code.")
    ap.add_argument("--version", action="version", version="FacetForge " + VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="build a themed asset pack")
    p.add_argument("pack")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_pack)
    a = sub.add_parser("asset", help="build one asset")
    a.add_argument("name")
    a.add_argument("--palette", default="medieval", choices=sorted(PALETTES))
    a.add_argument("--out")
    a.set_defaults(fn=cmd_asset)
    b = sub.add_parser("build", help="build a custom asset from a JSON spec")
    b.add_argument("spec")
    b.add_argument("--out")
    b.set_defaults(fn=cmd_build)
    l = sub.add_parser("list", help="list packs, assets, palettes, shapes")
    l.set_defaults(fn=cmd_list)
    args = ap.parse_args(argv)
    return args.fn(args)

if __name__ == "__main__":
    sys.exit(main())
