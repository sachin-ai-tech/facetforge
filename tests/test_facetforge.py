import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import facetforge as ff

def parse_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, version, total = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "bad magic"
    assert version == 2
    assert total == len(data), "length mismatch"
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A
    gltf = json.loads(data[20:20 + jlen])
    blen, btype = struct.unpack_from("<II", data, 20 + jlen)
    assert btype == 0x004E4942
    assert 20 + jlen + 8 + blen == total
    return gltf

class TestPrimitives(unittest.TestCase):
    def test_box_triangles(self):
        self.assertEqual(len(ff.prim_box([1, 1, 1], (1, 0, 0))), 12)

    def test_all_shapes_build(self):
        specs = [
            {"shape": "box", "size": [1, 2, 1]},
            {"shape": "cylinder", "radius": 0.5, "height": 1},
            {"shape": "cone", "radius": 0.5, "height": 1},
            {"shape": "sphere", "radius": 0.5},
            {"shape": "prism", "width": 2, "height": 1, "depth": 2},
            {"shape": "pyramid", "width": 2, "height": 1, "depth": 2},
        ]
        for spec in specs:
            self.assertGreater(len(ff.build_part(spec)), 0, spec)

    def test_unknown_shape_raises(self):
        with self.assertRaises(ValueError):
            ff.build_part({"shape": "torus"})

    def test_cylinder_top_normal_points_up(self):
        tris = ff.prim_cylinder(1, 2, (1, 1, 1), sides=8)
        ups = [ff._normal(a, b, c) for a, b, c, *_ in tris
               if abs(a[1] - 1) < 1e-9 and abs(b[1] - 1) < 1e-9
               and abs(c[1] - 1) < 1e-9]
        self.assertTrue(ups)
        for n in ups:
            self.assertGreater(n[1], 0.99)

class TestGlb(unittest.TestCase):
    def test_glb_structure(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "house.glb")
            tris = ff.build_mesh(ff.RECIPES["house"](ff.PALETTES["medieval"]))
            info = ff.write_glb(tris, "house", path)
            gltf = parse_glb(path)
            self.assertEqual(gltf["asset"]["version"], "2.0")
            self.assertEqual(gltf["nodes"][0]["name"], "house")
            attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
            self.assertEqual(set(attrs), {"POSITION", "NORMAL", "COLOR_0",
                                          "TEXCOORD_0"})
            pos = gltf["accessors"][0]
            self.assertEqual(pos["count"], info["triangles"] * 3)
            self.assertLessEqual(pos["min"][1], 0.01)  # sits on ground
            total_views = sum(v["byteLength"] for v in gltf["bufferViews"])
            self.assertGreaterEqual(gltf["buffers"][0]["byteLength"],
                                    total_views)
            for view in gltf["bufferViews"]:  # 4-byte aligned offsets
                self.assertEqual(view["byteOffset"] % 4, 0)

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            tris = ff.build_mesh(ff.RECIPES["tree"](ff.PALETTES["forest"]))
            a, b = os.path.join(td, "a.glb"), os.path.join(td, "b.glb")
            ff.write_glb(tris, "tree", a)
            ff.write_glb(tris, "tree", b)
            with open(a, "rb") as fa, open(b, "rb") as fb:
                self.assertEqual(fa.read(), fb.read())

class TestPacks(unittest.TestCase):
    def test_every_recipe_every_palette(self):
        for pal in ff.PALETTES.values():
            for name, recipe in ff.RECIPES.items():
                tris = ff.build_mesh(recipe(pal))
                self.assertGreater(len(tris), 10, name)
                lo, hi = ff.mesh_bounds(tris)
                self.assertGreater(hi[1], 0.3, name)       # has height
                self.assertLess(lo[1], 0.35, name)         # near ground

    def test_pack_cli_builds_preview_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "village")
            rc = ff.main(["pack", "medieval-village", "--out", out])
            self.assertEqual(rc, 0)
            with open(os.path.join(out, "pack.json")) as f:
                manifest = json.load(f)
            self.assertEqual(len(manifest["assets"]), 17)
            for asset in manifest["assets"]:
                parse_glb(os.path.join(out, asset["file"]))
            with open(os.path.join(out, "preview.html")) as f:
                html = f.read()
            self.assertIn("FacetForge preview", html)
            self.assertIn("GLTFLoader", html)

    def test_all_packs_build(self):
        with tempfile.TemporaryDirectory() as td:
            for pack in ff.PACKS:
                rc = ff.main(["pack", pack, "--out", os.path.join(td, pack)])
                self.assertEqual(rc, 0, pack)

    def test_custom_spec_build(self):
        with tempfile.TemporaryDirectory() as td:
            spec = {"name": "hut", "parts": [
                {"shape": "box", "size": [2, 1.5, 2], "pos": [0, 0.75, 0],
                 "color": "#e8dcc3"},
                {"shape": "prism", "width": 2.6, "height": 1.1, "depth": 2.6,
                 "pos": [0, 1.5, 0], "color": "#b5533c"}]}
            spec_path = os.path.join(td, "hut.json")
            with open(spec_path, "w") as f:
                json.dump(spec, f)
            rc = ff.main(["build", spec_path, "--out", td])
            self.assertEqual(rc, 0)
            parse_glb(os.path.join(td, "hut.glb"))

    def test_unknown_pack_and_asset(self):
        self.assertEqual(ff.main(["pack", "nope"]), 2)
        self.assertEqual(ff.main(["asset", "nope"]), 2)

class TestTexturesAndMaterials(unittest.TestCase):
    def test_every_texture_is_valid_png_and_deterministic(self):
        for name in ff.TEXTURE_PAINTERS:
            png = ff.texture_png(name)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"), name)
            width, height = struct.unpack_from(">II", png, 16)
            self.assertEqual((width, height), (ff.TEX_SIZE, ff.TEX_SIZE))
            self.assertLess(len(png), 60 * 1024, name)
        # regenerate from scratch: same bytes every time
        ff._tex_cache.clear()
        self.assertEqual(ff.texture_png("wood"),
                         ff._png_bytes(ff.TEXTURE_PAINTERS["wood"]()))

    def test_house_glb_embeds_textures_and_materials(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "house.glb")
            tris = ff.build_mesh(ff.RECIPES["house"](ff.PALETTES["medieval"]))
            info = ff.write_glb(tris, "house", path)
            gltf = parse_glb(path)
            names = [m["name"] for m in gltf["materials"]]
            for want in ("facetforge-plaster", "facetforge-shingles",
                         "facetforge-wood", "facetforge-stone",
                         "facetforge-glow"):
                self.assertIn(want, names)
            self.assertEqual(len(gltf["meshes"][0]["primitives"]),
                             len(gltf["materials"]))
            self.assertEqual(set(info["materials"]),
                             {n.replace("facetforge-", "") for n in names})
            # every textured material points at a real embedded PNG
            with open(path, "rb") as f:
                data = f.read()
            jlen = struct.unpack_from("<I", data, 12)[0]
            bin_off = 20 + jlen + 8
            for image in gltf["images"]:
                self.assertEqual(image["mimeType"], "image/png")
                view = gltf["bufferViews"][image["bufferView"]]
                start = bin_off + view["byteOffset"]
                self.assertEqual(data[start:start + 4], b"\x89PNG")
            for material in gltf["materials"]:
                pbr = material["pbrMetallicRoughness"]
                self.assertIn("roughnessFactor", pbr)
                if "baseColorTexture" in pbr:
                    tex = gltf["textures"][pbr["baseColorTexture"]["index"]]
                    self.assertIn("source", tex)
            glow = [m for m in gltf["materials"]
                    if m["name"] == "facetforge-glow"][0]
            self.assertIn("emissiveFactor", glow)
            self.assertEqual(gltf["samplers"][0]["wrapS"], 10497)  # repeat

    def test_palette_key_drives_material_and_mat_override(self):
        pal = ff.PALETTES["medieval"]
        tris = ff.build_part({"shape": "box", "size": [1, 1, 1],
                              "color": pal["roof"]})
        self.assertEqual({t[4] for t in tris}, {"shingles"})
        tris = ff.build_part({"shape": "box", "size": [1, 1, 1],
                              "color": "#b5533c", "mat": "stone"})
        self.assertEqual({t[4] for t in tris}, {"stone"})
        tris = ff.build_part({"shape": "box", "size": [1, 1, 1],
                              "color": "#ffb347"})
        self.assertEqual({t[4] for t in tris}, {"flame"})
        with self.assertRaises(ValueError):
            ff.build_part({"shape": "box", "size": [1, 1, 1],
                           "color": "#ffffff", "mat": "marble"})

    def test_uvs_are_world_scale(self):
        small = ff.prim_box([1, 1, 1], (1, 1, 1))
        big = ff.prim_box([3.4, 1, 1], (1, 1, 1))
        def max_u(tris):
            return max(uv[0] for t in tris for uv in t[5])
        self.assertAlmostEqual(max_u(small), 1 / ff.TEX_TILE_M, places=6)
        self.assertAlmostEqual(max_u(big), 3.4 / ff.TEX_TILE_M, places=6)

class TestSkillFile(unittest.TestCase):
    def test_skill_frontmatter(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "skills", "facetforge", "SKILL.md")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertTrue(text.startswith("---"))
        self.assertIn("name: facetforge", text)
        self.assertIn("description:", text)

if __name__ == "__main__":
    unittest.main()
