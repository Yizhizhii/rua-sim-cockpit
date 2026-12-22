"""Procedural high-craft textures, PBR/Phong materials, and smooth 3D meshes.

Pure-NumPy asset generator for MuJoCo 3.9+ ``MjSpec``. Produces cached
procedural textures (butcher-block oak, oiled walnut, blonde birch, micro-grain
silicone mat, woven emerald linen, brushed stainless steel, forged gunmetal
steel, satin brass, glossy ceramic enamel, spun copper, studio plaster) and
smooth lathe-revolved 3D triangle meshes (``uservert``/``userface``/``usertexcoord``)
with verified outward normals so visual props look studio-rendered while
collision geoms remain clean, fast analytic primitives.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable, List, Sequence, Tuple

import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# Procedural Texture Generators (cached in RAM as uint8 RGB arrays)
# ---------------------------------------------------------------------------


def _smooth_noise_2d(
    h: int,
    w: int,
    grid_y: int,
    grid_x: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Tileable 2D smooth value noise in [0, 1] via cosine-interpolated grid."""
    grid = rng.random((grid_y, grid_x), dtype=np.float32)
    ys = np.linspace(0.0, grid_y, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, grid_x, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % grid_y
    x0 = np.floor(xs).astype(np.int32) % grid_x
    y1 = (y0 + 1) % grid_y
    x1 = (x0 + 1) % grid_x
    ty = 0.5 - 0.5 * np.cos(np.pi * (ys - np.floor(ys)))
    tx = 0.5 - 0.5 * np.cos(np.pi * (xs - np.floor(xs)))

    ty2 = ty[:, None]
    tx2 = tx[None, :]
    c00 = grid[np.ix_(y0, x0)]
    c10 = grid[np.ix_(y1, x0)]
    c01 = grid[np.ix_(y0, x1)]
    c11 = grid[np.ix_(y1, x1)]
    top = c00 * (1.0 - tx2) + c01 * tx2
    bot = c10 * (1.0 - tx2) + c11 * tx2
    return (top * (1.0 - ty2) + bot * ty2).astype(np.float32)


def _fbm_2d(
    h: int,
    w: int,
    octaves: Sequence[Tuple[int, int, float]],
    seed: int,
) -> np.ndarray:
    """Tileable multi-octave 2D noise normalized to [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    total_w = 0.0
    for gy, gx, weight in octaves:
        acc += weight * _smooth_noise_2d(h, w, gy, gx, rng)
        total_w += weight
    if total_w > 0:
        acc /= total_w
    return np.clip(acc, 0.0, 1.0)


@lru_cache(maxsize=32)
def _generate_texture_bytes(kind: str) -> Tuple[int, int, bytes]:
    """Return ``(height, width, raw_rgb_bytes)`` for named procedural textures."""
    if kind == "butcher_oak":
        h, w = 512, 512
        n_planks = 8
        plank_h = h // n_planks
        rng = np.random.default_rng(101)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Organic stretched wood grain along X
        warp = _fbm_2d(h, w, [(8, 4, 0.6), (16, 8, 0.3), (32, 16, 0.1)], seed=102)
        fine = _fbm_2d(h, w, [(64, 8, 0.65), (128, 16, 0.35)], seed=103)

        base_r = np.zeros((h, w), dtype=np.float32)
        base_g = np.zeros((h, w), dtype=np.float32)
        base_b = np.zeros((h, w), dtype=np.float32)

        # Warm light Scandinavian oak palette (clean contrast for dark & colorful props)
        for p in range(n_planks):
            y0, y1 = p * plank_h, (p + 1) * plank_h if p < n_planks - 1 else h
            tone = float(rng.uniform(-0.045, 0.045))
            phase = float(rng.uniform(0.0, 6.28))
            freq = float(rng.uniform(0.18, 0.28))
            # Ring fibers warped organically
            ring = 0.5 + 0.5 * np.sin(
                yy[y0:y1] * freq + warp[y0:y1] * 8.5 + phase
            )
            ring = np.power(ring, 1.55)
            grain = 0.62 * ring + 0.38 * fine[y0:y1]

            # Warm honey-oak light-to-medium fibers
            r = 0.80 + tone - 0.11 * grain
            g = 0.69 + tone * 0.88 - 0.12 * grain
            b = 0.55 + tone * 0.72 - 0.11 * grain

            # Subtle horizontal butcher-block stave joint seam
            r[0, :] *= 0.84
            g[0, :] *= 0.82
            b[0, :] *= 0.80
            if y1 - y0 > 2:
                r[-1, :] *= 0.93
                g[-1, :] *= 0.92
                b[-1, :] *= 0.91

            # Subtle vertical finger-joint butt seam staggered per plank
            seam_x = int((p * 173 + 91) % w)
            r[:, seam_x] *= 0.87
            g[:, seam_x] *= 0.85
            b[:, seam_x] *= 0.83

            base_r[y0:y1] = r
            base_g[y0:y1] = g
            base_b[y0:y1] = b

        rgb = np.stack([base_r, base_g, base_b], axis=-1)

    elif kind == "walnut_wood":
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Longitudinal wood fibers running along V (yy) for lathe-turned handles!
        warp = _fbm_2d(h, w, [(6, 6, 0.6), (14, 14, 0.4)], seed=201)
        fine = _fbm_2d(h, w, [(8, 48, 0.65), (16, 96, 0.35)], seed=202)
        rings = 0.5 + 0.5 * np.sin(xx * 0.30 + warp * 8.5)
        grain = 0.62 * np.power(rings, 1.35) + 0.38 * fine
        # Warm perceptual sRGB oiled American walnut (rich & legible, never crushed)
        r = 0.66 - 0.22 * grain
        g = 0.46 - 0.17 * grain
        b = 0.31 - 0.13 * grain
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "birch_wood":
        h, w = 256, 256
        _, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Longitudinal silky blonde birch fibers along V (yy) for turned handles
        warp = _fbm_2d(h, w, [(4, 6, 0.6), (8, 16, 0.4)], seed=211)
        fine = _fbm_2d(h, w, [(8, 48, 0.7), (16, 96, 0.3)], seed=212)
        rings = 0.5 + 0.5 * np.sin(xx * 0.26 + warp * 6.0)
        grain = 0.52 * rings + 0.48 * fine
        # Silky Scandinavian blonde birch
        r = 0.91 - 0.11 * grain
        g = 0.81 - 0.12 * grain
        b = 0.64 - 0.13 * grain
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "slate_silicone":
        h, w = 256, 256
        rng = np.random.default_rng(301)
        macro = _fbm_2d(h, w, [(8, 8, 0.5), (24, 24, 0.5)], seed=302)
        micro = rng.normal(0.0, 0.018, size=(h, w)).astype(np.float32)
        # Perceptual sRGB graphite-slate silicone mat (tactile, not crushed black)
        v = 0.31 + 0.055 * macro + micro
        rgb = np.stack([v * 0.92, v * 0.99, v * 1.12], axis=-1)

    elif kind == "emerald_linen":
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        weave = 0.5 + 0.25 * np.sin(xx * 0.90) + 0.25 * np.sin(yy * 0.90)
        soft = _fbm_2d(h, w, [(8, 8, 0.6), (24, 24, 0.4)], seed=312)
        m = 0.60 * weave + 0.40 * soft
        # Rich woven botanical emerald/sage linen
        r = 0.23 + 0.075 * m
        g = 0.62 + 0.110 * m
        b = 0.43 + 0.080 * m
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "brushed_steel":
        h, w = 256, 256
        streaks = _fbm_2d(h, w, [(96, 4, 0.55), (128, 8, 0.30), (16, 4, 0.15)], seed=401)
        v = 0.78 + 0.14 * streaks
        rgb = np.stack([v * 0.98, v * 1.00, v * 1.03], axis=-1)

    elif kind == "forged_steel":
        h, w = 256, 256
        peen = _fbm_2d(h, w, [(16, 16, 0.42), (48, 48, 0.36), (96, 12, 0.22)], seed=411)
        # Brushed gunmetal forged steel (luminous metallic sheen in sRGB!)
        v = 0.41 + 0.15 * peen
        rgb = np.stack([v * 0.93, v * 0.98, v * 1.08], axis=-1)

    elif kind == "polished_brass":
        h, w = 256, 256
        brush = _fbm_2d(h, w, [(80, 6, 0.65), (24, 8, 0.35)], seed=421)
        # Warm satin champagne-gold brass
        r = 0.87 + 0.09 * brush
        g = 0.71 + 0.10 * brush
        b = 0.36 + 0.09 * brush
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "enamel_teal":
        h, w = 256, 256
        glaze = _fbm_2d(h, w, [(8, 8, 0.55), (24, 24, 0.45)], seed=501)
        # Luminous Le-Creuset Aegean teal ceramic glaze (rich in sRGB!)
        r = 0.15 + 0.07 * glaze
        g = 0.56 + 0.11 * glaze
        b = 0.66 + 0.11 * glaze
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "spun_copper":
        h, w = 256, 256
        spun = _fbm_2d(h, w, [(96, 6, 0.60), (24, 6, 0.40)], seed=511)
        # Refined brushed rose-copper cookware sheen (warm metallic, not neon orange)
        r = 0.84 + 0.10 * spun
        g = 0.48 + 0.10 * spun
        b = 0.34 + 0.08 * spun
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "studio_wall":
        h, w = 256, 256
        plaster = _fbm_2d(h, w, [(6, 6, 0.55), (20, 20, 0.30), (64, 64, 0.15)], seed=601)
        # Warm soft alabaster studio plaster
        r = 0.87 + 0.05 * plaster
        g = 0.855 + 0.05 * plaster
        b = 0.83 + 0.05 * plaster
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "studio_floor":
        h, w = 256, 256
        tile = _fbm_2d(h, w, [(10, 10, 0.5), (32, 32, 0.5)], seed=611)
        # Warm architectural concrete floor
        v = 0.64 + 0.07 * tile
        rgb = np.stack([v * 1.01, v * 1.00, v * 0.98], axis=-1)

    elif kind == "silicone_grip":
        h, w = 256, 256
        yy, _ = np.mgrid[0:h, 0:w].astype(np.float32)
        ribs = 0.5 + 0.5 * np.sin(yy * 0.55)
        micro = _fbm_2d(h, w, [(32, 32, 1.0)], seed=621)
        # Tactile graphite-slate ribbed grip sleeve (clearly shows ribbed texture!)
        v = 0.34 + 0.085 * ribs + 0.035 * micro
        rgb = np.stack([v * 0.92, v * 0.99, v * 1.12], axis=-1)

    elif kind == "porcelain_celadon":
        h, w = 256, 256
        glaze = _fbm_2d(h, w, [(8, 8, 0.55), (24, 24, 0.30), (64, 64, 0.15)], seed=701)
        # Luminous glazed celadon-jade porcelain (smooth fragile ceramic aesthetic)
        r = 0.74 + 0.09 * glaze
        g = 0.87 + 0.07 * glaze
        b = 0.84 + 0.08 * glaze
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "porcelain_satin_band":
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        micro = _fbm_2d(h, w, [(32, 32, 0.6), (64, 64, 0.4)], seed=711)
        sheen = 0.5 + 0.25 * np.sin(xx * 0.75) + 0.25 * np.sin(yy * 0.75)
        m = 0.60 * micro + 0.40 * sheen
        # Warm champagne-ivory frosted tactile waist band (narrow sweet-spot grip zone!)
        r = 0.84 + 0.07 * m
        g = 0.78 + 0.07 * m
        b = 0.66 + 0.06 * m
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "amber_glass":
        h, w = 256, 256
        swirl = _fbm_2d(h, w, [(8, 8, 0.55), (24, 24, 0.35), (64, 16, 0.10)], seed=731)
        # Warm smoked-amber crystal glass (visually distinct from celadon porcelain!)
        r = 0.78 + 0.12 * swirl
        g = 0.46 + 0.10 * swirl
        b = 0.18 + 0.07 * swirl
        rgb = np.stack([r, g, b], axis=-1)

    elif kind == "frosted_pearl_collar":
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        etch = _fbm_2d(h, w, [(24, 24, 0.55), (64, 64, 0.45)], seed=741)
        rib = 0.5 + 0.5 * np.sin(yy * 0.70)
        v = 0.86 + 0.07 * etch + 0.03 * rib
        # Crisp pearl-white etched frosted glass collar on amber flask
        rgb = np.stack([v * 0.99, v * 0.99, v * 1.02], axis=-1)

    else:
        raise ValueError(f"Unknown procedural texture kind '{kind}'")

    img_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    return h, w, img_u8.tobytes()


def register_studio_materials(spec: mujoco.MjSpec) -> None:
    """Register all shared high-craft procedural textures & materials into ``spec``."""
    tex_specs = [
        ("tex_butcher_oak", "butcher_oak"),
        ("tex_walnut_wood", "walnut_wood"),
        ("tex_birch_wood", "birch_wood"),
        ("tex_slate_silicone", "slate_silicone"),
        ("tex_emerald_linen", "emerald_linen"),
        ("tex_brushed_steel", "brushed_steel"),
        ("tex_forged_steel", "forged_steel"),
        ("tex_polished_brass", "polished_brass"),
        ("tex_enamel_teal", "enamel_teal"),
        ("tex_spun_copper", "spun_copper"),
        ("tex_studio_wall", "studio_wall"),
        ("tex_studio_floor", "studio_floor"),
        ("tex_silicone_grip", "silicone_grip"),
        ("tex_porcelain_celadon", "porcelain_celadon"),
        ("tex_porcelain_satin_band", "porcelain_satin_band"),
        ("tex_amber_glass", "amber_glass"),
        ("tex_frosted_pearl_collar", "frosted_pearl_collar"),
    ]
    for tex_name, kind in tex_specs:
        h, w, raw = _generate_texture_bytes(kind)
        t = spec.add_texture(
            name=tex_name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=w,
            height=h,
            nchannel=3,
        )
        t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
        t.data = raw

    def _add_mat(
        name: str,
        tex_name: str | None = None,
        rgba: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
        specular: float = 0.25,
        shininess: float = 0.35,
        reflectance: float = 0.0,
        texrepeat: Sequence[float] = (1.0, 1.0),
        texuniform: bool = False,
    ) -> None:
        m = spec.add_material(
            name=name,
            rgba=list(rgba),
            specular=specular,
            shininess=shininess,
            reflectance=reflectance,
            texrepeat=list(texrepeat),
            texuniform=texuniform,
        )
        if tex_name is not None:
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_name

    # Workbench & architectural surfaces
    _add_mat(
        "mat_butcher_oak",
        "tex_butcher_oak",
        specular=0.20,
        shininess=0.32,
        reflectance=0.035,
        texrepeat=(2.2, 2.2),
        texuniform=False,
    )
    _add_mat(
        "mat_walnut_wood",
        "tex_walnut_wood",
        specular=0.30,
        shininess=0.45,
        reflectance=0.04,
        texrepeat=(1.5, 1.5),
    )
    _add_mat(
        "mat_walnut_trim",
        "tex_walnut_wood",
        rgba=(0.76, 0.72, 0.68, 1.0),
        specular=0.22,
        shininess=0.35,
        reflectance=0.02,
        texrepeat=(3.0, 1.0),
    )
    _add_mat(
        "mat_birch_wood",
        "tex_birch_wood",
        specular=0.28,
        shininess=0.42,
        reflectance=0.03,
        texrepeat=(1.6, 1.6),
    )
    _add_mat(
        "mat_slate_silicone",
        "tex_slate_silicone",
        specular=0.08,
        shininess=0.14,
        reflectance=0.0,
        texrepeat=(3.0, 3.0),
        texuniform=True,
    )
    _add_mat(
        "mat_emerald_linen",
        "tex_emerald_linen",
        specular=0.12,
        shininess=0.20,
        reflectance=0.01,
        texrepeat=(4.0, 4.0),
        texuniform=True,
    )
    _add_mat(
        "mat_brushed_steel",
        "tex_brushed_steel",
        specular=0.72,
        shininess=0.76,
        reflectance=0.14,
        texrepeat=(2.0, 2.0),
    )
    _add_mat(
        "mat_anodized_dark",
        rgba=(0.15, 0.17, 0.21, 1.0),
        specular=0.36,
        shininess=0.48,
        reflectance=0.05,
    )
    _add_mat(
        "mat_forged_steel",
        "tex_forged_steel",
        specular=0.64,
        shininess=0.66,
        reflectance=0.11,
        texrepeat=(2.0, 2.0),
    )
    _add_mat(
        "mat_polished_brass",
        "tex_polished_brass",
        specular=0.86,
        shininess=0.86,
        reflectance=0.18,
        texrepeat=(1.5, 1.5),
    )
    _add_mat(
        "mat_enamel_teal",
        "tex_enamel_teal",
        specular=0.78,
        shininess=0.88,
        reflectance=0.12,
        texrepeat=(1.5, 1.5),
    )
    _add_mat(
        "mat_spun_copper",
        "tex_spun_copper",
        specular=0.80,
        shininess=0.82,
        reflectance=0.15,
        texrepeat=(1.5, 1.5),
    )
    _add_mat(
        "mat_cast_iron_interior",
        rgba=(0.16, 0.18, 0.21, 1.0),
        specular=0.24,
        shininess=0.30,
        reflectance=0.02,
    )
    _add_mat(
        "mat_studio_wall",
        "tex_studio_wall",
        specular=0.05,
        shininess=0.10,
        reflectance=0.0,
        texrepeat=(3.0, 2.0),
    )
    _add_mat(
        "mat_studio_floor",
        "tex_studio_floor",
        specular=0.10,
        shininess=0.18,
        reflectance=0.04,
        texrepeat=(4.0, 4.0),
    )
    _add_mat(
        "mat_oak_slat",
        "tex_butcher_oak",
        rgba=(0.86, 0.78, 0.68, 1.0),
        specular=0.16,
        shininess=0.26,
        reflectance=0.01,
        texrepeat=(1.0, 2.5),
    )
    _add_mat(
        "mat_silicone_grip",
        "tex_silicone_grip",
        specular=0.18,
        shininess=0.25,
        reflectance=0.0,
        texrepeat=(2.0, 1.0),
    )
    # Glass & water materials for water_carry
    _add_mat(
        "mat_glass_lower",
        rgba=(0.90, 0.95, 0.99, 0.68),
        specular=0.92,
        shininess=0.94,
        reflectance=0.14,
    )
    _add_mat(
        "mat_glass_upper",
        rgba=(0.93, 0.97, 1.0, 0.32),
        specular=0.95,
        shininess=0.96,
        reflectance=0.16,
    )
    _add_mat(
        "mat_glass_rim",
        rgba=(0.96, 0.99, 1.0, 0.88),
        specular=0.95,
        shininess=0.96,
        reflectance=0.18,
    )
    _add_mat(
        "mat_water_deep",
        rgba=(0.03, 0.44, 0.89, 1.0),
        specular=0.88,
        shininess=0.92,
        reflectance=0.14,
    )
    _add_mat(
        "mat_water_meniscus",
        rgba=(0.28, 0.84, 1.0, 1.0),
        specular=0.94,
        shininess=0.96,
        reflectance=0.18,
    )
    _add_mat(
        "mat_water_drop_a",
        rgba=(0.02, 0.38, 0.94, 1.0),
        specular=0.92,
        shininess=0.94,
        reflectance=0.15,
    )
    _add_mat(
        "mat_water_drop_b",
        rgba=(0.10, 0.60, 1.0, 1.0),
        specular=0.92,
        shininess=0.94,
        reflectance=0.15,
    )
    # Fragile glazed porcelain cylinder materials
    _add_mat(
        "mat_porcelain_celadon",
        "tex_porcelain_celadon",
        specular=0.88,
        shininess=0.92,
        reflectance=0.16,
        texrepeat=(2.0, 2.0),
    )
    _add_mat(
        "mat_porcelain_satin_band",
        "tex_porcelain_satin_band",
        specular=0.42,
        shininess=0.50,
        reflectance=0.05,
        texrepeat=(3.0, 1.5),
    )
    _add_mat(
        "mat_porcelain_fracture",
        rgba=(0.91, 0.89, 0.85, 1.0),
        specular=0.15,
        shininess=0.20,
        reflectance=0.0,
    )
    # Fragile smoked-amber crystal glass flask materials (paired generalization sibling!)
    _add_mat(
        "mat_amber_crystal",
        "tex_amber_glass",
        rgba=(1.0, 1.0, 1.0, 0.86),
        specular=0.95,
        shininess=0.96,
        reflectance=0.18,
        texrepeat=(2.0, 2.0),
    )
    _add_mat(
        "mat_amber_crystal_solid",
        "tex_amber_glass",
        rgba=(0.94, 0.90, 0.86, 1.0),
        specular=0.94,
        shininess=0.95,
        reflectance=0.18,
        texrepeat=(2.0, 2.0),
    )
    _add_mat(
        "mat_frosted_pearl_collar",
        "tex_frosted_pearl_collar",
        specular=0.48,
        shininess=0.55,
        reflectance=0.06,
        texrepeat=(3.0, 1.5),
    )
    _add_mat(
        "mat_amber_elixir",
        rgba=(0.86, 0.44, 0.08, 1.0),
        specular=0.92,
        shininess=0.94,
        reflectance=0.16,
    )
    _add_mat(
        "mat_glass_shard_edge",
        rgba=(0.96, 0.82, 0.62, 0.94),
        specular=0.90,
        shininess=0.92,
        reflectance=0.16,
    )


# ---------------------------------------------------------------------------
# Procedural Smooth Lathe-Revolved 3D Mesh Builder
# ---------------------------------------------------------------------------


def add_lathe_mesh(
    spec: mujoco.MjSpec,
    name: str,
    profile_rz: Sequence[Tuple[float, float]],
    segments: int = 48,
    axis: str = "z",
    close_bottom: bool = True,
    close_top: bool = True,
) -> mujoco.MjsMesh:
    """Create a watertight smooth surface-of-revolution mesh in ``spec``.

    Parameters
    ----------
    profile_rz:
        Ordered list of ``(radius, axial_coord)`` pairs running from bottom
        (low axial coord) to top (high axial coord). Radius must be >= 1e-4.
    segments:
        Circumferential resolution (48-56 looks completely circular in HD).
    axis:
        Revolution axis: ``'z'`` (default), ``'x'``, or ``'y'``.
    """
    pts = [(max(1e-4, float(r)), float(z)) for r, z in profile_rz]
    if len(pts) < 2:
        raise ValueError("profile_rz must contain at least 2 points")

    # Compute normalized arc-length V coordinate along the profile
    arc = [0.0]
    for i in range(1, len(pts)):
        dr = pts[i][0] - pts[i - 1][0]
        dz = pts[i][1] - pts[i - 1][1]
        arc.append(arc[-1] + math.hypot(dr, dz))
    total_arc = max(1e-6, arc[-1])
    v_coords = [a / total_arc for a in arc]

    verts: List[float] = []
    uvs: List[float] = []
    faces: List[int] = []

    n_rings = len(pts)
    n_cols = segments + 1  # duplicate seam column for clean UV wrap

    def _push_v(r: float, theta: float, h_val: float, u: float, v: float) -> int:
        c = math.cos(theta)
        s = math.sin(theta)
        if axis == "z":
            x, y, z = r * c, r * s, h_val
        elif axis == "x":
            # Right-handed mapping preserving outward orientation:
            # (r*c, r*s, h) -> (h, r*c, r*s) has det = +1
            x, y, z = h_val, r * c, r * s
        elif axis == "y":
            # (r*c, r*s, h) -> (r*s, h, r*c) has det = +1
            x, y, z = r * s, h_val, r * c
        else:
            raise ValueError(f"Invalid axis '{axis}'")
        idx = len(verts) // 3
        verts.extend([x, y, z])
        uvs.extend([u, v])
        return idx

    for ri, (r, h_val) in enumerate(pts):
        v = v_coords[ri]
        for ci in range(n_cols):
            u = ci / float(segments)
            theta = (2.0 * math.pi * (ci % segments)) / float(segments)
            _push_v(r, theta, h_val, u, v)

    # Quad strips with outward-facing CCW winding (assuming axial increases)
    # Check net axial direction to ensure outward normals even for reversed profiles
    axial_sign = 1.0 if (pts[-1][1] >= pts[0][1]) else -1.0
    for ri in range(n_rings - 1):
        row0 = ri * n_cols
        row1 = (ri + 1) * n_cols
        for ci in range(segments):
            a = row0 + ci
            b = row0 + ci + 1
            c = row1 + ci + 1
            d = row1 + ci
            if axial_sign >= 0.0:
                faces.extend([a, b, c, a, c, d])
            else:
                faces.extend([a, c, b, a, d, c])

    if close_bottom:
        center_bot = _push_v(0.0, 0.0, pts[0][1], 0.5, 0.0)
        for ci in range(segments):
            a = ci
            b = ci + 1
            if axial_sign >= 0.0:
                faces.extend([center_bot, b, a])
            else:
                faces.extend([center_bot, a, b])

    if close_top:
        center_top = _push_v(0.0, 0.0, pts[-1][1], 0.5, 1.0)
        top_row = (n_rings - 1) * n_cols
        for ci in range(segments):
            a = top_row + ci
            b = top_row + ci + 1
            if axial_sign >= 0.0:
                faces.extend([center_top, a, b])
            else:
                faces.extend([center_top, b, a])

    mesh = spec.add_mesh(name=name)
    mesh.uservert = verts
    mesh.userface = faces
    mesh.usertexcoord = uvs
    mesh.smoothnormal = True
    return mesh


def add_hollow_ring_mesh(
    spec: mujoco.MjSpec,
    name: str,
    outer_r: float,
    inner_r: float,
    z_bottom: float,
    z_top: float,
    bevel: float = 0.0015,
    segments: int = 56,
) -> mujoco.MjsMesh:
    """Create a smooth closed 3D ring/rim (e.g., round wooden tray rim or cup lip)."""
    b = min(bevel, 0.35 * (outer_r - inner_r), 0.35 * (z_top - z_bottom))
    # Closed cross-section loop going CCW in (r, z) plane -> outward normals!
    loop = [
        (inner_r + b, z_bottom),
        (outer_r - b, z_bottom),
        (outer_r, z_bottom + b),
        (outer_r, z_top - b),
        (outer_r - b, z_top),
        (inner_r + b, z_top),
        (inner_r, z_top - b),
        (inner_r, z_bottom + b),
        (inner_r + b, z_bottom),
    ]
    n_pts = len(loop)
    n_cols = segments + 1
    verts: List[float] = []
    uvs: List[float] = []
    faces: List[int] = []

    for ri, (r, z) in enumerate(loop):
        v = ri / float(n_pts - 1)
        for ci in range(n_cols):
            u = ci / float(segments)
            theta = (2.0 * math.pi * (ci % segments)) / float(segments)
            verts.extend([r * math.cos(theta), r * math.sin(theta), z])
            uvs.extend([u, v])

    for ri in range(n_pts - 1):
        row0 = ri * n_cols
        row1 = (ri + 1) * n_cols
        for ci in range(segments):
            a = row0 + ci
            b_idx = row0 + ci + 1
            c = row1 + ci + 1
            d = row1 + ci
            faces.extend([a, b_idx, c, a, c, d])

    mesh = spec.add_mesh(name=name)
    mesh.uservert = verts
    mesh.userface = faces
    mesh.usertexcoord = uvs
    mesh.smoothnormal = True
    return mesh


# ---------------------------------------------------------------------------
# Crafted 3D Start Pads & Raised-Lip Goal Serving Trays (visual-only)
# ---------------------------------------------------------------------------


def add_crafted_round_start_coaster(
    spec: mujoco.MjSpec,
    cx: float,
    cy: float,
    radius: float = 0.062,
) -> None:
    """Add a sculpted circular dark-slate silicone coaster with brushed-steel rim."""
    wb = spec.worldbody
    add_hollow_ring_mesh(
        spec,
        "start_coaster_ring_mesh",
        outer_r=radius + 0.0045,
        inner_r=radius - 0.001,
        z_bottom=0.0,
        z_top=0.0038,
        bevel=0.0012,
        segments=56,
    )
    wb.add_geom(
        name="start_pad_base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[cx, cy, 0.0010],
        size=[radius, 0.0010, 0.0],
        material="mat_slate_silicone",
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="start_pad_ring",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="start_coaster_ring_mesh",
        pos=[cx, cy, 0.0],
        material="mat_brushed_steel",
        contype=0,
        conaffinity=0,
    )
    # Subtle brass inner accent ring
    add_hollow_ring_mesh(
        spec,
        "start_coaster_inlay_mesh",
        outer_r=radius - 0.011,
        inner_r=radius - 0.0135,
        z_bottom=0.0016,
        z_top=0.0023,
        bevel=0.0002,
        segments=56,
    )
    wb.add_geom(
        name="start_pad_inlay",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="start_coaster_inlay_mesh",
        pos=[cx, cy, 0.0],
        material="mat_polished_brass",
        contype=0,
        conaffinity=0,
    )


def add_crafted_round_goal_tray(
    spec: mujoco.MjSpec,
    cx: float,
    cy: float,
    radius: float = 0.078,
) -> None:
    """Add a sculpted round walnut-rimmed emerald linen serving tray."""
    wb = spec.worldbody
    add_hollow_ring_mesh(
        spec,
        "goal_round_tray_rim_mesh",
        outer_r=radius + 0.011,
        inner_r=radius - 0.001,
        z_bottom=0.0,
        z_top=0.0095,
        bevel=0.0024,
        segments=64,
    )
    add_hollow_ring_mesh(
        spec,
        "goal_round_tray_brass_mesh",
        outer_r=radius + 0.0005,
        inner_r=radius - 0.0025,
        z_bottom=0.0016,
        z_top=0.0028,
        bevel=0.0003,
        segments=64,
    )
    wb.add_geom(
        name="goal_tray_inner",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[cx, cy, 0.0011],
        size=[radius, 0.0011, 0.0],
        material="mat_emerald_linen",
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="goal_tray_rim",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="goal_round_tray_rim_mesh",
        pos=[cx, cy, 0.0],
        material="mat_walnut_wood",
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="goal_tray_brass_trim",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="goal_round_tray_brass_mesh",
        pos=[cx, cy, 0.0],
        material="mat_polished_brass",
        contype=0,
        conaffinity=0,
    )


def add_crafted_rect_start_mat(
    spec: mujoco.MjSpec,
    cx: float,
    cy: float,
    hx: float = 0.110,
    hy: float = 0.110,
) -> None:
    """Add a precision dark-slate silicone work mat with anodized trim & corner pins."""
    wb = spec.worldbody
    wb.add_geom(
        name="start_pad_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy, 0.0009],
        size=[hx, hy, 0.0009],
        material="mat_slate_silicone",
        contype=0,
        conaffinity=0,
    )
    rail_w = 0.0045
    rail_h = 0.0018
    # 4 low brushed-steel perimeter frame bars
    bars = [
        ("n", [cx + hx + rail_w * 0.5, cy, rail_h], [rail_w * 0.5, hy + rail_w, rail_h]),
        ("s", [cx - hx - rail_w * 0.5, cy, rail_h], [rail_w * 0.5, hy + rail_w, rail_h]),
        ("e", [cx, cy + hy + rail_w * 0.5, rail_h], [hx, rail_w * 0.5, rail_h]),
        ("w", [cx, cy - hy - rail_w * 0.5, rail_h], [hx, rail_w * 0.5, rail_h]),
    ]
    for tag, pos, size in bars:
        wb.add_geom(
            name=f"start_pad_trim_{tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            material="mat_brushed_steel",
            contype=0,
            conaffinity=0,
        )
    # 4 subtle brass corner alignment studs
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            wb.add_geom(
                name=f"start_pad_stud_{int(sx)}_{int(sy)}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[cx + sx * (hx - 0.009), cy + sy * (hy - 0.009), 0.0019],
                size=[0.0032, 0.0004, 0.0],
                material="mat_polished_brass",
                contype=0,
                conaffinity=0,
            )


def add_crafted_rect_goal_tray(
    spec: mujoco.MjSpec,
    cx: float,
    cy: float,
    hx: float = 0.085,
    hy: float = 0.085,
) -> None:
    """Add a 3D walnut-framed emerald-linen serving tray with brass corner accents."""
    wb = spec.worldbody
    wb.add_geom(
        name="goal_tray_inner",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy, 0.0011],
        size=[hx, hy, 0.0011],
        material="mat_emerald_linen",
        contype=0,
        conaffinity=0,
    )
    rim_t = 0.009
    rim_h = 0.0046  # 9.2 mm tall sculpted rim
    rim_bars = [
        ("n", [cx + hx + rim_t * 0.5, cy, rim_h], [rim_t * 0.5, hy + rim_t, rim_h]),
        ("s", [cx - hx - rim_t * 0.5, cy, rim_h], [rim_t * 0.5, hy + rim_t, rim_h]),
        ("e", [cx, cy + hy + rim_t * 0.5, rim_h], [hx, rim_t * 0.5, rim_h]),
        ("w", [cx, cy - hy - rim_t * 0.5, rim_h], [hx, rim_t * 0.5, rim_h]),
    ]
    for tag, pos, size in rim_bars:
        wb.add_geom(
            name=f"goal_tray_rim_{tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            material="mat_walnut_wood",
            contype=0,
            conaffinity=0,
        )
    # Sleek rounded top lip capsules along the rim + brass corner mitre caps
    z_cap = rim_h * 2.0
    cap_r = rim_t * 0.48
    cap_edges = [
        ("n", [cx + hx + rim_t * 0.5, cy - hy - rim_t * 0.5, z_cap, cx + hx + rim_t * 0.5, cy + hy + rim_t * 0.5, z_cap]),
        ("s", [cx - hx - rim_t * 0.5, cy - hy - rim_t * 0.5, z_cap, cx - hx - rim_t * 0.5, cy + hy + rim_t * 0.5, z_cap]),
        ("e", [cx - hx - rim_t * 0.5, cy + hy + rim_t * 0.5, z_cap, cx + hx + rim_t * 0.5, cy + hy + rim_t * 0.5, z_cap]),
        ("w", [cx - hx - rim_t * 0.5, cy - hy - rim_t * 0.5, z_cap, cx + hx + rim_t * 0.5, cy - hy - rim_t * 0.5, z_cap]),
    ]
    for tag, ft in cap_edges:
        wb.add_geom(
            name=f"goal_tray_cap_{tag}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=ft,
            size=[cap_r, 0.0, 0.0],
            material="mat_walnut_wood",
            contype=0,
            conaffinity=0,
        )
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            wb.add_geom(
                name=f"goal_tray_corner_{int(sx)}_{int(sy)}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[
                    cx + sx * (hx + rim_t * 0.5),
                    cy + sy * (hy + rim_t * 0.5),
                    z_cap + 0.0006,
                ],
                size=[cap_r * 1.08, 0.0018, 0.0],
                material="mat_polished_brass",
                contype=0,
                conaffinity=0,
            )


# ---------------------------------------------------------------------------
# Architectural Studio Workbench Environment Builder
# ---------------------------------------------------------------------------


def build_studio_workbench(spec: mujoco.MjSpec) -> None:
    """Populate ``spec.worldbody`` with a studio-grade workbench & lab backdrop.

    Top collision surface of the butcher-block workbench lies exactly at ``z = 0.0``.
    All decorative rails, legs, robot mounting pedestal, and architectural back wall
    have ``contype=0, conaffinity=0`` and sit strictly outside the manipulation zone.
    """
    wb = spec.worldbody

    # 1. Warm studio floor below bench
    wb.add_geom(
        name="studio_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.76],
        size=[4.5, 4.5, 0.05],
        material="mat_studio_floor",
        contype=0,
        conaffinity=0,
    )

    # 2. Butcher-block warm oak tabletop slab (exact collision surface at z = 0.0!)
    tx, ty = 0.36, 0.0
    thx, thy, thz = 0.66, 0.64, 0.022
    wb.add_geom(
        name="tabletop",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[tx, ty, -thz],
        size=[thx, thy, thz],
        material="mat_butcher_oak",
        friction=[0.75, 0.015, 0.002],
        condim=4,
        solref=[0.006, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )

    # Chamfered walnut & dark-anodized edge trim framing the tabletop
    trim_w = 0.014
    edge_strips = [
        ("front", [tx + thx + trim_w * 0.5, ty, -thz], [trim_w * 0.5, thy + trim_w, thz]),
        ("back", [tx - thx - trim_w * 0.5, ty, -thz], [trim_w * 0.5, thy + trim_w, thz]),
        ("left", [tx, ty + thy + trim_w * 0.5, -thz], [thx, trim_w * 0.5, thz]),
        ("right", [tx, ty - thy - trim_w * 0.5, -thz], [thx, trim_w * 0.5, thz]),
    ]
    for tag, pos, size in edge_strips:
        wb.add_geom(
            name=f"table_edge_{tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            material="mat_walnut_trim",
            contype=0,
            conaffinity=0,
        )

    # Clean uninterrupted warm oak butcher-block surface (no wireframe overlay)

    # Dark anodized steel under-apron & 4 square structural bench legs
    wb.add_geom(
        name="table_underframe",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[tx, ty, -0.070],
        size=[thx - 0.04, thy - 0.04, 0.026],
        material="mat_anodized_dark",
        contype=0,
        conaffinity=0,
    )
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            wb.add_geom(
                name=f"table_leg_{int(sx)}_{int(sy)}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[tx + sx * (thx - 0.09), ty + sy * (thy - 0.09), -0.41],
                size=[0.028, 0.028, 0.35],
                material="mat_anodized_dark",
                contype=0,
                conaffinity=0,
            )

    # 3. Machined brushed-steel Franka Panda base mounting pedestal plate + 4 hex bolts
    add_lathe_mesh(
        spec,
        "panda_pedestal_mesh",
        profile_rz=[
            (0.118, 0.000),
            (0.118, 0.005),
            (0.112, 0.010),
            (0.096, 0.011),
            (0.092, 0.013),
        ],
        segments=56,
        axis="z",
    )
    wb.add_geom(
        name="panda_base_plate",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="panda_pedestal_mesh",
        pos=[0.0, 0.0, 0.0],
        material="mat_brushed_steel",
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="panda_base_gasket",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.0012],
        size=[0.124, 0.0012, 0.0],
        material="mat_anodized_dark",
        contype=0,
        conaffinity=0,
    )
    for k in range(4):
        ang = math.radians(45.0 + 90.0 * k)
        wb.add_geom(
            name=f"panda_base_bolt_{k}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.104 * math.cos(ang), 0.104 * math.sin(ang), 0.011],
            size=[0.0055, 0.003, 0.0],
            material="mat_anodized_dark",
            contype=0,
            conaffinity=0,
        )

    # 4. Architectural studio backdrop behind robot (X = -0.48) & far left wall (Y = +1.05)
    # Completely clear of robot workspace and all three cameras!
    wb.add_geom(
        name="studio_back_wall",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.50, 0.05, 0.45],
        size=[0.025, 2.20, 1.25],
        material="mat_studio_wall",
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="studio_side_wall_pos_y",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.42, 1.05, 0.45],
        size=[1.20, 0.025, 1.25],
        material="mat_studio_wall",
        contype=0,
        conaffinity=0,
    )
    # Dark architectural acoustic backing panel behind robot (extends full bench span)
    wb.add_geom(
        name="studio_slat_backing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.472, 0.08, 0.44],
        size=[0.006, 0.96, 0.46],
        material="mat_anodized_dark",
        contype=0,
        conaffinity=0,
    )
    # Modern vertical warm-oak acoustic slats mounted across the full studio backdrop
    n_slats = 31
    for i in range(n_slats):
        sy = -0.84 + (1.84 * i) / float(n_slats - 1)
        wb.add_geom(
            name=f"studio_wood_slat_{i:02d}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-0.458, sy, 0.44],
            size=[0.009, 0.017, 0.44],
            material="mat_oak_slat",
            contype=0,
            conaffinity=0,
        )
    # Clean brushed-aluminum top & bottom studio rail bars
    wb.add_geom(
        name="studio_rail_bottom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.452, 0.08, -0.012],
        size=[0.016, 0.98, 0.010],
        material="mat_brushed_steel",
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="studio_rail_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.452, 0.08, 0.895],
        size=[0.016, 0.98, 0.010],
        material="mat_brushed_steel",
        contype=0,
        conaffinity=0,
    )
    # Subtle rear dark cable duct bar behind table edge
    wb.add_geom(
        name="bench_rear_cable_bar",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.285, 0.0, 0.016],
        size=[0.016, 0.62, 0.016],
        material="mat_anodized_dark",
        contype=0,
        conaffinity=0,
    )
