from __future__ import annotations

import moderngl

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation
from biome_sim.render import shaders
from biome_sim.render.models import _draw_river_mist, life_geometry
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_ch7_sky_and_scene_shaders_compile_cleanly() -> None:
    ctx = moderngl.create_standalone_context(require=330)
    try:
        scene_prog = ctx.program(
            vertex_shader=shaders.SCENE_VERTEX,
            fragment_shader=shaders.SCENE_FRAGMENT,
        )
        sky_prog = ctx.program(
            vertex_shader=shaders.QUAD_VERTEX,
            fragment_shader=shaders.SKY_FRAGMENT,
        )
        for name in ("rain_strength", "sun_direction", "time", "frost", "lightning", "underwater"):
            assert name in scene_prog
        for name in ("rain_strength", "sun_direction", "cloud_time", "frost", "lightning", "submerged"):
            assert name in sky_prog
    finally:
        ctx.release()


def test_peak_spring_blossom_petals_emit_in_spring_and_not_mid_day_summer() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells = {(x, z): Ground(3.5, 0.1, 0.55) for x in range(-2, 3) for z in range(-2, 3)}
    habitat = Habitat(2.2, 0, cells, frozenset(), island_ids={c: 0 for c in cells})
    sim = LifeSimulation(habitat, 2026, populate=False)
    sim.focus = (0, 0)

    # Peak Spring bright midday (cos(phase) > 0.91, daylight >= 0.45)
    sim.ticks = round(12.0 / STEP)
    spring = life_geometry(sim, terrain, 0.0, underwater=False)
    # t=22.5 remains clear in test_atmospherics (cos(phase) ~ 0.707 <= 0.78)
    sim.ticks = round(22.5 / STEP)
    clear_day = life_geometry(sim, terrain, 0.0, underwater=False)

    assert len(spring["rock"]) > len(clear_day["rock"]) + 20


def test_highland_river_cascades_emit_mist_puffs() -> None:
    terrain = Terrain(TerrainParams(seed=2026))
    parts: dict[str, list] = {"body": []}
    _draw_river_mist(parts, terrain, 4.2)
    assert len(parts["body"]) >= 3
    for inst in parts["body"]:
        assert all(comp > 0.8 for comp in inst.color)
