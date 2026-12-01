from __future__ import annotations

from collections import defaultdict
from math import cos, hypot, isfinite, sin

from biome_sim.app import _create_window
from biome_sim.berries import BerryField
from biome_sim.birds import CoastalBirds, Flight
from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species
from biome_sim.rainwater import RainPools
from biome_sim.raptors import IslandHawks, RaptorFlight
from biome_sim.render import mesh
from biome_sim.render.frogs import draw_frogs
from biome_sim.render.meadow import draw_meadow_models
from biome_sim.render.models import Motion, animal_parts, life_geometry
from biome_sim.render.ocean import draw_fish_models
from biome_sim.render.raptors import draw_berries_and_hawks
from biome_sim.render.scene import Scene
from biome_sim.render.shorebirds import draw_coastal_birds
from biome_sim.replay import advance_to, build_world
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.vegetation.vegetation import VegetationField
from biome_sim.weather import daylight
from biome_sim.wetlands import WetlandFrogs


def test_all_procedural_animal_meshes_have_finite_unit_normals() -> None:
    factories = (
        mesh.fish_body,
        mesh.fish_tail,
        mesh.fin_blade,
        mesh.bird_body,
        lambda: mesh.wing_inner(-1),
        lambda: mesh.wing_inner(1),
        lambda: mesh.wing_outer(-1),
        lambda: mesh.wing_outer(1),
        mesh.tail_fan,
        mesh.beak_mesh,
        mesh.mammal_torso,
        mesh.snout_wedge,
        mesh.ear_blade,
        mesh.brush_tail,
        mesh.limb_taper,
    )
    for fn in factories:
        verts, idxs = fn()
        assert len(verts) >= 18
        assert len(verts) % 6 == 0
        assert len(idxs) >= 6 and len(idxs) % 3 == 0
        n_verts = len(verts) // 6
        assert max(idxs) < n_verts
        for v_i in range(n_verts):
            px, py, pz, nx, ny, nz = verts[v_i * 6 : (v_i + 1) * 6]
            assert all(isfinite(val) for val in (px, py, pz, nx, ny, nz))
            assert 0.98 <= hypot(nx, ny, nz) <= 1.02


def test_distinct_sculpted_parts_and_opengl_batches() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    habitat = Habitat.from_terrain(terrain)
    sim = LifeSimulation(habitat, 2026, terrain=terrain)
    sim.ticks = round(next(t for t in range(10, 260) if daylight(float(t)) > 0.75) / STEP)

    parts: dict = defaultdict(list)
    wolf = next(a for a in sim.animals.values() if a.species == Species.WOLF)
    fox = next(a for a in sim.animals.values() if a.species == Species.FOX)
    rabbit = next(a for a in sim.animals.values() if a.species == Species.RABBIT)

    w_parts: dict = defaultdict(list)
    f_parts: dict = defaultdict(list)
    r_parts: dict = defaultdict(list)
    animal_parts(w_parts, wolf, Motion(0, 0, 0, 0, 1.0, 0, 0), terrain, sim.time)
    animal_parts(f_parts, fox, Motion(0, 0, 0, 0, 1.0, 0, 0), terrain, sim.time)
    animal_parts(r_parts, rabbit, Motion(0, 0, 0, 0.5, 1.0, 0.3, 0), terrain, sim.time)

    assert len(w_parts["mammal_torso"]) >= 2 and w_parts["snout"] and w_parts["brush_tail"] and w_parts["ear"] and w_parts["limb"]
    assert f_parts["mammal_torso"] and f_parts["snout"] and f_parts["brush_tail"] and f_parts["ear"] and f_parts["limb"]
    assert r_parts["mammal_torso"] and r_parts["ear"] and r_parts["limb"]
    # Wolf snout/torso noticeably broader than slender fox
    assert w_parts["snout"][0].scale[0] > f_parts["snout"][0].scale[0]
    assert w_parts["mammal_torso"][0].scale[0] > f_parts["mammal_torso"][0].scale[0]

    draw_fish_models(parts, sim.aquatic, sim.time, 0.0)
    assert parts["fish_body"] and parts["fish_tail"] and parts["fin_blade"]

    for b in sim.coastal.colonies[0].birds:
        b.flight = Flight.PATROL
        b.age = 40.0
    draw_coastal_birds(parts, sim.coastal, sim.time, 0.0)
    assert parts["bird_body"] and parts["wing_inner_left"] and parts["wing_outer_left"] and parts["tail_fan"] and parts["beak"]

    draw_berries_and_hawks(parts, sim.berries, sim.hawks, terrain, sim.time, 0.0)
    assert len(parts["wing_inner_right"]) > len(sim.coastal.colonies[0].birds)

    draw_frogs(parts, sim.wetlands, terrain, sim.time, 0.0)
    assert parts["limb"]

    import pygame

    pygame.display.init()
    try:
        ctx = _create_window(hidden=True)
        scene = Scene(ctx)
        scene.load_world(terrain, VegetationField(terrain), sim)
        frame_parts = life_geometry(sim, terrain, 0.0, underwater=True)
        for key in (
            "fish_body",
            "fish_tail",
            "fin_blade",
            "bird_body",
            "wing_inner_left",
            "wing_outer_left",
            "tail_fan",
            "beak",
            "mammal_torso",
            "snout",
            "ear",
            "brush_tail",
            "limb",
        ):
            assert key in scene.dynamic
            assert key in frame_parts
    finally:
        pygame.quit()


def _gpu_rotate(
    p: tuple[float, float, float],
    yaw: float,
    pitch: float,
    roll: float,
) -> tuple[float, float, float]:
    x, y, z = p
    if roll != 0.0:
        r, s = cos(roll), sin(roll)
        x, y = r * x - s * y, s * x + r * y
    a, b = cos(pitch), sin(pitch)
    y, z = a * y + b * z, -b * y + a * z
    c, s = cos(yaw), sin(yaw)
    return (c * x + s * z, y, -s * x + c * z)


def test_two_segment_wing_wrist_continuity() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    habitat = Habitat.from_terrain(terrain)
    sim = LifeSimulation(habitat, 2026, terrain=terrain)

    # Pose one hawk in banking, climbing flight
    hawk = sim.hawks.hawks[0]
    hawk.flight = RaptorFlight.SOAR
    hawk.glide_blend = 0.25
    hawk.prev_yaw = hawk.yaw = 2.41
    hawk.prev_pitch = hawk.pitch = 0.27
    hawk.prev_bank = hawk.bank = -0.34
    hawk.wing_phase = 1.15

    # Pose one coastal bird in banking, diving patrol flight
    bird = sim.coastal.colonies[0].birds[0]
    bird.flight = Flight.PATROL
    bird.age = 40.0
    bird.prev_yaw = bird.yaw = 1.85
    bird.prev_pitch = bird.pitch = -0.22
    bird.prev_bank = bird.bank = 0.41
    bird.wing_phase = 2.05

    h_parts: dict = defaultdict(list)
    draw_berries_and_hawks(h_parts, sim.berries, sim.hawks, terrain, 0.0, STEP)
    b_parts: dict = defaultdict(list)
    draw_coastal_birds(b_parts, sim.coastal, 0.0, STEP)

    for parts_map in (h_parts, b_parts):
        for side, in_key, out_key in (
            (-1, "wing_inner_left", "wing_outer_left"),
            (1, "wing_inner_right", "wing_outer_right"),
        ):
            inner = parts_map[in_key][0]
            outer = parts_map[out_key][0]
            offset = _gpu_rotate(
                (side * 0.56 * inner.scale[0], 0.0, 0.0),
                inner.yaw,
                inner.pitch,
                inner.roll,
            )
            tip = tuple(inner.position[k] + offset[k] for k in range(3))
            gap = hypot(
                tip[0] - outer.position[0],
                tip[1] - outer.position[1],
                tip[2] - outer.position[2],
            )
            assert gap < 0.05, f"{in_key} -> {out_key} wrist gap {gap:.4f} >= 0.05"
