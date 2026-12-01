from __future__ import annotations

from math import hypot, pi, sin

from biome_sim.birds import CoastalBirds, Flight
from biome_sim.render.mesh import river_mesh
from biome_sim.render.models import vegetation_geometry
from biome_sim.replay import build_world
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.vegetation.vegetation import VegetationField
from biome_sim.weather import SEASON_LENGTH


def test_braided_floodplain_river_mesh_width_flow_normals_and_braiding() -> None:
    terrain = Terrain(TerrainParams(seed=2026))
    assert terrain.river_edges
    vertices, indices = river_mesh(terrain)
    assert len(vertices) > 0
    assert len(vertices) % 24 == 0
    assert len(indices) % 6 == 0

    quad_count = len(indices) // 6
    assert quad_count > len(terrain.river_edges)

    lowland_widths: list[float] = []
    alpine_widths: list[float] = []
    for quad_idx in range(quad_count):
        base = quad_idx * 24
        x0, y0, z0, nx0, ny0, nz0 = vertices[base : base + 6]
        x1, y1, z1 = vertices[base + 6 : base + 9]
        assert ny0 > 0.0
        assert hypot(nx0, nz0) >= 0.20
        width = hypot(x1 - x0, z1 - z0)
        avg_y = 0.5 * (y0 + y1)
        if avg_y < 4.0:
            lowland_widths.append(width)
        elif avg_y > 12.0:
            alpine_widths.append(width)

    assert lowland_widths
    assert alpine_widths
    assert max(lowland_widths) > max(alpine_widths)


def test_coastal_bird_seasonal_migration_and_survival() -> None:
    phases = {
        CoastalBirds.migration_phase(SEASON_LENGTH * frac)
        for frac in (0.15, 0.50, 0.78)
    }
    assert {"northward", "resident", "southward"} <= phases

    _, sim = build_world(2026)
    coastal = sim.coastal
    assert coastal is not None and len(coastal.colonies) >= 2
    assert coastal.aquatic is not None

    # Winter peak is near 0.75 * SEASON_LENGTH where sin(phase) == -1
    winter_t = SEASON_LENGTH * 0.75
    saw_migrate = False
    for step_i in range(48):
        t = winter_t + step_i * 0.25
        coastal.aquatic.step(0.25, t, 0.75, 0.45, threats=())
        coastal.step(0.25, t, 0.75, 0.0)
        for colony in coastal.colonies:
            for bird in colony.birds:
                if bird.age >= 24 and bird.hunger > 0.34:
                    bird.hunger = 0.12
                if bird.flight == Flight.MIGRATE:
                    saw_migrate = True

    assert saw_migrate
    assert coastal.migrations > 0

    # Spring return migration phase keeps flock alive
    spring_t = SEASON_LENGTH * 0.25
    assert CoastalBirds.migration_phase(spring_t) == "northward"
    for step_i in range(32):
        t = spring_t + step_i * 0.25
        coastal.aquatic.step(0.25, t, 0.80, 0.55, threats=())
        coastal.step(0.25, t, 0.80, 0.0)
    total_birds = sum(len(c.birds) for c in coastal.colonies)
    assert total_birds >= 6


def test_static_world_props_are_placed_and_deterministic() -> None:
    terrain, sim = build_world(2026)
    veg = VegetationField(terrain)
    parts_a = vegetation_geometry(terrain, veg, sim)
    parts_b = vegetation_geometry(terrain, veg, sim)
    assert parts_a == parts_b

    fallen_logs = [
        inst
        for inst in parts_a["trunk"]
        if abs(inst.pitch - pi * 0.5) < 0.05
    ]
    assert len(fallen_logs) >= 15

    alpine_boulders = [
        inst
        for inst in parts_a["rock"]
        if inst.position[1] >= 15.0 and inst.scale[0] >= 0.8
    ]
    assert len(alpine_boulders) >= 10

    bank_reeds = [
        inst
        for inst in parts_a["cone"]
        if inst.position[1] > 0.2 and abs(inst.pitch - 0.15) < 0.02
    ]
    assert len(bank_reeds) >= 15
