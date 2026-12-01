from __future__ import annotations

import pytest

from biome_sim.habitat import Habitat
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_default_world_scale_and_determinism() -> None:
    params = TerrainParams(seed=2026)
    assert params.size == 360.0
    assert params.grid == 241

    t1 = Terrain(params)
    t2 = Terrain(TerrainParams(seed=2026))
    assert t1.heights == t2.heights
    assert t1.river_edges == t2.river_edges


@pytest.mark.parametrize("seed", [2026, 14, 42, 7])
def test_sculpted_landforms_rivers_and_habitat(seed: int) -> None:
    terrain = Terrain(TerrainParams(seed=seed))
    g = terrain.params.grid
    land_heights = [
        terrain.heights[r][c]
        for r in range(g)
        for c in range(g)
        if terrain.heights[r][c] > 0.45
    ]
    land_slopes = [
        terrain.slope01[r][c]
        for r in range(g)
        for c in range(g)
        if terrain.heights[r][c] > 0.45
    ]

    plains = sum(1 for y in land_heights if 1.5 <= y <= 7.0)
    plateaus = sum(1 for y in land_heights if 10.0 <= y <= 20.0)
    assert plains >= 500
    assert plateaus >= 500
    assert terrain.height_max >= 26.0
    assert max(land_slopes) >= 0.25

    assert len(terrain.river_edges) >= 20
    # At least one river drains close to sea level at the coast.
    min_upstream = min(terrain.vertices_flat[a][1] for a, _, _ in terrain.river_edges)
    assert min_upstream <= 3.5

    habitat = Habitat.from_terrain(terrain)
    assert len(habitat.land) >= 2500
    assert any(g_cell.fertile and g_cell.elevation <= 7.0 for g_cell in habitat.land.values())
    assert any(g_cell.fertile and g_cell.elevation >= 10.0 for g_cell in habitat.land.values())
