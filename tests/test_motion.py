from math import pi

import pytest

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import Action, LifeSimulation, Sex, Species
from biome_sim.render.models import motion, paw_cycle
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_surface_height_matches_the_drawn_triangles() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=23))
    for triangle in terrain.tri_indices:
        points = [terrain.vertices_flat[index] for index in triangle]
        x, height, z = (sum(axis) / 3 for axis in zip(*points))
        assert terrain.surface_height(x, z) == pytest.approx(height)


def test_rabbit_hop_lifts_between_takeoff_and_landing() -> None:
    start, end = (0, 0), (1, 0)
    habitat = Habitat(
        2.2,
        0.0,
        {start: Ground(2, 0, 0.5, (end,)), end: Ground(2, 0, 0.5, (start,))},
        frozenset(),
    )
    simulation = LifeSimulation(habitat, 12, populate=False)
    terrain = Terrain(TerrainParams(seed=2026, grid=23))
    rabbit = simulation._add_animal(Species.RABBIT, Sex.FEMALE, start, adult=True)
    rabbit.next_cell, rabbit.action = end, Action.FLEE

    assert motion(simulation, rabbit, terrain, 0).rise == 0
    rabbit.progress = 0.50
    midair = motion(simulation, rabbit, terrain, 0)
    assert midair.x == pytest.approx(1.1)
    assert midair.rise > 0.6
    assert (midair.yaw - pi / 2) % (2 * pi) == pytest.approx(0)
    rabbit.progress = 1.0
    landed = motion(simulation, rabbit, terrain, 0)
    assert landed.rise == 0 and landed.x == pytest.approx(2.2)


def test_fox_paw_stays_planted_in_world_space_until_swing() -> None:
    start_offset, start_lift = paw_cycle(0.10, 0)
    follow_offset, follow_lift = paw_cycle(0.20, 0)
    assert start_lift == 0 and follow_lift == 0
    assert 0.10 + start_offset == pytest.approx(0.20 + follow_offset)
    _, lift = paw_cycle(0.82, 0)
    assert lift > 0.16
    stride_end, _ = paw_cycle(1.02, 0)
    assert stride_end == pytest.approx(paw_cycle(0, 0)[0])
