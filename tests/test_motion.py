from collections import defaultdict
from math import dist, pi

import pytest

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import Action, LifeSimulation, Sex, Species
from biome_sim.render.models import (
    Motion,
    animal_parts,
    fox_paw_cycle,
    hop_phase,
    motion,
    paw_cycle,
    solve_leg_joint,
)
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


def test_hop_moves_mostly_in_the_air_and_settles_at_both_contacts() -> None:
    assert hop_phase(0.15) == pytest.approx((0.05, 0.0))
    assert hop_phase(0.50) == pytest.approx((0.50, 1.0))
    assert hop_phase(0.85) == pytest.approx((0.95, 0.0))
    assert hop_phase(1) == (1.0, 0.0)


def test_fox_leg_joint_preserves_segment_lengths_and_bends_both_ways() -> None:
    hip, paw = (0.0, 0.72, 0.0), (0.0, 0.08, 0.14)
    bowed_back = solve_leg_joint(hip, paw, 0, 0.36, 0.38, -1)
    bowed_forward = solve_leg_joint(hip, paw, 0, 0.36, 0.38, 1)
    for joint in (bowed_back, bowed_forward):
        assert dist(hip, joint) == pytest.approx(0.36)
        assert dist(paw, joint) == pytest.approx(0.38)
    assert bowed_back[2] < 0 < bowed_forward[2]
    lowered = (0.0, -0.30, 0.15)
    extended = solve_leg_joint(hip, lowered, 0, 0.36, 0.38, 1)
    assert dist(hip, extended) + dist(extended, lowered) == pytest.approx(
        dist(hip, lowered)
    )


def test_rabbit_paws_use_the_drawn_ground_at_each_contact_point() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=31))
    sim = LifeSimulation(Habitat(2.2, 0, {}, frozenset()), 5, populate=False)
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    parts = defaultdict(list)
    animal_parts(parts, rabbit, Motion(15, 0, 0.25, 0, 0, 0, 0.14), terrain, 0)
    paws = [
        part
        for part in parts["body"]
        if part.scale[1] == pytest.approx(0.11 * 0.85 * rabbit.traits.size)
    ]
    assert len(paws) == 4
    for part in paws:
        x, y, z = part.position
        assert y - part.scale[1] == pytest.approx(terrain.surface_height(x, z))


def test_fox_hunt_pairs_diagonal_paws_and_stalk_lifts_them_less() -> None:
    for distance in (0.13, 0.53, 0.87):
        assert fox_paw_cycle(distance, -1, False, 1.0) == pytest.approx(
            fox_paw_cycle(distance, 1, True, 1.0)
        )
        assert fox_paw_cycle(distance, -1, False, 0.0) != fox_paw_cycle(
            distance, 1, True, 0.0
        )
    assert (
        fox_paw_cycle(0.87, -1, False, -1.0)[1] < fox_paw_cycle(0.87, -1, False, 1.0)[1]
    )


def test_fox_gait_blend_interpolates_within_a_simulation_tick() -> None:
    sim = LifeSimulation(Habitat(2.2, 0, {}, frozenset()), 5, populate=False)
    fox = sim._add_animal(Species.FOX, Sex.FEMALE, (0, 0), adult=True)
    fox.action = Action.STALK
    assert fox.fox_gait_at(0.125) == pytest.approx(-0.375)
    fox.gait_blend = fox.fox_gait_at(0.125)
    fox.action = Action.HUNT
    assert fox.fox_gait_at(0.0) == pytest.approx(-0.375)
    assert fox.fox_gait_at(0.06) == pytest.approx(-0.195)
