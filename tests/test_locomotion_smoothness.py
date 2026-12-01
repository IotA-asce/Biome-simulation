from __future__ import annotations

from collections import defaultdict
from math import pi, sin, tau

from biome_sim.aquatic import AquaticLife, _angle_diff
from biome_sim.birds import CoastalBirds, Flight
from biome_sim.habitat import Habitat
from biome_sim.life import STEP
from biome_sim.raptors import IslandHawks, RaptorFlight
from biome_sim.rainwater import RainPools
from biome_sim.render.ocean import draw_fish_models
from biome_sim.render.raptors import draw_berries_and_hawks
from biome_sim.render.shorebirds import draw_coastal_birds
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.wetlands import WetlandFrogs


def test_fish_smooth_turning_swim_phase_and_pitch_aligned_rendering() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    water = AquaticLife(terrain, 2026)
    max_yaw_step = 0.0
    prev_phases: dict[int, float] = {}

    for tick in range(240):
        water.step(STEP, (tick + 1) * STEP, 0.75, 0.62)
        if tick >= 10:
            for school in water.schools:
                for fish in school.fish:
                    dy = abs(_angle_diff(fish.yaw, fish.prev_yaw))
                    max_yaw_step = max(max_yaw_step, dy)
                    if fish.id in prev_phases:
                        # Handle wrap at tau * 1024
                        if fish.swim_phase >= prev_phases[fish.id]:
                            assert fish.swim_phase > prev_phases[fish.id]
                    prev_phases[fish.id] = fish.swim_phase

    assert max_yaw_step <= 0.86  # bounded turn rate; zero 180-deg flip snaps

    # Force a clear upward pitch on one fish and verify tail & dorsal fin track body pitch rigidly.
    sample = next(f for s in water.schools for f in s.fish)
    sample.prev_pitch = sample.pitch = 0.40
    sample.prev_yaw = sample.yaw = 0.0
    sample.prev_roll = sample.roll = 0.0
    sample.prev_x, sample.prev_y, sample.prev_z = sample.x, sample.y, sample.z
    parts: dict = defaultdict(list)
    draw_fish_models(parts, water, 10.0, STEP)
    body = next(inst for inst in parts["fish_body"] if abs(inst.position[0] - sample.x) < 0.05 and abs(inst.position[2] - sample.z) < 0.05)
    # Tail shifts downward in world Y when pitching nose-up (+0.40 rad) around rigid body frame.
    tail = min(parts["fish_tail"], key=lambda inst: (inst.position[0] - sample.x) ** 2 + (inst.position[2] - (sample.z - 0.5)) ** 2)
    assert tail.position[1] < body.position[1]
    assert abs(tail.pitch - body.pitch) < 1e-6


def test_bird_and_hawk_aerodynamic_turns_inward_bank_and_smooth_glide() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    habitat = Habitat.from_terrain(terrain)
    water = AquaticLife(terrain, 2026)
    coast = CoastalBirds(terrain, water, 2026)
    wetlands = WetlandFrogs(habitat, RainPools(habitat, terrain), 2026)
    hawks = IslandHawks(terrain, habitat, 2026)

    max_bird_dg = 0.0
    max_hawk_dg = 0.0
    max_bird_turn = 0.0
    max_hawk_turn = 0.0
    inward_checks = 0

    for tick in range(320):
        t = (tick + 1) * STEP
        prev_glide = {b.id: b.glide_blend for c in coast.colonies for b in c.birds}
        prev_hglide = {h.id: h.glide_blend for h in hawks.hawks}
        water.step(STEP, t, 0.78, 0.60, threats=coast.diving_positions())
        coast.step(STEP, t, 0.78, 0.0)
        hawks.step(STEP, t, 0.78, 0.0, [], wetlands, 0.0)
        for b in [bird for c in coast.colonies for bird in c.birds if bird.flight != Flight.ROOST]:
            if b.id in prev_glide:
                max_bird_dg = max(max_bird_dg, abs(b.glide_blend - prev_glide[b.id]))
            dyaw = _angle_diff(b.yaw, b.prev_yaw)
            if abs(dyaw) > 0.08:
                max_bird_turn = max(max_bird_turn, abs(dyaw))
                # Sustained turn should lean inward (-dyaw sign)
                if abs(b.bank) > 0.05 and dyaw * b.bank < 0:
                    inward_checks += 1
        for h in hawks.hawks:
            if h.id in prev_hglide:
                max_hawk_dg = max(max_hawk_dg, abs(h.glide_blend - prev_hglide[h.id]))
            if h.flight != RaptorFlight.PERCH:
                dyaw = _angle_diff(h.yaw, h.prev_yaw)
                max_hawk_turn = max(max_hawk_turn, abs(dyaw))

    assert max_bird_dg <= 0.25
    assert max_hawk_dg <= 0.25
    assert max_bird_turn <= 0.75
    assert max_hawk_turn <= 0.50
    assert inward_checks > 0

    # Interpolated midpoint elapsed=STEP*0.5 lies strictly between prev_position and position.
    flyer = next((b for c in coast.colonies for b in c.birds if b.flight != Flight.ROOST), None)
    assert flyer is not None
    ground_y = max(0.0, terrain.surface_height(11.0, 10.0)) + 5.0
    flyer.prev_position = (10.0, ground_y, 10.0)
    flyer.position = (12.0, ground_y + 0.4, 10.0)
    parts: dict = defaultdict(list)
    draw_coastal_birds(parts, coast, 40.0, STEP * 0.5)
    # Torso centered near x=11.0 (midpoint)
    assert any(
        10.6 < inst.position[0] < 11.4 and ground_y - 0.5 < inst.position[1] < ground_y + 0.9
        for inst in parts["body"]
    )


def test_hawk_interpolation_midpoint_and_glide_blend() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    habitat = Habitat.from_terrain(terrain)
    hawks = IslandHawks(terrain, habitat, 2026)
    h = hawks.hawks[0]
    h.prev_position = (4.0, 14.0, 6.0)
    h.position = (6.0, 14.4, 6.0)
    h.flight = RaptorFlight.SOAR
    h.glide_blend = 0.85
    parts: dict = defaultdict(list)
    from biome_sim.berries import BerryField

    berries = BerryField(habitat, 2026, frozenset(), populate=False)
    draw_berries_and_hawks(parts, berries, hawks, terrain, 20.0, STEP * 0.5)
    assert any(4.6 < inst.position[0] < 5.4 and 13.5 < inst.position[1] < 15.0 for inst in parts["body"])
