from biome_sim.habitat import Habitat
from biome_sim.life import STEP
from biome_sim.replay import advance_to, build_world, report
from biome_sim.render.models import life_geometry
from biome_sim.salmon import SalmonRun
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import SEASON_LENGTH


def test_salmon_run_activates_in_spring_and_retreats_in_peak_summer() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=65, size=140.0))
    habitat = Habitat.from_terrain(terrain)
    run = SalmonRun(terrain, habitat, 2026)
    assert run.segments, "Seed 2026 terrain+habitat should provide stream spawning segments"

    # Spring opening window (sin(0) == 0 -> |sin| < 0.60)
    for step_idx in range(40):
        run.step(0.25, step_idx * 0.25)
    assert run.runs_active
    assert len(run.fish) > 0
    assert run.spawns >= 1 or any(f.progress > 0 for f in run.fish)

    # Peak summer (SEASON_LENGTH * 0.25 -> |sin(pi/2)| == 1.0 >= 0.60)
    run.step(0.25, SEASON_LENGTH * 0.25)
    assert not run.runs_active
    assert not run.fish


def test_predator_catch_and_salmon_rendering() -> None:
    terrain, sim = build_world(2026)
    advance_to(sim, round(5.0 / STEP))
    assert sim.salmon.runs_active
    assert sim.salmon.fish

    # Moving to a salmon position allows try_catch_near to catch one
    target = sim.salmon.position_of(sim.salmon.fish[0])
    before = len(sim.salmon.fish)
    caught_before = sim.salmon.caught
    assert sim.salmon.try_catch_near(target[0], target[1], max_dist=3.0)
    assert len(sim.salmon.fish) == before - 1
    assert sim.salmon.caught == caught_before + 1

    # Life geometry includes salmon body + cone when active vs inactive
    active_parts = life_geometry(sim, terrain, 0.0, underwater=False)
    sim.ticks = round((SEASON_LENGTH * 0.25) / STEP)
    sim.salmon.step(STEP, sim.time)
    quiet_parts = life_geometry(sim, terrain, 0.0, underwater=False)
    assert len(active_parts["body"]) > len(quiet_parts["body"])
    summary = report(sim, 2026)
    assert summary["salmon"]["caught"] == caught_before + 1
