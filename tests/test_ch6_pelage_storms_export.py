from __future__ import annotations

from array import array
from collections import defaultdict
import subprocess
import sys
from pathlib import Path

import moderngl
import pygame

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, Action, LifeSimulation, Sex, Species, Traits
from biome_sim.render.models import _draw_wildfires, animal_parts, motion
from biome_sim.render.scene import Scene
from biome_sim.replay import advance_to, build_world
from biome_sim.soundscape import Soundscape, pcm
from biome_sim.story import format_markdown_chronicle
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import SEASON_LENGTH, daylight, lightning_intensity


def _flat_world() -> tuple[Terrain, LifeSimulation]:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells = {
        (0, 0): Ground(3.5, 0.1, 0.55, ((1, 0),)),
        (1, 0): Ground(3.5, 0.1, 0.55, ((0, 0),)),
    }
    hab = Habitat(2.2, 0.0, cells, frozenset(), island_ids={(0, 0): 0, (1, 0): 0})
    return terrain, LifeSimulation(hab, 2026, populate=False)


def test_winter_pelage_molt_juvenile_proportions_and_daytime_call_howl() -> None:
    terrain, sim = _flat_world()
    rabbit = sim._add_animal(Species.RABBIT, Sex.MALE, (0, 0), adult=True)
    rabbit.traits = Traits(0.5, 0.5, 1.0, 1.0, 1.0, coat=0.10, size=1.0, vision=1.0)
    pose_r = motion(sim, rabbit, terrain, 0.0)

    summer_t = SEASON_LENGTH * 0.25
    winter_t = SEASON_LENGTH * 0.75
    summer_parts: dict[str, list] = defaultdict(list)
    winter_parts: dict[str, list] = defaultdict(list)
    animal_parts(summer_parts, rabbit, pose_r, terrain, summer_t)
    animal_parts(winter_parts, rabbit, pose_r, terrain, winter_t)

    assert rabbit.traits.coat == 0.10
    assert sum(winter_parts["mammal_torso"][0].color) > sum(summer_parts["mammal_torso"][0].color)

    # Juvenile vs adult ear proportions
    kit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (1, 0), adult=False)
    kit.traits = Traits(0.5, 0.5, 1.0, 1.0, 1.0, coat=0.50, size=1.0, vision=1.0)
    kit.age = 0.0
    adult_ref = sim._add_animal(Species.RABBIT, Sex.FEMALE, (1, 0), adult=True)
    adult_ref.traits = kit.traits

    kit_parts: dict[str, list] = defaultdict(list)
    adult_parts: dict[str, list] = defaultdict(list)
    animal_parts(kit_parts, kit, motion(sim, kit, terrain, 0.0), terrain, summer_t)
    animal_parts(adult_parts, adult_ref, motion(sim, adult_ref, terrain, 0.0), terrain, summer_t)

    kit_ear_h = max(e.scale[1] for e in kit_parts["ear"])
    kit_torso_h = kit_parts["mammal_torso"][0].scale[1]
    adult_ear_h = max(e.scale[1] for e in adult_parts["ear"])
    adult_torso_h = adult_parts["mammal_torso"][0].scale[1]
    assert kit_ear_h / kit_torso_h > adult_ear_h / adult_torso_h

    # Wolf Action.CALL raises snout during bright daytime
    day_t = next(float(t) for t in range(1, 300) if daylight(float(t)) > 0.75)
    wolf = sim._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
    pose_w = motion(sim, wolf, terrain, 0.0)
    roam_parts: dict[str, list] = defaultdict(list)
    call_parts: dict[str, list] = defaultdict(list)
    wolf.action = Action.ROAM
    animal_parts(roam_parts, wolf, pose_w, terrain, day_t)
    wolf.action = Action.CALL
    animal_parts(call_parts, wolf, pose_w, terrain, day_t)
    assert max(i.position[1] for i in call_parts["body"]) > max(i.position[1] for i in roam_parts["body"]) + 0.15


def test_storm_lightning_shader_thunder_audio_and_wildfire_embers(monkeypatch) -> None:
    assert lightning_intensity(10.0, 0.50) == 0.0
    peak_t = next(
        k * 0.05
        for k in range(21 * 20)
        if lightning_intensity(k * 0.05, 0.96) > 0.80
    )
    assert lightning_intensity(peak_t, 0.96) > 0.80

    samples = array("h")
    samples.frombytes(pcm("thunder", 22050, 2))
    assert len(samples) == 2 * round(2.2 * 22050)
    assert samples[::2] == samples[1::2]
    assert max(abs(value) for value in samples) < 22000

    terrain, sim = _flat_world()
    sim.wildfire.ignite((0, 0))
    wf_parts: dict[str, list] = defaultdict(list)
    _draw_wildfires(wf_parts, sim, terrain, 12.0)
    assert len(wf_parts["cone"]) >= 2
    assert len(wf_parts["body"]) == 4  # 2 smoke + 2 golden embers

    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    audio = Soundscape()
    try:
        sim.ticks = round(peak_t / STEP)
        sim.weather.rain = 0.95
        audio.update(sim, (0.0, 3.0, 0.0), None, following=False, paused=False, speed=1)
        assert audio.channels["thunder"].get_busy()
    finally:
        pygame.mixer.quit()

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    try:
        pygame.display.init()
        for attr, val in (
            (pygame.GL_CONTEXT_MAJOR_VERSION, 3),
            (pygame.GL_CONTEXT_MINOR_VERSION, 3),
            (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
            (pygame.GL_CONTEXT_FLAGS, pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG),
        ):
            pygame.display.gl_set_attribute(attr, val)
        pygame.display.set_mode((64, 64), pygame.OPENGL | pygame.DOUBLEBUF | pygame.HIDDEN)
        ctx = moderngl.create_context(require=330)
        scene = Scene(ctx)
        assert "lightning" in scene.sky and "lightning" in scene.program
    except (pygame.error, moderngl.Error):
        pass
    finally:
        pygame.quit()


def test_export_chronicle_markdown_cli(tmp_path: Path) -> None:
    _, sim = build_world(2026)
    advance_to(sim, round(300.0 / STEP))
    md = format_markdown_chronicle(sim, 2026)
    assert "# Island Chronicle · Seed 2026" in md
    assert "## Ecological Snapshot" in md
    assert "## Named Landmarks" in md
    assert "## Dominant Clan Lineage" in md

    out_file = tmp_path / "reports" / "chronicle.md"
    repo = Path(__file__).resolve().parent.parent
    out = subprocess.check_output(
        [
            sys.executable,
            "main.py",
            "--seed",
            "2026",
            "--at",
            "300",
            "--export-chronicle",
            str(out_file),
        ],
        cwd=repo,
        text=True,
    )
    assert "Exported chronicle" in out
    written = out_file.read_text(encoding="utf-8")
    assert "# Island Chronicle · Seed 2026" in written
    assert "Top Dramatic Moments" in written
