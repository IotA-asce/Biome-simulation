from __future__ import annotations

import subprocess
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace

import pygame

from biome_sim.birds import Bird, Colony, Flight
from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, Action, LifeSimulation, Sex, Species
from biome_sim.render.overview import Overview
from biome_sim.replay import advance_to, build_world
from biome_sim.soundscape import Soundscape, pcm
from biome_sim.story import format_family_tree
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_family_tree_format_and_cli_flag() -> None:
    _, sim = build_world(2026)
    advance_to(sim, round(300.0 / STEP))

    tree = format_family_tree(sim, 2026)
    assert "Clan Family Tree" in tree
    assert "Gen " in tree
    assert "Summary:" in tree

    repo = Path(__file__).resolve().parent.parent
    out = subprocess.check_output(
        [sys.executable, "main.py", "--seed", "2026", "--at", "300", "--family"],
        cwd=repo,
        text=True,
    )
    assert "Clan Family Tree" in out
    assert "Summary:" in out


def test_overview_renders_landmarks_and_family_bond_links(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        terrain, sim = build_world(2026)
        assert sim.landmarks.landmarks
        animals = list(sim.animals.values())
        mother = next(a for a in animals if a.species == Species.WOLF and a.sex == Sex.FEMALE)
        mate = next(a for a in animals if a.species == Species.WOLF and a.sex == Sex.MALE)
        mother.bond_partner_id = mate.id
        pup = sim._add_animal(Species.WOLF, Sex.MALE, mother.cell, adult=False, lineage_id=mother.lineage_id)
        pup.mother_id = mother.id

        screen = pygame.Surface((1200, 800), pygame.SRCALPHA)
        font = pygame.font.SysFont(None, 19)
        Overview(terrain).draw(screen, font, sim, (0.0, 2.0, 0.0), mother.id, 0.0)
    finally:
        pygame.quit()


def test_river_audio_and_migration_day_call_cues(monkeypatch) -> None:
    samples = array("h")
    samples.frombytes(pcm("river", 22050, 2))
    assert len(samples) == 2 * round(3.0 * 22050)
    assert samples[::2] == samples[1::2]
    assert max(abs(value) for value in samples) < 16000

    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    audio = Soundscape()
    try:
        habitat = Habitat(
            2.2,
            0.0,
            {(0, 0): Ground(2.0, 0.1, 0.55), (1, 0): Ground(2.0, 0.1, 0.55)},
            frozenset({(1, 0)}),
        )
        sim = LifeSimulation(habitat, 2026, populate=False)
        # Ensure bright midday ticks so daylight > 0.62
        sim.ticks = round(140.0 / STEP)
        wolf = sim._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
        wolf.action = Action.CALL
        sim.coastal = SimpleNamespace(
            colonies=[
                Colony(
                    nest=(0.0, 2.0, 0.0),
                    birds=[
                        Bird(
                            id=1,
                            female=True,
                            position=(2.0, 4.0, 0.0),
                            velocity=(2.0, 0.0, 0.0),
                            age=40.0,
                            lifespan=200.0,
                            hunger=0.2,
                            flight=Flight.MIGRATE,
                        )
                    ],
                )
            ]
        )
        audio.update(sim, (2.2, 2.5, 0.0), None, following=False, paused=False, speed=1)
        assert audio.channels["river"].get_volume() > 0.05
        assert audio.channels["seabird"].get_busy()
        assert audio.channels["wolf"].get_busy()
    finally:
        pygame.mixer.quit()
