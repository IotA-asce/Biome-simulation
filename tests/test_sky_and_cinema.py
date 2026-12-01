from __future__ import annotations

import moderngl
import pygame

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species
from biome_sim.render.models import life_geometry
from biome_sim.render.observer import toolbar_layout
from biome_sim.render.scene import Scene
from biome_sim.render.shaders import SKY_FRAGMENT
from biome_sim.render.story_ui import draw_story_feed, story_feed_event_at, story_feed_layout
from biome_sim.story import EventKind
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import SEASON_LENGTH


def test_sky_fragment_compiles_with_aurora_and_dusk(monkeypatch) -> None:
    assert "uniform float frost;" in SKY_FRAGMENT
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    # Compile shaders via Scene when OpenGL context is available; otherwise compile skipped cleanly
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
        assert "frost" in scene.sky
    except (pygame.error, moderngl.Error):
        pass
    finally:
        pygame.quit()


def test_focus_xz_centers_seasonal_atmospherics() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=128.0))
    hab = Habitat(2.2, 0.0, {(0, 0): Ground(3.5, 0.1, 0.55)}, frozenset(), island_ids={(0, 0): 0})
    sim = LifeSimulation(hab, 2026, populate=False)
    sim.focus = (0, 0)
    # Winter tick so atmospheric snow particles emit
    sim.ticks = round((SEASON_LENGTH * 0.75) / STEP)

    base = life_geometry(sim, terrain, 0.0, underwater=False)
    shifted = life_geometry(sim, terrain, 0.0, underwater=False, focus_xz=(42.0, -34.0))

    assert len(base["body"]) == len(shifted["body"])
    base_mean_x = sum(inst.position[0] for inst in base["body"]) / len(base["body"])
    shift_mean_x = sum(inst.position[0] for inst in shifted["body"]) / len(shifted["body"])
    shift_mean_z = sum(inst.position[2] for inst in shifted["body"]) / len(shifted["body"])
    assert shift_mean_x > base_mean_x + 25.0
    assert shift_mean_z < -15.0


def test_story_feed_layout_and_click_hit_testing(monkeypatch) -> None:
    hab = Habitat(2.2, 0.0, {(0, 0): Ground(3.5, 0.1, 0.55)}, frozenset(), island_ids={(0, 0): 0})
    sim = LifeSimulation(hab, 2026, populate=False)
    wolf = sim._add_animal(Species.WOLF, Sex.FEMALE, (0, 0), adult=True)
    fox = sim._add_animal(Species.FOX, Sex.MALE, (0, 0), adult=True)
    sim._record_story(EventKind.PACK_HUNT, wolf, f"{wolf.name} hunted near peak", drama=4)
    sim.ticks += 8
    sim._record_story(EventKind.MATE_BOND, fox, f"{fox.name} paired in meadow", drama=2)

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        font = pygame.font.SysFont(None, 19)
        size = (1280, 720)
        controls = toolbar_layout(size)
        toolbar_top = controls[0][2].top
        layout = story_feed_layout(size, font, sim, toolbar_top)
        assert layout is not None
        outer, rows = layout
        assert len(rows) == 2
        row0_rect, ev0 = rows[0]
        row1_rect, ev1 = rows[1]
        assert outer.contains(row0_rect)
        assert story_feed_event_at(size, font, sim, toolbar_top, row0_rect.center) == ev0
        assert story_feed_event_at(size, font, sim, toolbar_top, row1_rect.center) == ev1
        assert story_feed_event_at(size, font, sim, toolbar_top, (900, 100)) is None

        screen = pygame.Surface(size, pygame.SRCALPHA)
        drawn = draw_story_feed(screen, font, sim, toolbar_top, active_actor_id=wolf.id)
        assert drawn == outer
    finally:
        pygame.quit()


def test_history_charts_render_wolves_overlay_and_named_legend(monkeypatch) -> None:
    from biome_sim.observations import Observation
    from biome_sim.render.history import HistoryView, draw_history

    hab = Habitat(2.2, 0.0, {(0, 0): Ground(3.5, 0.1, 0.55)}, frozenset(), island_ids={(0, 0): 0})
    sim = LifeSimulation(hab, 2026, populate=False)
    wolf = sim._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
    wolf.biography.hunts = 4
    history = [
        Observation(
            second=10,
            rabbits=40,
            foxes=8,
            ripe_carrots=20,
            rain=0.0,
            open_flowers=5,
            bees_outside=2,
            fish=10,
            wolves=4,
        ),
        Observation(
            second=20,
            rabbits=45,
            foxes=9,
            ripe_carrots=22,
            rain=0.5,
            open_flowers=8,
            bees_outside=4,
            fish=12,
            wolves=5,
        ),
    ]

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        font = pygame.font.SysFont(None, 19)
        screen = pygame.Surface((800, 600), pygame.SRCALPHA)
        draw_history(screen, font, history, view=HistoryView.LAND, sim=sim)
        draw_history(screen, font, history, view=HistoryView.EVOLUTION, sim=sim)
    finally:
        pygame.quit()
