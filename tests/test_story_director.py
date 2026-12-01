from __future__ import annotations

import pygame

from biome_sim.director import StoryDirector
from biome_sim.habitat import Cell, Ground, Habitat
from biome_sim.life import Action, LifeSimulation, Sex, Species
from biome_sim.render.life import draw_life_hud
from biome_sim.render.observer import draw_toolbar, toolbar_layout
from biome_sim.render.story_ui import describe_intent, draw_story_banner, draw_story_feed
from biome_sim.story import EventKind
from biome_sim.terrain.terrain import Terrain, TerrainParams


def _line_world(length: int = 12) -> tuple[Terrain, LifeSimulation]:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells: dict[Cell, Ground] = {}
    for x in range(length):
        neighbors = tuple(nx for nx in ((x - 1, 0), (x + 1, 0)) if 0 <= nx[0] < length)
        cells[(x, 0)] = Ground(3.5, 0.1, 0.55, neighbors)
    habitat = Habitat(2.2, 0.0, cells, frozenset(), island_ids={c: 0 for c in cells})
    return terrain, LifeSimulation(habitat, 2026, populate=False)


def test_director_toggle_and_cycle_cast() -> None:
    terrain, sim = _line_world()
    wolf = sim._add_animal(Species.WOLF, Sex.FEMALE, (2, 0), adult=True)
    wolf.biography.hunts = 4
    fox = sim._add_animal(Species.FOX, Sex.MALE, (5, 0), adult=True)
    fox.biography.hunts = 1

    director = StoryDirector()
    assert director.toggle(sim) is True
    assert director.protagonist_id == wolf.id

    goal = director.update(sim, terrain, 0.0, 0.5, 0.9)
    assert goal is not None
    assert goal.distance > 5.0
    assert 0.1 <= goal.pitch <= 1.0

    nxt = director.cycle_protagonist(sim)
    assert nxt is not None and nxt.id == fox.id
    assert director.protagonist_id == fox.id


def test_director_dwell_prevents_thrash_and_allows_drama_cut() -> None:
    terrain, sim = _line_world()
    wolf_a = sim._add_animal(Species.WOLF, Sex.MALE, (2, 0), adult=True)
    wolf_a.biography.hunts = 3
    wolf_b = sim._add_animal(Species.WOLF, Sex.FEMALE, (6, 0), adult=True)
    wolf_b.action = Action.HUNT

    director = StoryDirector(min_dwell=14.0)
    director.toggle(sim)
    assert director.protagonist_id == wolf_a.id

    # Emit dramatic event on wolf_b early in dwell: should NOT thrash cut immediately
    sim.ticks += 1
    sim._record_story(
        EventKind.PACK_HUNT,
        wolf_b,
        f"{wolf_b.name} led a dramatic pack hunt",
        drama=4,
    )
    goal_early = director.update(sim, terrain, 0.0, 2.0, 0.9)
    assert goal_early is not None
    assert director.protagonist_id == wolf_a.id

    # Advance past anti-thrash dwell threshold (min_dwell * 0.55 = 7.7s) and emit drama event
    goal_mid = director.update(sim, terrain, 0.0, 6.5, 0.9)
    assert goal_mid is not None
    sim.ticks += 1
    sim._record_story(
        EventKind.TERRITORY_CLASH,
        wolf_b,
        f"{wolf_b.name} drove a rival off territory",
        drama=4,
    )
    goal_cut = director.update(sim, terrain, 0.0, 0.5, 0.9)
    assert goal_cut is not None
    assert director.protagonist_id == wolf_b.id
    assert "drove a rival" in goal_cut.banner


def test_passing_hold_and_heir_handoff() -> None:
    terrain, sim = _line_world()
    mother = sim._add_animal(Species.WOLF, Sex.FEMALE, (3, 0), adult=True, lineage_id=50)
    mother.biography.hunts = 10
    daughter = sim._add_animal(Species.WOLF, Sex.FEMALE, (4, 0), adult=False, lineage_id=50)
    daughter.mother_id = mother.id
    unrelated = sim._add_animal(Species.FOX, Sex.MALE, (8, 0), adult=True, lineage_id=99)
    unrelated.biography.hunts = 5

    director = StoryDirector()
    director.toggle(sim)
    assert director.protagonist_id == mother.id
    director.update(sim, terrain, 0.0, 0.2, 0.9)

    # Mother passes away
    del sim.animals[mother.id]
    hold_goal = director.update(sim, terrain, 0.0, 1.0, 0.9)
    assert hold_goal is not None
    assert "Remembering" in hold_goal.banner
    assert director.protagonist_id == mother.id

    # Hold expires (>3s total) -> heir handoff selects daughter over higher-scoring unrelated fox
    director.update(sim, terrain, 0.0, 2.5, 0.9)
    handoff_goal = director.update(sim, terrain, 0.0, 0.1, 0.9)
    assert handoff_goal is not None
    assert director.protagonist_id == daughter.id
    assert "Heir handoff" in handoff_goal.banner

    # Verify clanmate fallback when an animal with no offspring dies
    clanmate = sim._add_animal(Species.WOLF, Sex.MALE, (5, 0), adult=True, lineage_id=50)
    del sim.animals[daughter.id]
    director.update(sim, terrain, 0.0, 1.0, 0.9)
    director.update(sim, terrain, 0.0, 2.5, 0.9)
    director.update(sim, terrain, 0.0, 0.1, 0.9)
    assert director.protagonist_id == clanmate.id


def test_story_hud_feed_and_banner_render_offscreen(monkeypatch) -> None:
    terrain, sim = _line_world()
    wolf = sim._add_animal(Species.WOLF, Sex.FEMALE, (2, 0), adult=True, lineage_id=20)
    mate = sim._add_animal(Species.WOLF, Sex.MALE, (3, 0), adult=True, lineage_id=21)
    wolf.bond_partner_id = mate.id
    pup = sim._add_animal(Species.WOLF, Sex.MALE, (2, 0), adult=False, lineage_id=20)
    pup.mother_id = wolf.id
    sim._record_story(EventKind.PACK_HUNT, wolf, f"{wolf.name} led a pack kill", drama=4)

    assert "alongside" in describe_intent(sim, wolf)

    director = StoryDirector()
    director.toggle(sim)

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        font = pygame.font.SysFont(None, 19)
        for size in ((1200, 800), (365, 520)):
            screen = pygame.Surface(size, pygame.SRCALPHA)
            controls = toolbar_layout(size)
            toolbar_top = controls[0][2].top
            draw_life_hud(screen, font, sim, 2026, 1, False, wolf.id, True, 60.0)
            feed_rect = draw_story_feed(screen, font, sim, toolbar_top, active_actor_id=wolf.id)
            if size[0] >= 365:
                assert feed_rect is not None
                assert feed_rect.bottom <= toolbar_top
            banner_rect = draw_story_banner(screen, font, director, sim)
            if size[0] >= 640:
                assert banner_rect is not None
            else:
                assert banner_rect is None
            draw_toolbar(screen, font, controls, {pygame.K_t, pygame.K_f}, paused=False)
    finally:
        pygame.quit()
