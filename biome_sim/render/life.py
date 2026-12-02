"""Population HUD and animal inspector."""

from __future__ import annotations

from collections import Counter

import pygame

from biome_sim.birds import Colony
from biome_sim.habitat import Cell
from biome_sim.life import THUMP_TICKS, CarrotStage, Death, LifeSimulation, Sex, Species
from biome_sim.pollination import Bloom
from biome_sim.render.story_ui import describe_intent
from biome_sim.scenario import Scenario
from biome_sim.weather import Season, daylight, season_at

CARROT_COLORS = {
    CarrotStage.GROWING: (168, 222, 99),
    CarrotStage.RIPE: (255, 170, 70),
    CarrotStage.ROTTEN: (173, 137, 103),
}
RABBIT_COLOR = (242, 230, 211)
FOX_COLOR = (250, 120, 64)
WOLF_COLOR = (176, 186, 198)
WATER_COLOR = (98, 224, 247)
BIRD_COLOR = (182, 224, 221)
POOL_COLOR = (82, 186, 206)


def _panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rows: list[tuple[str, tuple[int, int, int]]],
    *,
    right: bool = False,
) -> None:
    align_right = right and screen.get_width() >= 790
    available = max(25, screen.get_width() - 47)
    if align_right:
        available = min(available, 400)
    labels = []
    for text, color in rows:
        if font.size(text)[0] <= available:
            labels.append(font.render(text, True, color))
            continue
        line = ""
        for word in text.split():
            attempt = f"{line} {word}".strip()
            if line and font.size(attempt)[0] > available:
                labels.append(font.render(line, True, color))
                line = word
            else:
                line = attempt
        if line:
            labels.append(font.render(line, True, color))
    line_height = font.get_linesize() + 4
    width = max(label.get_width() for label in labels) + 22
    height = 19 + line_height * len(labels)
    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.rect(panel, (13, 21, 24, 227), panel.get_rect(), border_radius=7)
    for i, label in enumerate(labels):
        panel.blit(label, (11, 9 + i * line_height))
    align_right = right and screen.get_width() >= 790
    screen.blit(
        panel,
        (
            screen.get_width() - width - 12 if align_right else 12,
            12,
        ),
    )


def _draw_overview(
    screen: pygame.Surface,
    font: pygame.font.Font,
    sim: LifeSimulation,
    seed: int,
    speed: int,
    paused: bool,
    fps: float,
) -> None:
    ink = (224, 235, 230)
    muted = (177, 197, 193)
    time = f"{int(sim.time) // 60:02}:{sim.time % 60:04.1f}"
    clock = f"{time}   {'Paused' if paused else f'{speed}× speed'}   |   Seed {seed}"
    if fps > 0:
        clock += f"   |   {fps:.0f} FPS"
    population = Counter((a.species, a.sex) for a in sim.animals.values())
    stages = Counter(p.stage for p in sim.plants.values())
    dead = sum(sim.stats.deaths.values())
    hunts = sim.stats.deaths[Species.RABBIT, Death.PREDATION]
    light = daylight(sim.time)
    time_of_day = (
        "Night" if light < 0.18 else "Twilight" if light < 0.45 else "Daylight"
    )
    meadow = sim.pollination
    blooms = sum(flower.stage == Bloom.OPEN for flower in meadow.flowers.values())
    rows = [
        (f"{clock}  ·  {season_at(sim.time)}", ink),
        (
            f"{sim.weather.condition.title()}  ·  {time_of_day}  ·  Soil moisture {100 * sim.weather.moisture_delta:+.0f} points",
            WATER_COLOR,
        ),
        (
            f"Carrots  {stages[CarrotStage.RIPE]} ripe  /  {stages[CarrotStage.GROWING]} growing  /  {stages[CarrotStage.ROTTEN]} rotten",
            CARROT_COLORS[CarrotStage.RIPE],
        ),
        (
            f"Rabbits  {population[Species.RABBIT, Sex.FEMALE]} F  /  {population[Species.RABBIT, Sex.MALE]} M  ·  {sim.stats.births[Species.RABBIT]} born",
            RABBIT_COLOR,
        ),
        (
            f"Foxes      {population[Species.FOX, Sex.FEMALE]} F  /  {population[Species.FOX, Sex.MALE]} M  ·  {sim.stats.births[Species.FOX]} born",
            FOX_COLOR,
        ),
        (
            f"Wolves    {population[Species.WOLF, Sex.FEMALE]} F  /  {population[Species.WOLF, Sex.MALE]} M  ·  {sim.stats.births[Species.WOLF]} born",
            WOLF_COLOR,
        ),
        (
            f"Carrots eaten {sim.stats.carrots_eaten}  ·  Hunts {hunts}  ·  Scavenged {sim.carrion.scavenged}  ·  Drinks {sim.stats.drinks}  ·  Deaths {dead}",
            muted,
        ),
        (
            f"Burrow visits {sim.stats.burrow_visits}  ·  Litters {sim.stats.burrow_litters} burrow / {sim.stats.den_litters} den",
            muted,
        ),
        (
            f"Wildflowers {blooms} open  ·  Bees {len(meadow.workers)}  ·  Pollinations {meadow.transfers}",
            (225, 197, 235),
        ),
    ]
    if sim.stats.thumps:
        rows.append(
            (
                f"Rabbit alarm calls {sim.stats.thumps}  ·  Warnings heard {sim.stats.warnings_heard}",
                muted,
            )
        )
    if sim.pools.basins:
        rows.append(
            (
                f"Rain pools {len(sim.pools.active)} / {len(sim.pools.basins)} drinkable  ·  {sim.pools.drinks} drinks",
                POOL_COLOR,
            )
        )
    if sim.wetlands.sites:
        rows.append(
            (
                f"Wetlands  {sim.wetlands.living} frogs  ·  {sim.wetlands.tadpoles} tadpoles",
                (188, 225, 139),
            )
        )
    if sim.aquatic is not None:
        fish = sum(len(group.fish) for group in sim.aquatic.schools)
        rows.append(
            (
                f"Coastal fish {fish}  ·  Schools {len(sim.aquatic.schools)}  ·  Washed ashore {sim.carrion.fish_arrivals}",
                WATER_COLOR,
            )
        )
    if sim.coastal is not None:
        birds = sum(len(colony.birds) for colony in sim.coastal.colonies)
        rows.append(
            (
                f"Coastal birds {birds}  ·  Caught {sim.coastal.catches}  ·  Chicks {sim.coastal.hatches}",
                BIRD_COLOR,
            )
        )
    if sim.berries.bushes or (sim.hawks and sim.hawks.hawks):
        rows.append(
            (
                f"Berries {sim.berries.total_ripe} ripe  ·  Hawks {len(sim.hawks.hawks) if sim.hawks else 0} ({sim.hawks.catches if sim.hawks else 0} stoops)",
                (229, 134, 146),
            )
        )
    islands = len(set(sim.habitat.island_ids.values())) or 1
    if islands > 1 or sim.stats.island_crossings:
        rows.append(
            (
                f"Archipelago {islands} islands  ·  Crossings {sim.stats.island_crossings}",
                WATER_COLOR,
            )
        )
    alive, total = coexistence_count(sim)
    rows.append(
        (
            f"Ecosystem  {alive}/{total} species active",
            (138, 226, 158) if alive == total else (238, 198, 118),
        )
    )
    if sim.scenario != Scenario.NATURAL:
        rows.insert(1, (sim.scenario.label, (240, 205, 131)))
    _panel(screen, font, rows)


def coexistence_count(sim: LifeSimulation) -> tuple[int, int]:
    species = {a.species for a in sim.animals.values()}
    alive = sum(
        (
            Species.RABBIT in species,
            Species.FOX in species,
            Species.WOLF in species,
            bool(sim.hawks and sim.hawks.hawks),
            bool(sim.pollination.workers),
            sim.wetlands.living > 0,
            bool(sim.aquatic and any(s.fish for s in sim.aquatic.schools)),
            bool(sim.coastal and any(c.birds for c in sim.coastal.colonies)),
        )
    )
    return alive, 8


def draw_ambient_badge(
    screen: pygame.Surface,
    font: pygame.font.Font,
    sim: LifeSimulation,
    seed: int,
    speed: int,
    paused: bool,
) -> None:
    season = season_at(sim.time)
    dot_colors = {
        Season.SPRING: (144, 222, 148),
        Season.SUMMER: (242, 206, 108),
        Season.AUTUMN: (236, 148, 76),
        Season.WINTER: (176, 214, 244),
    }
    light = daylight(sim.time)
    time_of_day = "Night" if light < 0.18 else "Twilight" if light < 0.45 else "Daylight"
    alive, total = coexistence_count(sim)
    clock = f"{int(sim.time) // 60:02}:{sim.time % 60:04.1f}"
    rate = "Paused" if paused else f"{speed}×"
    summary = (
        f"{clock}  ·  {season.value}  ·  {time_of_day}  ·  "
        f"{sim.weather.condition.title()}  ·  {rate}  ·  "
        f"{alive}/{total} species  ·  Seed {seed}"
    )
    label = font.render(summary, True, (224, 235, 230))
    width = min(screen.get_width() - 24, label.get_width() + 36)
    height = label.get_height() + 14
    pill = pygame.Surface((max(40, width), height), pygame.SRCALPHA)
    pygame.draw.rect(pill, (13, 21, 24, 224), pill.get_rect(), border_radius=8)
    pygame.draw.rect(pill, (68, 96, 88, 220), pill.get_rect(), width=1, border_radius=8)
    pygame.draw.circle(pill, dot_colors[season], (14, height // 2), 4)
    pill.blit(label, (26, 7), area=pygame.Rect(0, 0, max(0, width - 32), label.get_height()))
    screen.blit(pill, (12, 12))


def draw_life_hud(
    screen: pygame.Surface,
    font: pygame.font.Font,
    sim: LifeSimulation,
    seed: int,
    speed: int,
    paused: bool,
    selected: int | None,
    following: bool,
    fps: float,
    tracked_colony: Colony | None = None,
    focused_pool: Cell | None = None,
    *,
    show_metrics: bool = True,
    show_details: bool = True,
) -> None:
    ink = (224, 235, 230)
    muted = (177, 197, 193)
    animal = sim.animals.get(selected) if selected is not None else None
    has_details = (
        animal is not None or tracked_colony is not None or focused_pool is not None
    )
    if show_metrics and (
        screen.get_width() >= 790 or not has_details or not show_details
    ):
        _draw_overview(screen, font, sim, seed, speed, paused, fps)
    elif not show_metrics and show_details:
        draw_ambient_badge(screen, font, sim, seed, speed, paused)
    if not show_details:
        return
    if animal is not None:
        traits = animal.traits
        title_name = animal.name or f"{animal.species.title()} #{animal.id}"
        clan_label = animal.clan_name or f"Clan #{animal.lineage_id}"
        stage_prefix = "Elder " if animal.age >= animal.lifespan * 0.68 else ""
        stage_label = f"{stage_prefix}{animal.sex.title()} {'Adult' if animal.adult else 'Juvenile'}"
        pos = sim.habitat.position(animal.cell)
        landmark = sim.landmarks.describe(pos[0], pos[1], sim.habitat.island_of(animal.cell))
        rows = [
            (
                f"{title_name} · {clan_label} ({animal.species.title()} #{animal.id})",
                RABBIT_COLOR if animal.species == Species.RABBIT else WOLF_COLOR if animal.species == Species.WOLF else FOX_COLOR,
            ),
            (
                f"Gen {animal.generation} · {animal.variant_name} · {stage_label}{' · Following' if following else ''}",
                ink,
            ),
            (
                f"Now {describe_intent(sim, animal)} {landmark}",
                (238, 224, 176),
            ),
            (
                f"Hunger {animal.hunger:.0%}  ·  Stamina {animal.stamina:.0%}  ·  Urge {animal.urge:.0%}",
                ink,
            ),
            (
                f"Age {animal.age:.0f}s / {animal.lifespan:.0f}s  ·  Speed {traits.speed:.2f}×  ·  Size {traits.size:.2f}×",
                ink,
            ),
            (
                f"Boldness {traits.boldness:.0%}  ·  Vision {traits.vision:.2f}×  ·  Coat {traits.coat:.0%}",
                muted,
            ),
            (
                f"Clan #{animal.lineage_id} · Isl {sim.habitat.island_of(animal.cell) + 1} · Esc {animal.biography.escapes} · Hunts {animal.biography.hunts} · Young {animal.biography.offspring} · Cross {animal.biography.crossings}",
                muted,
            ),
        ]
        if animal.species in (Species.FOX, Species.WOLF):
            rows.append(
                (
                    f"Thirst {animal.thirst:.0%}  ·  Weight {animal.weight:.2f}×{' (overweight)' if animal.overweight else ''}",
                    WATER_COLOR,
                )
            )
        if animal.bond_partner_id is not None:
            mate = sim.animals.get(animal.bond_partner_id)
            mate_label = (
                (mate.name or f"#{mate.id}")
                if mate is not None
                else f"#{animal.bond_partner_id} (deceased)"
            )
            rows.append((f"Bonded mate: {mate_label}", (230, 186, 220)))
        if animal.mother_id is not None:
            mother = sim.animals.get(animal.mother_id)
            mother_label = (
                (mother.name or f"#{mother.id}")
                if mother is not None
                else f"#{animal.mother_id} (deceased)"
            )
            rows.append((f"Mother: {mother_label}", muted))
        living_young = [
            a.name or f"#{a.id}"
            for a in sim.animals.values()
            if a.mother_id == animal.id
        ]
        if living_young:
            extra = len(living_young) - 3
            shown = ", ".join(living_young[:3]) + (f" (+{extra})" if extra > 0 else "")
            rows.append((f"Living offspring: {shown}", (166, 222, 182)))
        if (
            animal.species == Species.RABBIT
            and sim.ticks < animal.heard_thump + THUMP_TICKS
        ):
            rows.append(("Heard a nearby alarm", (235, 203, 139)))
        if animal.sheltered:
            rows.append(
                (f"Underground  ·  emerges in {animal.shelter_time:.0f}s", muted)
            )
        if animal.mate_traits is not None:
            rows.append(
                (f"Pregnant  ·  Litter due in {max(0, animal.gestation):.0f}s", ink)
            )
        actor_story = sim.story.for_actor(animal.id)[-2:]
        if actor_story:
            for ev in actor_story:
                rows.append((f"• {ev.summary}", (232, 214, 162)))
        elif animal.biography.milestones:
            for ms in animal.biography.milestones[-2:]:
                rows.append((f"• {ms}", (232, 214, 162)))
        _panel(screen, font, rows, right=True)

    elif tracked_colony is not None:
        bird = tracked_colony.birds[0] if tracked_colony.birds else None
        colony_size = len(tracked_colony.birds)
        rows = [
            (
                f"Coastal colony  ·  {colony_size} {'bird' if colony_size == 1 else 'birds'}",
                BIRD_COLOR,
            ),
        ]
        if bird is not None:
            rows.extend(
                [
                    (
                        f"Bird #{bird.id}  ·  {'Female' if bird.female else 'Male'}  ·  {bird.flight.capitalize()}",
                        ink,
                    ),
                    (
                        f"Age {bird.age:.0f}s  ·  Hunger {bird.hunger:.0%}"
                        + ("  ·  Carrying fish" if bird.carrying else ""),
                        muted,
                    ),
                ]
            )
        _panel(screen, font, rows, right=True)

    elif focused_pool is not None:
        basin = sim.pools.basins[focused_pool]
        site = sim.wetlands.sites[focused_pool]
        stage = (
            "Drinkable"
            if focused_pool in sim.pools.active
            else "Shallow"
            if basin.fill > 0.04
            else "Dry"
        )
        rows = [
            (f"Rain pool  ·  {stage}  ·  {basin.fill:.0%} full", POOL_COLOR),
            (f"Frogs {len(site.frogs)}  ·  Insect stock {int(site.insects)}", ink),
        ]
        if site.brood is not None:
            rows.append((f"Brood  ·  {site.brood.size} {site.brood.stage}", muted))
        _panel(screen, font, rows, right=True)
