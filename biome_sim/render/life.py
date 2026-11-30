"""Terrain markers and the live ecosystem inspector for the Pygame view."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from math import pi, sin

import pygame

from biome_sim.life import Animal, CarrotStage, Death, LifeSimulation, Sex, Species
from biome_sim.render.camera import CameraFrame
from biome_sim.terrain.terrain import Terrain

CARROT_COLORS = {
    CarrotStage.GROWING: (168, 222, 99),
    CarrotStage.RIPE: (255, 170, 70),
    CarrotStage.ROTTEN: (173, 137, 103),
}
RABBIT_COLOR = (242, 230, 211)
FOX_COLOR = (250, 120, 64)
WATER_COLOR = (98, 224, 247)


@dataclass(frozen=True, slots=True)
class Marker:
    x: int
    y: int
    depth: float
    size: int
    facing: int = 1
    stage: CarrotStage | None = None
    animal: Animal | None = None


def animal_position(
    sim: LifeSimulation, animal: Animal, terrain: Terrain, fraction: float = 0.0
) -> tuple[float, float, float]:
    x, z = sim.habitat.position(animal.cell)
    lift = 0.0
    if animal.next_cell is not None:
        nx, nz = sim.habitat.position(animal.next_cell)
        # The view interpolates between fixed ticks without changing the model.
        progress = min(
            1.0, animal.progress + fraction * animal.travel_speed / sim.habitat.step
        )
        x += (nx - x) * progress
        z += (nz - z) * progress
        if animal.species == Species.RABBIT:
            lift = 0.92 * sin(pi * progress)
    return x, terrain.sample_height(x, z) + 0.15 + lift, z


def project_life(
    sim: LifeSimulation,
    terrain: Terrain,
    frame: CameraFrame,
    fraction: float,
) -> dict[int, list[Marker]]:
    buckets: dict[int, list[Marker]] = defaultdict(list)
    cells = terrain.params.grid - 1
    world_size = terrain.params.size
    half = world_size / 2

    def marker_at(
        position: tuple[float, float, float],
        *,
        stage: CarrotStage | None = None,
        animal: Animal | None = None,
        facing: int = 1,
    ) -> None:
        projected = frame.project(position)
        if projected is None:
            return
        px, py, depth = projected
        if not -32 < px < frame.w + 32 or not -32 < py < frame.h + 32:
            return
        size = (
            max(4, min(26, round(frame.f * 1.45 / depth)))
            if animal
            else max(2, min(9, round(frame.f * 0.67 / depth)))
        )
        if animal is not None and not animal.adult:
            size = max(3, round(size * 0.70))
        if animal is not None and animal.overweight:
            size = round(size * 1.16)
        col = min(cells - 1, max(0, int((position[0] + half) / world_size * cells)))
        row = min(cells - 1, max(0, int((position[2] + half) / world_size * cells)))
        buckets[row * cells + col].append(
            Marker(round(px), round(py), depth, size, facing, stage, animal)
        )

    for cell in sim.habitat.springs:
        x, z = sim.habitat.position(cell)
        marker_at((x, terrain.sample_height(x, z) + 0.25, z))
    for cell, patch in sim.plants.items():
        if patch.stage != CarrotStage.SEED:
            x, z = sim.habitat.position(cell)
            marker_at((x, terrain.sample_height(x, z) + 0.25, z), stage=patch.stage)
    for animal in sim.animals.values():
        x, y, z = animal_position(sim, animal, terrain, fraction)
        start = animal.previous_cell if animal.next_cell is None else animal.cell
        end = animal.next_cell or animal.cell
        facing = 1
        if start is not None:
            heading = (end[0] - start[0]) * frame.right[0] + (
                end[1] - start[1]
            ) * frame.right[2]
            facing = 1 if heading >= 0 else -1
        marker_at((x, y, z), animal=animal, facing=facing)
    return buckets


def draw_cell_life(
    surface: pygame.Surface,
    markers: list[Marker],
    selected: int | None,
    fog: Callable[[tuple[int, int, int], float], tuple[int, int, int]],
    hit_regions: list[tuple[pygame.Rect, int]],
) -> None:
    for marker in sorted(markers, key=lambda marker: marker.depth, reverse=True):
        x, y, size = marker.x, marker.y, marker.size
        if marker.stage is not None:
            color = fog(CARROT_COLORS[marker.stage], marker.depth)
            if marker.stage == CarrotStage.RIPE:
                pygame.draw.polygon(
                    surface,
                    color,
                    [(x - size, y - size), (x + size, y - size), (x, y + 1)],
                )
                pygame.draw.line(
                    surface,
                    (145, 211, 113),
                    (x, y - size),
                    (x + size // 2, y - 2 * size),
                )
            elif marker.stage == CarrotStage.GROWING:
                pygame.draw.lines(
                    surface,
                    color,
                    False,
                    [(x - size, y - size), (x, y), (x + size, y - size)],
                )
            else:
                pygame.draw.line(surface, color, (x - size, y), (x + size, y - 1), 2)
            continue
        animal = marker.animal
        if animal is None:
            pygame.draw.ellipse(
                surface,
                fog(WATER_COLOR, marker.depth),
                (x - size - 2, y - 2, size * 2 + 4, 5),
            )
            continue

        direction = marker.facing
        body_y = y - size
        body = pygame.Rect(x - size, body_y - size // 2, size * 2, size + 1)
        head = (x + direction * (size - 1), body_y - size // 2)
        rabbit = animal.species == Species.RABBIT
        color = fog(RABBIT_COLOR if rabbit else FOX_COLOR, marker.depth)
        outline = (30, 28, 25)
        if rabbit:
            pygame.draw.circle(
                surface, color, (x - direction * size, body_y), max(2, size // 3)
            )
            for ear in (head[0] - size // 4, head[0] + size // 4):
                pygame.draw.line(
                    surface,
                    color,
                    (ear, head[1]),
                    (ear - direction, head[1] - size),
                    max(2, size // 4),
                )
        else:
            tail = [
                (x - direction * size // 2, body_y),
                (x - direction * size * 2, body_y - size // 2),
                (x - direction * size * 3 // 2, body_y + size // 2),
            ]
            pygame.draw.polygon(surface, color, tail)
            pygame.draw.circle(
                surface, fog(RABBIT_COLOR, marker.depth), tail[1], max(1, size // 5)
            )
            pygame.draw.polygon(
                surface,
                color,
                [
                    (head[0] - size // 2, head[1]),
                    (head[0] - size // 4, head[1] - size),
                    (head[0] + size // 3, head[1]),
                ],
            )
        pygame.draw.ellipse(surface, color, body)
        pygame.draw.ellipse(surface, outline, body, 1)
        pygame.draw.circle(surface, color, head, max(2, size // 2))
        pygame.draw.circle(
            surface, outline, (head[0] + direction * max(1, size // 4), head[1]), 1
        )
        hit = pygame.Rect(
            x - 2 * size - 3, y - 3 * size - 3, 4 * size + 6, 3 * size + 8
        )
        if animal.id == selected:
            pygame.draw.rect(surface, (255, 235, 138), hit, width=1, border_radius=4)
        hit_regions.append((hit, animal.id))


def _panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rows: list[tuple[str, tuple[int, int, int]]],
    *,
    right: bool = False,
) -> None:
    labels = [font.render(text, True, color) for text, color in rows]
    line_height = font.get_linesize() + 4
    width = max(label.get_width() for label in labels) + 22
    height = 19 + line_height * len(labels)
    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.rect(panel, (13, 21, 24, 227), panel.get_rect(), border_radius=7)
    for i, label in enumerate(labels):
        panel.blit(label, (11, 9 + i * line_height))
    align_right = right and screen.get_width() >= 680
    screen.blit(
        panel,
        (
            screen.get_width() - width - 12 if align_right else 12,
            12 if align_right or not right else 166,
        ),
    )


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
    _panel(
        screen,
        font,
        [
            (clock, ink),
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
                f"{sim.stats.carrots_eaten} carrots eaten  ·  {hunts} hunts  ·  {sim.stats.drinks} drinks  ·  {dead} deaths",
                muted,
            ),
        ],
    )
    animal = sim.animals.get(selected) if selected is not None else None
    if animal is not None:
        traits = animal.traits
        rows = [
            (
                f"{animal.species.title()} #{animal.id}  ·  {animal.sex.title()}  ·  {'Adult' if animal.adult else 'Juvenile'}",
                RABBIT_COLOR if animal.species == Species.RABBIT else FOX_COLOR,
            ),
            (
                f"{animal.action.capitalize()}{'  ·  Following' if following else ''}",
                ink,
            ),
            (
                f"Hunger {animal.hunger:.0%}  ·  Stamina {animal.stamina:.0%}  ·  Urge {animal.urge:.0%}",
                ink,
            ),
            (
                f"Age {animal.age:.0f}s / {animal.lifespan:.0f}s   ·   Speed {traits.speed:.2f}×",
                ink,
            ),
            (
                f"Boldness {traits.boldness:.0%}  ·  Sociability {traits.sociability:.0%}",
                muted,
            ),
            (
                f"Endurance {traits.stamina:.2f}×  ·  Metabolism {traits.metabolism:.2f}×",
                muted,
            ),
        ]
        if animal.species == Species.FOX:
            rows.append(
                (
                    f"Thirst {animal.thirst:.0%}  ·  Weight {animal.weight:.2f}×{' (overweight)' if animal.overweight else ''}",
                    WATER_COLOR,
                )
            )
        if animal.mate_traits is not None:
            rows.append(
                (f"Pregnant  ·  Litter due in {max(0, animal.gestation):.0f}s", ink)
            )
        _panel(screen, font, rows, right=True)

    controls = (
        "Space pause  ·  1/2/3 speed  ·  . step  ·  Click/Tab inspect  ·  F follow  ·  R new seed",
        "Drag/Arrows orbit  ·  Wheel zoom  ·  V vegetation  ·  U underwater  ·  G wireframe  ·  P render scale",
    )
    for i, label in enumerate(controls):
        text = font.render(label, True, ink)
        x, y = 12, screen.get_height() - (2 - i) * (font.get_linesize() + 4) - 8
        pygame.draw.rect(
            screen,
            (13, 21, 24),
            (x - 4, y - 2, text.get_width() + 8, text.get_height() + 4),
            border_radius=4,
        )
        screen.blit(text, (x, y))
