"""A clickable map of the seeded terrain and currently visible activity."""

from __future__ import annotations

import pygame

from biome_sim.life import LifeSimulation, Species
from biome_sim.render.life import (
    BIRD_COLOR,
    FOX_COLOR,
    POOL_COLOR,
    RABBIT_COLOR,
    WATER_COLOR,
)
from biome_sim.render.models import motion
from biome_sim.terrain.terrain import Terrain

MAP_SIZE = 188
MARGIN = 12
HIVE_COLOR = (240, 184, 86)
SHELTER_COLOR = (201, 165, 127)
MAP_LABEL = (210, 227, 220)


def map_region(window: tuple[int, int], bottom: int = 94) -> pygame.Rect:
    size = min(MAP_SIZE, window[0] - 3 * MARGIN, window[1] - bottom - 30)
    if size < 90:
        return pygame.Rect(0, 0, 0, 0)
    return pygame.Rect(
        window[0] - size - 2 * MARGIN, window[1] - size - bottom, size, size
    )


def map_position(
    region: pygame.Rect, size: float, x: float, z: float
) -> tuple[float, float]:
    return (
        region.left + (x / size + 0.5) * (region.width - 1),
        region.top + (z / size + 0.5) * (region.height - 1),
    )


def world_position(
    region: pygame.Rect, size: float, point: tuple[int, int]
) -> tuple[float, float]:
    return (
        size * ((point[0] - region.left) / (region.width - 1) - 0.5),
        size * ((point[1] - region.top) / (region.height - 1) - 0.5),
    )


class Overview:
    def __init__(self, terrain: Terrain):
        self.terrain = terrain
        self.base = pygame.Surface((MAP_SIZE, MAP_SIZE))
        grid = terrain.params.grid - 1
        for row in range(MAP_SIZE):
            heights = terrain.heights[round(row * grid / (MAP_SIZE - 1))]
            for col in range(MAP_SIZE):
                height = heights[round(col * grid / (MAP_SIZE - 1))]
                if height <= 0:
                    depth = max(0.0, 1.0 + height / 14.0)
                    color = (
                        20 + round(12 * depth),
                        50 + round(38 * depth),
                        70 + round(29 * depth),
                    )
                elif height < 1.6:
                    color = (170, 162, 112)
                else:
                    relief = min(1.0, height / 24)
                    color = (
                        49 + round(78 * relief),
                        96 + round(44 * relief),
                        63 + round(44 * relief),
                    )
                self.base.set_at((col, row), color)

    def draw(
        self,
        screen: pygame.Surface,
        font: pygame.font.Font,
        sim: LifeSimulation,
        center: tuple[float, float, float],
        selected: int | None,
        elapsed: float,
        *,
        bottom: int = 94,
    ) -> None:
        bounds = map_region(screen.get_size(), bottom)
        if not bounds.width:
            return
        card = bounds.inflate(2 * MARGIN, 0)
        card.top -= 27
        card.height += 59
        background = pygame.Surface(card.size, pygame.SRCALPHA)
        pygame.draw.rect(
            background, (13, 21, 24, 243), background.get_rect(), border_radius=7
        )
        screen.blit(background, card)
        screen.blit(
            font.render(
                "Map  ·  Click to travel" if bounds.width >= 130 else "Map",
                True,
                MAP_LABEL,
            ),
            (bounds.x, bounds.y - 20),
        )
        screen.blit(pygame.transform.smoothscale(self.base, bounds.size), bounds)
        size = self.terrain.params.size

        def dot(x: float, z: float, color: tuple[int, int, int], radius: int) -> None:
            point = map_position(bounds, size, x, z)
            pygame.draw.circle(screen, color, point, radius)

        for cell in sim.burrows | sim.dens:
            dot(*sim.habitat.position(cell), SHELTER_COLOR, 2)
        for cell in sim.habitat.springs:
            dot(*sim.habitat.position(cell), WATER_COLOR, 3)
        for cell in sim.pools.basins:
            color = POOL_COLOR if cell in sim.pools.active else (113, 108, 70)
            dot(*sim.habitat.position(cell), color, 3)
        for cell in sim.pollination.hives:
            dot(*sim.habitat.position(cell), HIVE_COLOR, 3)
        if sim.coastal is not None:
            for colony in sim.coastal.colonies:
                x, _, z = colony.nest
                dot(x, z, BIRD_COLOR, 3)
        for animal in sim.animals.values():
            if animal.sheltered:
                continue
            pose = motion(sim, animal, self.terrain, elapsed)
            dot(
                pose.x,
                pose.z,
                RABBIT_COLOR if animal.species == Species.RABBIT else (176, 186, 198) if animal.species == Species.WOLF else FOX_COLOR,
                3 if animal.species == Species.WOLF else 2,
            )
            if animal.id == selected:
                pygame.draw.circle(
                    screen,
                    (255, 231, 130),
                    map_position(bounds, size, pose.x, pose.z),
                    5,
                    width=1,
                )
        cx, cz = map_position(bounds, size, center[0], center[2])
        if bounds.collidepoint(cx, cz):
            pygame.draw.line(screen, (255, 255, 245), (cx - 6, cz), (cx + 6, cz), 2)
            pygame.draw.line(screen, (255, 255, 245), (cx, cz - 6), (cx, cz + 6), 2)
        legend = [("Rabbit", RABBIT_COLOR), ("Fox", FOX_COLOR), ("Hive", HIVE_COLOR)]
        if bounds.width >= 188 and sim.coastal and sim.coastal.colonies:
            legend.append(("Nest", BIRD_COLOR))
        if bounds.width >= 146 and sim.pools.basins:
            legend.append(("Pool", POOL_COLOR))
        columns = 3 if len(legend) > 4 else len(legend)
        for i, (text, color) in enumerate(legend):
            row, col = divmod(i, columns)
            left = bounds.x + round(bounds.width * col / columns)
            top = bounds.bottom + 5 + row * 15
            pygame.draw.circle(screen, color, (left + 2, top + 8), 2)
            screen.blit(font.render(text, True, MAP_LABEL), (left + 7, top))
