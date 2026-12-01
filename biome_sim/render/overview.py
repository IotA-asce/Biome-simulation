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
                elif height < 1.8:
                    color = (176, 164, 112)
                elif height < 12.0:
                    relief = (height - 1.8) / 10.2
                    color = (
                        44 + round(34 * relief),
                        94 + round(32 * relief),
                        54 + round(16 * relief),
                    )
                elif height < 21.0:
                    relief = (height - 12.0) / 9.0
                    color = (
                        78 + round(44 * relief),
                        116 + round(4 * relief),
                        68 + round(18 * relief),
                    )
                elif height < 27.5:
                    relief = (height - 21.0) / 6.5
                    color = (
                        116 + round(38 * relief),
                        112 + round(38 * relief),
                        102 + round(46 * relief),
                    )
                else:
                    color = (224, 232, 238)
                self.base.set_at((col, row), color)
        size = terrain.params.size
        for a, b, _ in terrain.river_edges:
            ax, _, az = terrain.vertices_flat[a]
            bx, _, bz = terrain.vertices_flat[b]
            p0 = (round((ax / size + 0.5) * (MAP_SIZE - 1)), round((az / size + 0.5) * (MAP_SIZE - 1)))
            p1 = (round((bx / size + 0.5) * (MAP_SIZE - 1)), round((bz / size + 0.5) * (MAP_SIZE - 1)))
            pygame.draw.line(self.base, (58, 152, 188), p0, p1, 1)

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

        overlay = pygame.Surface(bounds.size, pygame.SRCALPHA)
        seen_straits: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for a, dests in sim.habitat.strait_links.items():
            for b in dests:
                seen_straits.add((a, b) if a < b else (b, a))
        for a, b in seen_straits:
            p0 = map_position(bounds, size, *sim.habitat.position(a))
            p1 = map_position(bounds, size, *sim.habitat.position(b))
            for k in range(4):
                t0, t1 = k * 0.25, k * 0.25 + 0.14
                q0 = (
                    round(p0[0] + (p1[0] - p0[0]) * t0 - bounds.left),
                    round(p0[1] + (p1[1] - p0[1]) * t0 - bounds.top),
                )
                q1 = (
                    round(p0[0] + (p1[0] - p0[0]) * t1 - bounds.left),
                    round(p0[1] + (p1[1] - p0[1]) * t1 - bounds.top),
                )
                pygame.draw.line(overlay, (124, 212, 224, 200), q0, q1, 2)

        for animal in sim.animals.values():
            if animal.species == Species.WOLF and not animal.sheltered:
                ax, az = sim.habitat.position(animal.cell)
                px, py = map_position(bounds, size, ax, az)
                local = (round(px - bounds.left), round(py - bounds.top))
                pygame.draw.circle(overlay, (150, 174, 204, 48), local, 13)
                pygame.draw.circle(overlay, (176, 186, 198, 125), local, 13, 1)

        if selected is not None and selected in sim.animals and not sim.animals[selected].sheltered:
            main_animal = sim.animals[selected]
            main_pose = motion(sim, main_animal, self.terrain, elapsed)
            mx, my = map_position(bounds, size, main_pose.x, main_pose.z)
            rel_ids: list[int] = []
            seen_rel = {selected}
            for rid in (main_animal.bond_partner_id, main_animal.mother_id):
                if rid is not None and rid not in seen_rel:
                    seen_rel.add(rid)
                    rel_ids.append(rid)
            for other in sim.animals.values():
                if other.mother_id == selected and other.id not in seen_rel:
                    seen_rel.add(other.id)
                    rel_ids.append(other.id)
            for rid in rel_ids:
                rel = sim.animals.get(rid)
                if rel is None or rel.sheltered:
                    continue
                rpose = motion(sim, rel, self.terrain, elapsed)
                rx, ry = map_position(bounds, size, rpose.x, rpose.z)
                pygame.draw.line(
                    overlay,
                    (92, 214, 210, 195),
                    (round(mx - bounds.left), round(my - bounds.top)),
                    (round(rx - bounds.left), round(ry - bounds.top)),
                    2,
                )
                pygame.draw.circle(
                    overlay,
                    (92, 224, 218, 225),
                    (round(rx - bounds.left), round(ry - bounds.top)),
                    4,
                    1,
                )
        screen.blit(overlay, bounds.topleft)

        prev_clip = screen.get_clip()
        screen.set_clip(bounds)
        for lm in getattr(sim, "landmarks", None).landmarks if getattr(sim, "landmarks", None) else ():
            lx, ly = map_position(bounds, size, lm.x, lm.z)
            ix, iy = round(lx), round(ly)
            if lm.kind == "peak":
                pygame.draw.polygon(
                    screen,
                    (245, 232, 168),
                    ((ix, iy - 4), (ix - 3, iy + 2), (ix + 3, iy + 2)),
                    1,
                )
            elif lm.kind == "river":
                pygame.draw.polygon(
                    screen,
                    (102, 224, 242),
                    ((ix, iy - 3), (ix + 3, iy), (ix, iy + 3), (ix - 3, iy)),
                    1,
                )
            elif lm.kind == "meadow":
                pygame.draw.circle(screen, (176, 230, 138), (ix, iy), 3, 1)
            else:
                pygame.draw.polygon(
                    screen,
                    (228, 206, 146),
                    ((ix, iy - 3), (ix + 3, iy), (ix, iy + 3), (ix - 3, iy)),
                    1,
                )
        for cell in sim.burrows:
            px, py = map_position(bounds, size, *sim.habitat.position(cell))
            pygame.draw.circle(screen, (214, 178, 122), (round(px), round(py)), 4, 1)
        if sim.hawks is not None:
            for hawk in sim.hawks.hawks:
                px, py = map_position(bounds, size, hawk.position[0], hawk.position[2])
                pygame.draw.circle(screen, (235, 194, 86), (round(px), round(py)), 5, 1)
        for cell in sim.wildfire.burning:
            px, py = map_position(bounds, size, *sim.habitat.position(cell))
            pygame.draw.circle(screen, (255, 112, 42), (round(px), round(py)), 4)
            pygame.draw.circle(screen, (255, 214, 86), (round(px), round(py)), 2)
        screen.set_clip(prev_clip)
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
