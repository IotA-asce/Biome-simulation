"""Procedural mesh geometry for the 3D view."""

from __future__ import annotations

from array import array
from math import cos, hypot, pi, sin, sqrt, tau
from typing import NamedTuple

from biome_sim.terrain.terrain import Terrain

Vec3 = tuple[float, float, float]


class Instance(NamedTuple):
    position: Vec3
    scale: Vec3
    color: Vec3
    yaw: float = 0.0
    pitch: float = 0.0
    key: int = 0
    roll: float = 0.0

    def packed(self) -> tuple[float, ...]:
        return (
            *self.position,
            *self.scale,
            *self.color,
            self.yaw,
            self.pitch,
            self.key,
            self.roll,
        )


def normalize(x: float, y: float, z: float) -> Vec3:
    length = sqrt(x * x + y * y + z * z)
    return x / length, y / length, z / length


def terrain_mesh(terrain: Terrain) -> tuple[array, array]:
    vertices = array("f")
    indices = array("I")
    grid = terrain.params.grid
    heights = terrain.heights
    step = terrain.params.size / (grid - 1)
    for i, point in enumerate(terrain.vertices_flat):
        row, col = divmod(i, grid)
        dx = heights[row][min(col + 1, grid - 1)] - heights[row][max(col - 1, 0)]
        dz = heights[min(row + 1, grid - 1)][col] - heights[max(row - 1, 0)][col]
        vertices.extend((*point, *normalize(-dx, 2 * step, -dz)))
    for triangle in terrain.tri_indices:
        indices.extend(triangle)
    return vertices, indices


def sphere(sides: int = 12, bands: int = 7) -> tuple[array, array]:
    vertices = array("f")
    indices = array("I")
    for row in range(bands + 1):
        latitude = pi * row / bands
        for col in range(sides):
            angle = tau * col / sides
            p = (sin(latitude) * cos(angle), cos(latitude), sin(latitude) * sin(angle))
            vertices.extend((*p, *p))
    for row in range(bands):
        for col in range(sides):
            a = row * sides + col
            b = row * sides + (col + 1) % sides
            indices.extend((a, a + sides, b, b, a + sides, b + sides))
    return vertices, indices


def cone(radius_top: float, sides: int) -> tuple[array, array]:
    vertices = array("f")
    indices = array("I")
    for i in range(sides):
        a, b = tau * i / sides, tau * (i + 1) / sides
        norm = normalize(cos((a + b) / 2), (1 - radius_top) * 0.5, sin((a + b) / 2))
        start = len(vertices) // 6
        for angle, y, radius in (
            (a, -1, 1),
            (b, -1, 1),
            (b, 1, radius_top),
            (a, 1, radius_top),
        ):
            vertices.extend((radius * cos(angle), y, radius * sin(angle), *norm))
        indices.extend((start, start + 1, start + 2, start, start + 2, start + 3))
        start = len(vertices) // 6
        for y, radius in ((-1, 1), (1, radius_top)):
            vertices.extend((0, y, 0, 0, y, 0))
            for angle in (a, b):
                vertices.extend((radius * cos(angle), y, radius * sin(angle), 0, y, 0))
        indices.extend((start, start + 1, start + 2, start + 3, start + 5, start + 4))
    return vertices, indices


def plane() -> tuple[array, array]:
    return array(
        "f",
        (
            (-1, 0, -1, 0, 1, 0)
            + (1, 0, -1, 0, 1, 0)
            + (1, 0, 1, 0, 1, 0)
            + (-1, 0, 1, 0, 1, 0)
        ),
    ), array("I", (0, 2, 1, 0, 3, 2))


def conifer_crown() -> tuple[array, array]:
    vertices, indices = array("f"), array("I")
    sides = 12
    for layer, (top, skirt, width) in enumerate(
        (
            (1.0, 0.38, 0.44),
            (0.76, -0.04, 0.64),
            (0.42, -0.46, 0.84),
            (0.08, -0.94, 1.0),
        )
    ):
        start = len(vertices) // 6
        vertices.extend((0, top, 0, 0, 1, 0))
        vertices.extend((0, skirt - 0.065, 0, 0, -1, 0))
        for side in range(sides):
            angle = tau * side / sides + layer * 0.55
            x, z = cos(angle), sin(angle)
            branch = (1.0 if side % 2 == 0 else 0.75) + 0.075 * sin(side * 2.4 + layer)
            radius = width * branch
            low = skirt + (0.065 if side % 2 else -0.085) + 0.04 * sin(side * 1.3)
            vertices.extend(
                (
                    x * radius * 0.57,
                    low + 0.23,
                    z * radius * 0.57,
                    *normalize(x, 0.68, z),
                )
            )
            vertices.extend((x * radius, low, z * radius, *normalize(x, 0.29, z)))
        for side in range(sides):
            inner = start + 2 + side * 2
            next_inner = start + 2 + ((side + 1) % sides) * 2
            indices.extend(
                (
                    start,
                    next_inner,
                    inner,
                    inner,
                    next_inner,
                    inner + 1,
                    inner + 1,
                    next_inner,
                    next_inner + 1,
                    start + 1,
                    inner + 1,
                    next_inner + 1,
                )
            )
    return vertices, indices


def grass_tuft() -> tuple[array, array]:
    vertices, indices = array("f"), array("I")
    for blade in range(5):
        angle = blade * 2.39996
        height = 0.61 + 0.10 * (blade % 4)
        x, z = cos(angle), sin(angle)
        base = len(vertices) // 6
        for radius, level, width in (
            (0.06, 0, 0.07),
            (0.20, 0.48, 0.051),
            (0.39, 0.80, 0.026),
        ):
            for sign in (-1, 1):
                vertices.extend(
                    (
                        radius * x - sign * width * z,
                        height * level,
                        radius * z + sign * width * x,
                        x * 0.8,
                        0.60,
                        z * 0.8,
                    )
                )
        vertices.extend((0.56 * x, height, 0.56 * z, x * 0.48, 0.88, z * 0.48))
        for start in (base, base + 2):
            indices.extend(
                (start, start + 1, start + 2, start + 2, start + 1, start + 3)
            )
        indices.extend((base + 4, base + 5, base + 6))
    return vertices, indices


def pool_disc(sides: int = 36) -> tuple[array, array]:
    vertices, indices = array("f", (0, 0, 0, 0, 1, 0)), array("I")
    for i in range(sides):
        angle = tau * i / sides
        radius = 0.97 + 0.03 * cos(angle * 3)
        vertices.extend((radius * cos(angle), 0, radius * sin(angle), 0, 1, 0))
        indices.extend((0, (i + 1) % sides + 1, i + 1))
    return vertices, indices


def wing_mesh(side: int) -> tuple[array, array]:
    shape = (
        (0, 0.035, 0.24),
        (0.56, 0.065, 0.19),
        (1.12, 0, -0.09),
        (0.75, -0.027, -0.29),
        (0, 0, -0.20),
    )
    vertices = array(
        "f", (axis for x, y, z in shape for axis in (side * x, y, z, 0, 1, 0))
    )
    return vertices, array("I", (0, 1, 3, 1, 2, 3, 0, 3, 4))


def river_mesh(terrain: Terrain) -> tuple[array, array]:
    vertices, indices = array("f"), array("I")
    thresh = max(1, terrain.params.river_threshold)
    sea_top = terrain.sea_level_y + 0.03
    for first, second, flow in terrain.river_edges:
        x, _, z = terrain.vertices_flat[first]
        nx, _, nz = terrain.vertices_flat[second]
        dx, dz = nx - x, nz - z
        span = hypot(dx, dz)
        if span < 1e-6:
            continue
        width = min(1.35, 0.34 + (flow / thresh) * 0.18)
        offset_x, offset_z = dz * width / span, -dx * width / span
        start = len(vertices) // 6
        for px, pz in (
            (x - offset_x, z - offset_z),
            (x + offset_x, z + offset_z),
            (nx + offset_x, nz + offset_z),
            (nx - offset_x, nz - offset_z),
        ):
            y = max(sea_top, terrain.surface_height(px, pz) + 0.08)
            vertices.extend((px, y, pz, 0, 1, 0))
        indices.extend((start, start + 1, start + 2, start, start + 2, start + 3))
    return vertices, indices
