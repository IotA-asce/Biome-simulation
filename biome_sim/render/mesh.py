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
    for first, second, flow in terrain.river_edges:
        x, _, z = terrain.vertices_flat[first]
        nx, _, nz = terrain.vertices_flat[second]
        dx, dz = nx - x, nz - z
        width = min(0.48, 0.14 + flow / terrain.params.river_threshold * 0.058)
        offset_x, offset_z = dz * width / hypot(dx, dz), -dx * width / hypot(dx, dz)
        start = len(vertices) // 6
        for px, pz in (
            (x - offset_x, z - offset_z),
            (x + offset_x, z + offset_z),
            (nx + offset_x, nz + offset_z),
            (nx - offset_x, nz - offset_z),
        ):
            vertices.extend((px, terrain.surface_height(px, pz) + 0.04, pz, 0, 1, 0))
        indices.extend((start, start + 1, start + 2, start, start + 2, start + 3))
    return vertices, indices
