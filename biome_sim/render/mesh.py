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


def _loft_z(
    rings: tuple[tuple[float, float, float, float], ...], sides: int = 10
) -> tuple[array, array]:
    """Sweep elliptical cross-sections (z, y_offset, rx, ry) along +Z."""
    vertices = array("f")
    indices = array("I")
    ring_count = len(rings)
    pos_grid: list[list[Vec3]] = []
    for z, y_off, rx, ry in rings:
        ring_pts = []
        for col in range(sides):
            ang = tau * col / sides
            ring_pts.append((rx * cos(ang), y_off + ry * sin(ang), z))
        pos_grid.append(ring_pts)

    for r_idx, ring_pts in enumerate(pos_grid):
        z, _, rx, ry = rings[r_idx]
        r_prev = max(0, r_idx - 1)
        r_next = min(ring_count - 1, r_idx + 1)
        for col in range(sides):
            ang = tau * col / sides
            tc_x, tc_y = -rx * sin(ang), ry * cos(ang)
            p0 = pos_grid[r_prev][col]
            p1 = pos_grid[r_next][col]
            tz_x, tz_y, tz_z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            nx = tc_y * tz_z
            ny = -tc_x * tz_z
            nz = tc_x * tz_y - tc_y * tz_x
            mag = sqrt(nx * nx + ny * ny + nz * nz)
            if mag < 1e-6:
                nrm = (cos(ang), sin(ang), 0.0)
            else:
                nrm = (nx / mag, ny / mag, nz / mag)
            vertices.extend((*ring_pts[col], *nrm))

    for r_idx in range(ring_count - 1):
        row_a = r_idx * sides
        row_b = (r_idx + 1) * sides
        for col in range(sides):
            nxt = (col + 1) % sides
            indices.extend(
                (row_a + col, row_b + col, row_a + nxt, row_a + nxt, row_b + col, row_b + nxt)
            )

    tail_z, tail_y, _, _ = rings[0]
    tail_center = len(vertices) // 6
    vertices.extend((0.0, tail_y, tail_z, 0.0, 0.0, -1.0))
    for col in range(sides):
        x, y, z = pos_grid[0][col]
        vertices.extend((x, y, z, 0.0, 0.0, -1.0))
    for col in range(sides):
        indices.extend((tail_center, tail_center + 1 + ((col + 1) % sides), tail_center + 1 + col))

    nose_z, nose_y, _, _ = rings[-1]
    nose_center = len(vertices) // 6
    vertices.extend((0.0, nose_y, nose_z, 0.0, 0.0, 1.0))
    for col in range(sides):
        x, y, z = pos_grid[-1][col]
        vertices.extend((x, y, z, 0.0, 0.0, 1.0))
    for col in range(sides):
        indices.extend((nose_center, nose_center + 1 + col, nose_center + 1 + ((col + 1) % sides)))
    return vertices, indices


def _prism_tris(
    tris: tuple[tuple[Vec3, Vec3, Vec3], ...],
) -> tuple[array, array]:
    vertices = array("f")
    indices = array("I")
    for a, b, c in tris:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        mag = sqrt(nx * nx + ny * ny + nz * nz)
        nrm = (0.0, 1.0, 0.0) if mag < 1e-7 else (nx / mag, ny / mag, nz / mag)
        base = len(vertices) // 6
        for pt in (a, b, c):
            vertices.extend((*pt, *nrm))
        indices.extend((base, base + 1, base + 2))
    return vertices, indices


def fish_body() -> tuple[array, array]:
    return _loft_z(
        (
            (-1.00, 0.00, 0.16, 0.24),
            (-0.62, 0.02, 0.50, 0.64),
            (-0.10, 0.06, 0.90, 0.96),
            (0.38, 0.04, 1.00, 0.95),
            (0.76, -0.02, 0.66, 0.62),
            (1.00, -0.04, 0.18, 0.22),
        ),
        sides=10,
    )


def fish_tail() -> tuple[array, array]:
    r_l = (-0.16, 0.0, 0.04)
    r_r = (0.16, 0.0, 0.04)
    r_t = (0.0, 0.24, 0.02)
    r_b = (0.0, -0.24, 0.02)
    up_tip = (0.0, 0.96, -1.0)
    lo_tip = (0.0, -0.96, -1.0)
    n_l = (-0.06, 0.0, -0.46)
    n_r = (0.06, 0.0, -0.46)
    return _prism_tris(
        (
            (r_r, n_r, up_tip),
            (r_t, r_r, up_tip),
            (r_l, up_tip, n_l),
            (r_l, r_t, up_tip),
            (r_r, lo_tip, n_r),
            (r_r, r_b, lo_tip),
            (r_l, n_l, lo_tip),
            (r_b, r_l, lo_tip),
        )
    )


def fin_blade() -> tuple[array, array]:
    f_l = (-0.12, 0.0, 0.52)
    f_r = (0.12, 0.0, 0.52)
    b_l = (-0.08, 0.0, -0.68)
    b_r = (0.08, 0.0, -0.68)
    tip = (0.0, 1.0, -0.35)
    return _prism_tris(
        (
            (f_l, b_l, tip),
            (b_r, f_r, tip),
            (f_r, f_l, tip),
            (b_l, b_r, tip),
        )
    )


def bird_body() -> tuple[array, array]:
    return _loft_z(
        (
            (-1.00, 0.05, 0.22, 0.18),
            (-0.52, 0.02, 0.66, 0.56),
            (0.05, -0.02, 0.96, 0.88),
            (0.52, -0.04, 1.00, 0.96),
            (0.86, 0.04, 0.62, 0.60),
            (1.00, 0.08, 0.20, 0.20),
        ),
        sides=10,
    )


def wing_inner(side: int) -> tuple[array, array]:
    # Cambered tapered inner wing from shoulder x=0 to carpal wrist x=side*0.56
    t = (
        (0.0, 0.038, 0.22),
        (side * 0.56, 0.032, 0.19),
        (side * 0.56, 0.015, -0.17),
        (0.0, 0.010, -0.22),
    )
    b = (
        (0.0, -0.016, 0.21),
        (side * 0.56, -0.010, 0.18),
        (side * 0.56, -0.008, -0.16),
        (0.0, -0.014, -0.21),
    )
    a, c, d, e = t
    ua, uc, ud, ue = b
    tris = (
        (a, c, d),
        (a, d, e),
        (uc, ua, ud),
        (ud, ua, ue),
        (a, ua, uc),
        (a, uc, c),
        (d, ud, ue),
        (d, ue, e),
        (c, uc, ud),
        (c, ud, d),
    )
    return _prism_tris(tris if side > 0 else tuple((p2, p1, p0) for p0, p1, p2 in tris))


def wing_outer(side: int) -> tuple[array, array]:
    # Swept tapered primary airfoil hinged cleanly at carpal wrist (0,0,0) -> x=side*0.68
    t = (
        (0.0, 0.032, 0.19),
        (side * 0.34, 0.022, 0.09),
        (side * 0.68, 0.010, -0.15),
        (side * 0.42, 0.005, -0.29),
        (0.0, 0.015, -0.17),
    )
    b = (
        (0.0, -0.010, 0.18),
        (side * 0.34, -0.008, 0.08),
        (side * 0.68, -0.006, -0.15),
        (side * 0.42, -0.008, -0.28),
        (0.0, -0.008, -0.16),
    )
    a, c, tip, d, e = t
    ua, uc, utip, ud, ue = b
    tris = (
        (a, c, e),
        (c, d, e),
        (c, tip, d),
        (uc, ua, ue),
        (ud, uc, ue),
        (tip, uc, ud),
        (a, ua, uc),
        (a, uc, c),
        (c, uc, utip),
        (c, utip, tip),
        (tip, utip, ud),
        (tip, ud, d),
        (d, ud, ue),
        (d, ue, e),
    )
    return _prism_tris(tris if side > 0 else tuple((p2, p1, p0) for p0, p1, p2 in tris))


def tail_fan() -> tuple[array, array]:
    b_t = (0.0, 0.028, 0.06)
    b_b = (0.0, -0.024, 0.06)
    l_f = (-0.86, 0.006, -0.92)
    m_f = (0.0, 0.018, -1.00)
    r_f = (0.86, 0.006, -0.92)
    return _prism_tris(
        (
            (b_t, r_f, m_f),
            (b_t, m_f, l_f),
            (b_b, m_f, r_f),
            (b_b, l_f, m_f),
        )
    )


def beak_mesh() -> tuple[array, array]:
    top = (0.0, 0.46, 0.0)
    bot = (0.0, -0.44, 0.0)
    lft = (-0.48, 0.0, 0.0)
    rgt = (0.48, 0.0, 0.0)
    tip = (0.0, -0.14, 1.00)
    return _prism_tris(
        (
            (top, rgt, tip),
            (lft, top, tip),
            (rgt, bot, tip),
            (bot, lft, tip),
            (top, lft, bot),
            (top, bot, rgt),
        )
    )


def mammal_torso() -> tuple[array, array]:
    return _loft_z(
        (
            (-1.00, 0.04, 0.42, 0.46),
            (-0.56, 0.08, 0.90, 0.94),
            (0.00, 0.02, 0.78, 0.82),
            (0.56, -0.04, 0.98, 1.00),
            (0.92, 0.04, 0.66, 0.68),
            (1.04, 0.10, 0.24, 0.26),
        ),
        sides=12,
    )


def snout_wedge() -> tuple[array, array]:
    return _loft_z(
        (
            (-0.45, 0.02, 0.95, 0.90),
            (0.10, -0.02, 0.72, 0.68),
            (0.68, -0.06, 0.46, 0.42),
            (1.00, -0.08, 0.24, 0.22),
        ),
        sides=8,
    )


def ear_blade() -> tuple[array, array]:
    # Rounded, softly cupped ear extending from base y=0 to rounded apex y=1
    rings = (
        (0.00, 0.56, 0.44),
        (0.28, 0.72, 0.42),
        (0.62, 0.62, 0.32),
        (0.88, 0.36, 0.20),
        (1.00, 0.14, 0.12),
    )
    sides = 8
    vertices = array("f")
    indices = array("I")
    for idx, (y, rx, rz) in enumerate(rings):
        z_cup = -0.08 * sin(pi * (idx / (len(rings) - 1)))
        for col in range(sides):
            ang = tau * col / sides
            cx, cz = cos(ang), sin(ang)
            ny = 0.28 * (idx / (len(rings) - 1))
            inv = 1.0 / (cx * cx + cz * cz + ny * ny) ** 0.5
            vertices.extend((rx * cx, y, rz * cz + z_cup, cx * inv, ny * inv, cz * inv))
    for r_idx in range(len(rings) - 1):
        ra = r_idx * sides
        rb = (r_idx + 1) * sides
        for col in range(sides):
            nxt = (col + 1) % sides
            indices.extend((ra + col, ra + nxt, rb + col, ra + nxt, rb + nxt, rb + col))
    return vertices, indices


def brush_tail() -> tuple[array, array]:
    return _loft_z(
        (
            (-1.00, 0.10, 0.16, 0.16),
            (-0.62, 0.14, 0.64, 0.64),
            (-0.26, 0.08, 0.88, 0.86),
            (0.00, 0.00, 0.32, 0.34),
        ),
        sides=8,
    )


def limb_taper() -> tuple[array, array]:
    # Vertical Y-aligned muscular limb segment from hip/top (+1) to ankle/bottom (-1)
    rings = (
        (-1.00, 0.46),
        (-0.35, 0.60),
        (0.35, 0.84),
        (1.00, 0.96),
    )
    sides = 8
    vertices = array("f")
    indices = array("I")
    for y, r in rings:
        for col in range(sides):
            ang = tau * col / sides
            cx, cz = cos(ang), sin(ang)
            vertices.extend((r * cx, y, r * cz, cx, 0.0, cz))
    for r_idx in range(len(rings) - 1):
        ra = r_idx * sides
        rb = (r_idx + 1) * sides
        for col in range(sides):
            nxt = (col + 1) % sides
            indices.extend((ra + col, rb + col, ra + nxt, ra + nxt, rb + col, rb + nxt))
    return vertices, indices


def river_mesh(terrain: Terrain) -> tuple[array, array]:
    vertices, indices = array("f"), array("I")
    if not terrain.river_edges:
        return vertices, indices
    thresh = max(1, terrain.params.river_threshold)
    sea_y = terrain.sea_level_y
    sea_top = sea_y + 0.03

    # Accumulate continuous flow directions and widths per river vertex for seamless joins
    dir_acc: dict[int, list[float]] = {}
    max_flow: dict[int, float] = {}
    slope_acc: dict[int, list[float]] = {}
    for first, second, flow in terrain.river_edges:
        x0, y0, z0 = terrain.vertices_flat[first]
        x1, y1, z1 = terrain.vertices_flat[second]
        dx, dz = x1 - x0, z1 - z0
        span = hypot(dx, dz)
        if span < 1e-6:
            continue
        fx, fz = dx / span, dz / span
        slope = max(0.0, (y0 - y1) / span)
        for v in (first, second):
            acc = dir_acc.setdefault(v, [0.0, 0.0])
            acc[0] += fx * flow
            acc[1] += fz * flow
            if flow > max_flow.get(v, 0.0):
                max_flow[v] = flow
            sa = slope_acc.setdefault(v, [0.0, 0.0])
            sa[0] += slope
            sa[1] += 1.0

    def _vertex_data(v: int) -> tuple[tuple[float, float], tuple[float, float], float, tuple[float, float, float]]:
        vx, vy_grid, vz = terrain.vertices_flat[v]
        ax, az = dir_acc[v]
        mag = hypot(ax, az)
        fx, fz = (ax / mag, az / mag) if mag > 1e-6 else (1.0, 0.0)
        flow_v = max_flow[v]
        width_base = 0.36 + 0.42 * sqrt(max(0.0, flow_v / thresh))
        delta_flare = max(0.0, (4.0 - vy_grid) / 4.0) * min(1.0, flow_v / (thresh * 2.5))
        width = max(0.36, min(2.45, width_base + 1.05 * delta_flare))
        avg_slope = slope_acc[v][0] / max(1.0, slope_acc[v][1])
        hill_factor = max(0.0, min(1.0, (vy_grid - 2.2) / 3.5))
        eff_slope = avg_slope * hill_factor
        tilt = 0.22 + min(0.68, eff_slope * 1.9)
        inv = 1.0 / sqrt(1.0 + tilt * tilt)
        vn = (fx * tilt * inv, inv, fz * tilt * inv)
        return (vx, vz), (fz, -fx), width, vn

    def _bank_y(px: float, pz: float, raw_v_y: float) -> float:
        base_y = terrain.surface_height(px, pz) + 0.08
        if raw_v_y < 0.45:
            # Smoothly slope estuary mouths just beneath the ocean plane so no square cap juts out
            t_sea = max(0.0, min(1.0, (raw_v_y + 0.20) / 0.65))
            return (sea_y - 0.06) * (1.0 - t_sea) + max(sea_top, base_y) * t_sea
        return max(sea_top, base_y)

    for first, second, flow in terrain.river_edges:
        if first not in dir_acc or second not in dir_acc:
            continue
        p0, perp0, w0, vn0 = _vertex_data(first)
        p1, perp1, w1, vn1 = _vertex_data(second)
        y0_raw = terrain.vertices_flat[first][1]
        y1_raw = terrain.vertices_flat[second][1]

        start = len(vertices) // 6
        corners = (
            (p0[0] - perp0[0] * w0, p0[1] - perp0[1] * w0, y0_raw, vn0),
            (p0[0] + perp0[0] * w0, p0[1] + perp0[1] * w0, y0_raw, vn0),
            (p1[0] + perp1[0] * w1, p1[1] + perp1[1] * w1, y1_raw, vn1),
            (p1[0] - perp1[0] * w1, p1[1] - perp1[1] * w1, y1_raw, vn1),
        )
        for px, pz, y_raw, vn in corners:
            vertices.extend((px, _bank_y(px, pz, y_raw), pz, *vn))
        indices.extend((start, start + 1, start + 2, start, start + 2, start + 3))

        avg_y = 0.5 * (y0_raw + y1_raw)
        span = hypot(p1[0] - p0[0], p1[1] - p0[1])
        if avg_y < 6.0 and flow >= thresh * 1.8 and span > 0.25:
            pref = 1.0 if ((first * 31 + second * 17) & 1) == 0 else -1.0
            for side in (pref, -pref):
                bx0 = p0[0] + perp0[0] * side * (w0 * 0.78)
                bz0 = p0[1] + perp0[1] * side * (w0 * 0.78)
                bx1 = p1[0] + perp1[0] * side * (w1 * 0.78)
                bz1 = p1[1] + perp1[1] * side * (w1 * 0.78)
                h0 = terrain.surface_height(bx0, bz0)
                h1 = terrain.surface_height(bx1, bz1)
                if (
                    sea_top - 0.15 <= h0 <= avg_y + 1.05
                    and sea_top - 0.15 <= h1 <= avg_y + 1.05
                ):
                    bw0, bw1 = w0 * 0.36, w1 * 0.36
                    b_start = len(vertices) // 6
                    for px, pz, y_raw, vn in (
                        (bx0 - perp0[0] * bw0, bz0 - perp0[1] * bw0, y0_raw, vn0),
                        (bx0 + perp0[0] * bw0, bz0 + perp0[1] * bw0, y0_raw, vn0),
                        (bx1 + perp1[0] * bw1, bz1 + perp1[1] * bw1, y1_raw, vn1),
                        (bx1 - perp1[0] * bw1, bz1 - perp1[1] * bw1, y1_raw, vn1),
                    ):
                        vertices.extend((px, _bank_y(px, pz, y_raw), pz, *vn))
                    indices.extend(
                        (b_start, b_start + 1, b_start + 2, b_start, b_start + 2, b_start + 3)
                    )
                    break
    return vertices, indices
