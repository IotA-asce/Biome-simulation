"""Seeded coastal fish with 3D Reynolds boids and predator flash-scatter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import cos, hypot, sin

from biome_sim.core.prng import Mulberry32
from biome_sim.terrain.terrain import Terrain

MAX_SCHOOL_SIZE = 20
Point = tuple[float, float, float]

PERCEPTION_RADIUS = 6.2
SEPARATION_RADIUS = 2.05
MIN_SPEED = 1.45
CRUISE_SPEED = 2.35
MAX_SPEED = 3.65
SCATTER_SPEED = 3.65
THREAT_RADIUS = 3.5
SURFACE_THREAT_CEILING = 0.35


def _norm3(x: float, y: float, z: float) -> Point:
    mag = hypot(x, y, z)
    if mag < 1e-6:
        return 1.0, 0.0, 0.0
    inv = 1.0 / mag
    return x * inv, y * inv, z * inv


@dataclass(slots=True)
class Fish:
    id: int
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    age: float
    lifespan: float
    hunger: float

    @property
    def speed(self) -> float:
        return hypot(self.vx, self.vy, self.vz)


@dataclass(slots=True)
class School:
    anchor: Point
    fish: list[Fish] = field(default_factory=list)
    algae: float = 0.74
    cooldown: float = 23.0

    def center(self) -> Point:
        if not self.fish:
            return self.anchor
        scale = 1 / len(self.fish)
        return (
            sum(f.x for f in self.fish) * scale,
            sum(f.y for f in self.fish) * scale,
            sum(f.z for f in self.fish) * scale,
        )


class AquaticLife:
    def __init__(self, terrain: Terrain, seed: int):
        self.terrain = terrain
        self.rng = Mulberry32(seed ^ 0x53484F4C)
        self.schools: list[School] = []
        self.births = 0
        self.deaths = 0
        self.meals = 0
        self.caught = 0
        self.scatters = 0
        self.losses: list[Fish] = []
        self._next_id = 1
        step = max(1, terrain.params.grid // 38)
        points = [
            terrain.vertex(r, c)
            for r in range(step, terrain.params.grid - step, step)
            for c in range(step, terrain.params.grid - step, step)
        ]
        candidates = [point for point in points if -19 <= point[1] <= -5]
        candidates.sort(key=lambda point: self.rng.random())
        min_spacing = min(28, terrain.params.size * 0.14)
        max_schools = 14 if terrain.params.size >= 300.0 else 7
        initial_fish = 11 if terrain.params.size >= 300.0 else 9
        for x, floor, z in candidates:
            if any(
                hypot(x - s.anchor[0], z - s.anchor[2]) < min_spacing
                for s in self.schools
            ):
                continue
            school = School((x, max(-4.0, floor * 0.44), z))
            self.schools.append(school)
            for _ in range(initial_fish):
                self._spawn(school, self._random(28, 72))
            if len(self.schools) >= max_schools:
                break

    def catch(self, school: School, target: Fish) -> bool:
        for index, fish in enumerate(school.fish):
            if fish.id == target.id:
                school.fish.pop(index)
                self.caught += 1
                self.deaths += 1
                return True
        return False

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _spawn(self, school: School, age: float = 0.0) -> None:
        x, y, z = school.anchor
        px, pz, floor = x, z, self.terrain.surface_height(x, z)
        height = max(floor + 0.55, min(-0.42, y))
        heading = self._random(0.0, 6.28318)
        best_clear = -1.0
        for _ in range(8):
            angle = self._random(0, 6.28318)
            dist = self._random(1.4, 4.6)
            cx, cz = x + cos(angle) * dist, z + sin(angle) * dist
            cfloor = self.terrain.surface_height(cx, cz)
            if cfloor >= -1.65:
                continue
            ch = max(cfloor + 0.55, min(-0.42, y + self._random(-0.85, 0.85)))
            clear = min(
                (hypot(cx - f.x, ch - f.y, cz - f.z) for f in school.fish),
                default=99.0,
            )
            if clear > best_clear:
                best_clear = clear
                px, pz, floor, height = cx, cz, cfloor, ch
                heading = angle + self._random(0.9, 1.8)
        vx, vz = cos(heading) * CRUISE_SPEED, sin(heading) * CRUISE_SPEED
        vy = self._random(-0.22, 0.22)
        school.fish.append(
            Fish(
                self._next_id,
                px,
                height,
                pz,
                vx,
                vy,
                vz,
                age,
                self._random(175, 305),
                self._random(0.16, 0.41),
            )
        )
        self._next_id += 1

    def step(
        self,
        dt: float,
        time: float,
        light: float,
        warmth: float,
        threats: Sequence[Point] = (),
    ) -> None:
        self.losses.clear()
        grid: dict[tuple[int, int], list[tuple[int, float, float, float, float, float, float]]] = {}
        cell_size = PERCEPTION_RADIUS
        for school in self.schools:
            for fish in school.fish:
                key = (int(fish.x // cell_size), int(fish.z // cell_size))
                grid.setdefault(key, []).append(
                    (fish.id, fish.x, fish.y, fish.z, fish.vx, fish.vy, fish.vz)
                )

        for index, school in enumerate(self.schools):
            school.algae = min(
                1.0, school.algae + dt * (0.011 + 0.012 * light + 0.002 * warmth)
            )
            school.cooldown = max(0.0, school.cooldown - dt)
            alive = []
            for fish in school.fish:
                fish.age += dt
                fish.hunger += dt * 0.0065
                if fish.age < fish.lifespan and fish.hunger < 1.0:
                    alive.append(fish)
                else:
                    self.losses.append(fish)
            self.deaths += len(school.fish) - len(alive)
            school.fish = alive
            if not alive:
                continue
            self._swim(school, index, time, dt, grid, threats)
            adults = sum(f.age >= 24 and f.hunger < 0.64 for f in school.fish)
            if (
                school.cooldown <= 0
                and adults >= 2
                and school.algae >= 0.37
                and len(alive) < MAX_SCHOOL_SIZE
            ):
                count = min(
                    MAX_SCHOOL_SIZE - len(alive), 2 if school.algae >= 0.56 else 1
                )
                for _ in range(count):
                    self._spawn(school)
                school.algae -= 0.085 * count
                school.cooldown = self._random(22, 36)
                self.births += count

    def _swim(
        self,
        school: School,
        index: int,
        time: float,
        dt: float,
        grid: dict[tuple[int, int], list[tuple[int, float, float, float, float, float, float]]],
        threats: Sequence[Point],
    ) -> None:
        group = school.fish
        ax, ay, az = school.anchor
        half = self.terrain.params.size / 2 - 0.5
        # Smooth reef current target sweeping a wide coastal loop
        orbit_angle = time * 0.22 + index * 1.65
        near_hunger = sum(f.hunger for f in group) / len(group)
        patrol_radius = 4.8 if near_hunger >= 0.42 else 9.6
        current_x = ax + patrol_radius * cos(orbit_angle)
        current_z = az + patrol_radius * sin(orbit_angle)
        current_y = max(-4.8, min(-0.9, ay + 0.85 * sin(orbit_angle * 0.8)))

        for fish in group:
            spd = max(0.25, hypot(fish.vx, fish.vy, fish.vz))
            fx_dir, fy_dir, fz_dir = fish.vx / spd, fish.vy / spd, fish.vz / spd

            sep_x = sep_y = sep_z = 0.0
            ali_x = ali_y = ali_z = 0.0
            coh_x = coh_y = coh_z = 0.0
            n_align = 0
            n_coh = 0
            min_nbr = PERCEPTION_RADIUS

            cx_cell = int(fish.x // PERCEPTION_RADIUS)
            cz_cell = int(fish.z // PERCEPTION_RADIUS)
            for gx in (cx_cell - 1, cx_cell, cx_cell + 1):
                for gz in (cz_cell - 1, cz_cell, cz_cell + 1):
                    bucket = grid.get((gx, gz))
                    if not bucket:
                        continue
                    for oid, ox, oy, oz, ovx, ovy, ovz in bucket:
                        if oid == fish.id:
                            continue
                        dx, dy, dz = ox - fish.x, oy - fish.y, oz - fish.z
                        dist = hypot(dx, dy, dz)
                        if dist < 1e-5 or dist > PERCEPTION_RADIUS:
                            continue
                        min_nbr = min(min_nbr, dist)
                        fwd_dot = (dx * fx_dir + dy * fy_dir + dz * fz_dir) / dist
                        if fwd_dot < -0.35 and dist > SEPARATION_RADIUS:
                            continue
                        if dist < SEPARATION_RADIUS:
                            repulse = ((SEPARATION_RADIUS - dist) / SEPARATION_RADIUS) / dist
                            close_boost = 3.2 if dist < 1.05 else 1.0
                            sep_x -= dx * repulse * 1.45 * close_boost
                            sep_y -= dy * repulse * 1.15 * close_boost
                            sep_z -= dz * repulse * 1.45 * close_boost
                        ali_x += ovx
                        ali_y += ovy
                        ali_z += ovz
                        coh_x += ox
                        coh_y += oy
                        coh_z += oz
                        n_align += 1
                        n_coh += 1

            steer_x = sep_x * 2.85
            steer_y = sep_y * 2.35
            steer_z = sep_z * 2.85

            if n_align > 0:
                inv = 1.0 / n_align
                steer_x += (ali_x * inv - fish.vx) * 1.38
                steer_y += (ali_y * inv - fish.vy) * 1.25
                steer_z += (ali_z * inv - fish.vz) * 1.38

            scattered = False
            escape_x = escape_y = escape_z = 0.0
            for tx, ty, tz in threats:
                if ty > SURFACE_THREAT_CEILING:
                    continue
                ex, ey, ez = fish.x - tx, fish.y - ty, fish.z - tz
                ed = hypot(ex, ey, ez)
                if 0.001 < ed < THREAT_RADIUS:
                    scattered = True
                    weight = ((THREAT_RADIUS - ed) / THREAT_RADIUS) * 4.0
                    nx, ny, nz = _norm3(ex, min(-0.18, ey - 0.35), ez)
                    escape_x += nx * weight
                    escape_y += ny * weight
                    escape_z += nz * weight

            if scattered:
                self.scatters += 1
                steer_x += escape_x
                steer_y += escape_y
                steer_z += escape_z
            else:
                if n_coh > 0:
                    inv = 1.0 / n_coh
                    steer_x += (coh_x * inv - fish.x) * 0.52
                    steer_y += (coh_y * inv - fish.y) * 0.42
                    steer_z += (coh_z * inv - fish.z) * 0.52

                # Soft home/algae grazing orbit + tangential swirl
                hx = (ax - fish.x) if fish.hunger >= 0.42 else (current_x - fish.x)
                hz = (az - fish.z) if fish.hunger >= 0.42 else (current_z - fish.z)
                h_dist = hypot(hx, hz)
                if h_dist > 11.5:
                    steer_x += (hx / h_dist) * 1.65
                    steer_z += (hz / h_dist) * 1.65
                elif h_dist > 0.1:
                    w_home = 0.44 if fish.hunger >= 0.42 else 0.28
                    steer_x += (hx / h_dist) * w_home
                    steer_z += (hz / h_dist) * w_home
                steer_y += (current_y - fish.y) * 0.55
                steer_y += 0.24 * sin(time * 1.15 + fish.id * 1.9)

            # Look-ahead boundary & reef avoidance before hitting shore or seabed
            look = 0.95
            lx = fish.x + fish.vx * look
            lz = fish.z + fish.vz * look
            ahead_floor = self.terrain.surface_height(lx, lz)
            if abs(lx) > half - 2.0 or abs(lz) > half - 2.0 or ahead_floor >= -1.75:
                rx, _, rz = _norm3(ax - fish.x, 0.0, az - fish.z)
                steer_x += rx * 4.2
                steer_z += rz * 4.2
            min_safe_y = max(ahead_floor, self.terrain.surface_height(fish.x, fish.z)) + 0.65
            if fish.y < min_safe_y:
                steer_y += (min_safe_y - fish.y) * 4.8
            elif fish.y > -0.60:
                steer_y -= (fish.y + 0.60) * 4.2

            max_accel = (9.5 if scattered or min_nbr < 1.0 else 4.9) * dt
            steer_mag = hypot(steer_x, steer_y, steer_z)
            if steer_mag > 1e-6:
                step_scale = min(1.0, max_accel / steer_mag) if steer_mag * dt > max_accel else dt
                # Smooth acceleration blend
                accel = min(max_accel, steer_mag * dt)
                fish.vx += (steer_x / steer_mag) * accel
                fish.vy += (steer_y / steer_mag) * accel
                fish.vz += (steer_z / steer_mag) * accel

            # Enforce dynamic swimming speed band [MIN_SPEED, MAX_SPEED/SCATTER_SPEED]
            top_speed = SCATTER_SPEED if scattered else MAX_SPEED
            new_spd = hypot(fish.vx, fish.vy, fish.vz)
            target_spd = (
                SCATTER_SPEED
                if scattered
                else max(MIN_SPEED, min(top_speed, new_spd + (CRUISE_SPEED - new_spd) * min(1.0, 2.2 * dt)))
            )
            if new_spd < 1e-5:
                vx_n, vy_n, vz_n = cos(fish.id * 1.7), 0.0, sin(fish.id * 1.7)
            else:
                inv = 1.0 / new_spd
                vx_n, vy_n, vz_n = fish.vx * inv, fish.vy * inv, fish.vz * inv
            fish.vx, fish.vy, fish.vz = vx_n * target_spd, vy_n * target_spd, vz_n * target_spd

            nx = max(-half, min(half, fish.x + dt * fish.vx))
            nz = max(-half, min(half, fish.z + dt * fish.vz))
            floor = self.terrain.surface_height(nx, nz)
            if floor >= -1.45:
                rx, _, rz = _norm3(ax - fish.x + sep_x * 1.8, 0.0, az - fish.z + sep_z * 1.8)
                nx_v, ny_v, nz_v = _norm3(rx * CRUISE_SPEED, fish.vy * 0.25, rz * CRUISE_SPEED)
                fish.vx, fish.vy, fish.vz = (
                    nx_v * CRUISE_SPEED,
                    ny_v * CRUISE_SPEED,
                    nz_v * CRUISE_SPEED,
                )
                floor = self.terrain.surface_height(fish.x, fish.z)
            else:
                fish.x, fish.z = nx, nz
            fish.y = max(floor + 0.43, min(-0.31, fish.y + dt * fish.vy))

            if (
                fish.hunger >= 0.38
                and school.algae >= 0.075
                and hypot(fish.x - ax, fish.z - az) < 6.4
            ):
                fish.hunger = max(0.0, fish.hunger - 0.34)
                school.algae -= 0.075
                self.meals += 1
