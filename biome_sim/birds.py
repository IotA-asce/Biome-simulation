"""Coastal birds with 3D flocking boids, banking flight, and social foraging."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import atan2, cos, hypot, pi, sin, tau

from biome_sim.aquatic import AquaticLife, Fish, Point, School
from biome_sim.core.prng import Mulberry32
from biome_sim.terrain.terrain import Terrain
from biome_sim.weather import SEASON_LENGTH

FLOCK_SEP_RADIUS = 3.0
FLOCK_ALIGN_RADIUS = 11.5
FLOCK_COH_RADIUS = 16.0
RECRUIT_RADIUS = 20.0
MAX_COLONY_BIRDS = 9


def _angle_diff(target: float, current: float) -> float:
    return (target - current + pi) % tau - pi


class Flight(StrEnum):
    ROOST = "roosting"
    PATROL = "patrolling"
    MIGRATE = "migrating"
    HUNT = "searching for fish"
    DIVE = "diving"
    RETURN = "returning to nest"


@dataclass(slots=True)
class Bird:
    id: int
    female: bool
    position: Point
    velocity: Point
    age: float
    lifespan: float
    hunger: float
    flight: Flight = Flight.ROOST
    prey: int | None = None
    carrying: bool = False
    pause: float = 0.0
    bank: float = 0.0
    gliding: bool = False
    prev_position: Point = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    prev_yaw: float = 0.0
    pitch: float = 0.0
    prev_pitch: float = 0.0
    prev_bank: float = 0.0
    glide_blend: float = 0.0
    wing_phase: float = 0.0


@dataclass(slots=True)
class Colony:
    nest: Point
    birds: list[Bird] = field(default_factory=list)
    provisions: float = 0.24
    nest_cooldown: float = 34.0


class CoastalBirds:
    def __init__(self, terrain: Terrain, aquatic: AquaticLife, seed: int):
        self.terrain = terrain
        self.aquatic = aquatic
        self.rng = Mulberry32(seed ^ 0x42495244)
        self.colonies: list[Colony] = []
        self.catches = 0
        self.deliveries = 0
        self.hatches = 0
        self.deaths = 0
        self.recruits = 0
        self.dispersals = 0
        self.migrations = 0
        self.splashes: list[tuple[float, float, float]] = []
        self._next_id = 1
        stride = max(1, terrain.params.grid // 53)
        sites: list[Point] = []
        for row in range(stride, terrain.params.grid - stride, stride):
            for col in range(stride, terrain.params.grid - stride, stride):
                x, y, z = terrain.vertex(row, col)
                if not 0.9 <= y <= 13.0 or terrain.sample_slope(x, z) > 0.44:
                    continue
                if not any(
                    terrain.sample_height(x + dx, z + dz) < -0.6
                    for dx, dz in ((8, 0), (-8, 0), (0, 8), (0, -8))
                ):
                    continue
                if not any(
                    hypot(x - group.anchor[0], z - group.anchor[2]) < 95
                    for group in aquatic.schools
                ):
                    continue
                sites.append((x, y, z))
        sites.sort(key=lambda site: self.rng.random())
        max_colonies = 6 if terrain.params.size >= 300.0 else 3
        for nest in sites:
            if any(
                hypot(nest[0] - other.nest[0], nest[2] - other.nest[2]) < 26
                for other in self.colonies
            ):
                continue
            colony = Colony(nest)
            self.colonies.append(colony)
            for female in (True, False, True, False):
                self._hatch(colony, female, self._random(42, 126))
            if len(self.colonies) >= max_colonies:
                break

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _perch(self, colony: Colony, bird_id: int) -> Point:
        x, y, z = colony.nest
        angle = bird_id * 2.39996
        x += 0.76 * cos(angle)
        z += 0.76 * sin(angle)
        return x, max(y, self.terrain.surface_height(x, z)) + 0.44, z

    def _hatch(self, colony: Colony, female: bool, age: float = 0.0) -> None:
        perch = self._perch(colony, self._next_id)
        init_yaw = (self._next_id * 2.4) % tau
        colony.birds.append(
            Bird(
                self._next_id,
                female,
                perch,
                (0.0, 0.0, 0.0),
                age,
                self._random(295, 455),
                self._random(0.16, 0.31),
                pause=self._random(0.5, 2.4),
                prev_position=perch,
                yaw=init_yaw,
                prev_yaw=init_yaw,
                wing_phase=(self._next_id * 1.91) % tau,
            )
        )
        self._next_id += 1

    def diving_positions(self) -> tuple[Point, ...]:
        return tuple(
            bird.position
            for colony in self.colonies
            for bird in colony.birds
            if bird.flight == Flight.DIVE
        )

    def step(self, dt: float, time: float, light: float, rain: float) -> None:
        self.splashes = [
            (sx, sz, st) for sx, sz, st in self.splashes if 0.0 <= time - st <= 2.0
        ]
        flock_grid: dict[
            tuple[int, int],
            list[tuple[int, float, float, float, float, float, float, Flight]],
        ] = {}
        cell_size = FLOCK_COH_RADIUS
        for colony in self.colonies:
            for bird in colony.birds:
                if bird.flight != Flight.ROOST and bird.age >= 16:
                    bx, by, bz = bird.position
                    entry = (
                        bird.id,
                        bx,
                        by,
                        bz,
                        bird.velocity[0],
                        bird.velocity[1],
                        bird.velocity[2],
                        bird.flight,
                    )
                    flock_grid.setdefault(
                        (int(bx // cell_size), int(bz // cell_size)), []
                    ).append(entry)
        for colony in self.colonies:
            colony.nest_cooldown = max(0.0, colony.nest_cooldown - dt)
            for bird in colony.birds:
                bird.age += dt
                bird.hunger += dt * (0.0028 if bird.age < 16 else 0.0036)
            alive = [
                bird
                for bird in colony.birds
                if bird.age < bird.lifespan and bird.hunger < 1
            ]
            self.deaths += len(colony.birds) - len(alive)
            colony.birds = alive
            for bird in alive:
                self._act(bird, colony, dt, time, light, rain, flock_grid)
            sexes = {
                bird.female for bird in alive if bird.age >= 30 and bird.hunger < 0.70
            }
            if (
                len(sexes) == 2
                and len(alive) < MAX_COLONY_BIRDS
                and colony.provisions >= 0.48
                and colony.nest_cooldown <= 0
            ):
                females = sum(1 for b in alive if b.female)
                males = len(alive) - females
                female_prob = max(
                    0.25, min(0.75, 0.50 + 0.25 * (males - females) / max(1, len(alive)))
                )
                self._hatch(colony, self.rng.random() < female_prob)
                colony.provisions -= 0.48
                colony.nest_cooldown = self._random(28, 46)
                self.hatches += 1
        self._disperse_colonies()

    def _disperse_colonies(self) -> None:
        if len(self.colonies) < 2:
            return
        # 1. Rescue single-sex stranded colonies by pairing with an opposite-sex colony
        for colony in self.colonies:
            adults = [b for b in colony.birds if b.age >= 24]
            sexes = {b.female for b in adults}
            if len(sexes) != 1 or any(b.age < 24 for b in colony.birds):
                continue
            only_sex = next(iter(sexes))
            for target in self.colonies:
                if target is colony or len(target.birds) >= MAX_COLONY_BIRDS:
                    continue
                target_sexes = {b.female for b in target.birds if b.age >= 24}
                if (not only_sex) in target_sexes and only_sex not in target_sexes:
                    migrant = next((b for b in adults if not b.carrying), adults[0])
                    colony.birds.remove(migrant)
                    migrant.flight = Flight.PATROL
                    target.birds.append(migrant)
                    self.dispersals += 1
                    break
        # 2. Pioneer an empty cliff nest from a thriving colony
        empty = [c for c in self.colonies if not c.birds]
        if not empty:
            return
        for colony in self.colonies:
            females = [b for b in colony.birds if b.age >= 24 and b.female and not b.carrying]
            males = [b for b in colony.birds if b.age >= 24 and not b.female and not b.carrying]
            if len(colony.birds) >= MAX_COLONY_BIRDS - 2 and len(females) >= 2 and len(males) >= 2:
                dest = empty.pop(0)
                for migrant in (females[0], males[0]):
                    colony.birds.remove(migrant)
                    migrant.flight = Flight.PATROL
                    dest.birds.append(migrant)
                    self.dispersals += 1
                if not empty:
                    break

    def _prey(self, bird: Bird) -> tuple[School, Fish] | None:
        x, _, z = bird.position
        candidates = [
            (school, fish)
            for school in self.aquatic.schools
            if len(school.fish) >= 4
            for fish in school.fish
            if fish.y >= -6.1
        ]
        retained = next(
            ((group, fish) for group, fish in candidates if fish.id == bird.prey), None
        )
        if retained is not None:
            return retained
        return min(
            candidates,
            key=lambda item: (item[1].x - x) ** 2 + (item[1].z - z) ** 2,
            default=None,
        )

    def _flock_bias(
        self,
        bird: Bird,
        flock_grid: dict[
            tuple[int, int],
            list[tuple[int, float, float, float, float, float, float, Flight]],
        ],
        *,
        recruit: bool,
    ) -> tuple[float, float, float, Point | None]:
        bx, by, bz = bird.position
        sep_x = sep_y = sep_z = 0.0
        ali_x = ali_y = ali_z = 0.0
        coh_x = coh_y = coh_z = 0.0
        n_align = 0
        n_coh = 0
        best_dive: Point | None = None
        best_dive_d2 = RECRUIT_RADIUS * RECRUIT_RADIUS

        cx, cz = int(bx // FLOCK_COH_RADIUS), int(bz // FLOCK_COH_RADIUS)
        reach = 2 if recruit else 1
        for gx in range(cx - reach, cx + reach + 1):
            for gz in range(cz - reach, cz + reach + 1):
                for oid, ox, oy, oz, ovx, ovy, ovz, oflight in flock_grid.get((gx, gz), ()):
                    if oid == bird.id:
                        continue
                    dx, dy, dz = ox - bx, oy - by, oz - bz
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 < 1e-6:
                        continue
                    dist = hypot(dx, dy, dz)
                    if dist < FLOCK_SEP_RADIUS:
                        rep = ((FLOCK_SEP_RADIUS - dist) / FLOCK_SEP_RADIUS) / dist
                        gain = 14.0 if dist < 1.8 else 4.2
                        sep_x -= dx * rep * gain
                        sep_y -= dy * rep * (5.0 if dist < 1.8 else 2.0)
                        sep_z -= dz * rep * gain
                    if dist < FLOCK_ALIGN_RADIUS and oflight in (Flight.PATROL, Flight.HUNT, Flight.MIGRATE):
                        ali_x += ovx
                        ali_y += ovy
                        ali_z += ovz
                        n_align += 1
                    if dist < FLOCK_COH_RADIUS and oflight in (Flight.PATROL, Flight.HUNT, Flight.MIGRATE):
                        coh_x += ox
                        coh_y += oy
                        coh_z += oz
                        n_coh += 1
                    if recruit and oflight == Flight.DIVE and d2 < best_dive_d2:
                        best_dive_d2 = d2
                        best_dive = (ox, oy, oz)

        vx, vy, vz = bird.velocity
        steer_x = sep_x
        steer_y = sep_y
        steer_z = sep_z
        if n_align > 0:
            inv = 1.0 / n_align
            steer_x += (ali_x * inv - vx) * 0.42
            steer_y += (ali_y * inv - vy) * 0.25
            steer_z += (ali_z * inv - vz) * 0.42
        if n_coh > 0:
            inv = 1.0 / n_coh
            steer_x += (coh_x * inv - bx) * 0.18
            steer_y += (coh_y * inv - by) * 0.14
            steer_z += (coh_z * inv - bz) * 0.18
        return steer_x, steer_y, steer_z, best_dive

    @staticmethod
    def migration_phase(time: float) -> str:
        s = sin(tau * time / SEASON_LENGTH)
        if s <= -0.25:
            return "southward"
        if s >= 0.30:
            return "northward"
        return "resident"

    def _act(
        self,
        bird: Bird,
        colony: Colony,
        dt: float,
        time: float,
        light: float,
        rain: float,
        flock_grid: dict[
            tuple[int, int],
            list[tuple[int, float, float, float, float, float, float, Flight]],
        ],
    ) -> None:
        bird.prev_position = bird.position
        bird.prev_yaw = bird.yaw
        bird.prev_pitch = bird.pitch
        bird.prev_bank = bird.bank
        if bird.age < 16:
            return
        if bird.pause > 0:
            bird.pause = max(0, bird.pause - dt)
            if bird.flight == Flight.ROOST:
                bird.bank = 0.0
                bird.pitch = 0.0
                bird.gliding = False
                bird.glide_blend = 0.0
                return
        if bird.carrying or (light < 0.19 or rain > 0.88) and bird.hunger < 0.64:
            self._return(bird, colony, dt, time)
            return

        sep_x, sep_y, sep_z, recruit_dive = self._flock_bias(
            bird, flock_grid, recruit=bird.hunger >= 0.24
        )
        hunt_threshold = 0.34 if colony.provisions < 0.50 else 0.38
        if bird.hunger >= hunt_threshold or bird.flight == Flight.DIVE:
            quarry = self._prey(bird)
            if quarry is not None:
                group, fish = quarry
                bird.prey = fish.id
                x, _, z = bird.position
                dist_h = hypot(fish.x - x, fish.z - z)
                diving = bird.flight == Flight.DIVE or dist_h <= 4.8
                bird.flight = Flight.DIVE if diving else Flight.HUNT
                # Lead-intercept moving fish boids rather than trailing their tail
                lead_t = min(0.55, dist_h / 7.2) if diving else min(0.45, dist_h / 6.0)
                aim_x = fish.x + fish.vx * lead_t
                aim_y = fish.y + fish.vy * lead_t * 0.65
                aim_z = fish.z + fish.vz * lead_t
                bias = (0.0, 0.0, 0.0) if diving else (sep_x, sep_y, sep_z)
                self._move(
                    bird,
                    (aim_x, aim_y if diving else 5.2, aim_z),
                    dt,
                    time,
                    diving=diving,
                    steer_bias=bias,
                )
                x, y, z = bird.position
                if (
                    diving
                    and hypot(x - fish.x, z - fish.z) < 0.88
                    and abs(y - fish.y) < 0.82
                ):
                    if self.aquatic.catch(group, fish):
                        self.catches += 1
                        bird.carrying = True
                        bird.hunger = max(0, bird.hunger - 0.18)
                        bird.prey = None
                        bird.flight = Flight.RETURN
                return

        x, y, z = colony.nest
        bx, by, bz = bird.position
        prev_flight = bird.flight
        bird.flight = Flight.PATROL
        if recruit_dive is not None:
            self.recruits += 1
            goal = (recruit_dive[0], max(y + 4.2, 5.0), recruit_dive[2])
            self._move(bird, goal, dt, time, steer_bias=(sep_x, sep_y, sep_z))
            return

        if bird.age >= 24 and len(self.colonies) >= 2:
            phase = self.migration_phase(time)
            south_colony = max(self.colonies, key=lambda c: c.nest[2])
            if (
                phase == "southward"
                and colony is not south_colony
                and colony.nest[2] < south_colony.nest[2] - 12.0
            ):
                if prev_flight != Flight.MIGRATE:
                    self.migrations += 1
                bird.flight = Flight.MIGRATE
                loop_a = time * 0.24 + (bird.id % 5) * 0.55
                anchor_x = south_colony.nest[0] + 15.0 * cos(loop_a)
                anchor_z = south_colony.nest[2] + 15.0 * sin(loop_a)
                cruise_y = max(y + 7.2, 10.5) + 1.1 * sin(time * 0.45 + bird.id)
                self._move(
                    bird,
                    (anchor_x, cruise_y, anchor_z),
                    dt,
                    time,
                    steer_bias=(sep_x * 1.4, sep_y, sep_z * 1.4),
                )
                return
            if phase == "northward" and hypot(bx - x, bz - z) > 36.0:
                if prev_flight != Flight.MIGRATE:
                    self.migrations += 1
                bird.flight = Flight.MIGRATE
                loop_a = time * 0.24 + (bird.id % 5) * 0.55
                goal_x = x + 6.0 * cos(loop_a)
                goal_z = z + 6.0 * sin(loop_a)
                cruise_y = max(y + 6.5, 9.5) + 0.9 * sin(time * 0.45 + bird.id)
                self._move(
                    bird,
                    (goal_x, cruise_y, goal_z),
                    dt,
                    time,
                    steer_bias=(sep_x * 1.4, sep_y, sep_z * 1.4),
                )
                return

        # Open-coast boid patrol: smooth heading momentum + soft coastal/reef attraction + thermals
        school_anchor = min(
            (s.anchor for s in self.aquatic.schools if s.fish),
            key=lambda a: (a[0] - x) ** 2 + (a[2] - z) ** 2,
            default=(x, y, z),
        )
        home_x = x * 0.55 + school_anchor[0] * 0.45
        home_z = z * 0.55 + school_anchor[2] * 0.45
        dist_home = hypot(home_x - bx, home_z - bz)
        vx, _, vz = bird.velocity
        cur_spd = hypot(vx, vz)
        if cur_spd < 0.4:
            heading = (bird.id * 1.93 + time * 0.25)
            fwd_x, fwd_z = cos(heading) * 5.2, sin(heading) * 5.2
        else:
            fwd_x, fwd_z = vx, vz

        # Gentle swirl tangential to patrol center plus tether when drifting > 16 units
        dx_h, dz_h = home_x - bx, home_z - bz
        tangent_x, tangent_z = -dz_h, dx_h
        t_mag = max(1e-4, hypot(tangent_x, tangent_z))
        pull = max(0.0, (dist_home - 13.5) * 0.35)
        thermal_y = max(y + 4.4, 5.6) + 1.45 * sin(time * 0.36 + bird.id * 1.3)
        goal_x = bx + fwd_x * 1.2 + (tangent_x / t_mag) * 3.8 + dx_h * (0.16 + pull * 0.08) + sep_x * 2.2
        goal_z = bz + fwd_z * 1.2 + (tangent_z / t_mag) * 3.8 + dz_h * (0.16 + pull * 0.08) + sep_z * 2.2
        goal_y = thermal_y + sep_y * 1.5
        self._move(bird, (goal_x, goal_y, goal_z), dt, time)

    def _return(self, bird: Bird, colony: Colony, dt: float, time: float) -> None:
        nest = self._perch(colony, bird.id)
        bird.flight = Flight.RETURN
        self._move(bird, nest, dt, time, landing=True)
        if hypot(*(a - b for a, b in zip(bird.position, nest))) >= 0.62:
            return
        bird.position, bird.velocity, bird.flight = nest, (0.0, 0.0, 0.0), Flight.ROOST
        bird.bank = 0.0
        bird.gliding = False
        bird.pause = 0.9
        if bird.carrying:
            colony.provisions = min(1.9, colony.provisions + 0.32)
            self.deliveries += 1
            bird.hunger = max(0, bird.hunger - 0.44)
            bird.carrying = False

    def _move(
        self,
        bird: Bird,
        goal: Point,
        dt: float,
        time: float,
        *,
        diving: bool = False,
        landing: bool = False,
        steer_bias: Point = (0.0, 0.0, 0.0),
    ) -> None:
        x, y, z = bird.position
        tx, ty, tz = goal
        dx, dz = tx - x + steer_bias[0], tz - z + steer_bias[2]
        distance = hypot(dx, dz)
        sep_mag = hypot(steer_bias[0], steer_bias[2])
        target_speed = 6.45 if diving else 5.45
        if landing and distance < 4.5:
            target_speed = max(2.2, min(5.45, distance * 1.45))

        prev_vx, prev_vy, prev_vz = bird.velocity
        prev_h = hypot(prev_vx, prev_vz)
        want_yaw = atan2(dx, dz) if distance > 0.05 else bird.yaw
        if prev_h < 0.35:
            bird.yaw = want_yaw
            bird.prev_yaw = want_yaw
            cur_yaw = want_yaw
        else:
            cur_yaw = atan2(prev_vx, prev_vz)

        max_turn = (
            (5.2 if distance < 2.2 else 3.4)
            if diving
            else (4.0 if landing and distance < 4.0 else (3.6 if sep_mag > 2.2 else 2.25))
        ) * dt
        dyaw = max(-max_turn, min(max_turn, _angle_diff(want_yaw, cur_yaw)))
        new_yaw = (cur_yaw + dyaw) % tau
        if prev_h < 0.35:
            cur_speed = target_speed * 0.65
        else:
            cur_speed = min(6.5, prev_h + (target_speed - prev_h) * min(1.0, 4.5 * dt))
        vx = sin(new_yaw) * cur_speed
        vz = cos(new_yaw) * cur_speed

        # In shaders.py (+X is left, positive roll lifts +X): turning left (+dyaw) requires negative bank
        yaw_rate = dyaw / max(1e-4, dt)
        target_bank = max(-0.68, min(0.68, -yaw_rate * 0.24))
        bird.bank += (target_bank - bird.bank) * min(1.0, 6.5 * dt)

        half = self.terrain.params.size * 0.5 - 0.1
        nx = max(-half, min(half, x + vx * dt))
        nz = max(-half, min(half, z + vz * dt))
        floor = self.terrain.surface_height(nx, nz)
        if diving:
            target_y = max(floor + 0.32, ty)
        elif landing and distance < 3.5:
            target_y = max(floor + 0.5, ty)
        else:
            # Smooth pull-up arc after shallow catches instead of clipping ocean level
            climb_min = floor + (2.6 if (landing and y < 2.5) else 1.5)
            target_y = max(climb_min, 3.8 if distance > 2 else 0.8, ty + steer_bias[1])
        rise = max(-9.2 if diving else -3.4, min(5.5, (target_y - y) * 2.4))
        ny = max(floor + 0.32, y + rise * dt)
        if diving and y > 0.08 >= ny and floor < 0.0:
            self.splashes.append((nx, nz, time))
            if len(self.splashes) > 40:
                self.splashes = self.splashes[-40:]
        bird.position = nx, ny, nz
        bird.velocity = (nx - x) / dt, (ny - y) / dt, (nz - z) / dt
        horiz = hypot(bird.velocity[0], bird.velocity[2])
        bird.yaw = atan2(bird.velocity[0], bird.velocity[2]) if horiz > 0.05 else new_yaw
        bird.pitch = atan2(bird.velocity[1], max(0.65, horiz)) * 0.83

        wants_glide = (
            not diving
            and not landing
            and bird.velocity[1] <= 0.35
            and sin(time * 0.85 + bird.id * 1.7) > 0.10
        )
        max_dg = 1.6 * dt
        dg = max(-max_dg, min(max_dg, (1.0 if wants_glide else 0.0) - bird.glide_blend))
        bird.glide_blend = max(0.0, min(1.0, bird.glide_blend + dg))
        bird.gliding = bird.glide_blend >= 0.5
        freq = 5.2 if bird.flight in (Flight.PATROL, Flight.MIGRATE) else 7.8
        bird.wing_phase = (
            bird.wing_phase + dt * freq * (1.0 - 0.78 * bird.glide_blend)
        ) % (tau * 1024)
