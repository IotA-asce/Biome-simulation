"""World-space animals, vegetation and terrain-following animation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin, sqrt, tau

from biome_sim.core.prng import Mulberry32
from biome_sim.life import RULES, STEP, Action, Animal, CarrotStage, LifeSimulation, Species
from biome_sim.nutrients import Remains
from biome_sim.render.frogs import draw_frogs
from biome_sim.render.meadow import draw_meadow_models
from biome_sim.render.mesh import Instance, Vec3
from biome_sim.render.ocean import draw_fish_models
from biome_sim.render.raptors import draw_berries_and_hawks
from biome_sim.render.shorebirds import draw_coastal_birds
from biome_sim.render.trees import broadleaf_tree
from biome_sim.terrain.terrain import Terrain
from biome_sim.vegetation.vegetation import VegetationField, VegKind
from biome_sim.weather import SEASON_LENGTH, daylight

Parts = dict[str, list[Instance]]


@dataclass(frozen=True, slots=True)
class Motion:
    x: float
    z: float
    yaw: float
    phase: float
    distance: float
    rise: float
    pitch: float
    gait: float = 0.0
    roll: float = 0.0


def _ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def hop_phase(phase: float) -> tuple[float, float]:
    """Return horizontal progress and unit lift through takeoff, flight and contact."""
    takeoff, landing = 0.15, 0.85
    if phase <= takeoff:
        return 0.05 * _ease(phase / takeoff), 0.0
    if phase >= landing:
        return 0.95 + 0.05 * _ease((phase - landing) / (1 - landing)), 0.0
    flight = (phase - takeoff) / (landing - takeoff)
    return 0.05 + 0.90 * flight, 4 * flight * (1 - flight)


def solve_leg_joint(
    hip: Vec3, paw: Vec3, yaw: float, upper: float, lower: float, bend: int
) -> Vec3:
    """Solve an elbow or hock in the animal's fore-and-aft plane."""
    sy, cy = sin(yaw), cos(yaw)
    forward = (paw[0] - hip[0]) * sy + (paw[2] - hip[2]) * cy
    vertical = paw[1] - hip[1]
    span = hypot(forward, vertical)
    if span < 1e-7:
        return hip[0] + sy * upper * bend, hip[1], hip[2] + cy * upper * bend
    extension = max(1.0, span / (upper + lower))
    upper *= extension
    lower *= extension
    along = min(
        upper, max(-upper, (span * span + upper * upper - lower * lower) / (2 * span))
    )
    offset = sqrt(max(0.0, upper * upper - along * along)) * bend
    local_z = (forward * along - vertical * offset) / span
    y = hip[1] + (vertical * along + forward * offset) / span
    return hip[0] + sy * local_z, y, hip[2] + cy * local_z


def motion(
    sim: LifeSimulation, animal: Animal, terrain: Terrain, elapsed: float
) -> Motion:
    x0, z0 = sim.habitat.position(animal.cell)
    x, z = x0, z0
    previous = animal.previous_cell
    last_yaw = (
        atan2(animal.cell[0] - previous[0], animal.cell[1] - previous[1])
        if previous
        else animal.id * 2.4
    )
    phase, distance, rise = 0.0, animal.distance_traveled, 0.0
    yaw = last_yaw
    turn_lean = 0.0
    if animal.next_cell is not None:
        nx, nz = sim.habitat.position(animal.next_cell)
        dx, dz = nx - x0, nz - z0
        seg_len = max(1e-6, hypot(dx, dz))
        out_x, out_z = dx / seg_len, dz / seg_len
        next_yaw = atan2(dx, dz)
        span = sim.habitat.step * max(
            1.0, hypot(animal.next_cell[0] - animal.cell[0], animal.next_cell[1] - animal.cell[1])
        )
        phase = min(
            1.0, animal.progress + elapsed * animal.travel_speed / span
        )
        distance += (phase - animal.progress) * span
        if animal.species == Species.RABBIT:
            phase_xz, air = hop_phase(phase)
            sprint = animal.action in (Action.FLEE, Action.SEEK_BURROW)
            rise = air * (0.70 if sprint else 0.49)
        else:
            phase_xz = phase

        use_spline = False
        if previous is not None and previous != animal.cell and previous != animal.next_cell:
            px0, pz0 = sim.habitat.position(previous)
            in_dx, in_dz = x0 - px0, z0 - pz0
            in_len = max(1e-6, hypot(in_dx, in_dz))
            in_x, in_z = in_dx / in_len, in_dz / in_len
            if in_x * out_x + in_z * out_z > -0.25:
                use_spline = True
                s = phase_xz
                s2, s3 = s * s, s * s * s
                t0x, t0z = in_x * seg_len, in_z * seg_len
                t1x, t1z = dx, dz
                h00 = 2.0 * s3 - 3.0 * s2 + 1.0
                h10 = s3 - 2.0 * s2 + s
                h01 = -2.0 * s3 + 3.0 * s2
                h11 = s3 - s2
                x = h00 * x0 + h10 * t0x + h01 * nx + h11 * t1x
                z = h00 * z0 + h10 * t0z + h01 * nz + h11 * t1z
                dh00 = 6.0 * s2 - 6.0 * s
                dh10 = 3.0 * s2 - 4.0 * s + 1.0
                dh01 = -6.0 * s2 + 6.0 * s
                dh11 = 3.0 * s2 - 2.0 * s
                vx = dh00 * x0 + dh10 * t0x + dh01 * nx + dh11 * t1x
                vz = dh00 * z0 + dh10 * t0z + dh01 * nz + dh11 * t1z
                yaw = atan2(vx, vz) if hypot(vx, vz) > 1e-5 else next_yaw
                if animal.species in (Species.FOX, Species.WOLF):
                    cross_turn = in_x * out_z - in_z * out_x
                    turn_lean = max(
                        -0.14, min(0.14, -cross_turn * sin(pi * phase_xz) * 0.16)
                    )
        if not use_spline:
            offset = (next_yaw - last_yaw + pi) % (2 * pi) - pi
            yaw = last_yaw + offset * _ease(min(1.0, phase * 3.5))
            x = x0 + dx * phase_xz
            z = z0 + dz * phase_xz

    nx_n, ny_n, nz_n = terrain.surface_normal(x, z)
    sy_m, cy_m = sin(yaw), cos(yaw)
    dh_fwd = -(nx_n * sy_m + nz_n * cy_m) / max(0.25, ny_n)
    dh_side = -(nx_n * cy_m - nz_n * sy_m) / max(0.25, ny_n)
    slope_pitch = max(-0.52, min(0.52, atan2(dh_fwd, 1.0)))
    slope_roll = max(-0.42, min(0.42, atan2(dh_side, 1.0) * 0.72))
    if animal.next_cell is not None:
        if animal.species == Species.RABBIT:
            pitch = 0.65 * slope_pitch + rise * (1 - 2 * phase) * 1.15
            roll = slope_roll * (1.0 - 0.5 * min(1.0, rise / 0.5))
        else:
            pitch = 0.85 * slope_pitch
            roll = max(-0.45, min(0.45, slope_roll + turn_lean))
    else:
        pitch = 0.72 * slope_pitch
        roll = slope_roll
    gait = animal.fox_gait_at(elapsed) if animal.species in (Species.FOX, Species.WOLF) else 0.0
    return Motion(x, z, yaw, phase, distance, rise, pitch, gait, roll)


def paw_cycle(
    distance: float, offset: float, stance: float = 0.62, lift: float = 0.21
) -> tuple[float, float]:
    """Give a planted paw equal and opposite motion to the fox's moving body."""
    stride = 1.02
    phase = (distance / stride + offset) % 1.0
    middle = stance * 0.5
    if phase < stance:
        return stride * (middle - phase), 0.0
    swing = (phase - stance) / (1 - stance)
    return stride * (stance * _ease(swing) - middle), lift * sin(pi * swing)


def fox_paw_cycle(
    distance: float, side: int, front: bool, gait: float
) -> tuple[float, float]:
    stalk, chase = max(0.0, -gait), max(0.0, gait)
    offset = (0.5 if side > 0 else 0.0) + (0.25 + 0.25 * chase if front else 0.0)
    stance = 0.62 + 0.13 * stalk - 0.15 * chase
    lift = 0.21 - 0.10 * stalk + 0.06 * chase
    return paw_cycle(distance, offset, stance, lift)


def animal_parts(
    parts: Parts,
    animal: Animal,
    pose: Motion,
    terrain: Terrain,
    time: float,
    *,
    alert: bool = False,
) -> None:
    adult_size = 0.60 + 0.40 * min(1.0, animal.age / RULES[animal.species].adult_age)
    rabbit = animal.species == Species.RABBIT
    wolf = animal.species == Species.WOLF
    base_scale = 0.85 if rabbit else 1.62 if wolf else 1.22
    size = adult_size * animal.traits.size * base_scale
    horizontal_swell = 1.0 + (0.55 * max(0, animal.weight - 1.0) if not rabbit else 0.0)
    ground = terrain.surface_height(pose.x, pose.z)
    y0 = ground + pose.rise
    moving = animal.next_cell is not None
    grazing = animal.action in (Action.EAT, Action.EAT_CARRION, Action.WATER)
    stalk = max(0.0, -pose.gait)
    if moving and not rabbit:
        chase = max(0.0, pose.gait)
        y0 += 0.065 * size * chase * sin(2 * pi * pose.distance / (1.02 * size)) ** 2
    body, back = animal.coat_color
    frost = max(0.0, -sin(tau * time / SEASON_LENGTH) - 0.58) / 0.42
    if frost > 0.25:
        molt = (0.24 if rabbit else 0.14 if not wolf else 0.08) * frost
        body = tuple(ch + (0.90 - ch) * molt for ch in body)
        back = tuple(ch + (0.93 - ch) * molt for ch in back)
    youth = max(0.0, 1.0 - animal.age / RULES[animal.species].adult_age)
    juv_head = 1.0 + 0.16 * youth
    juv_ear = 1.0 + 0.20 * youth
    cream = (0.91, 0.85, 0.69)
    dark = (0.088, 0.063, 0.055)
    tint = 0.95 + 0.10 * (animal.id % 5) / 4
    body = tuple(min(0.98, channel * tint) for channel in body)
    sy, cy = sin(pose.yaw), cos(pose.yaw)
    roll = pose.roll
    cr, sr = cos(roll), sin(roll)
    passive_pitch = 0.045 * sin(time * 2 + animal.id)
    if rabbit and alert and not moving:
        pitch = pose.pitch + passive_pitch + 0.26
    else:
        pitch = pose.pitch if moving else pose.pitch + passive_pitch
    c, s = cos(pitch), sin(pitch)

    def world(x: float, y: float, z: float, *, rotate_body: bool = True) -> Vec3:
        if rotate_body:
            dy = (y - 0.12 * stalk) - 0.52
            x, dy = cr * x - sr * dy, sr * x + cr * dy
            y, z = 0.52 + c * dy + s * z, -s * dy + c * z
        return (
            pose.x + size * (x * cy + z * sy),
            y0 + size * y,
            pose.z + size * (-x * sy + z * cy),
        )

    def part(
        shape: str,
        x: float,
        y: float,
        z: float,
        w: float,
        h: float,
        length: float,
        color: Vec3,
        p: float = 0.0,
        yaw_offset: float = 0.0,
    ) -> None:
        parts.setdefault(shape, []).append(
            Instance(
                world(x, y, z),
                (size * w, size * h, size * length),
                color,
                pose.yaw + yaw_offset,
                pitch + p,
                animal.id,
                roll=roll,
            )
        )

    def paw_position(x: float, z: float, height: float, lift: float = 0) -> Vec3:
        px, _, pz = world(x, 0, z, rotate_body=False)
        return px, terrain.surface_height(px, pz) + height * size + lift, pz

    def leg_segment(start: Vec3, end: Vec3, width: float, color: Vec3) -> None:
        x, y, z = (b - a for a, b in zip(start, end))
        midpoint = tuple((a + b) * 0.5 for a, b in zip(start, end))
        limb_pitch = atan2(-(x * sy + z * cy), y)
        radius = width * size
        length = hypot(x, y, z) * 0.5 + radius * 0.45
        parts.setdefault("limb", []).append(
            Instance(
                midpoint,
                (radius, length, radius),
                color,
                pose.yaw,
                limb_pitch,
                animal.id,
            )
        )

    if rabbit:
        tuck = pose.rise * 0.24
        crouch = 0.058 * (1.0 - min(1.0, pose.rise * 4)) if moving else 0.0
        part("mammal_torso", 0, 0.52 - crouch, 0.0, 0.35, 0.38 + crouch, 0.56, body)
        part("body", 0, 0.49 - crouch, -0.24, 0.34, 0.36, 0.32, back)
        part("body", 0, 0.54, -0.64, 0.18, 0.17, 0.17, cream)
        head_y = 0.46 if grazing else (0.90 if alert and not moving else 0.74 - crouch)
        head_z = 0.64 if grazing else 0.44
        part("body", 0, head_y, head_z, 0.25 * juv_head, 0.26 * juv_head, 0.28 * juv_head, body)
        part("body", 0, head_y - 0.10, head_z + 0.16, 0.19 * juv_head, 0.13 * juv_head, 0.17 * juv_head, cream)
        for side in (-1, 1):
            ear_pitch = (
                -0.42
                if animal.action == Action.FLEE
                else (0.18 if alert and not moving else -0.13)
            )
            part(
                "ear",
                side * 0.12,
                head_y + 0.14,
                head_z - 0.07,
                0.135 * juv_ear,
                0.42 * juv_ear,
                0.105 * juv_ear,
                body,
                ear_pitch,
            )
            part(
                "ear",
                side * 0.12,
                head_y + 0.14,
                head_z - 0.025,
                0.078 * juv_ear,
                0.32 * juv_ear,
                0.055 * juv_ear,
                (0.72, 0.41, 0.38),
                ear_pitch,
            )
            part(
                "body",
                side * 0.213,
                head_y + 0.037,
                head_z + 0.12,
                0.047,
                0.050,
                0.042,
                dark,
            )
            # 2-bone articulated hind-leg spring IK (hip -> hock -> paw)
            hind_hip = world(side * 0.15, 0.42 - crouch, -0.22)
            hind_ankle = paw_position(side * 0.17, -0.27 - 0.18 * pose.rise, 0.11, pose.rise + size * tuck)
            hock = solve_leg_joint(hind_hip, hind_ankle, pose.yaw, size * 0.24, size * 0.24, -1)
            leg_segment(hock, hind_hip, 0.082, body)
            leg_segment(hind_ankle, hock, 0.054, body)
            front_reach = 0.40 + 0.26 * pose.rise * (2 * pose.phase - 1)
            front_hip = world(side * 0.14, 0.46 - crouch, 0.30)
            front_ankle = paw_position(side * 0.15, front_reach, 0.11, pose.rise + size * tuck)
            elbow = solve_leg_joint(front_hip, front_ankle, pose.yaw, size * 0.22, size * 0.22, 1)
            leg_segment(elbow, front_hip, 0.052, body)
            leg_segment(front_ankle, elbow, 0.042, cream)
            for paw_x, paw_z, paw_scale, color in (
                (side * 0.17, -0.27 - 0.18 * pose.rise, (0.11, 0.11, 0.22), body),
                (side * 0.15, front_reach, (0.08, 0.11, 0.15), cream),
            ):
                ankle = paw_position(
                    paw_x, paw_z, paw_scale[1], pose.rise + size * tuck
                )
                parts["body"].append(
                    Instance(
                        ankle,
                        tuple(axis * size for axis in paw_scale),
                        color,
                        pose.yaw,
                        0,
                        animal.id,
                    )
                )
        part("body", 0, head_y - 0.085, head_z + 0.282, 0.073, 0.048, 0.052, dark)
        return

    tail_wag = (
        0.28 * sin(time * 9.0 + animal.id) if animal.action == Action.COURT else 0.0
    )
    tail_pitch = (0.35 + 0.10 * sin(pose.distance * 3.5 + time * 1.1)) if wolf else (0.18 + 0.14 * sin(pose.distance * 4 + time * 1.3))
    torso_w = (0.31 if wolf else 0.245) * horizontal_swell
    torso_h = 0.33 if wolf else 0.28
    torso_l = 0.66 if wolf else 0.60
    part("mammal_torso", 0, 0.72, -0.02, torso_w, torso_h, torso_l, body)
    part("mammal_torso", 0, 0.76, 0.34, 0.23 if wolf else 0.18, 0.29 if wolf else 0.24, 0.28, back if wolf else cream, 0.18)
    part("brush_tail", 0, 0.68, -0.58, 0.20 if wolf else 0.19, 0.20 if wolf else 0.19, 0.62 if wolf else 0.68, back, tail_pitch, yaw_offset=tail_wag)
    if not wolf:
        part("body", 0, 0.68 - 0.56 * sin(tail_pitch), -1.16, 0.125, 0.125, 0.17, cream, tail_pitch, yaw_offset=tail_wag)
    howl = (
        wolf
        and not moving
        and not grazing
        and (
            animal.action == Action.CALL
            or (daylight(time) < 0.48 and sin(time * 0.65 + animal.id * 1.7) > 0.35)
        )
    )
    head_y, head_z = (
        (0.43, 0.68)
        if grazing
        else (
            (1.16, 0.48)
            if howl
            else (1.0 - 0.28 * stalk, 0.52 + 0.12 * stalk)
        )
    )
    head_pitch = 0.52 if howl else 0.16
    snout_pitch = -0.62 if howl else 0.10
    part("body", 0, head_y, head_z, (0.23 if wolf else 0.20) * juv_head, (0.22 if wolf else 0.20) * juv_head, 0.28 * juv_head, body, head_pitch)
    part(
        "snout",
        0,
        head_y + (0.04 if howl else -0.06),
        head_z + (0.20 if howl else 0.24),
        (0.16 if wolf else 0.135) * juv_head,
        (0.14 if wolf else 0.125) * juv_head,
        (0.22 if wolf else 0.24) * juv_head,
        back if wolf else cream,
        snout_pitch,
    )
    part(
        "body",
        0,
        head_y + (0.18 if howl else -0.10),
        head_z + (0.37 if howl else 0.45),
        0.072,
        0.056,
        0.058,
        dark,
    )
    for side in (-1, 1):
        part(
            "ear",
            side * (0.145 if wolf else 0.135),
            head_y + 0.14,
            head_z - 0.04,
            (0.13 if wolf else 0.14) * juv_ear,
            (0.25 if wolf else 0.28) * juv_ear,
            0.10 * juv_ear,
            back,
            -0.14,
        )
        part(
            "ear",
            side * (0.145 if wolf else 0.135),
            head_y + 0.145,
            head_z + 0.015,
            0.072 * juv_ear,
            0.17 * juv_ear,
            0.045 * juv_ear,
            (0.72, 0.42, 0.31),
            -0.14,
        )
        part(
            "body",
            side * 0.168,
            head_y + 0.025,
            head_z + 0.175,
            0.044,
            0.037,
            0.040,
            dark,
        )
        for front in (False, True):
            shift, lift = (
                fox_paw_cycle(pose.distance / size, side, front, pose.gait)
                if moving
                else (0.0, 0.0)
            )
            paw_z = (0.45 if front else -0.48) + shift
            leg_x = side * (0.163 if front else 0.196 * horizontal_swell)
            paw = paw_position(leg_x, paw_z, 0.073, lift * size)
            hip = world(leg_x, 0.61, 0.40 if front else -0.44)
            joint = solve_leg_joint(
                hip, paw, pose.yaw, size * 0.34, size * 0.34, -1 if front else 1
            )
            leg_segment(joint, hip, 0.092 if front else 0.12, back)
            leg_segment(paw, joint, 0.063, body if wolf else dark)
            parts["body"].append(
                Instance(
                    paw,
                    (size * 0.085, size * 0.073, size * 0.14),
                    dark,
                    pose.yaw,
                    0,
                    animal.id,
                )
            )


def life_geometry(
    sim: LifeSimulation,
    terrain: Terrain,
    elapsed: float,
    *,
    underwater: bool = True,
    selected: int | None = None,
    focus_xz: tuple[float, float] | None = None,
) -> Parts:
    parts: Parts = defaultdict(list)
    for cell, patch in sim.plants.items():
        if patch.stage == CarrotStage.SEED:
            continue
        x, z = sim.habitat.position(cell)
        y = terrain.surface_height(x, z)
        yaw = cell[0] * 0.38 + cell[1] * 2.4
        ripe = patch.stage == CarrotStage.RIPE
        rotten = patch.stage == CarrotStage.ROTTEN
        if ripe or rotten:
            color = (0.98, 0.38, 0.067) if ripe else (0.32, 0.18, 0.09)
            parts["rock"].append(
                Instance(
                    (x, y - 0.026, z),
                    (0.205, 0.19 if ripe else 0.087, 0.18),
                    color,
                    yaw,
                )
            )
        spread = 0.29 + (0.0 if rotten else 0.29 * min(1.0, patch.progress / 25))
        color = (0.28, 0.65, 0.17)
        height = spread * 1.34
        if ripe:
            spread, height = 0.69, 0.88
        elif rotten:
            spread, height = 0.39, 0.14
            color = (0.35, 0.28, 0.13)
        parts["grass"].append(
            Instance(
                (x, y + (0.12 if ripe else 0.035), z),
                (spread, height, spread * 1.07),
                color,
                yaw,
            )
        )
    for cell in sim.habitat.springs:
        x, z = sim.habitat.position(cell)
        y = terrain.surface_height(x, z)
        parts["body"].append(
            Instance((x, y + 0.042, z), (0.74, 0.086, 0.60), (0.15, 0.53, 0.58))
        )
        for i in range(7):
            a = i * 0.9
            px, pz = x + 0.78 * cos(a), z + 0.63 * sin(a)
            parts["body"].append(
                Instance(
                    (px, terrain.surface_height(px, pz) + 0.045, pz),
                    (0.19, 0.11, 0.18),
                    (0.41, 0.43, 0.39),
                    a,
                )
            )
    for cell, portions in sim.carrion.remains.items():
        x, z = sim.habitat.position(cell)
        y = terrain.surface_height(x, z)
        yaw = cell[0] * 0.77 + cell[1] * 1.33
        if portions[0].source == Remains.FISH:
            parts["rock"].append(
                Instance(
                    (x, y + 0.065, z), (0.24, 0.075, 0.46), (0.51, 0.64, 0.67), yaw
                )
            )
            tail_x, tail_z = x + sin(yaw) * 0.39, z + cos(yaw) * 0.39
            parts["rock"].append(
                Instance(
                    (tail_x, terrain.surface_height(tail_x, tail_z) + 0.052, tail_z),
                    (0.21, 0.05, 0.16),
                    (0.28, 0.42, 0.46),
                    yaw,
                )
            )
            continue
        parts["rock"].append(
            Instance((x, y + 0.15, z), (0.29, 0.19, 0.49), (0.39, 0.31, 0.23), yaw)
        )
        parts["rock"].append(
            Instance(
                (x + sin(yaw) * 0.32, y + 0.14, z + cos(yaw) * 0.32),
                (0.19, 0.17, 0.23),
                (0.51, 0.42, 0.32),
                yaw,
            )
        )
    for animal in sim.animals.values():
        if animal.sheltered:
            continue
        pose = motion(sim, animal, terrain, elapsed)
        alert = animal.species == Species.RABBIT and (
            (animal.heard_thump >= 0 and sim.ticks - animal.heard_thump <= 14)
            or (animal.last_thump >= 0 and sim.ticks - animal.last_thump <= 14)
        )
        animal_parts(parts, animal, pose, terrain, sim.time + elapsed, alert=alert)
    for cell, signal in sim.thumps.items():
        age = (sim.ticks - signal.tick) * STEP + elapsed
        if 0.0 <= age < 2.2:
            fade = 1.0 - age / 2.2
            cx, cz = sim.habitat.position(cell)
            radius = 0.45 + age * 1.45
            for k in range(12):
                angle = k * (2.0 * pi / 12.0)
                rx = cx + radius * cos(angle)
                rz = cz + radius * sin(angle)
                ry = terrain.surface_height(rx, rz) + 0.06
                parts["body"].append(
                    Instance(
                        (rx, ry, rz),
                        (0.14 * fade, 0.04 * fade, 0.24 * fade),
                        (0.86, 0.72, 0.46),
                        angle,
                    )
                )
    draw_meadow_models(parts, sim.pollination, terrain, sim.time + elapsed, elapsed)
    draw_frogs(parts, sim.wetlands, terrain, sim.time + elapsed, elapsed)
    draw_berries_and_hawks(parts, sim.berries, sim.hawks, terrain, sim.time + elapsed, elapsed)
    if underwater and sim.aquatic is not None:
        draw_fish_models(parts, sim.aquatic, sim.time + elapsed, elapsed)
    if sim.coastal is not None:
        draw_coastal_birds(parts, sim.coastal, sim.time + elapsed, elapsed)
    _draw_ice_straits(parts, sim, sim.time + elapsed)
    _draw_wildfires(parts, sim, terrain, sim.time + elapsed)
    _draw_salmon(parts, sim, terrain, sim.time + elapsed)
    _draw_snow_tracks(parts, sim, terrain, sim.time + elapsed)
    _draw_atmospherics(parts, sim, terrain, sim.time + elapsed, focus_xz=focus_xz)
    _draw_river_mist(parts, terrain, sim.time + elapsed, focus_xz=focus_xz)
    if selected is not None:
        _draw_family_rings(parts, sim, terrain, elapsed, selected)
    return parts


def _draw_family_rings(
    parts: Parts,
    sim: LifeSimulation,
    terrain: Terrain,
    elapsed: float,
    selected: int,
) -> None:
    protagonist = sim.animals.get(selected)
    if protagonist is None or protagonist.sheltered:
        return
    spin = (sim.time + elapsed) * 0.45
    radius = (
        0.68
        if protagonist.species == Species.RABBIT
        else 0.92
        if protagonist.species == Species.FOX
        else 1.10
    )
    pose = motion(sim, protagonist, terrain, elapsed)
    for k in range(10):
        angle = k * (tau / 10.0) + spin
        rx = pose.x + radius * cos(angle)
        rz = pose.z + radius * sin(angle)
        parts["body"].append(
            Instance(
                (rx, terrain.surface_height(rx, rz) + 0.045, rz),
                (0.09, 0.025, 0.14),
                (0.95, 0.78, 0.28),
                angle,
            )
        )
    family_ids: list[int] = []
    seen_ids = {selected}
    for rel_id in (protagonist.bond_partner_id, protagonist.mother_id):
        if rel_id is not None and rel_id not in seen_ids:
            seen_ids.add(rel_id)
            family_ids.append(rel_id)
    for other in sim.animals.values():
        if other.mother_id == selected and other.id not in seen_ids:
            seen_ids.add(other.id)
            family_ids.append(other.id)
    for rel_id in family_ids:
        fam = sim.animals.get(rel_id)
        if fam is None or fam.sheltered:
            continue
        fam_radius = 0.78 * (
            0.68
            if fam.species == Species.RABBIT
            else 0.92
            if fam.species == Species.FOX
            else 1.10
        )
        fam_pose = motion(sim, fam, terrain, elapsed)
        for k in range(6):
            angle = k * (tau / 6.0) + spin
            rx = fam_pose.x + fam_radius * cos(angle)
            rz = fam_pose.z + fam_radius * sin(angle)
            parts["body"].append(
                Instance(
                    (rx, terrain.surface_height(rx, rz) + 0.042, rz),
                    (0.075, 0.022, 0.11),
                    (0.36, 0.84, 0.82),
                    angle,
                )
            )


def _draw_salmon(
    parts: Parts, sim: LifeSimulation, terrain: Terrain, time: float
) -> None:
    if not sim.salmon.fish or not sim.salmon.segments:
        return
    for salmon in sim.salmon.fish:
        lx, lz, hx, hz = sim.salmon.segments[salmon.segment_index]
        sx, sz = sim.salmon.position_of(salmon)
        yaw = atan2(hx - lx, hz - lz)
        sy_yaw, cy_yaw = sin(yaw), cos(yaw)
        leap = salmon.leap_height(time)
        sy = terrain.surface_height(sx, sz) + 0.14 + leap
        pitch = -0.55 * cos(time * 3.4 + salmon.leap_phase) if leap > 0.02 else 0.0
        wag = 0.22 * sin(time * 12.0 + salmon.id * 1.9)
        parts.setdefault("fish_body", []).append(
            Instance((sx, sy, sz), (0.11, 0.14, 0.38), (0.76, 0.25, 0.22), yaw, pitch)
        )
        parts.setdefault("body", []).append(
            Instance((sx, sy + 0.04, sz), (0.06, 0.06, 0.14), (0.85, 0.88, 0.90), yaw, pitch)
        )
        parts.setdefault("fish_tail", []).append(
            Instance(
                (sx - sy_yaw * 0.36, sy - 0.02, sz - cy_yaw * 0.36),
                (0.08, 0.18, 0.22),
                (0.72, 0.78, 0.82),
                yaw + wag,
                pitch,
            )
        )
        parts.setdefault("fin_blade", []).append(
            Instance(
                (sx, sy + 0.11, sz),
                (0.05, 0.13, 0.16),
                (0.55, 0.24, 0.24),
                yaw,
                pitch - 0.15,
            )
        )
        if 0.02 < leap < 0.25 and terrain.surface_height(sx, sz) < 0.85:
            water_y = terrain.surface_height(sx, sz) + 0.06
            for k in range(4):
                a = k * 1.5708 + salmon.id * 0.7
                parts["body"].append(
                    Instance(
                        (sx + 0.28 * cos(a), water_y, sz + 0.28 * sin(a)),
                        (0.07, 0.03, 0.07),
                        (0.76, 0.90, 0.94),
                    )
                )


def _draw_wildfires(
    parts: Parts, sim: LifeSimulation, terrain: Terrain, time: float
) -> None:
    if not sim.wildfire.burning and not sim.wildfire.ash:
        return
    for cell in sim.wildfire.ash:
        x, z = sim.habitat.position(cell)
        y = terrain.surface_height(x, z)
        parts["rock"].append(
            Instance((x, y + 0.03, z), (0.85, 0.06, 0.85), (0.14, 0.13, 0.12))
        )
    for cell, remaining in sim.wildfire.burning.items():
        x, z = sim.habitat.position(cell)
        y = terrain.surface_height(x, z)
        flicker = 0.72 + 0.25 * sin(time * 9.5 + x * 0.7 + z * 0.5)
        fade = min(1.0, remaining / 4.0)
        parts["rock"].append(
            Instance((x, y + 0.04, z), (0.88, 0.07, 0.88), (0.12, 0.10, 0.09))
        )
        parts["cone"].append(
            Instance(
                (x, y + 0.36 * flicker * fade, z),
                (0.32 * fade, 0.76 * flicker * fade, 0.32 * fade),
                (0.96, 0.42, 0.08),
                yaw=(time * 2.0 + x) % tau,
            )
        )
        parts["cone"].append(
            Instance(
                (x + 0.12 * sin(time * 7.0 + z), y + 0.28 * flicker * fade, z),
                (0.18 * fade, 0.54 * flicker * fade, 0.18 * fade),
                (0.98, 0.78, 0.22),
            )
        )
        for p in range(2):
            rise = (time * 1.65 + p * 1.2 + x * 0.3) % 2.4
            s = 0.14 + 0.12 * (rise / 2.4)
            parts["body"].append(
                Instance(
                    (
                        x + 0.24 * sin(time * 1.4 + rise + p),
                        y + 1.15 + rise,
                        z + 0.20 * cos(time * 1.1 + p),
                    ),
                    (s, s * 0.78, s),
                    (0.26, 0.25, 0.24),
                )
            )
        for e in range(2):
            rise_e = (time * 2.4 + e * 1.15 + x * 0.6) % 2.8
            swirl = time * 3.2 + e * 3.1 + rise_e * 1.7
            parts["body"].append(
                Instance(
                    (
                        x + 0.32 * sin(swirl),
                        y + 0.55 + rise_e,
                        z + 0.32 * cos(swirl),
                    ),
                    (0.045, 0.045, 0.045),
                    (0.99, 0.72, 0.20),
                )
            )


def _draw_snow_tracks(
    parts: Parts, sim: LifeSimulation, terrain: Terrain, time: float
) -> None:
    season_phase = tau * time / SEASON_LENGTH
    frost = max(0.0, -sin(season_phase) - 0.58) / 0.42
    if frost <= 0.35:
        return
    for animal in sim.animals.values():
        if (
            animal.sheltered
            or animal.previous_cell is None
            or animal.previous_cell == animal.cell
        ):
            continue
        ax, az = sim.habitat.position(animal.previous_cell)
        bx, bz = sim.habitat.position(animal.cell)
        yaw = atan2(bx - ax, bz - az)
        for frac in (0.30, 0.72):
            tx = ax + (bx - ax) * frac
            tz = az + (bz - az) * frac
            ty = terrain.surface_height(tx, tz)
            if ty > 0.1:
                parts["body"].append(
                    Instance(
                        (tx, ty + 0.015, tz),
                        (0.11, 0.018, 0.13),
                        (0.48, 0.54, 0.58),
                        yaw,
                    )
                )


def _draw_ice_straits(parts: Parts, sim: LifeSimulation, time: float) -> None:
    if not sim.habitat.strait_links:
        return
    season_phase = tau * time / SEASON_LENGTH
    frost = max(0.0, -sin(season_phase) - 0.58) / 0.42
    if frost < 0.35:
        return
    cover = min(1.0, (frost - 0.35) / 0.45)
    seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for a, dests in sim.habitat.strait_links.items():
        for b in dests:
            seen.add((a, b) if a < b else (b, a))
    colors = ((0.76, 0.87, 0.93), (0.84, 0.92, 0.96))
    for edge_index, (a, b) in enumerate(sorted(seen)):
        ax, az = sim.habitat.position(a)
        bx, bz = sim.habitat.position(b)
        heading = atan2(bx - ax, bz - az)
        for k, t in enumerate((0.16, 0.33, 0.50, 0.67, 0.84)):
            ix = ax + (bx - ax) * t + ((k % 2) * 2 - 1) * 0.25
            iz = az + (bz - az) * t - ((k % 2) * 2 - 1) * 0.20
            parts["rock"].append(
                Instance(
                    (ix, 0.04, iz),
                    (
                        (0.75 + 0.14 * (k % 2)) * cover,
                        0.11 * cover,
                        (0.85 + 0.12 * ((k + 1) % 2)) * cover,
                    ),
                    colors[(edge_index + k) % 2],
                    yaw=heading + k * 0.45,
                )
            )


def _draw_atmospherics(
    parts: Parts,
    sim: LifeSimulation,
    terrain: Terrain,
    time: float,
    *,
    focus_xz: tuple[float, float] | None = None,
) -> None:
    season_phase = tau * time / SEASON_LENGTH
    spring = max(0.0, cos(season_phase))
    autumn = max(0.0, -cos(season_phase - 0.15)) ** 2.3
    frost = max(0.0, -sin(season_phase) - 0.58) / 0.42
    light = daylight(time)
    if focus_xz is not None:
        cx, cz = focus_xz
    else:
        cx, cz = sim.habitat.position(sim.focus) if sim.focus is not None else (0.0, 0.0)
    if frost > 0.28:
        for i in range(44):
            a = (i * 2.39996 + time * 0.22) % tau
            r = 4.0 + (i * 1.49) % 36.0
            mx = cx + cos(a) * r + 1.1 * sin(time * 0.8 + i)
            mz = cz + sin(a) * r + 0.8 * cos(time * 0.7 + i)
            ground = terrain.surface_height(mx, mz)
            drop = 7.2 - (time * 1.45 + i * 0.67) % 7.2
            parts["body"].append(
                Instance((mx, max(0.2, ground) + 0.35 + drop, mz), (0.055, 0.055, 0.055), (0.90, 0.94, 0.98))
            )
    elif autumn > 0.35:
        palette = ((0.84, 0.48, 0.13), (0.74, 0.29, 0.11), (0.88, 0.66, 0.18))
        for i in range(36):
            a = (i * 2.39996 + time * 0.31) % tau
            r = 4.5 + (i * 1.53) % 32.0
            mx = cx + cos(a) * r + 1.4 * sin(time * 1.1 + i)
            mz = cz + sin(a) * r + 1.2 * cos(time * 0.9 + i)
            ground = terrain.surface_height(mx, mz)
            if ground <= 0.2:
                continue
            drop = 6.0 - (time * 0.95 + i * 0.73) % 6.0
            parts["rock"].append(
                Instance(
                    (mx, ground + 0.25 + drop, mz),
                    (0.09, 0.025, 0.07),
                    palette[i % len(palette)],
                    yaw=(time * 1.6 + i) % tau,
                    pitch=0.35 * sin(time * 2.0 + i),
                )
            )
    elif light < 0.45 and frost < 0.15 and sim.weather.rain < 0.35:
        for i in range(32):
            a = (i * 2.39996 + sin(time * 0.18 + i) * 0.4) % tau
            r = 3.5 + (i * 1.37) % 30.0
            mx = cx + cos(a) * r
            mz = cz + sin(a) * r
            ground = terrain.surface_height(mx, mz)
            if ground <= 0.15:
                continue
            pulse = 0.55 + 0.45 * sin(time * 4.2 + i * 1.7)
            s = 0.042 + 0.022 * pulse
            my = ground + 0.55 + 1.45 * abs(sin(time * 0.65 + i * 1.3))
            parts["body"].append(
                Instance((mx, my, mz), (s, s, s), (0.85 * pulse, 0.96 * pulse, 0.36 * pulse))
            )
    elif spring > 0.78 and light >= 0.45 and sim.weather.rain < 0.45:
        petals = ((0.96, 0.76, 0.84), (0.98, 0.89, 0.91), (0.95, 0.84, 0.70))
        for i in range(44):
            a = (i * 2.39996 + time * 0.26) % tau
            r = 2.2 + (i * 1.31) % 24.0
            mx = cx + cos(a) * r + 1.5 * sin(time * 1.2 + i)
            mz = cz + sin(a) * r + 1.1 * cos(time * 0.9 + i)
            ground = terrain.surface_height(mx, mz)
            if ground <= 0.2:
                continue
            drop = 5.4 - (time * 0.78 + i * 0.61) % 5.4
            parts["rock"].append(
                Instance(
                    (mx, ground + 0.30 + drop, mz),
                    (0.105, 0.024, 0.075),
                    petals[i % len(petals)],
                    yaw=(time * 1.8 + i) % tau,
                    pitch=0.42 * sin(time * 2.1 + i),
                )
            )


def _draw_river_mist(
    parts: Parts,
    terrain: Terrain,
    time: float,
    *,
    focus_xz: tuple[float, float] | None = None,
) -> None:
    edges = getattr(terrain, "river_edges", ())
    if not edges:
        return
    cx, cz = focus_xz if focus_xz is not None else (0.0, 0.0)
    cascades: list[tuple[int, float, float, float]] = []
    for src_i, dst_i, _ in edges:
        x0, y0, z0 = terrain.vertex_i(src_i)
        x1, y1, z1 = terrain.vertex_i(dst_i)
        if y0 <= 1.2 or y0 - y1 < 0.34:
            continue
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        mz = 0.5 * (z0 + z1)
        if focus_xz is not None and hypot(mx - cx, mz - cz) > 70.0:
            continue
        cascades.append((src_i, mx, my, mz))
    if not cascades:
        return
    stride = max(1, (len(cascades) + 11) // 12)
    for src_i, mx, my, mz in cascades[::stride][:12]:
        for k in range(4):
            lift = (time * 0.75 + k * 0.25 + (src_i % 7) * 0.14) % 1.0
            drift_a = (src_i * 1.7 + k * 1.57) % tau
            px = mx + cos(drift_a) * (0.28 + 0.50 * lift)
            pz = mz + sin(drift_a) * (0.28 + 0.50 * lift)
            py = my + 0.14 + 0.95 * lift
            size = 0.14 + 0.14 * sin(lift * pi)
            parts["body"].append(
                Instance((px, py, pz), (size, size * 0.78, size), (0.84, 0.92, 0.96))
            )


def shelter_geometry(sim: LifeSimulation, terrain: Terrain) -> Parts:
    parts: Parts = defaultdict(list)
    for sites, scale in ((sim.burrows, 0.78), (sim.dens, 1.37)):
        for cell in sorted(sites):
            x, z = sim.habitat.position(cell)
            y = terrain.surface_height(x, z)
            ground = sim.habitat.land[cell]
            downhill = min(
                ground.neighbors,
                key=lambda target: sim.habitat.land[target].elevation,
                default=cell,
            )
            a = atan2(downhill[0] - cell[0], downhill[1] - cell[1])
            sy, cy = sin(a), cos(a)
            parts["rock"].append(
                Instance(
                    (x, y + 0.20 * scale, z),
                    (scale, 0.52 * scale, 0.79 * scale),
                    (0.33, 0.27, 0.18),
                    a,
                )
            )
            mouth_x, mouth_z = x + sy * 0.66 * scale, z + cy * 0.66 * scale
            mouth_y = terrain.surface_height(mouth_x, mouth_z) + 0.20 * scale
            parts["body"].append(
                Instance(
                    (mouth_x, mouth_y, mouth_z),
                    (0.37 * scale, 0.31 * scale, 0.18 * scale),
                    (0.069, 0.052, 0.038),
                    a,
                    0.17,
                )
            )
            for side in (-1, 1):
                px, pz = (
                    mouth_x + side * cy * 0.48 * scale,
                    mouth_z - side * sy * 0.48 * scale,
                )
                py = terrain.surface_height(px, pz) + 0.16 * scale
                parts["rock"].append(
                    Instance(
                        (px, py, pz),
                        (0.365 * scale, 0.28 * scale, 0.28 * scale),
                        (0.42, 0.39, 0.32),
                        a + side * 0.4,
                    )
                )
    return parts


def vegetation_geometry(
    terrain: Terrain, vegetation: VegetationField, sim: LifeSimulation
) -> Parts:
    parts: Parts = defaultdict(list)
    rng = Mulberry32(terrain.params.seed ^ 0x4A37391F)
    entrances = sim.burrows | sim.dens | sim.pollination.hives.keys()
    nests = [colony.nest for colony in sim.coastal.colonies] if sim.coastal else []
    basins = [sim.habitat.position(cell) for cell in sim.pools.basins]
    for v in vegetation.instances:
        x, _, z = v.pos
        y = terrain.surface_height(x, z)
        angle = rng.random() * 6.28
        tint = 0.76 + rng.random() * 0.40
        spacing = sim.habitat.step
        col = (x - sim.habitat.origin) / spacing
        row = (z - sim.habitat.origin) / spacing
        in_patch = (
            (round(col), round(row)) in sim.plants
            or (round(col), round(row)) in entrances
        ) and hypot(col - round(col), row - round(row)) < 0.53
        if (
            nests
            and y > 0
            and any((x - nx) ** 2 + (z - nz) ** 2 < 18 for nx, _, nz in nests)
        ):
            continue
        if (
            basins
            and y > 0
            and any((x - bx) ** 2 + (z - bz) ** 2 < 6.8 for bx, bz in basins)
        ):
            continue
        if v.kind == VegKind.TREE and y > 0 and not in_patch:
            size = 0.76 + v.scale * 0.86
            if 2.15 < y < 18 and v.tint in (1, 4):
                broadleaf_tree(parts, x, y, z, size, angle, tint)
                continue
            parts["trunk"].append(
                Instance(
                    (x, y + size * 1.21, z),
                    (0.22 * size, 1.49 * size, 0.22 * size),
                    (0.31, 0.20, 0.12),
                    angle,
                )
            )
            slender = 0.83 + (v.tint % 5) * 0.085
            height = size * (1.77 + 0.16 * (v.tint % 3))
            crown_y = y + size * (3.05 + 0.07 * (v.tint % 3))
            parts["pine"].append(
                Instance(
                    (x, crown_y, z),
                    (size * slender, height, size * slender * 0.92),
                    (0.155 * tint, 0.335 * tint, (0.195 + 0.012 * (v.tint % 4)) * tint),
                    angle,
                )
            )
        elif v.kind == VegKind.BUSH and y > 0 and not in_patch:
            size = v.scale * 0.59 + 0.27
            for lobe in range(3):
                radius = size * (0.82 if lobe == 0 else 0.51)
                offset = 0.0 if lobe == 0 else size * 0.54
                a = angle + lobe * 2.2
                parts["rock"].append(
                    Instance(
                        (x + offset * sin(a), y + radius * 0.43, z + offset * cos(a)),
                        (radius, radius * 0.64, radius * 0.92),
                        ((0.24 + 0.012 * lobe) * tint, 0.44 * tint, 0.205 * tint),
                        a,
                    )
                )
        elif v.kind == VegKind.KELP and y < -0.18:
            size = min(-y * 0.40, v.scale * 0.65 + 0.42)
            parts["cone"].append(
                Instance(
                    (x, y + size * 0.88, z),
                    (0.15 * size, size, 0.19 * size),
                    (0.13, 0.40 * tint, 0.32),
                    angle,
                    0.19,
                )
            )
    for i in range(3800):
        half = terrain.params.size / 2
        x = (rng.random() * 2 - 1) * half
        z = (rng.random() * 2 - 1) * half
        y = terrain.surface_height(x, z)
        if y < 0.85:
            continue
        angle = 6.28 * rng.random()
        slope = terrain.sample_slope(x, z)
        if slope > 0.24 or y > 17:
            if slope > 0.55:
                continue
            size = 0.22 + 0.88 * rng.random()
            rock_tint = (0.50, 0.52, 0.54) if y > 19.0 else (0.38, 0.37, 0.30)
            parts["rock"].append(
                Instance(
                    (x, y + 0.15 * size, z),
                    (size, 0.62 * size, 0.87 * size),
                    rock_tint,
                    angle,
                )
            )
        else:
            size = 0.21 + rng.random() * 0.39
            color = (0.29 + rng.random() * 0.11, 0.48, 0.16)
            parts["grass"].append(
                Instance((x, y, z), (size, size * 1.35, size), color, angle)
            )
    for bx, bz in basins:
        floor = terrain.surface_height(bx, bz)
        for i in range(10):
            angle = i * 2.39996
            radius = 1.7 + 1.55 * ((i * 7) % 10) / 9
            x, z = bx + radius * sin(angle), bz + radius * cos(angle)
            y = terrain.surface_height(x, z)
            if not floor - 0.15 <= y <= floor + 0.28:
                continue
            height = 0.42 + 0.24 * (i % 3) / 2
            parts["cone"].append(
                Instance(
                    (x, y + height * 0.45, z),
                    (0.043, height * 0.52, 0.043),
                    (0.33, 0.42, 0.14),
                    angle,
                    0.14,
                )
            )
            parts["rock"].append(
                Instance(
                    (x + 0.07 * sin(angle), y + height * 0.98, z + 0.07 * cos(angle)),
                    (0.065, 0.095, 0.062),
                    (0.36, 0.24, 0.13),
                    angle,
                    0.14,
                )
            )
    _draw_world_props(parts, terrain, vegetation, sim, nests, basins, entrances)
    return parts


def _draw_world_props(
    parts: Parts,
    terrain: Terrain,
    vegetation: VegetationField,
    sim: LifeSimulation,
    nests: list[tuple[float, float, float]],
    basins: list[tuple[float, float]],
    entrances: set[tuple[int, int]],
) -> None:
    prop_rng = Mulberry32(terrain.params.seed ^ 0x50524F50)
    half = terrain.params.size * 0.48
    spacing = sim.habitat.step
    tree_pts = [
        (v.pos[0], v.pos[2]) for v in vegetation.instances if v.kind == VegKind.TREE
    ]

    def _clear_of_features(x: float, z: float) -> bool:
        col = (x - sim.habitat.origin) / spacing
        row = (z - sim.habitat.origin) / spacing
        cell = (round(col), round(row))
        if (cell in sim.plants or cell in entrances) and hypot(
            col - cell[0], row - cell[1]
        ) < 0.75:
            return False
        if nests and any((x - nx) ** 2 + (z - nz) ** 2 < 20.0 for nx, _, nz in nests):
            return False
        if basins and any((x - bx) ** 2 + (z - bz) ** 2 < 10.0 for bx, bz in basins):
            return False
        if tree_pts and any((x - tx) ** 2 + (z - tz) ** 2 < 3.6 for tx, tz in tree_pts):
            return False
        return True

    # 1. Alpine boulder outcrops
    outcrops = 0
    for _ in range(420):
        if outcrops >= 45:
            break
        x = (prop_rng.random() * 2 - 1) * half
        z = (prop_rng.random() * 2 - 1) * half
        y = terrain.surface_height(x, z)
        if not 15.0 <= y <= 28.0:
            continue
        slope = terrain.sample_slope(x, z)
        if not 0.06 <= slope <= 0.48:
            continue
        outcrops += 1
        base_yaw = prop_rng.random() * tau
        bw = 0.85 + prop_rng.random() * 0.70
        bh = 0.52 + prop_rng.random() * 0.40
        bd = 0.78 + prop_rng.random() * 0.57
        tone = 0.48 + prop_rng.random() * 0.08
        parts["rock"].append(
            Instance(
                (x, y + bh * 0.34, z),
                (bw, bh, bd),
                (tone, tone * 1.01, tone * 1.04),
                base_yaw,
            )
        )
        flanks = 1 + int(prop_rng.random() * 2)
        for k in range(flanks):
            ang = base_yaw + 1.4 + k * 2.1
            dist = bw * (0.65 + 0.25 * prop_rng.random())
            fx = x + sin(ang) * dist
            fz = z + cos(ang) * dist
            fy = terrain.surface_height(fx, fz)
            fs = 0.36 + prop_rng.random() * 0.42
            ft = tone - 0.04 + prop_rng.random() * 0.05
            parts["rock"].append(
                Instance(
                    (fx, fy + fs * 0.26, fz),
                    (fs * 1.15, fs * 0.65, fs * 0.92),
                    (ft, ft, ft * 1.03),
                    ang,
                )
            )

    # 2. Mossy fallen forest logs
    logs = 0
    for _ in range(650):
        if logs >= 50:
            break
        x = (prop_rng.random() * 2 - 1) * half
        z = (prop_rng.random() * 2 - 1) * half
        y = terrain.surface_height(x, z)
        if not 3.0 <= y <= 14.0:
            continue
        if terrain.sample_slope(x, z) >= 0.14:
            continue
        if not _clear_of_features(x, z):
            continue
        angle = prop_rng.random() * tau
        radius = 0.16 + prop_rng.random() * 0.08
        half_len = 0.95 + prop_rng.random() * 0.70
        ex = sin(angle) * half_len * 0.85
        ez = cos(angle) * half_len * 0.85
        y_a = terrain.surface_height(x + ex, z + ez)
        y_b = terrain.surface_height(x - ex, z - ez)
        if abs(y_a - y_b) > 0.36 or min(y_a, y_b) < 2.2:
            continue
        logs += 1
        y_log = min(y, y_a, y_b) + radius * 0.56
        parts["trunk"].append(
            Instance(
                (x, y_log, z),
                (radius, half_len, radius),
                (0.29, 0.21, 0.14),
                angle,
                pi * 0.5,
            )
        )
        for sign in (-0.42, 0.38):
            mx = x + sin(angle) * half_len * sign
            mz = z + cos(angle) * half_len * sign
            parts["rock"].append(
                Instance(
                    (mx, y_log + radius * 0.85, mz),
                    (radius * 1.15, radius * 0.55, radius * 1.45),
                    (0.22, 0.39, 0.16),
                    angle + 0.3,
                )
            )

    # 3. Riverbank and estuary reeds
    if terrain.river_edges:
        thresh = max(1, terrain.params.river_threshold)
        reeds = 0
        for idx, (first, second, flow) in enumerate(terrain.river_edges[::4]):
            if reeds >= 90:
                break
            x0, y0, z0 = terrain.vertices_flat[first]
            x1, y1, z1 = terrain.vertices_flat[second]
            y_mid = 0.5 * (y0 + y1)
            if not 0.25 <= y_mid <= 5.5:
                continue
            dx, dz = x1 - x0, z1 - z0
            span = hypot(dx, dz)
            if span < 1e-5:
                continue
            width = min(2.45, 0.36 + 0.42 * sqrt(max(0.0, flow / thresh)) + (0.85 if y_mid < 2.8 else 0.0))
            side = 1.0 if (idx & 1) == 0 else -1.0
            lat = width + 0.35 + prop_rng.random() * 0.60
            cx = 0.5 * (x0 + x1) + (dz / span) * side * lat
            cz = 0.5 * (z0 + z1) - (dx / span) * side * lat
            ry = terrain.surface_height(cx, cz)
            if not 0.15 <= ry <= y_mid + 1.4:
                continue
            reeds += 1
            for k in range(3):
                ang = k * 2.094 + prop_rng.random() * 0.5
                rx = cx + 0.18 * cos(ang)
                rz = cz + 0.18 * sin(ang)
                base_y = terrain.surface_height(rx, rz)
                if base_y < 0.10:
                    continue
                h = 0.46 + 0.26 * prop_rng.random()
                parts["cone"].append(
                    Instance(
                        (rx, base_y + h * 0.45, rz),
                        (0.042, h * 0.52, 0.042),
                        (0.30, 0.44, 0.15),
                        ang,
                        0.15,
                    )
                )
                parts["rock"].append(
                    Instance(
                        (rx + 0.05 * sin(ang), base_y + h * 0.96, rz + 0.05 * cos(ang)),
                        (0.062, 0.092, 0.058),
                        (0.36, 0.23, 0.12),
                        ang,
                        0.15,
                    )
                )
