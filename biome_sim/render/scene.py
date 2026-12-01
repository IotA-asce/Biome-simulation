"""OpenGL passes for the depth-tested biome and its observer HUD."""

from __future__ import annotations

from array import array
from math import cos, sin, tau

import moderngl as gl
import pygame

from biome_sim.life import LifeSimulation
from biome_sim.rainwater import BASIN_RADIUS
from biome_sim.render import shaders
from biome_sim.render.camera import CameraFrame
from biome_sim.render.mesh import (
    Instance,
    beak_mesh,
    bird_body,
    brush_tail,
    cone,
    conifer_crown,
    ear_blade,
    fin_blade,
    fish_body,
    fish_tail,
    grass_tuft,
    limb_taper,
    mammal_torso,
    normalize,
    plane,
    pool_disc,
    river_mesh,
    snout_wedge,
    sphere,
    tail_fan,
    terrain_mesh,
    wing_inner,
    wing_mesh,
    wing_outer,
)
from biome_sim.render.models import (
    Parts,
    life_geometry,
    shelter_geometry,
    vegetation_geometry,
)
from biome_sim.terrain.terrain import Terrain
from biome_sim.vegetation.vegetation import VegetationField
from biome_sim.weather import (
    DAY_CYCLE_SECONDS,
    SEASON_LENGTH,
    Weather,
    daylight,
    lightning_intensity,
)


class Batch:
    def __init__(self, ctx: gl.Context, program: gl.Program, mesh: tuple[array, array]):
        vertices, indices = mesh
        self.vertices = ctx.buffer(vertices.tobytes())
        self.indices = ctx.buffer(indices.tobytes())
        self.instances = ctx.buffer(reserve=52, dynamic=True)
        self.count = 0
        self.vao = ctx.vertex_array(
            program,
            [
                (self.vertices, "3f 3f", "in_position", "in_normal"),
                (
                    self.instances,
                    "3f 3f 3f 4f /i",
                    "offset",
                    "scale",
                    "pigment",
                    "pose",
                ),
            ],
            self.indices,
        )

    def upload(self, instances: list[Instance]) -> None:
        self.count = len(instances)
        if not instances:
            return
        data = array(
            "f", (value for instance in instances for value in instance.packed())
        )
        if len(data) * 4 > self.instances.size:
            self.instances.orphan(len(data) * 4)
        self.instances.write(data)

    def draw(self) -> None:
        if self.count:
            self.vao.render(instances=self.count)

    def release(self) -> None:
        self.vao.release()
        self.vertices.release()
        self.indices.release()
        self.instances.release()


class Scene:
    def __init__(self, ctx: gl.Context):
        self.ctx = ctx
        self.program = ctx.program(
            vertex_shader=shaders.SCENE_VERTEX, fragment_shader=shaders.SCENE_FRAGMENT
        )
        self.sky = ctx.program(
            vertex_shader=shaders.QUAD_VERTEX, fragment_shader=shaders.SKY_FRAGMENT
        )
        self.compose = ctx.program(
            vertex_shader=shaders.QUAD_VERTEX,
            fragment_shader=shaders.COMPOSITE_FRAGMENT,
        )
        self.rain_program = ctx.program(
            vertex_shader=shaders.RAIN_VERTEX, fragment_shader=shaders.RAIN_FRAGMENT
        )
        self.rain_lines = ctx.vertex_array(self.rain_program, [])
        self.sky_quad = ctx.vertex_array(self.sky, [])
        self.compose_quad = ctx.vertex_array(self.compose, [])
        self.compose["scene"].value = 0
        self.compose["hud"].value = 1
        self.program["shadow_map"].value = 2
        self.program["height_map"].value = 3
        self.shadow_texture = ctx.depth_texture((3072, 3072))
        self.shadow_texture.compare_func = "<="
        self.shadow_texture.repeat_x = self.shadow_texture.repeat_y = False
        self.shadow_texture.filter = (gl.LINEAR, gl.LINEAR)
        self.shadow = ctx.framebuffer(depth_attachment=self.shadow_texture)
        self.leaf_cover = 1.0
        self._shadow_frame: tuple[float, bool, bool, float, float] | None = None
        self.ctx.gc_mode = "auto"
        self.meshes = {
            "body": sphere(),
            "rock": sphere(6, 4),
            "cone": cone(0.035, 6),
            "pine": conifer_crown(),
            "broadleaf": sphere(8, 5),
            "grass": grass_tuft(),
            "trunk": cone(0.72, 7),
        }
        self.static = {
            key: Batch(ctx, self.program, mesh) for key, mesh in self.meshes.items()
        }
        self.dynamic = {
            key: Batch(ctx, self.program, self.meshes[key])
            for key in ("body", "cone", "rock", "grass")
        }
        self.dynamic["wing_left"] = Batch(ctx, self.program, wing_mesh(-1))
        self.dynamic["wing_right"] = Batch(ctx, self.program, wing_mesh(1))
        self.dynamic["fish_body"] = Batch(ctx, self.program, fish_body())
        self.dynamic["fish_tail"] = Batch(ctx, self.program, fish_tail())
        self.dynamic["fin_blade"] = Batch(ctx, self.program, fin_blade())
        self.dynamic["bird_body"] = Batch(ctx, self.program, bird_body())
        self.dynamic["wing_inner_left"] = Batch(ctx, self.program, wing_inner(-1))
        self.dynamic["wing_inner_right"] = Batch(ctx, self.program, wing_inner(1))
        self.dynamic["wing_outer_left"] = Batch(ctx, self.program, wing_outer(-1))
        self.dynamic["wing_outer_right"] = Batch(ctx, self.program, wing_outer(1))
        self.dynamic["tail_fan"] = Batch(ctx, self.program, tail_fan())
        self.dynamic["beak"] = Batch(ctx, self.program, beak_mesh())
        self.dynamic["mammal_torso"] = Batch(ctx, self.program, mammal_torso())
        self.dynamic["snout"] = Batch(ctx, self.program, snout_wedge())
        self.dynamic["ear"] = Batch(ctx, self.program, ear_blade())
        self.dynamic["brush_tail"] = Batch(ctx, self.program, brush_tail())
        self.dynamic["limb"] = Batch(ctx, self.program, limb_taper())
        self.shelters = {
            key: Batch(ctx, self.program, self.meshes[key]) for key in ("body", "rock")
        }
        self.water = Batch(ctx, self.program, plane())
        self.pools = Batch(ctx, self.program, pool_disc())
        self.ground: Batch | None = None
        self.height_map: gl.Texture | None = None
        self.color: gl.Texture | None = None
        self.depth: gl.Renderbuffer | None = None
        self.target: gl.Framebuffer | None = None
        self.hud: gl.Texture | None = None
        self.rivers: Batch | None = None

    def load_world(
        self, terrain: Terrain, vegetation: VegetationField, sim: LifeSimulation
    ) -> None:
        self._shadow_frame = None
        if self.ground is not None:
            self.ground.release()
        if self.height_map is not None:
            self.height_map.release()
        if self.rivers is not None:
            self.rivers.release()
            self.rivers = None
        if terrain.river_edges:
            self.rivers = Batch(self.ctx, self.program, river_mesh(terrain))
            self.rivers.upload([Instance((0, 0, 0), (1, 1, 1), (0.11, 0.44, 0.56))])
        self.ground = Batch(self.ctx, self.program, terrain_mesh(terrain))
        self.ground.upload([Instance((0, 0, 0), (1, 1, 1), (0.3, 0.4, 0.24))])
        parts = vegetation_geometry(terrain, vegetation, sim)
        self._upload(self.static, parts)
        self._upload(self.shelters, shelter_geometry(sim, terrain))
        span = max(1250.0, terrain.params.size * 3.2)
        self.water.upload([Instance((0, 0, 0), (span, 1, span), (0.1, 0.4, 0.5))])
        grid = terrain.params.grid
        self.height_map = self.ctx.texture(
            (grid, grid),
            1,
            array("f", (p[1] for p in terrain.vertices_flat)).tobytes(),
            dtype="f4",
        )
        self.height_map.filter = (gl.LINEAR, gl.LINEAR)
        self.height_map.repeat_x = self.height_map.repeat_y = False
        self.program["terrain_size"].value = terrain.params.size
        self.program["terrain_grid"].value = grid
        self.program["shadow_extent"].value = terrain.params.size * 0.64

    @staticmethod
    def _upload(batches: dict[str, Batch], parts: Parts) -> None:
        for name, batch in batches.items():
            batch.upload(parts.get(name, []))

    def _allocate(self, scene_size: tuple[int, int], window: tuple[int, int]) -> None:
        if self.color is None or self.color.size != scene_size:
            if self.target is not None:
                self.target.release()
                self.color.release()
                self.depth.release()
            self.color = self.ctx.texture(scene_size, 4)
            self.color.filter = (gl.LINEAR, gl.LINEAR)
            self.color.repeat_x = self.color.repeat_y = False
            self.depth = self.ctx.depth_renderbuffer(scene_size)
            self.target = self.ctx.framebuffer(self.color, self.depth)
        if self.hud is None or self.hud.size != window:
            if self.hud is not None:
                self.hud.release()
            self.hud = self.ctx.texture(window, 4)
            self.hud.filter = (gl.LINEAR, gl.LINEAR)
            self.hud.repeat_x = self.hud.repeat_y = False

    def _camera(self, frame: CameraFrame, time: float, weather: Weather) -> None:
        projection = (2 * frame.f / frame.w, 2 * frame.f / frame.h, frame.near)
        phase = (time / DAY_CYCLE_SECONDS) * tau + 1.0
        sun_level = daylight(time)
        sun_power = sun_level * (1 - 0.64 * weather.rain)
        wind = 0.62 + 0.48 * weather.rain + 0.16 * weather.dry
        sun = normalize(
            -0.62 + 0.17 * cos(phase),
            0.38 + 0.31 * sin(phase),
            0.50 + 0.16 * cos(phase),
        )
        light_right = normalize(sun[2], 0.0, -sun[0])
        light_up = (
            sun[1] * light_right[2],
            sun[2] * light_right[0] - sun[0] * light_right[2],
            -sun[1] * light_right[0],
        )
        color_ratio = 0.17 + sun_power * 0.83
        haze = tuple(
            a + b * color_ratio
            for a, b in zip((0.115, 0.145, 0.24), (0.56, 0.54, 0.46))
        )
        ceiling = tuple(
            a + b * color_ratio for a, b in zip((0.042, 0.07, 0.14), (0.19, 0.40, 0.55))
        )
        haze = tuple(
            a + (b - a) * weather.rain * 0.65 for a, b in zip(haze, (0.40, 0.48, 0.48))
        )
        ceiling = tuple(
            a + (b - a) * weather.rain * 0.82
            for a, b in zip(ceiling, (0.31, 0.38, 0.43))
        )
        for name, value in (
            ("eye", frame.cam_pos),
            ("right", frame.right),
            ("up", frame.up),
            ("forward", frame.forward),
            ("projection", projection),
            ("time", time),
            ("rain", weather.rain),
            ("wind", wind),
        ):
            self.rain_program[name].value = value
        for program in (self.program, self.sky):
            program["right"].value = frame.right
            program["up"].value = frame.up
            program["forward"].value = frame.forward
            program["projection"].value = projection
            program["sun_direction"].value = sun
            program["haze"].value = haze
        self.sky["ceiling"].value = ceiling
        self.sky["power"].value = sun_power
        self.sky["cloud_time"].value = time
        self.sky["daylight_level"].value = sun_level
        self.sky["rain_strength"].value = weather.rain
        self.sky["submerged"].value = frame.cam_pos[1] < -0.25
        season_phase = tau * time / SEASON_LENGTH
        frost = max(0.0, -sin(season_phase) - 0.58) / 0.42
        flash = lightning_intensity(time, weather.rain)
        self.sky["frost"].value = frost
        self.sky["lightning"].value = flash
        cover = max(0.0, min(1.0, (sin(season_phase - 0.27) + 0.87) / 0.82))
        self.leaf_cover = cover * cover * (3 - 2 * cover)
        self.program["leaf_cover"].value = max(self.leaf_cover, 0.06)
        self.program["autumn"].value = max(0.0, -cos(season_phase - 0.15)) ** 2.3
        self.program["frost"].value = frost
        self.program["lightning"].value = flash
        self.program["daylight_level"].value = sun_level
        self.program["wind"].value = wind
        self.program["soil_shift"].value = weather.moisture_delta
        self.program["rain_strength"].value = weather.rain
        self.program["eye"].value = frame.cam_pos
        self.program["light_right"].value = light_right
        self.program["light_up"].value = light_up
        self.program["sun_power"].value = sun_power
        self.program["time"].value = time

    def _world(self, show_vegetation: bool) -> None:
        self.program["mode"].value = 1
        self.program["foliage"].value = 0.0
        self.ground.draw()
        self.program["mode"].value = 0
        if show_vegetation:
            foliage_bend = {
                "pine": 0.37,
                "broadleaf": 0.26,
                "cone": 0.19,
                "grass": 0.46,
            }
            materials = {"trunk": 5, "broadleaf": 6}
            for kind, batch in self.static.items():
                if kind == "broadleaf" and self.leaf_cover <= 0.06:
                    continue
                self.program["foliage"].value = foliage_bend.get(kind, 0.0)
                self.program["mode"].value = materials.get(kind, 0)
                batch.draw()
            self.program["mode"].value = 0
            self.program["foliage"].value = 0.0
        for batch in self.shelters.values():
            batch.draw()
        for name, batch in self.dynamic.items():
            self.program["foliage"].value = 0.22 if name == "grass" else 0.0
            batch.draw()
        self.program["foliage"].value = 0.0

    def _draw_pools(self, sim: LifeSimulation) -> None:
        water = []
        for cell, basin in sim.pools.basins.items():
            if basin.fill < 0.04:
                continue
            x, z = sim.habitat.position(cell)
            y = basin.water_surface
            water.append(
                Instance((x, y, z), (BASIN_RADIUS, 1, BASIN_RADIUS), (0.10, 0.30, 0.27))
            )
        if water:
            self.program["mode"].value = 4
            self.pools.upload(water)
            self.pools.draw()

    def _water(self) -> None:
        self.program["mode"].value = 2
        self.water.draw()

    def render(
        self,
        terrain: Terrain,
        sim: LifeSimulation,
        frame: CameraFrame,
        elapsed: float,
        window: tuple[int, int],
        scale: float,
        selected: int | None,
        *,
        show_vegetation: bool,
        underwater: bool,
        wireframe: bool,
        pick: tuple[int, int] | None = None,
    ) -> int | None:
        # All three render passes use identical geometry and the same interpolated pose.
        size = (max(1, round(window[0] * scale)), max(1, round(window[1] * scale)))
        self._allocate(size, window)
        show_fish = underwater or frame.cam_pos[1] < 0
        time = sim.time + elapsed
        view_focus = (
            frame.cam_pos[0] + frame.forward[0] * 18.0,
            frame.cam_pos[2] + frame.forward[2] * 18.0,
        )
        self._upload(
            self.dynamic,
            life_geometry(
                sim,
                terrain,
                elapsed,
                underwater=show_fish,
                selected=selected,
                focus_xz=view_focus,
            ),
        )
        self._camera(frame, time, sim.weather)
        self.program["selected_id"].value = selected or 0
        self.program["underwater"].value = underwater
        self.hud.use(1)
        self.height_map.use(3)
        self.shadow_texture.use(2)
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.ctx.depth_func = "<="
        picked = None
        if pick is not None:
            self.target.use()
            self.target.clear(0, 0, 0, 0)
            self.program["pass_type"].value = 2
            self._world(show_vegetation)
            self._water()
            x = max(0, min(size[0] - 1, int(pick[0] * size[0] / window[0])))
            y = max(
                0, min(size[1] - 1, size[1] - 1 - int(pick[1] * size[1] / window[1]))
            )
            raw = self.target.read(viewport=(x, y, 1, 1), components=3, alignment=1)
            picked = int.from_bytes(raw, "little") or None
            self.program["selected_id"].value = picked or 0

        shadow_frame = (
            time,
            show_vegetation,
            show_fish,
            sim.weather.rain,
            sim.weather.dry,
        )
        if self._shadow_frame != shadow_frame:
            # Bind a different texture while writing the shadow attachment.
            self.height_map.use(2)
            self.shadow.use()
            self.shadow.clear(depth=1.0)
            self.program["pass_type"].value = 1
            self._world(show_vegetation)
            self._shadow_frame = shadow_frame
        self.shadow_texture.use(2)
        self.target.use()
        self.target.clear()
        self.ctx.disable(gl.DEPTH_TEST)
        self.sky_quad.render(vertices=3)
        self.ctx.enable(gl.DEPTH_TEST)
        self.program["pass_type"].value = 0
        self._world(show_vegetation)
        if self.rivers is not None:
            self.program["mode"].value = 4
            self.rivers.draw()
            self.program["mode"].value = 0
        self._draw_pools(sim)
        if wireframe:
            self.program["mode"].value = 3
            self.ctx.wireframe = True
            self.ground.draw()
            self.ctx.wireframe = False
        if underwater:
            self.ctx.enable(gl.BLEND)
            self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        self._water()
        if sim.weather.rain > 0.04 and frame.cam_pos[1] > 0:
            self.ctx.enable(gl.BLEND)
            self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
            self.rain_lines.render(mode=gl.LINES, vertices=2 * 27 * 27)
        return picked

    def present(self, surface: pygame.Surface) -> None:
        self.hud.write(pygame.image.tobytes(surface, "RGBA"))
        self.color.use(0)
        self.hud.use(1)
        screen = self.ctx.detect_framebuffer(0)
        screen.use()
        self.ctx.enable_only(0)
        self.compose_quad.render(vertices=3)
