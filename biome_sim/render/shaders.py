"""Shader sources shared by the color, shadow and object selection passes."""

SCENE_VERTEX = """
#version 330
in vec3 in_position;
in vec3 in_normal;
in vec3 offset;
in vec3 scale;
in vec3 pigment;
in vec3 pose;
uniform vec3 eye;
uniform vec3 right;
uniform vec3 up;
uniform vec3 forward;
uniform vec3 projection;
uniform vec3 sun_direction;
uniform vec3 light_right;
uniform vec3 light_up;
uniform float shadow_extent;
uniform int pass_type;
out vec3 world;
out vec3 normal;
out vec3 color;
out vec3 light_position;
flat out int object_id;
vec3 rotate(vec3 p) {
    float a = cos(pose.y), b = sin(pose.y);
    p = vec3(p.x, a * p.y + b * p.z, -b * p.y + a * p.z);
    float c = cos(pose.x), s = sin(pose.x);
    return vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}
void main() {
    world = offset + rotate(in_position * scale);
    normal = normalize(rotate(in_normal / scale));
    color = pigment;
    object_id = int(pose.z + 0.5);
    light_position = vec3(dot(world, light_right) / shadow_extent,
                          dot(world, light_up) / shadow_extent,
                          -dot(world, sun_direction) / (shadow_extent * 1.35));
    vec3 ray = world - eye;
    float d = dot(ray, forward);
    gl_Position = pass_type == 1 ? vec4(light_position, 1.0)
        : vec4(dot(ray, right) * projection.x, dot(ray, up) * projection.y,
               d * 1.0004 - 2.0004 * projection.z, d);
}
"""

SCENE_FRAGMENT = """
#version 330
uniform vec3 eye;
uniform vec3 sun_direction;
uniform vec3 haze;
uniform float sun_power;
uniform float time;
uniform float terrain_size;
uniform int terrain_grid;
uniform int mode;
uniform int pass_type;
uniform int selected_id;
uniform bool underwater;
uniform sampler2D shadow_map;
uniform sampler2D height_map;
in vec3 world;
in vec3 normal;
in vec3 color;
in vec3 light_position;
flat in int object_id;
out vec4 frag;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i+vec2(1,0)), f.x),
               mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y);
}
float shade(vec3 n) {
    vec3 uv = light_position * 0.5 + 0.5;
    if (any(lessThan(uv, vec3(0))) || any(greaterThan(uv, vec3(1)))) return 1.0;
    vec2 px = 1.0 / vec2(textureSize(shadow_map, 0));
    float bias = 0.00092 + 0.00165 * (1.0 - max(0.0, dot(n, sun_direction)));
    float total = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            total += uv.z - bias <= texture(shadow_map, uv.xy + vec2(x,y)*px).r ? 1.0 : 0.0;
        }
    }
    return total / 9.0;
}
void main() {
    if (pass_type == 1) return;
    if (pass_type == 2) {
        if (mode == 2 && underwater) discard;
        frag = vec4(float(object_id & 255), float((object_id >> 8) & 255),
                    float((object_id >> 16) & 255), 255.0) / 255.0;
        return;
    }
    vec3 n = normalize(normal);
    float distance_to_eye = length(world - eye);
    float fog = 1.0 - exp(-max(0.0, distance_to_eye - 40.0) * 0.0046);
    vec3 material = color;
    if (mode == 1) {
        float grass = noise(world.xz * 0.12);
        float grain = noise(world.xz * 3.1);
        vec3 low = mix(vec3(.16,.29,.14), vec3(.37,.49,.22), grass);
        vec3 high = vec3(.43,.46,.34);
        material = mix(low, high, max(smoothstep(13.0, 23.0, world.y), smoothstep(.12,.57,1.0-n.y)));
        material = mix(vec3(.64,.56,.36), material, smoothstep(.34, 2.25, world.y+grass*.8));
        material = mix(vec3(.045,.21,.22), material, smoothstep(-9.0, .12, world.y));
        material *= 0.92 + 0.16 * grain;
    }
    if (mode == 2) {
        vec2 uv = world.xz / terrain_size + 0.5;
        float height = -20.0;
        if (all(greaterThanEqual(uv,vec2(0))) && all(lessThanEqual(uv,vec2(1)))) {
            float g = float(terrain_grid);
            height = texture(height_map, (uv * (g - 1.0) + 0.5) / g).r;
        }
        vec2 pos = world.xz;
        float a = dot(pos, vec2(.80,.53)) * 1.4 + time*0.9;
        float b = dot(pos, vec2(-.23,.97)) * 2.1 - time*1.3;
        float c = dot(pos, vec2(.96,-.28)) * .44 - time*.48;
        float wave = 1.0 - smoothstep(.17, 1.40, max(fwidth(a), fwidth(b)));
        n = normalize(vec3(wave*(.08*cos(a)+.045*cos(c)), 1.0, wave*(.07*cos(b)-.055*cos(c))));
        vec3 view = normalize(eye - world);
        float fresnel = pow(1.0-abs(dot(view,n)), 3.0);
        float shallow = exp(-max(0.0,-height)*.27);
        vec3 ocean = mix(vec3(.034,.20,.28), vec3(.12,.52,.49), shallow);
        float shimmer = pow(max(0.0, dot(reflect(-sun_direction,n),view)), 38.0);
        float foam = (1.0 - smoothstep(.01,.60,abs(height + .23 + .27*sin(c)))) * (.37 + .63*noise(pos*.95));
        ocean = mix(ocean * (.40 + sun_power*.60), haze, .26*fresnel);
        ocean += vec3(.90,.66,.39) * shimmer * .52 * sun_power;
        ocean = mix(ocean, vec3(.74,.86,.71), foam * .58 * sun_power);
        frag = vec4(mix(ocean,haze,fog*.76), underwater ? 0.34 : 1.0);
        return;
    }
    float direct = max(0.0, dot(n,sun_direction));
    float light = .46 + .18 * max(0.0, n.y) + direct * sun_power * (.15 + .56 * shade(n));
    vec3 lit = material * light * vec3(1.08,1.03,.93);
    lit += material * vec3(.09,.14,.22) * (1.0-sun_power);
    if (object_id > 0 && object_id == selected_id) {
        float edge = pow(1.0 - max(0.0, dot(n, normalize(eye-world))), 2.5);
        lit += vec3(.34,.23,.08) * edge;
    }
    if (mode == 3) lit = mix(lit, vec3(.55,.76,.61), .45);
    frag = vec4(mix(lit, haze, fog), 1.0);
}
"""

QUAD_VERTEX = """
#version 330
out vec2 uv;
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = corner;
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""

SKY_FRAGMENT = """
#version 330
in vec2 uv;
uniform vec3 haze;
uniform vec3 ceiling;
uniform vec3 forward;
uniform vec3 right;
uniform vec3 up;
uniform vec3 projection;
uniform vec3 sun_direction;
uniform float power;
out vec4 frag;
void main() {
    vec2 screen = uv * 2.0 - 1.0;
    vec3 ray = normalize(forward + right * (screen.x / projection.x) + up * (screen.y / projection.y));
    vec3 atmosphere = mix(haze,ceiling,smoothstep(-.10,.69,ray.y));
    float sun = max(0.0,dot(ray,sun_direction));
    atmosphere += vec3(.93,.54,.21) * pow(sun,14.0) * .29 * power;
    atmosphere += vec3(1.0,.87,.54) * smoothstep(.999,.9996,sun) * power;
    frag = vec4(atmosphere,1.0);
}
"""

COMPOSITE_FRAGMENT = """
#version 330
in vec2 uv;
uniform sampler2D scene;
uniform sampler2D hud;
out vec4 frag;
void main() {
    vec4 overlay = texture(hud, vec2(uv.x, 1.0-uv.y));
    frag = vec4(mix(texture(scene,uv).rgb, overlay.rgb, overlay.a),1.0);
}
"""

RAIN_VERTEX = """
#version 330
uniform vec3 eye;
uniform vec3 right;
uniform vec3 up;
uniform vec3 forward;
uniform vec3 projection;
uniform float time;
uniform float rain;
out float visibility;
float random(vec2 p) { return fract(sin(dot(p, vec2(14.789, 49.949))) * 43758.54); }
void main() {
    int index = gl_VertexID / 2;
    vec2 tile = floor(eye.xz / 3.7) + vec2(index % 27 - 13, index / 27 - 13);
    float scatter = random(tile);
    vec2 xz = (tile + vec2(scatter, random(tile.yx + 4.5))) * 3.7;
    float ceiling = (floor(eye.y / 14.0) + 2.0) * 14.0;
    float height = ceiling - mod(time * (14.5 + scatter * 3.0) + scatter * 56.0, 56.0);
    float tip = float(gl_VertexID % 2);
    vec3 p = vec3(xz.x + height * 0.095 + tip * .065, height + tip * .70,
                  xz.y + height * 0.045 + tip * .033);
    vec3 ray = p - eye;
    float depth = dot(ray, forward);
    gl_Position = vec4(dot(ray,right) * projection.x,dot(ray,up) * projection.y,
                       depth * 1.0004 - 2.0004 * projection.z,depth);
    visibility = rain * (1.0 - smoothstep(26.0, 57.0, length(ray))) * smoothstep(1.0, 4.5, depth) * (.20 + tip * .17);
}
"""

RAIN_FRAGMENT = """
#version 330
in float visibility;
out vec4 frag;
void main() { frag = vec4(.75, .88, 1.0, visibility); }
"""
