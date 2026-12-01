"""Shader sources shared by the color, shadow and object selection passes."""

SCENE_VERTEX = """
#version 330
in vec3 in_position;
in vec3 in_normal;
in vec3 offset;
in vec3 scale;
in vec3 pigment;
in vec4 pose;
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
uniform float time;
uniform float wind;
uniform float foliage;
uniform float leaf_cover;
uniform int mode;
out vec3 world;
out vec3 local_position;
out vec3 normal;
out vec3 color;
out vec3 light_position;
flat out int object_id;
vec3 rotate(vec3 p) {
    if (pose.w != 0.0) {
        float r = cos(pose.w), s = sin(pose.w);
        p = vec3(r*p.x-s*p.y,s*p.x+r*p.y,p.z);
    }
    float a = cos(pose.y), b = sin(pose.y);
    p = vec3(p.x, a * p.y + b * p.z, -b * p.y + a * p.z);
    float c = cos(pose.x), s = sin(pose.x);
    return vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}
void main() {
    vec3 shape_scale = scale;
    if (mode == 6) {
        shape_scale *= vec3(leaf_cover, .36+.64*leaf_cover, leaf_cover);
    }
    world = offset + rotate(in_position * shape_scale);
    local_position = in_position;
    normal = normalize(rotate(in_normal / shape_scale));
    if (foliage > 0.0) {
        float tip = pow(clamp(0.5 + 0.5 * in_position.y, 0.0, 1.0), 2.0);
        float gust = .63 * sin(time * 1.27 + dot(offset.xz,vec2(.123,.149)))
                   + .37 * sin(time * 2.85 + dot(offset.xz,vec2(-.35,.22)));
        vec2 deflection = vec2(.78,.53) * gust * tip * foliage * wind;
        world.xz += deflection;
        normal = normalize(normal - vec3(deflection.x, 0.0, deflection.y) * .12);
    }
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
uniform float daylight_level;
uniform float soil_shift;
uniform float rain_strength;
uniform float lightning;
uniform float autumn;
uniform float frost;
uniform float foliage;
uniform float time;
uniform float terrain_size;
uniform int terrain_grid;
uniform int mode;
uniform int pass_type;
uniform int selected_id;
uniform bool underwater;
uniform sampler2DShadow shadow_map;
uniform sampler2D height_map;
in vec3 world;
in vec3 local_position;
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
float detail_noise(vec2 p) {
    vec2 gradient = fwidth(p);
    float detail = 1.0 - smoothstep(.33, 1.10, max(gradient.x, gradient.y));
    return mix(.5, noise(p), detail);
}
float shade(vec3 n) {
    vec3 uv = light_position * 0.5 + 0.5;
    if (any(lessThan(uv, vec3(0))) || any(greaterThan(uv, vec3(1)))) return 1.0;
    vec2 px = 1.0 / vec2(textureSize(shadow_map, 0));
    float bias = 0.00044 + 0.00112 * (1.0 - max(0.0, dot(n, sun_direction)));
    float depth = uv.z - bias;
    float total = texture(shadow_map, vec3(uv.xy,depth)) * 2.0;
    total += texture(shadow_map, vec3(uv.xy + vec2(.57,1.62)*px,depth));
    total += texture(shadow_map, vec3(uv.xy + vec2(-1.55,.59)*px,depth));
    total += texture(shadow_map, vec3(uv.xy + vec2(-.53,-1.60)*px,depth));
    total += texture(shadow_map, vec3(uv.xy + vec2(1.59,-.55)*px,depth));
    return total / 6.0;
}
float caustic_cell(vec2 p, float t) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    float d1 = 8.0, d2 = 8.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 g = vec2(float(x), float(y));
            float h = hash(i + g);
            vec2 o = 0.5 + 0.42 * sin(t * (0.75 + 0.4 * h) + 6.28318 * vec2(h, fract(h * 17.3)));
            float d = length(g + o - f);
            if (d < d1) { d2 = d1; d1 = d; }
            else if (d < d2) { d2 = d; }
        }
    }
    return pow(clamp(1.0 - (d2 - d1) * 1.45, 0.0, 1.0), 2.6);
}
float caustic_web(vec2 p, float t) {
    vec2 warp = 0.35 * vec2(sin(p.y * 0.55 + t * 0.6), cos(p.x * 0.48 - t * 0.5));
    float c1 = caustic_cell((p + warp) * 0.46, t);
    float c2 = caustic_cell((p - warp * 0.7) * 0.72 + vec2(3.1, 1.7), -t * 0.85);
    return clamp(0.65 * c1 + 0.45 * c2, 0.0, 1.0);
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
    float fog = 1.0 - exp(-max(0.0, distance_to_eye - 85.0) * 0.0022);
    vec3 material = color;
    if (mode == 1) {
        vec2 p = world.xz;
        float broad = noise(p * .068);
        float grass = detail_noise(p * .82);
        float grains = detail_noise(p * 4.3);
        float steepness = 1.0 - max(0.0, n.y);
        float stone_mix = max(smoothstep(19.5, 29.0, world.y),
                              smoothstep(.12, .42, steepness + .09 * (broad - .5)));
        vec3 lush_plain = mix(vec3(.14, .265, .105), vec3(.34, .47, .20), broad);
        vec3 highland_meadow = mix(vec3(.24, .34, .165), vec3(.41, .45, .24), broad);
        vec3 fertile = mix(lush_plain, highland_meadow, smoothstep(7.5, 16.5, world.y));
        fertile *= .88 + .22 * grass + .075 * grains;
        fertile = mix(fertile, fertile * vec3(1.26, 1.035, .67), autumn * .68);
        vec3 soil = mix(vec3(.25, .22, .14), vec3(.40, .36, .24), grass);
        float bare = smoothstep(.52, .79, grass * .45 + broad * .55);
        vec3 low = mix(fertile, soil, bare * .62);
        float seams = detail_noise(vec2(p.x * .42 + p.y * .06, world.y * 1.1 + p.y * .25));
        float strata = .86 + .14 * sin(world.y * 1.9 + seams * 2.4);
        vec3 sed_rock = mix(vec3(.30, .27, .22), vec3(.52, .46, .35), broad) * strata;
        vec3 granite = mix(vec3(.36, .36, .37), vec3(.56, .55, .53), broad);
        vec3 rock = mix(sed_rock, granite, smoothstep(16.0, 25.0, world.y));
        rock *= .86 + .20 * seams + .08 * grains;
        material = mix(low, rock, stone_mix);
        float beach = 1.0 - smoothstep(.38, 2.25, world.y + .42 * (broad - .5) + .24 * (grass - .5));
        vec3 sand = mix(vec3(.34, .29, .20), vec3(.68, .60, .39), .73 + .20 * grass);
        sand *= .87 + grains * .22;
        material = mix(material, sand, beach * (1.0 - .62 * stone_mix));
        vec3 seabed = mix(vec3(.052, .155, .165), vec3(.15, .29, .27), broad);
        material = mix(seabed, material, smoothstep(-7.2, .18, world.y));
        float alpine_snow = smoothstep(24.5, 31.0, world.y + 2.8 * (broad - .5))
                          * smoothstep(.50, .78, n.y);
        float winter_snow = frost * smoothstep(4.5, 16.0, world.y + 3.0 * (broad - .5))
                          * smoothstep(.50, .82, n.y) * (.58 + .34 * grass);
        float snow_cover = max(alpine_snow * .88, winter_snow * .82);
        material = mix(material, vec3(.84, .89, .94), snow_cover);
        float wetness = max(0.0, soil_shift) * smoothstep(.2, 2.5, world.y);
        float dryness = max(0.0, -soil_shift) * smoothstep(.3, 2.2, world.y);
        material = mix(material, material * vec3(.62, .76, .81), wetness * 3.4);
        material = mix(material, material * vec3(1.18, .96, .68), dryness * 3.2);
    } else if (mode == 5) {
        vec2 bark = vec2(atan(local_position.x,local_position.z)*4.8,world.y*.67);
        float ridges = detail_noise(bark);
        float mottling = detail_noise(world.xz*.83+vec2(world.y*.78));
        material *= .75 + .32*ridges + .16*mottling;
        float moss = (1.0-smoothstep(-.91,-.42,local_position.y)) * max(0.0,mottling-.2);
        material = mix(material,vec3(.23,.29,.125),moss);
    } else if (mode == 6) {
        float leaves = detail_noise(world.xz*3.5 + vec2(world.y*2.55));
        vec3 gold = mix(vec3(.57,.28,.071),vec3(.69,.52,.137),.22+.68*leaves);
        material = mix(color,gold,autumn*.96);
        material *= .82 + leaves*.31;
    } else if (foliage > 0.0) {
        float foliage_pattern = detail_noise(world.xz * 3.3 + vec2(world.y * 1.6));
        material *= .84 + .29 * foliage_pattern;
        material += vec3(.023,.028,.010) * max(0.0,n.y);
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
        float gloss = mix(38.0, 15.0, rain_strength);
        float shimmer = pow(max(0.0, dot(reflect(-sun_direction,n),view)), gloss) * (1.0 - .72*rain_strength);
        float foam = (1.0 - smoothstep(.01,.60,abs(height + .23 + .27*sin(c)))) * (.37 + .63*noise(pos*.95));
        float lap = sin(height * 5.2 - time * 1.95 + noise(pos * 0.45) * 2.2);
        float crest = smoothstep(0.45, 0.92, lap) * (1.0 - smoothstep(0.02, 1.15, max(0.0, -height)));
        foam = clamp(foam + crest * 0.42, 0.0, 1.0);
        ocean = mix(ocean * (.40 + sun_power*.60), haze, .26*fresnel);
        ocean += vec3(.90,.66,.39) * shimmer * .52 * sun_power;
        ocean = mix(ocean, vec3(.74,.86,.71), foam * .58 * sun_power);
        float horizon = max(fog*.75, smoothstep(240.0, 780.0, distance_to_eye));
        frag = vec4(mix(ocean,haze,horizon), underwater ? 0.34 : 1.0);
        return;
    }
    if (mode == 4) {
        vec2 uv = world.xz / terrain_size + 0.5;
        float g = float(terrain_grid);
        float floor = texture(height_map, (uv * (g - 1.0) + 0.5) / g).r;
        float depth = max(0.0, world.y-floor);
        vec2 p = world.xz;
        vec2 flow_vec = n.xz;
        float flow_mag = length(flow_vec);
        float foam = 0.0;
        float streak = 0.0;
        if (flow_mag > 0.02) {
            vec2 flow_dir = flow_vec / flow_mag;
            vec2 cross_dir = vec2(-flow_dir.y, flow_dir.x);
            float rapid = smoothstep(0.32, 0.60, flow_mag);
            float along = dot(p, flow_dir) - time * (1.65 + 2.6 * rapid);
            float across = dot(p, cross_dir);
            float wave_a = cos(along * 3.4 + sin(across * 2.2) * 0.7);
            float wave_b = sin(across * 4.0 - along * 1.7);
            vec2 grad = flow_dir * (0.042 * wave_a) + cross_dir * (0.030 * wave_b);
            n = normalize(vec3(grad.x, 1.0, grad.y));
            float advect = noise(p * 1.65 - flow_dir * time * (1.8 + 1.4 * rapid));
            streak = smoothstep(0.52, 0.88, advect * 0.55 + detail_noise(vec2(across * 1.8, along * 0.45)) * 0.45);
            float churn = 0.6 * noise(p * 3.1 - flow_dir * time * 3.1) + 0.4 * detail_noise(vec2(across * 2.6, along * 1.4));
            float bank_foam = (1.0 - smoothstep(0.01, 0.12, depth)) * 0.18;
            foam = clamp(
                rapid * smoothstep(0.50, 0.84, churn) * 0.75 + bank_foam * (0.30 + 0.70 * rapid),
                0.0,
                0.68
            );
        } else {
            float wave_x = 0.035*cos(p.x*3.1+p.y*1.2-time*1.6);
            float wave_z = 0.035*sin(p.y*3.7-p.x*.7+time*1.2);
            n = normalize(vec3(wave_x,1.0,wave_z));
        }
        vec3 view = normalize(eye-world);
        float grazing = pow(1.0-abs(dot(view,n)), 3.0);
        float glitter = pow(max(0.0, dot(reflect(-sun_direction,n),view)), 39.0);
        float shallow = 1.0-smoothstep(.01,.26,depth);
        vec3 bank = vec3(.36,.35,.21)*(0.83+0.20*noise(p*4.0));
        vec3 pool = mix(color,bank,shallow*.68)*(.56+.36*sun_power);
        pool = mix(pool, pool * vec3(.88, 1.04, 1.08) + vec3(.04, .06, .08), streak * .26);
        pool = mix(pool, haze, .16+.45*grazing);
        pool = mix(pool, vec3(.86, .92, .95) * (.68 + .32 * sun_power), foam * .72);
        pool += vec3(.85,.78,.56)*glitter*.76*sun_power;
        frag = vec4(mix(pool,haze,fog),1.0);
        return;
    }
    float direct = max(0.0, dot(n,sun_direction));
    float cloud_mask = smoothstep(0.56, 0.84, noise(world.xz * 0.018 + vec2(time * 0.042, -time * 0.025)));
    float cloud_shadow = mix(1.0, 0.72, cloud_mask * (0.55 + 0.45 * rain_strength));
    float golden = smoothstep(0.06, 0.32, sun_direction.y) * (1.0 - smoothstep(0.32, 0.62, sun_direction.y)) * (1.0 - 0.7 * rain_strength);
    vec3 sun_tint = mix(vec3(1.08, 1.03, .93), vec3(1.22, 0.98, 0.78), golden * 0.65);
    float light = .46 + .18 * max(0.0, n.y) + direct * sun_power * cloud_shadow * (.15 + .56 * shade(n));
    vec3 lit = material * light * sun_tint;
    lit += material * vec3(.09,.14,.22) * (1.0-sun_power);
    lit *= .66 + .34 * sqrt(daylight_level);
    lit += material * vec3(.42,.52,.68) * lightning * (0.35 + 0.65 * max(0.0, n.y));
    if (object_id > 0 && object_id == selected_id) {
        float edge = pow(1.0 - max(0.0, dot(n, normalize(eye-world))), 2.5);
        lit += vec3(.34,.23,.08) * edge;
    }
    if (mode == 3) lit = mix(lit, vec3(.55,.76,.61), .45);
    float caustics = caustic_web(world.xz, time) * exp(min(0.0, world.y) * .15) * (.28 + .72 * max(0.0, n.y)) * sun_power;
    if (underwater && eye.y >= -.25 && world.y < -.04 && world.y > -6.5) {
        lit += vec3(.08, .17, .16) * caustics * .65;
    }
    if (eye.y < -.25 && world.y < 0.0) {
        lit += vec3(.14, .27, .26) * caustics;
        float depth_fog = 1.0 - exp(-distance_to_eye * .030);
        frag = vec4(mix(lit * vec3(.68,.95,1.08), vec3(.045,.22,.26), depth_fog), 1.0);
        return;
    }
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
uniform float daylight_level;
uniform float cloud_time;
uniform float rain_strength;
uniform float frost;
uniform float lightning;
uniform bool submerged;
out vec4 frag;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float layered_noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1,0)), f.x),
               mix(hash(i + vec2(0,1)), hash(i + vec2(1,1)), f.x), f.y);
}
void main() {
    vec2 screen = uv * 2.0 - 1.0;
    vec3 ray = normalize(forward + right * (screen.x / projection.x) + up * (screen.y / projection.y));
    if (submerged) {
        vec3 base_sea = mix(vec3(.029,.115,.147),vec3(.10,.33,.37),smoothstep(-.65,.54,ray.y));
        float shaft = layered_noise(vec2(atan(ray.z, ray.x) * 6.0 + cloud_time * .14, ray.y * 2.5));
        float sun_rays = pow(clamp(shaft, 0.0, 1.0), 2.2) * smoothstep(-0.15, 0.75, ray.y) * power * (1.0 - 0.65 * rain_strength);
        frag = vec4(base_sea + vec3(.14, .28, .26) * sun_rays * .45, 1.0);
        return;
    }
    vec3 atmosphere = mix(haze,ceiling,smoothstep(-.10,.67,ray.y));
    float sun = max(0.0,dot(ray,sun_direction));
    float dusk = smoothstep(.13,.35,daylight_level) * (1.0 - smoothstep(.40,.70,daylight_level));
    atmosphere += vec3(.82,.41,.17) * pow(sun,13.0) * (.26 * power + .37 * dusk);
    atmosphere += vec3(.92,.48,.22) * pow(1.0 - clamp(ray.y, 0.0, 1.0), 4.0) * dusk * (.45 + .55 * pow(sun, 2.0)) * (1.0 - .65 * rain_strength) * .42;
    atmosphere += vec3(1.0,.87,.54) * smoothstep(.999,.99967,sun) * power * (1.0-.90*rain_strength);
    if (ray.y > .01) {
        float bow_window = smoothstep(.06, .24, rain_strength) * (1.0 - smoothstep(.68, .94, rain_strength)) * smoothstep(.08, .30, power);
        if (bow_window > .005) {
            float anti_angle = acos(clamp(dot(ray, -sun_direction), -1.0, 1.0));
            float bt = clamp((anti_angle - 0.707) / 0.052, 0.0, 1.0);
            float primary = sin(bt * 3.1415926) * step(0.707, anti_angle) * step(anti_angle, 0.759);
            float bt2 = clamp((anti_angle - 0.866) / 0.048, 0.0, 1.0);
            float secondary = sin(bt2 * 3.1415926) * step(0.866, anti_angle) * step(anti_angle, 0.914) * 0.28;
            vec3 spec = clamp(0.55 + 0.45 * cos(6.28318 * (vec3(0.0, 0.33, 0.67) + (1.0 - bt) * 0.78)), 0.0, 1.0);
            atmosphere += spec * (primary + secondary) * bow_window * smoothstep(.01, .16, ray.y) * 0.34;
        }
        float night = 1.0 - smoothstep(.08,.25,daylight_level);
        if (night > .01) {
            vec2 angles = vec2(atan(ray.z,ray.x), asin(clamp(ray.y,0.0,1.0))) * vec2(67.0,79.0);
            vec2 cell = floor(angles);
            float seed = hash(cell + vec2(7.7,11.8));
            float star = (1.0 - smoothstep(.02,.16,length(fract(angles)-.5))) * step(.982,seed);
            float twinkle = .69 + .31 * sin(cloud_time*2.1 + seed*247.0);
            vec3 moon_dir = normalize(vec3(-sun_direction.x,.43,-sun_direction.z));
            float facing_moon = max(0.0,dot(ray,moon_dir));
            vec3 moon_glow = vec3(.57,.69,.88) * (.06*pow(facing_moon,53.0) + .50*smoothstep(.99924,.99955,facing_moon));
            float gal = abs(dot(ray, normalize(vec3(0.52, 0.38, -0.76))));
            float mw = exp(-gal * gal * 18.0) * (0.45 + 0.55 * layered_noise(ray.xz / (ray.y + 0.35) * 3.2)) * smoothstep(0.05, 0.38, ray.y);
            float m_slot = floor(cloud_time / 16.0);
            float m_t = mod(cloud_time, 16.0);
            float streak = 0.0;
            if (m_t < 1.05 && ray.y > 0.18) {
                float a0 = hash(vec2(m_slot, 3.1)) * 6.28318;
                float e0 = 0.36 + 0.36 * hash(vec2(m_slot, 9.7));
                vec3 m_dir0 = vec3(cos(e0) * cos(a0), sin(e0), cos(e0) * sin(a0));
                vec3 east = vec3(-sin(a0), 0.0, cos(a0));
                float sign_a = step(0.5, hash(vec2(m_slot, 1.7))) * 2.0 - 1.0;
                vec3 raw_vel = east * sign_a * 0.75 + vec3(0.0, -0.50, 0.0);
                vec3 m_vel = normalize(raw_vel - m_dir0 * dot(raw_vel, m_dir0)) * 0.42;
                vec3 head = normalize(m_dir0 + m_vel * m_t);
                vec3 tail_dir = normalize(m_vel - head * dot(m_vel, head));
                float along = dot(head - ray, tail_dir);
                if (along >= 0.0 && along <= 0.22) {
                    vec3 closest = normalize(head - tail_dir * along);
                    float perp = length(ray - closest);
                    streak = exp(-perp * perp * 11000.0) * (1.0 - along / 0.22) * sin(clamp(m_t / 1.05, 0.0, 1.0) * 3.1415926);
                }
            }
            vec3 sky_acc = (vec3(.77,.84,1.0)*star*twinkle + moon_glow) * smoothstep(.01,.20,ray.y);
            sky_acc += vec3(0.55, 0.68, 0.90) * mw * (1.0 - 0.85 * rain_strength) * 0.22;
            sky_acc += vec3(0.96, 0.98, 1.0) * streak * (1.0 - 0.85 * rain_strength) * 1.25;
            atmosphere += sky_acc * night;
            if (frost > .15) {
                vec2 ap = ray.xz / (ray.y + .18);
                float w1 = sin(ap.x * 1.45 + cloud_time * .22 + layered_noise(ap * .80 + vec2(cloud_time * .06, 0.0)) * 3.2);
                float w2 = cos(ap.x * 1.05 - cloud_time * .16 + layered_noise(ap * 1.15 - vec2(0.0, cloud_time * .05)) * 2.6);
                float c1 = exp(-pow(ap.y * .90 - .55 - .35 * w1, 2.0) * 5.2);
                float c2 = exp(-pow(ap.y * .75 + .45 - .30 * w2, 2.0) * 6.5) * .65;
                float rays = .62 + .38 * layered_noise(vec2(ap.x * 5.5 + cloud_time * .18, ray.y * 3.5));
                float band = smoothstep(.06, .26, ray.y) * (1.0 - smoothstep(.55, .88, ray.y));
                vec3 aur_col = mix(vec3(.14, .86, .54), mix(vec3(.16, .72, .82), vec3(.46, .26, .78), smoothstep(.24, .58, ray.y)), smoothstep(.10, .38, ray.y));
                atmosphere += aur_col * (c1 + c2) * rays * band * night * frost * (1.0 - .85 * rain_strength) * .62;
            }
        }
        vec2 plane = ray.xz / (ray.y + .27);
        vec2 drifting = plane * 2.5 + vec2(cloud_time*.026, -cloud_time*.015);
        float cloud = layered_noise(drifting)*.56 + layered_noise(drifting*2.05)*.29
                    + layered_noise(drifting*4.12)*.15;
        float coverage = mix(.58,.33,rain_strength);
        float thickness = smoothstep(coverage, min(.96,coverage+.24), cloud);
        vec3 cloud_color = mix(vec3(.15,.18,.26),vec3(.83,.86,.83),sqrt(daylight_level));
        cloud_color = mix(cloud_color,vec3(.39,.45,.49),rain_strength*.76);
        cloud_color += vec3(.32,.15,.06)*pow(sun,6.0)*dusk;
        atmosphere = mix(atmosphere,cloud_color, thickness*smoothstep(.01,.21,ray.y)*.87);
        atmosphere += vec3(.58,.72,.96) * lightning * (0.18 + 0.55 * thickness) * smoothstep(.01, .25, ray.y);
    }
    frag = vec4(atmosphere,1.0);
}
"""

COMPOSITE_FRAGMENT = """
#version 330
in vec2 uv;
uniform sampler2D scene;
uniform sampler2D hud;
out vec4 frag;
const vec3 luminance = vec3(.299,.587,.114);
vec3 filtered_scene() {
    vec3 center = texture(scene,uv).rgb;
    vec2 pixel = 1.0 / vec2(textureSize(scene,0));
    float a = dot(texture(scene,uv + pixel*vec2(-.5,.5)).rgb,luminance);
    float b = dot(texture(scene,uv + pixel*vec2(.5,.5)).rgb,luminance);
    float c = dot(texture(scene,uv + pixel*vec2(-.5,-.5)).rgb,luminance);
    float d = dot(texture(scene,uv + pixel*vec2(.5,-.5)).rgb,luminance);
    float middle = dot(center,luminance);
    float darkest = min(middle,min(min(a,b),min(c,d)));
    float brightest = max(middle,max(max(a,b),max(c,d)));
    if (brightest - darkest < max(.047, brightest*.11)) return center;
    vec2 edge = vec2((c+d)-(a+b),(a+c)-(b+d));
    float reduce = max(.011,(a+b+c+d)*.033);
    edge = clamp(edge / (min(abs(edge.x),abs(edge.y))+reduce),vec2(-3),vec2(3))*pixel;
    vec3 average = .5*(texture(scene,uv-edge*.27).rgb+texture(scene,uv+edge*.27).rgb);
    return mix(center,average,.76);
}
void main() {
    vec4 overlay = texture(hud, vec2(uv.x, 1.0-uv.y));
    frag = vec4(mix(filtered_scene(),overlay.rgb,overlay.a),1.0);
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
uniform float wind;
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
    vec2 lean = vec2(.178,.096) * wind * (1.0 + .24 * sin(time * .72 + scatter*3.0));
    vec3 p = vec3(xz.x + (height + tip*.70) * lean.x, height + tip * .70,
                  xz.y + (height + tip*.70) * lean.y);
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
