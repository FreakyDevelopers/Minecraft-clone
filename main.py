import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyglet
from pyglet.gl import (
    glBindTexture,
    glClearColor,
    glDisable,
    glEnable,
    glCullFace,
    glDepthFunc,
    glDepthMask,
    glTexParameteri,
    glViewport,
    GL_BACK,
    GL_CULL_FACE,
    GL_DEPTH_TEST,
    GL_LEQUAL,
    GL_REPEAT,
    GL_TEXTURE_2D,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
)

# ---------- Config ----------
CHUNK_SIZE = 16
CHUNK_HEIGHT = 64
VIEW_DISTANCE = 3  # chunks radius to render (reduced for FPS)
PRELOAD_DISTANCE = 6  # chunks radius to generate (reduces pop-in)
SYNC_RADIUS = 1  # chunks radius to generate synchronously around player
MAX_MESH_BUILDS_PER_FRAME = 2
MAX_GEN_SUBMITS_PER_FRAME = 2
MAX_GEN_IN_FLIGHT = 8
BLOCK_SIZE = 1.0
GRAVITY = -24.0
JUMP_VELOCITY = 8.5
MOVE_SPEED = 5.5
SPRINT_MULT = 1.6
MOUSE_SENS = 0.15
MAX_RAY_DIST = 6.0
RAY_STEP = 0.1
FOG_COLOR = (0.72, 0.84, 0.98)
SUN_DIR = (0.4364, 0.8729, 0.2182)  # normalized (0.4,0.8,0.2)
SHADOW_MAX_DIST = 40.0
SHADOW_STEP = 0.5

# Texture
DIRT_TEX_PATH = "assets/dirt.png"

# ---------- Math ----------

def clamp(x, a, b):
    return max(a, min(b, x))


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    return np.array(
        [
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
            [0, 0, -1, 0],
        ],
        dtype=np.float32,
    )


def look_at(eye, target, up):
    f = target - eye
    f = f / np.linalg.norm(f)
    u = up / np.linalg.norm(up)
    s = np.cross(f, u)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)

    m = np.identity(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def yaw_pitch_to_dir(yaw_deg, pitch_deg):
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    x = math.cos(pitch) * math.cos(yaw)
    y = math.sin(pitch)
    z = math.cos(pitch) * math.sin(yaw)
    return np.array([x, y, z], dtype=np.float32)


# ---------- World Generation ----------

def hash2d(x, z, seed=1337):
    n = x * 374761393 + z * 668265263 + seed * 1442695040888963407
    n = (n ^ (n >> 13)) * 1274126177
    return n ^ (n >> 16)


def value_noise(x, z, scale=32):
    # Coarse grid
    gx = math.floor(x / scale)
    gz = math.floor(z / scale)
    tx = (x / scale) - gx
    tz = (z / scale) - gz

    def v(ix, iz):
        h = hash2d(ix, iz) & 0xFFFF
        return h / 65535.0

    v00 = v(gx, gz)
    v10 = v(gx + 1, gz)
    v01 = v(gx, gz + 1)
    v11 = v(gx + 1, gz + 1)

    # Smoothstep
    sx = tx * tx * (3 - 2 * tx)
    sz = tz * tz * (3 - 2 * tz)

    ix0 = v00 + (v10 - v00) * sx
    ix1 = v01 + (v11 - v01) * sx
    return ix0 + (ix1 - ix0) * sz


def height_at(x, z):
    h = value_noise(x, z, 32) * 10.0 + value_noise(x, z, 8) * 4.0
    return int(10 + h)


# ---------- Blocks ----------
AIR = 0
DIRT = 1
GRASS = 2

# Grass tint (top face) and side-strip tint
GRASS_TOP_COLOR = (0.5945, 1.6250, 0.4481)
GRASS_SIDE_COLOR = (0.6756, 1.5000, 0.5585)
GRASS_SIDE_STRIP_PIXELS = 3
TEX_SIZE = 64.0


def generate_chunk_data(cx, cz):
    blocks = np.zeros((CHUNK_SIZE, CHUNK_HEIGHT, CHUNK_SIZE), dtype=np.uint8)
    base_x = cx * CHUNK_SIZE
    base_z = cz * CHUNK_SIZE
    for x in range(CHUNK_SIZE):
        for z in range(CHUNK_SIZE):
            wx = base_x + x
            wz = base_z + z
            h = clamp(height_at(wx, wz), 1, CHUNK_HEIGHT - 1)
            blocks[x, : h, z] = DIRT
            # Top layer: mostly grass with occasional dirt patches
            # Use hash to keep it deterministic
            patch = (hash2d(wx, wz) & 0xFF) < 40  # ~15% dirt patches
            blocks[x, h, z] = DIRT if patch else GRASS
    return blocks


# ---------- Chunk ----------
class Chunk:
    def __init__(self, cx, cz):
        self.cx = cx
        self.cz = cz
        self.blocks = np.zeros((CHUNK_SIZE, CHUNK_HEIGHT, CHUNK_SIZE), dtype=np.uint8)
        self.dirty = True
        self.generated = False

    def generate(self):
        self.blocks = generate_chunk_data(self.cx, self.cz)
        self.generated = True
        self.dirty = True

    def set_blocks(self, data):
        self.blocks = data
        self.generated = True
        self.dirty = True


# ---------- World ----------
class World:
    def __init__(self):
        self.chunks = {}

    def get_chunk(self, cx, cz, create=True):
        key = (cx, cz)
        chunk = self.chunks.get(key)
        if chunk is None and create:
            chunk = Chunk(cx, cz)
            self.chunks[key] = chunk
        return chunk

    def get_block(self, x, y, z):
        if y < 0 or y >= CHUNK_HEIGHT:
            return AIR
        cx = x // CHUNK_SIZE
        cz = z // CHUNK_SIZE
        chunk = self.get_chunk(cx, cz, create=False)
        if chunk is None or not chunk.generated:
            return AIR
        lx = x % CHUNK_SIZE
        lz = z % CHUNK_SIZE
        return chunk.blocks[lx, y, lz]

    def set_block(self, x, y, z, block_id):
        if y < 0 or y >= CHUNK_HEIGHT:
            return
        cx = x // CHUNK_SIZE
        cz = z // CHUNK_SIZE
        chunk = self.get_chunk(cx, cz, create=True)
        if not chunk.generated:
            chunk.generate()
        lx = x % CHUNK_SIZE
        lz = z % CHUNK_SIZE
        chunk.blocks[lx, y, lz] = block_id
        chunk.dirty = True

        # Neighbor chunk may need update if on border
        if lx == 0:
            nb = self.get_chunk(cx - 1, cz, create=False)
            if nb:
                nb.dirty = True
        if lx == CHUNK_SIZE - 1:
            nb = self.get_chunk(cx + 1, cz, create=False)
            if nb:
                nb.dirty = True
        if lz == 0:
            nb = self.get_chunk(cx, cz - 1, create=False)
            if nb:
                nb.dirty = True
        if lz == CHUNK_SIZE - 1:
            nb = self.get_chunk(cx, cz + 1, create=False)
            if nb:
                nb.dirty = True


# ---------- Meshing ----------
FACE_DIRS = [
    (1, 0, 0),  # +X
    (-1, 0, 0),  # -X
    (0, 1, 0),  # +Y
    (0, -1, 0),  # -Y
    (0, 0, 1),  # +Z
    (0, 0, -1),  # -Z
]

FACE_VERTS = {
    (1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
    (-1, 0, 0): [(0, 0, 1), (0, 1, 1), (0, 1, 0), (0, 0, 0)],
    (0, 1, 0): [(0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)],
    (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
    (0, 0, 1): [(1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1)],
    (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
}


def face_color_and_strip(block_id, d, sign):
    # Grass tint only on top face; side faces use strip in shader
    if block_id == GRASS and d == 1 and sign == 1:
        return GRASS_TOP_COLOR, 0.0
    if block_id == GRASS and d != 1:
        return (1.0, 1.0, 1.0), 1.0
    return (1.0, 1.0, 1.0), 0.0


def build_chunk_mesh(world, chunk):
    if not chunk.generated:
        return ([], [], [])
    positions = []
    uvs = []
    colors = []
    gmasks = []
    lights = []
    indices = []
    index_offset = 0

    base_x = chunk.cx * CHUNK_SIZE
    base_z = chunk.cz * CHUNK_SIZE
    dims = [CHUNK_SIZE, CHUNK_HEIGHT, CHUNK_SIZE]
    blocks = chunk.blocks

    def block_at(lx, ly, lz):
        if ly < 0 or ly >= CHUNK_HEIGHT:
            return AIR
        if 0 <= lx < CHUNK_SIZE and 0 <= lz < CHUNK_SIZE:
            return blocks[lx, ly, lz]
        return world.get_block(base_x + lx, ly, base_z + lz)

    def is_sunlit(wx, wy, wz):
        # Ray march toward sun direction to test occlusion
        sx, sy, sz = SUN_DIR
        x = wx + sx * 0.1
        y = wy + sy * 0.1
        z = wz + sz * 0.1
        dist = 0.0
        while dist < SHADOW_MAX_DIST:
            bx = int(math.floor(x))
            by = int(math.floor(y))
            bz = int(math.floor(z))
            if world.get_block(bx, by, bz) != AIR:
                return False
            x += sx * SHADOW_STEP
            y += sy * SHADOW_STEP
            z += sz * SHADOW_STEP
            dist += SHADOW_STEP
        return True

    # Greedy meshing over 3 axes
    for d in range(3):
        u = (d + 1) % 3
        v = (d + 2) % 3

        for s in range(dims[d] + 1):
            # Build mask for this slice
            mask = [[0 for _ in range(dims[v])] for _ in range(dims[u])]
            for i in range(dims[u]):
                for j in range(dims[v]):
                    coord = [0, 0, 0]
                    coord[d] = s
                    coord[u] = i
                    coord[v] = j

                    # Block on negative side of the slice
                    if s == 0:
                        a = AIR
                    else:
                        ax, ay, az = coord[0], coord[1], coord[2]
                        if d == 0:
                            ax -= 1
                        elif d == 1:
                            ay -= 1
                        else:
                            az -= 1
                        a = block_at(ax, ay, az)

                    # Block on positive side of the slice
                    if s == dims[d]:
                        b = AIR
                    else:
                        bx, by, bz = coord[0], coord[1], coord[2]
                        b = block_at(bx, by, bz)

                    if a != AIR and b == AIR:
                        mask[i][j] = int(a)  # face toward +d
                    elif a == AIR and b != AIR:
                        mask[i][j] = -int(b)  # face toward -d

            # Greedy merge the mask
            i = 0
            while i < dims[u]:
                j = 0
                while j < dims[v]:
                    m = mask[i][j]
                    if m == 0:
                        j += 1
                        continue
                    block_id = abs(m)
                    sign = 1 if m > 0 else -1
                    # Width
                    w = 1
                    while j + w < dims[v] and mask[i][j + w] == m:
                        w += 1
                    # Height
                    h = 1
                    done = False
                    while i + h < dims[u] and not done:
                        for k in range(w):
                            if mask[i + h][j + k] != m:
                                done = True
                                break
                        if not done:
                            h += 1

                    # Quad corners in chunk coords
                    coord = [0, 0, 0]
                    coord[d] = s
                    coord[u] = i
                    coord[v] = j

                    du = [0, 0, 0]
                    dv = [0, 0, 0]
                    du[u] = h
                    dv[v] = w

                    p0 = coord
                    p1 = [coord[0] + du[0], coord[1] + du[1], coord[2] + du[2]]
                    p2 = [p1[0] + dv[0], p1[1] + dv[1], p1[2] + dv[2]]
                    p3 = [coord[0] + dv[0], coord[1] + dv[1], coord[2] + dv[2]]

                    # Vertex order (flip for opposite faces)
                    if m > 0:
                        quad = [p0, p1, p2, p3]
                        quad_uv = [(0.0, 0.0), (0.0, float(h)), (float(w), float(h)), (float(w), 0.0)]
                    else:
                        quad = [p0, p3, p2, p1]
                        quad_uv = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]

                    color, gmask = face_color_and_strip(block_id, d, sign)
                    # Sunlight shading (directional + shadows) + ambient
                    if d == 0:
                        nx, ny, nz = sign, 0.0, 0.0
                    elif d == 1:
                        nx, ny, nz = 0.0, sign, 0.0
                    else:
                        nx, ny, nz = 0.0, 0.0, sign
                    diff = max(0.0, nx * SUN_DIR[0] + ny * SUN_DIR[1] + nz * SUN_DIR[2])
                    ambient = 0.35
                    light = ambient
                    if diff > 0.0:
                        # Face center world position for shadow test
                        fx = base_x + coord[0] + du[0] * 0.5 + dv[0] * 0.5
                        fy = coord[1] + du[1] * 0.5 + dv[1] * 0.5
                        fz = base_z + coord[2] + du[2] * 0.5 + dv[2] * 0.5
                        if is_sunlit(fx, fy, fz):
                            light += diff * 0.65

                    # Darken underground blocks (no skylight)
                    bx, by, bz = coord[0], coord[1], coord[2]
                    if sign > 0:
                        if d == 0:
                            bx -= 1
                        elif d == 1:
                            by -= 1
                        else:
                            bz -= 1
                    wx = base_x + bx
                    wz = base_z + bz
                    surface = height_at(wx, wz)
                    if by < surface - 1:
                        light *= 0.45
                    for vi, (vx, vy, vz) in enumerate(quad):
                        positions.extend(
                            [
                                base_x + vx * BLOCK_SIZE,
                                vy * BLOCK_SIZE,
                                base_z + vz * BLOCK_SIZE,
                            ]
                        )
                        uu, vv = quad_uv[vi]
                        uvs.extend((uu, vv))
                        colors.extend(color)
                        gmasks.append(gmask)
                        lights.append(light)

                    indices.extend(
                        [
                            index_offset + 0,
                            index_offset + 1,
                            index_offset + 2,
                            index_offset + 0,
                            index_offset + 2,
                            index_offset + 3,
                        ]
                    )
                    index_offset += 4

                    # Clear the mask
                    for di in range(h):
                        for dj in range(w):
                            mask[i + di][j + dj] = 0
                    j += w
                i += 1

    return (positions, uvs, colors, gmasks, lights, indices)


# ---------- Rendering ----------
VERT_SHADER = """
#version 330 core
in vec3 position;
in vec2 texcoord;
in vec3 color;
in float gmask;
in float light;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec2 v_uv;
out vec3 v_color;
out float v_gmask;
out float v_depth;
out float v_light;

void main() {
    v_uv = texcoord;
    v_color = color;
    v_gmask = gmask;
    v_light = light;
    vec4 view_pos = u_view * vec4(position, 1.0);
    v_depth = -view_pos.z;
    gl_Position = u_proj * view_pos;
}
"""

FRAG_SHADER = """
#version 330 core
in vec2 v_uv;
in vec3 v_color;
in float v_gmask;
in float v_depth;
in float v_light;

uniform sampler2D u_tex;
uniform vec3 u_fog_color;
uniform float u_fog_near;
uniform float u_fog_far;

out vec4 fragColor;

void main() {
    vec4 tex = texture(u_tex, v_uv);
    vec3 col = v_color;
    if (v_gmask > 0.5) {
        float px = floor(fract(v_uv.x) * 64.0);
        float jitter = mod(px * 3.0 + 7.0, 2.0);
        float edge = 1.0 - (3.0 + jitter) / 64.0;
        float ty = fract(v_uv.y);
        if (ty >= edge) {
            col *= vec3(0.6756, 1.5000, 0.5585);
        }
    }
    vec3 base = tex.rgb * col * v_light;
    float fog = clamp((v_depth - u_fog_near) / (u_fog_far - u_fog_near), 0.0, 1.0);
    vec3 final_col = mix(base, u_fog_color, fog);
    fragColor = vec4(final_col, tex.a);
}
"""

SKY_VERT = """
#version 330 core
in vec3 position;
out vec3 v_dir;
uniform mat4 u_view;
uniform mat4 u_proj;
void main() {
    // Remove translation from view matrix so skybox stays centered
    mat4 view = u_view;
    view[3] = vec4(0.0, 0.0, 0.0, 1.0);
    vec4 pos = u_proj * view * vec4(position, 1.0);
    gl_Position = pos.xyww; // push to far plane
    v_dir = position;
}
"""

SKY_FRAG = """
#version 330 core
in vec3 v_dir;
out vec4 fragColor;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

void main() {
    vec3 dir = normalize(v_dir);
    // Sky gradient based on y
    float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 top = vec3(0.52, 0.74, 0.98);
    vec3 bottom = vec3(0.78, 0.90, 1.0);
    vec3 sky = mix(bottom, top, t);

    // Cloud UVs (simple planar projection)
    vec2 uv = dir.xz * 0.5 + 0.5;

    // Single square sun using sun direction basis
    vec3 sunDir = normalize(vec3(0.4, 0.6, 0.2)); // afternoon-ish
    vec3 up = vec3(0.0, 1.0, 0.0);
    vec3 right = normalize(cross(up, sunDir));
    vec3 sunUp = normalize(cross(sunDir, right));
    float sx = dot(dir, right);
    float sy = dot(dir, sunUp);
    float sz = dot(dir, sunDir);
    float sun = 0.0;
    float glow = 0.0;
    if (sz > 0.0) {
        float d = max(abs(sx), abs(sy));
        sun = step(d, 0.06);
        glow = smoothstep(0.30, 0.08, d);
    }
    vec3 sun_col = vec3(1.0, 0.98, 0.85);
    vec3 glow_col = vec3(1.0, 0.85, 0.55);
    sky = mix(sky, glow_col, glow * 0.55);
    sky = mix(sky, sun_col, sun);

    // Blocky clouds
    vec2 grid = floor(uv * vec2(24.0, 12.0));
    float c = noise(grid * 0.35);
    float cloud = step(0.72, c);
    vec3 cloud_col = vec3(0.95, 0.97, 1.0);
    sky = mix(sky, cloud_col, cloud * 0.6);

    fragColor = vec4(sky, 1.0);
}
"""


class ChunkMesh:
    def __init__(self, program, positions, uvs, colors, gmasks, lights, indices):
        self.program = program
        self.count = len(indices)
        if self.count == 0:
            self.vlist = None
            return
        self.vlist = program.vertex_list_indexed(
            len(positions) // 3,
            GL_TRIANGLES,
            indices,
            position=("f", positions),
            texcoord=("f", uvs),
            color=("f", colors),
            gmask=("f", gmasks),
            light=("f", lights),
        )

    def delete(self):
        if self.vlist is not None:
            self.vlist.delete()
            self.vlist = None

    def draw(self):
        if self.vlist is not None:
            self.vlist.draw(GL_TRIANGLES)


# ---------- Player ----------
class Player:
    def __init__(self, pos):
        self.pos = np.array(pos, dtype=np.float32)
        self.vel = np.zeros(3, dtype=np.float32)
        self.yaw = 0.0
        self.pitch = 0.0
        self.on_ground = False

    @property
    def eye(self):
        return self.pos + np.array([0, 1.6, 0], dtype=np.float32)


# ---------- Collision ----------
PLAYER_W = 0.6
PLAYER_H = 1.8


def aabb_collides(world, pos):
    # pos is feet position
    min_x = pos[0] - PLAYER_W / 2
    max_x = pos[0] + PLAYER_W / 2
    min_y = pos[1]
    max_y = pos[1] + PLAYER_H
    min_z = pos[2] - PLAYER_W / 2
    max_z = pos[2] + PLAYER_W / 2

    for x in range(math.floor(min_x), math.floor(max_x) + 1):
        for y in range(math.floor(min_y), math.floor(max_y) + 1):
            for z in range(math.floor(min_z), math.floor(max_z) + 1):
                if world.get_block(x, y, z) != AIR:
                    return True
    return False


def move_with_collisions(world, player, delta):
    # Axis-separated collision resolution
    for axis in range(3):
        if delta[axis] == 0:
            continue
        new_pos = player.pos.copy()
        new_pos[axis] += delta[axis]
        if not aabb_collides(world, new_pos):
            player.pos = new_pos
        else:
            if axis == 1:
                if delta[axis] < 0:
                    player.on_ground = True
                player.vel[axis] = 0.0


# ---------- Raycast ----------

def raycast(world, origin, direction, max_dist=MAX_RAY_DIST):
    pos = np.array(origin, dtype=np.float32)
    step = direction * RAY_STEP
    last_block = None

    dist = 0.0
    while dist <= max_dist:
        block = (int(math.floor(pos[0])), int(math.floor(pos[1])), int(math.floor(pos[2])))
        if block != last_block:
            if world.get_block(*block) != AIR:
                return block, last_block
            last_block = block
        pos += step
        dist += RAY_STEP
    return None, None


# ---------- Game ----------
class Game(pyglet.window.Window):
    def __init__(self):
        config = pyglet.gl.Config(double_buffer=True, depth_size=24, major_version=3, minor_version=3)
        super().__init__(1280, 720, "Voxel Sandbox", resizable=True, config=config)

        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        # Disable culling for now to avoid winding issues.
        # Can be re-enabled once face winding is verified.
        # glEnable(GL_CULL_FACE)
        # glCullFace(GL_BACK)
        glClearColor(0.72, 0.84, 0.98, 1.0)

        self.program = pyglet.graphics.shader.ShaderProgram(
            pyglet.graphics.shader.Shader(VERT_SHADER, "vertex"),
            pyglet.graphics.shader.Shader(FRAG_SHADER, "fragment"),
        )
        self.sky_program = pyglet.graphics.shader.ShaderProgram(
            pyglet.graphics.shader.Shader(SKY_VERT, "vertex"),
            pyglet.graphics.shader.Shader(SKY_FRAG, "fragment"),
        )
        # Skybox cube
        sky_verts = [
            # positions
            -1, -1, -1,  1, -1, -1,  1,  1, -1,  -1,  1, -1,  # back
            -1, -1,  1,  1, -1,  1,  1,  1,  1,  -1,  1,  1,  # front
            -1, -1, -1, -1,  1, -1, -1,  1,  1,  -1, -1,  1,  # left
             1, -1, -1,  1,  1, -1,  1,  1,  1,   1, -1,  1,  # right
            -1,  1, -1,  1,  1, -1,  1,  1,  1,  -1,  1,  1,  # top
            -1, -1, -1,  1, -1, -1,  1, -1,  1,  -1, -1,  1,  # bottom
        ]
        sky_indices = [
            0, 1, 2, 0, 2, 3,        # back
            4, 5, 6, 4, 6, 7,        # front
            8, 9,10, 8,10,11,        # left
           12,13,14,12,14,15,        # right
           16,17,18,16,18,19,        # top
           20,21,22,20,22,23,        # bottom
        ]
        self.sky_vlist = self.sky_program.vertex_list_indexed(
            24,
            pyglet.gl.GL_TRIANGLES,
            sky_indices,
            position=("f", sky_verts),
        )

        self.texture = pyglet.image.load(DIRT_TEX_PATH).get_texture()
        self.texture.mag_filter = pyglet.gl.GL_NEAREST
        self.texture.min_filter = pyglet.gl.GL_NEAREST
        glBindTexture(GL_TEXTURE_2D, self.texture.id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)

        self.world = World()
        self.meshes = {}
        self.mesh_queue = deque()
        self.mesh_queued = set()
        self.render_set = set()
        self.preload_set = set()
        self.last_chunk = None
        self.gen_executor = ThreadPoolExecutor(max_workers=2)
        self.gen_futures = {}
        self.gen_pending = deque()

        spawn_h = height_at(0, 0) + 3
        self.player = Player((0.0, float(spawn_h), 0.0))
        self.player.yaw = 45.0
        self.player.pitch = -20.0

        self.keys = pyglet.window.key.KeyStateHandler()
        self.push_handlers(self.keys)

        self.set_exclusive_mouse(True)
        self.mouse_captured = True

        pyglet.clock.schedule_interval(self.update, 1 / 60.0)

        # Build initial chunks around spawn before first update
        self.update_active_chunks()

    # ----- Input -----
    def on_mouse_motion(self, x, y, dx, dy):
        if not self.mouse_captured:
            return
        self.player.yaw += dx * MOUSE_SENS
        self.player.pitch += dy * MOUSE_SENS
        self.player.pitch = clamp(self.player.pitch, -89.9, 89.9)

    def on_key_press(self, symbol, modifiers):
        if symbol == pyglet.window.key.ESCAPE:
            self.mouse_captured = not self.mouse_captured
            self.set_exclusive_mouse(self.mouse_captured)

    def on_mouse_press(self, x, y, button, modifiers):
        if not self.mouse_captured:
            return
        direction = yaw_pitch_to_dir(self.player.yaw, self.player.pitch)
        hit, prev = raycast(self.world, self.player.eye, direction)
        if hit is None:
            return
        if button == pyglet.window.mouse.LEFT:
            self.world.set_block(*hit, AIR)
        elif button == pyglet.window.mouse.RIGHT and prev is not None:
            self.world.set_block(*prev, DIRT)

    # ----- Update -----
    def update(self, dt):
        was_on_ground = self.player.on_ground
        self.player.on_ground = False

        # Ensure nearby chunks exist before physics/collision (only when chunk changes)
        self.update_active_chunks()
        self.process_gen_queue()
        self.process_gen_results()

        speed = MOVE_SPEED * (SPRINT_MULT if self.keys[pyglet.window.key.LSHIFT] else 1.0)
        forward = yaw_pitch_to_dir(self.player.yaw, 0)
        right = np.array([-forward[2], 0, forward[0]], dtype=np.float32)
        move = np.zeros(3, dtype=np.float32)

        if self.keys[pyglet.window.key.W]:
            move += forward
        if self.keys[pyglet.window.key.S]:
            move -= forward
        if self.keys[pyglet.window.key.A]:
            move -= right
        if self.keys[pyglet.window.key.D]:
            move += right

        if np.linalg.norm(move) > 0:
            move = move / np.linalg.norm(move)
            self.player.vel[0] = move[0] * speed
            self.player.vel[2] = move[2] * speed
        else:
            self.player.vel[0] = 0
            self.player.vel[2] = 0

        if self.keys[pyglet.window.key.SPACE] and was_on_ground:
            self.player.vel[1] = JUMP_VELOCITY
            self.player.on_ground = False

        # Gravity
        self.player.vel[1] += GRAVITY * dt

        # Move with collision
        delta = self.player.vel * dt
        move_with_collisions(self.world, self.player, np.array([delta[0], 0, 0], dtype=np.float32))
        move_with_collisions(self.world, self.player, np.array([0, delta[1], 0], dtype=np.float32))
        move_with_collisions(self.world, self.player, np.array([0, 0, delta[2]], dtype=np.float32))

        # Enqueue any dirty visible chunks and build a few per frame
        self.enqueue_dirty_visible()
        self.process_mesh_queue()

        # If the player somehow falls below the world, respawn at surface
        if self.player.pos[1] < -10.0:
            respawn_h = height_at(int(self.player.pos[0]), int(self.player.pos[2])) + 3
            self.player.pos[1] = float(respawn_h)
            self.player.vel[1] = 0.0

    def update_active_chunks(self):
        px = int(math.floor(self.player.pos[0]))
        pz = int(math.floor(self.player.pos[2]))
        pcx = px // CHUNK_SIZE
        pcz = pz // CHUNK_SIZE
        if self.last_chunk == (pcx, pcz):
            return
        self.last_chunk = (pcx, pcz)

        needed_render = set()
        needed_preload = set()
        for dx in range(-PRELOAD_DISTANCE, PRELOAD_DISTANCE + 1):
            for dz in range(-PRELOAD_DISTANCE, PRELOAD_DISTANCE + 1):
                if dx * dx + dz * dz > PRELOAD_DISTANCE * PRELOAD_DISTANCE:
                    continue
                needed_preload.add((pcx + dx, pcz + dz))
                if dx * dx + dz * dz <= VIEW_DISTANCE * VIEW_DISTANCE:
                    needed_render.add((pcx + dx, pcz + dz))

        # Generate nearby chunks synchronously to avoid falling through
        for dx in range(-SYNC_RADIUS, SYNC_RADIUS + 1):
            for dz in range(-SYNC_RADIUS, SYNC_RADIUS + 1):
                self.ensure_chunk_sync(pcx + dx, pcz + dz)

        # Queue remaining chunks for async generation
        for cx, cz in needed_preload:
            self.ensure_chunk_async(cx, cz)

        # Drop meshes far away
        for key in list(self.meshes.keys()):
            if key not in needed_render:
                self.meshes[key].delete()
                del self.meshes[key]

        self.render_set = needed_render
        self.preload_set = needed_preload

    def ensure_chunk_sync(self, cx, cz):
        chunk = self.world.get_chunk(cx, cz, create=True)
        if not chunk.generated:
            chunk.generate()

    def ensure_chunk_async(self, cx, cz):
        key = (cx, cz)
        chunk = self.world.get_chunk(cx, cz, create=True)
        if chunk.generated:
            return
        if key in self.gen_futures:
            return
        if key in self.gen_pending:
            return
        self.gen_pending.append(key)

    def process_gen_queue(self):
        submits = 0
        while (
            self.gen_pending
            and submits < MAX_GEN_SUBMITS_PER_FRAME
            and len(self.gen_futures) < MAX_GEN_IN_FLIGHT
        ):
            key = self.gen_pending.popleft()
            cx, cz = key
            fut = self.gen_executor.submit(generate_chunk_data, cx, cz)
            self.gen_futures[key] = fut
            submits += 1

    def process_gen_results(self):
        done = []
        for key, fut in self.gen_futures.items():
            if fut.done():
                done.append(key)
        for key in done:
            fut = self.gen_futures.pop(key)
            data = fut.result()
            chunk = self.world.get_chunk(*key, create=True)
            chunk.set_blocks(data)

    def enqueue_dirty_visible(self):
        # Prioritize closest chunks
        px = int(math.floor(self.player.pos[0])) // CHUNK_SIZE
        pz = int(math.floor(self.player.pos[2])) // CHUNK_SIZE
        keys = []
        for key in self.render_set:
            chunk = self.world.get_chunk(*key, create=False)
            if chunk is None:
                continue
            if (chunk.dirty or key not in self.meshes) and key not in self.mesh_queued:
                dx = key[0] - px
                dz = key[1] - pz
                keys.append((dx * dx + dz * dz, key))
        keys.sort(key=lambda t: t[0])
        for _, key in keys:
            self.mesh_queue.append(key)
            self.mesh_queued.add(key)

    def process_mesh_queue(self):
        builds = 0
        while self.mesh_queue and builds < MAX_MESH_BUILDS_PER_FRAME:
            key = self.mesh_queue.popleft()
            self.mesh_queued.discard(key)
            if key not in self.render_set:
                continue
            chunk = self.world.get_chunk(*key, create=False)
            if chunk is None or not chunk.generated:
                continue
            if not chunk.dirty and key in self.meshes:
                continue
            positions, uvs, colors, gmasks, lights, indices = build_chunk_mesh(self.world, chunk)
            if key in self.meshes:
                self.meshes[key].delete()
            self.meshes[key] = ChunkMesh(self.program, positions, uvs, colors, gmasks, lights, indices)
            chunk.dirty = False
            builds += 1
    # ----- Draw -----
    def on_draw(self):
        self.clear()

        aspect = self.width / self.height
        proj = perspective(70.0, aspect, 0.05, 200.0)
        direction = yaw_pitch_to_dir(self.player.yaw, self.player.pitch)
        view = look_at(self.player.eye, self.player.eye + direction, np.array([0, 1, 0], dtype=np.float32))

        # Skybox
        glDepthMask(False)
        self.sky_program.use()
        self.sky_program["u_proj"] = proj.T.flatten().tolist()
        self.sky_program["u_view"] = view.T.flatten().tolist()
        self.sky_vlist.draw(GL_TRIANGLES)
        glDepthMask(True)

        self.program.use()
        # OpenGL expects column-major matrices.
        self.program["u_proj"] = proj.T.flatten().tolist()
        self.program["u_view"] = view.T.flatten().tolist()

        self.texture.bind(0)
        self.program["u_tex"] = 0
        fog_near = VIEW_DISTANCE * CHUNK_SIZE * 0.45
        fog_far = VIEW_DISTANCE * CHUNK_SIZE * 0.95
        self.program["u_fog_color"] = FOG_COLOR
        self.program["u_fog_near"] = fog_near
        self.program["u_fog_far"] = fog_far

        for mesh in self.meshes.values():
            mesh.draw()


    def on_resize(self, width, height):
        super().on_resize(width, height)
        glViewport(0, 0, width, height)


if __name__ == "__main__":
    game = Game()
    pyglet.app.run()
