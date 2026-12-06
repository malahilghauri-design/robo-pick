"""RoboPick simulation environment (PyBullet, headless).

A KUKA iiwa arm on a table, 4-6 coloured objects of varied shapes,
two sorting bins (left / right), and a fixed RGB-D camera.
Everything is seeded and reproducible: reset(seed) rebuilds the same
scene and the same language instruction every time.
"""

import math
import os

import numpy as np

try:
    import pybullet as p
    import pybullet_data
except ImportError as exc:  # pragma: no cover - import error is fatal at runtime
    raise ImportError("pybullet is required. Install it with: pip install pybullet") from exc

TABLE_TOP_Z = 0.62
ROBOT_BASE = (0.0, -0.36, TABLE_TOP_Z)
WORKSPACE_X = (-0.32, 0.32)
WORKSPACE_Y = (-0.06, 0.34)
BIN_LEFT = (-0.45, 0.16)
BIN_RIGHT = (0.45, 0.16)
BIN_HALF = 0.075

COLORS = {
    "red": (0.85, 0.10, 0.10),
    "blue": (0.10, 0.25, 0.85),
    "green": (0.10, 0.65, 0.20),
    "yellow": (0.95, 0.80, 0.05),
}
SHAPES = ("cube", "sphere", "cylinder")
UNSEEN_SHAPES = ("capsule", "cone")
BINS = ("left", "right")

CAM_WIDTH = 128
CAM_HEIGHT = 128
CAM_FOV = 55.0
CAM_NEAR = 0.05
CAM_FAR = 3.0
CAM_EYE = (0.0, 0.78, 1.10)
CAM_TARGET = (0.0, 0.05, TABLE_TOP_Z)
CAM_UP = (0.0, 0.0, 1.0)

EE_LINK = 6
N_JOINTS = 7


def quat_multiply(a, b):
    """Hamilton product of two quaternions (x, y, z, w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_from_euler_z(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def make_cone_obj(path, radius=0.035, height=0.07, segments=16):
    """Write a simple cone mesh as a Wavefront OBJ file."""
    apex = (0.0, 0.0, height / 2.0)
    base_z = -height / 2.0
    verts = [apex]
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        verts.append((radius * math.cos(ang), radius * math.sin(ang), base_z))
    verts.append((0.0, 0.0, base_z))
    lines = []
    for v in verts:
        lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}")
    # side faces: apex, base[i+1], base[i]
    for i in range(segments):
        j = (i + 1) % segments
        lines.append(f"f 1 {2 + j} {2 + i}")
    # base cap fan around the centre vertex
    centre = len(verts)
    for i in range(segments):
        j = (i + 1) % segments
        lines.append(f"f {centre} {2 + i} {2 + j}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


class PickSortEnv:
    """PyBullet pick-and-sort scene."""

    def __init__(self, gui=False, seed=0):
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / 240.0)
        self.view_matrix = p.computeViewMatrix(CAM_EYE, CAM_TARGET, CAM_UP)
        self.proj_matrix = p.computeProjectionMatrixFOV(
            CAM_FOV, CAM_WIDTH / CAM_HEIGHT, CAM_NEAR, CAM_FAR
        )
        self.robot = None
        self.objects = []  # list of dicts: id, color, shape, size, pos
        self.bins = {}
        self.target = None  # dict: color, shape, bin
        self.constraint = None
        self.held_id = None
        self.seed = seed
        self.steps = 0  # physics steps since construction
        self._cone_path = None

    def _step_sim(self):
        p.stepSimulation()
        self.steps += 1

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)

    # ------------------------------------------------------------------ scene
    def _add_table(self):
        half = (0.62, 0.50, 0.02)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                  rgbaColor=(0.75, 0.72, 0.68, 1.0))
        p.createMultiBody(0, col, vis, (0, 0.05, TABLE_TOP_Z - 0.02))

    def _add_bin(self, name, centre):
        cx, cy = centre
        floor_half = (BIN_HALF + 0.01, BIN_HALF + 0.01, 0.008)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=floor_half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=floor_half,
                                  rgbaColor=(0.45, 0.45, 0.48, 1.0))
        p.createMultiBody(0, col, vis, (cx, cy, TABLE_TOP_Z + 0.008))
        wall_h = 0.05
        wall_t = 0.008
        for dx, dy, hx, hy in (
            (0, BIN_HALF + 0.005, BIN_HALF + 0.01, wall_t),
            (0, -BIN_HALF - 0.005, BIN_HALF + 0.01, wall_t),
            (BIN_HALF + 0.005, 0, wall_t, BIN_HALF + 0.01),
            (-BIN_HALF - 0.005, 0, wall_t, BIN_HALF + 0.01),
        ):
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=(hx, hy, wall_h / 2))
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=(hx, hy, wall_h / 2),
                                      rgbaColor=(0.35, 0.35, 0.38, 1.0))
            p.createMultiBody(0, col, vis,
                              (cx + dx, cy + dy, TABLE_TOP_Z + wall_h / 2))
        self.bins[name] = (cx, cy)

    def _add_object(self, color, shape, size, pos):
        rgba = COLORS[color] + (1.0,)
        z = TABLE_TOP_Z
        orn = p.getQuaternionFromEuler((0, 0, 0))
        if shape == "cube":
            half = 0.026 * size
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=(half, half, half))
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=(half, half, half),
                                      rgbaColor=rgba)
            z += half
        elif shape == "sphere":
            r = 0.030 * size
            col = p.createCollisionShape(p.GEOM_SPHERE, radius=r)
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=rgba)
            z += r
        elif shape == "cylinder":
            r = 0.028 * size
            h = 0.060 * size
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=h)
            vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h,
                                      rgbaColor=rgba)
            z += h / 2
        elif shape == "capsule":
            r = 0.024 * size
            h = 0.045 * size
            col = p.createCollisionShape(p.GEOM_CAPSULE, radius=r, height=h)
            vis = p.createVisualShape(p.GEOM_CAPSULE, radius=r, length=h,
                                      rgbaColor=rgba)
            # lying on its side
            orn = p.getQuaternionFromEuler((0, math.pi / 2, 0))
            z += r
        elif shape == "cone":
            if self._cone_path is None:
                self._cone_path = make_cone_obj(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "assets", "cone.obj"))
            col = p.createCollisionShape(p.GEOM_MESH, fileName=self._cone_path,
                                         flags=p.GEOM_FORCE_CONCAVE_TRIMESH)
            vis = p.createVisualShape(p.GEOM_MESH, fileName=self._cone_path,
                                      rgbaColor=rgba)
            z += 0.035 * size
        else:  # pragma: no cover - unknown shape
            raise ValueError(f"unknown shape {shape}")
        body = p.createMultiBody(0.15, col, vis, (pos[0], pos[1], z), orn)
        p.changeDynamics(body, -1, lateralFriction=0.6, spinningFriction=0.1)
        half_h = {"cube": 0.026 * size, "sphere": 0.030 * size,
                  "cylinder": 0.030 * size, "capsule": 0.024 * size,
                  "cone": 0.035 * size}[shape]
        return body, half_h

    def reset(self, seed, generalisation=False):
        """Rebuild the scene from a seed. Returns the instruction dict."""
        self.seed = seed
        rng = np.random.default_rng(seed)
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / 240.0)
        self._add_table()
        self._add_bin("left", BIN_LEFT)
        self._add_bin("right", BIN_RIGHT)
        self.robot = p.loadURDF("kuka_iiwa/model.urdf", ROBOT_BASE,
                                useFixedBase=True)
        for j in range(N_JOINTS):
            p.resetJointState(self.robot, j, 0.0)
        self._move_home()
        n_obj = int(rng.integers(4, 7))
        shapes = list(SHAPES)
        if generalisation:
            shapes = list(SHAPES) + list(UNSEEN_SHAPES)
        # sample (color, shape) combos; force a same-colour and a same-shape
        # distractor for the target so colour or shape alone is not enough
        combos = [(c, s) for c in COLORS for s in shapes]
        rng.shuffle(combos)
        chosen = combos[:n_obj]
        target_idx = int(rng.integers(0, n_obj))
        t_color, t_shape = chosen[target_idx]
        # ensure a same-colour different-shape distractor exists
        if not any(c == t_color and s != t_shape for c, s in chosen):
            for i, (c, s) in enumerate(chosen):
                if i != target_idx and s != t_shape:
                    chosen[i] = (t_color, s)
                    break
        # ensure a same-shape different-colour distractor exists
        if not any(s == t_shape and c != t_color for c, s in chosen):
            for i, (c, s) in enumerate(chosen):
                if i != target_idx and c != t_color:
                    chosen[i] = (c, t_shape)
                    break
        # sample positions with a minimum separation
        positions = []
        tries = 0
        while len(positions) < n_obj and tries < 500:
            tries += 1
            x = rng.uniform(*WORKSPACE_X)
            y = rng.uniform(*WORKSPACE_Y)
            if all((x - px) ** 2 + (y - py) ** 2 > 0.10 ** 2 for px, py in positions):
                positions.append((x, y))
        while len(positions) < n_obj:  # fallback: relax the spacing
            positions.append((rng.uniform(*WORKSPACE_X), rng.uniform(*WORKSPACE_Y)))
        self.objects = []
        for (color, shape), pos in zip(chosen, positions):
            size = float(rng.uniform(0.85, 1.2))
            body, half_h = self._add_object(color, shape, size, pos)
            self.objects.append({"id": body, "color": color, "shape": shape,
                                 "size": size, "pos": pos, "half_h": half_h})
        self.target = {"color": t_color, "shape": t_shape,
                       "bin": str(rng.choice(BINS))}
        self.constraint = None
        self.held_id = None
        for _ in range(30):
            self._step_sim()
        return dict(self.target)

    # ------------------------------------------------------------- camera
    def render(self):
        """Return (rgb uint8 HxWx3, depth_metric HxW float32, seg HxW int)."""
        _, _, rgb, depth_buf, seg = p.getCameraImage(
            CAM_WIDTH, CAM_HEIGHT, self.view_matrix, self.proj_matrix,
            renderer=p.ER_TINY_RENDERER)
        rgb = np.asarray(rgb, dtype=np.uint8).reshape(CAM_HEIGHT, CAM_WIDTH, 4)[:, :, :3]
        depth_buf = np.asarray(depth_buf, dtype=np.float32).reshape(CAM_HEIGHT, CAM_WIDTH)
        seg = np.asarray(seg, dtype=np.int32).reshape(CAM_HEIGHT, CAM_WIDTH)
        depth = CAM_FAR * CAM_NEAR / (CAM_FAR - (CAM_FAR - CAM_NEAR) * depth_buf)
        return rgb, depth, seg

    def unproject(self, u, v, depth_buf_value):
        """Pixel (u, v) plus raw depth buffer value -> world (x, y, z)."""
        ndc = np.array([2.0 * u / CAM_WIDTH - 1.0,
                        1.0 - 2.0 * v / CAM_HEIGHT,
                        2.0 * depth_buf_value - 1.0, 1.0])
        view = np.asarray(self.view_matrix).reshape(4, 4).T
        proj = np.asarray(self.proj_matrix).reshape(4, 4).T
        clip = np.linalg.inv(proj @ view) @ ndc
        return clip[:3] / clip[3]

    # ------------------------------------------------------------- arm
    def _move_home(self):
        home = [0.0, -0.4, 0.0, -1.2, 0.0, 0.8, 0.0]
        for j, q in enumerate(home):
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL,
                                    targetPosition=q, force=200)
        for _ in range(120):
            self._step_sim()

    def ee_pose(self):
        state = p.getLinkState(self.robot, EE_LINK, computeForwardKinematics=True)
        return np.array(state[4]), np.array(state[5])  # world pos, world orn

    def move_ee(self, target_pos, target_orn, steps=100):
        """IK move of the end effector to a pose. Returns final EE position."""
        target_pos = np.asarray(target_pos, dtype=float)
        joints = p.calculateInverseKinematics(
            self.robot, EE_LINK, target_pos.tolist(), target_orn,
            maxNumIterations=120, residualThreshold=1e-5)
        for j in range(N_JOINTS):
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL,
                                    targetPosition=joints[j], force=200)
        for _ in range(steps):
            self._step_sim()
        pos, _ = self.ee_pose()
        return pos

    def down_orientation(self, yaw=0.0):
        """Tool pointing straight down, rotated by yaw around world Z."""
        q_down = p.getQuaternionFromEuler((math.pi, 0.0, 0.0))
        return quat_multiply(quat_from_euler_z(yaw), q_down)

    # ------------------------------------------------------------- grasp
    def try_grasp(self):
        """Attach the object directly below the end effector, if any.

        Grasping is simulated with a proximity-triggered fixed constraint,
        not with contact-based fingers: the KUKA iiwa model has no
        gripper. The gripper counts as closed on an object when the end
        effector is horizontally close to the object centre and just
        above its top face. Returns the attached body id or None.
        """
        ee_pos, _ = self.ee_pose()
        best, best_d = None, 0.04
        for obj in self.objects:
            pos = np.array(self.object_position(obj["id"]))
            top = pos[2] + obj["half_h"]
            horiz = float(np.linalg.norm(pos[:2] - ee_pos[:2]))
            above = float(ee_pos[2] - top)
            if horiz < best_d and -0.01 < above < 0.06:
                best, best_d = obj["id"], horiz
        if best is None:
            return None
        self.constraint = p.createConstraint(
            self.robot, EE_LINK, best, -1, p.JOINT_FIXED,
            (0, 0, 0), (0, 0, 0), (0, 0, 0))
        self.held_id = best
        return best

    def release(self):
        if self.constraint is not None:
            p.removeConstraint(self.constraint)
            self.constraint = None
            self.held_id = None
            for _ in range(40):
                self._step_sim()

    def held_object(self):
        """Body id currently held, or None (checked by proximity to the EE)."""
        if self.held_id is None:
            return None
        ee_pos, _ = self.ee_pose()
        pos, _ = p.getBasePositionAndOrientation(self.held_id)
        if float(np.linalg.norm(np.array(pos) - ee_pos)) < 0.10:
            return self.held_id
        return None

    def object_position(self, body_id):
        pos, _ = p.getBasePositionAndOrientation(body_id)
        return np.array(pos)

    def object_in_bin(self, body_id, bin_name):
        cx, cy = self.bins[bin_name]
        pos = self.object_position(body_id)
        return (abs(pos[0] - cx) < BIN_HALF and abs(pos[1] - cy) < BIN_HALF
                and pos[2] < TABLE_TOP_Z + 0.10)

    def step(self, n=1):
        for _ in range(n):
            self._step_sim()
