"""
04 - Humanoid Fighter (Booster K1)
==================================
PD control on the Booster K1 (22 DoF) performing a martial-arts / fighter combo:
  1. Smooth transition into fighting stance (kuda-kuda) + boxing guard
  2. Right front kick (chamber -> extend -> retract)
  3. Right straight punch (extend -> retract)
  4. Return to fighting stance and repeat smoothly

    Run:  uv run python 04_humanoid_wave.py
"""

import time

import mujoco
import mujoco.viewer
import numpy as np


# ======================================================================
# 1. Load the robot
# ======================================================================
# The K1 has no balance controller, so we delete its free joint.
# That pins the trunk in the air so it can kick and punch without falling over.

spec = mujoco.MjSpec.from_file("models/k1/K1_22dof.xml")
for j in [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]:
    spec.delete(j)
model = spec.compile()
data = mujoco.MjData(model)


# ======================================================================
# 2. Joint lookup & PD gains per joint group
# ======================================================================
# idx["right_elbow_yaw_joint"] -> position of that motor in data.ctrl
# qadr / vadr                  -> where that motor's joint lives in qpos / qvel

names = [model.actuator(i).name for i in range(model.nu)]
idx = {n: i for i, n in enumerate(names)}
joint = [model.actuator_trnid[i, 0] for i in range(model.nu)]
qadr = [model.jnt_qposadr[j] for j in joint]
vadr = [model.jnt_dofadr[j] for j in joint]

# Joint angle limits & actuator force limits for safe clamping
jnt_min = np.array([model.jnt_range[j, 0] for j in joint])
jnt_max = np.array([model.jnt_range[j, 1] for j in joint])
force_min = model.actuator_forcerange[:, 0].copy()
force_max = model.actuator_forcerange[:, 1].copy()

# Tuned PD gains: stronger on legs (higher inertia), responsive on arms, light on head
# Disetel lebih responsif untuk serangan cepat petarung
KP = np.zeros(model.nu)
KD = np.zeros(model.nu)
for i, name in enumerate(names):
    if "head" in name:
        KP[i], KD[i] = 20.0, 1.2
    elif "shoulder" in name or "elbow" in name:
        KP[i], KD[i] = 60.0, 2.5
    elif "knee" in name:
        KP[i], KD[i] = 160.0, 6.0
    elif "hip" in name:
        KP[i], KD[i] = 140.0, 5.5
    else:  # ankle
        KP[i], KD[i] = 80.0, 3.0


# ======================================================================
# 3. Fighter keyframe poses
# ======================================================================
# Coordinate frame: +X forward, +Y left, +Z up.
# At angle 0, arms are in T-pose and legs are straight down.

def make_pose(angles_dict, base=None):
    """Build a 22-DoF target vector from a dictionary of joint angles."""
    pose = np.zeros(model.nu) if base is None else base.copy()
    for name, val in angles_dict.items():
        pose[idx[name]] = val
    return np.clip(pose, jnt_min, jnt_max)


POSE_ZERO = np.zeros(model.nu)

# Posisi awal: kuda-kuda (orthodox fighting stance) + kedua tangan guard meninju
POSE_STANCE = make_pose({
    # Kepala fokus ke depan
    "aahead_yaw_joint": 0.0,
    "aahead_pitch_joint": 0.12,

    # Tangan kiri (lead guard di depan dada/dagu)
    "aaleft_shoulder_pitch_joint": -0.85,
    "left_shoulder_roll_joint": -1.25,
    "left_elbow_pitch_joint": 0.55,
    "left_elbow_yaw_joint": -1.65,

    # Tangan kanan (rear guard siap memukul)
    "aaright_shoulder_pitch_joint": -0.75,
    "right_shoulder_roll_joint": 1.25,
    "right_elbow_pitch_joint": 0.55,
    "right_elbow_yaw_joint": 1.85,

    # Kaki kiri (tumpuan depan kuda-kuda)
    "left_hip_pitch_joint": -0.55,
    "left_hip_roll_joint": 0.18,
    "left_hip_yaw_joint": 0.18,
    "left_knee_pitch_joint": 0.75,
    "left_ankle_pitch_joint": -0.20,
    "left_ankle_roll_joint": -0.18,

    # Kaki kanan (kaki belakang kuda-kuda, siap menendang)
    "right_hip_pitch_joint": 0.05,
    "right_hip_roll_joint": -0.20,
    "right_hip_yaw_joint": -0.25,
    "right_knee_pitch_joint": 0.65,
    "right_ankle_pitch_joint": -0.60,
    "right_ankle_roll_joint": 0.20,
})

# Fase angkat lutut sebelum tendangan (chamber)
POSE_KICK_CHAMBER = make_pose({
    "right_hip_pitch_joint": -1.45,
    "right_hip_roll_joint": -0.08,
    "right_hip_yaw_joint": 0.0,
    "right_knee_pitch_joint": 1.85,
    "right_ankle_pitch_joint": 0.20,
    "right_ankle_roll_joint": 0.0,
}, base=POSE_STANCE)

# Fase tendangan depan penuh (front kick extend)
POSE_KICK_EXTEND = make_pose({
    "right_hip_pitch_joint": -1.55,
    "right_hip_roll_joint": -0.05,
    "right_hip_yaw_joint": 0.0,
    "right_knee_pitch_joint": 0.10,
    "right_ankle_pitch_joint": 0.25,
    "right_ankle_roll_joint": 0.0,
}, base=POSE_STANCE)

# Fase pukulan lurus tangan kanan (right straight punch)
POSE_PUNCH_RIGHT = make_pose({
    "aaright_shoulder_pitch_joint": -1.55,
    "right_shoulder_roll_joint": 1.45,
    "right_elbow_pitch_joint": 0.10,
    "right_elbow_yaw_joint": 0.05,
}, base=POSE_STANCE)


# ======================================================================
# 4. Smooth trajectory interpolation: target_angles(t)
# ======================================================================

def smoothstep(s):
    """Smooth 0 -> 1 curve with zero velocity at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def blend(pose_a, pose_b, s):
    return (1.0 - smoothstep(s)) * pose_a + smoothstep(s) * pose_b


# Timeline untuk 1 siklus bertarung (tempo cepat, tajam & eksplosif)
# Format: (durasi_detik, pose_awal, pose_akhir)
CYCLE_SEGMENTS = [
    (0.35, POSE_STANCE,       POSE_STANCE),        # Siap di kuda-kuda & guard
    (0.14, POSE_STANCE,       POSE_KICK_CHAMBER),  # Angkat lutut cepat (chamber)
    (0.09, POSE_KICK_CHAMBER, POSE_KICK_EXTEND),   # Snap kick eksplosif ke depan
    (0.08, POSE_KICK_EXTEND,  POSE_KICK_EXTEND),   # Tahan puncak tendangan sangat singkat
    (0.10, POSE_KICK_EXTEND,  POSE_KICK_CHAMBER),  # Tarik kaki cepat
    (0.14, POSE_KICK_CHAMBER, POSE_STANCE),        # Jejakkan kembali kaki ke kuda-kuda
    (0.12, POSE_STANCE,       POSE_STANCE),        # Jeda tipis sebelum kombinasi pukulan
    (0.09, POSE_STANCE,       POSE_PUNCH_RIGHT),   # Pukulan straight kanan cepat (jab/cross)
    (0.07, POSE_PUNCH_RIGHT,  POSE_PUNCH_RIGHT),   # Impact pukulan
    (0.12, POSE_PUNCH_RIGHT,  POSE_STANCE),        # Tarik kembali ke posisi guard
    (0.30, POSE_STANCE,       POSE_STANCE),        # Tahan kuda-kuda sebelum kombo berikutnya
]
CYCLE_DURATION = sum(seg[0] for seg in CYCLE_SEGMENTS)
INTRO_DURATION = 0.70  # Transisi awal dari T-pose ke kuda-kuda dipercepat


def target_angles(t):
    """Return the 22-DoF target joint angles at simulation time t."""
    if t < INTRO_DURATION:
        return blend(POSE_ZERO, POSE_STANCE, t / INTRO_DURATION)

    tc = (t - INTRO_DURATION) % CYCLE_DURATION
    elapsed = 0.0
    for duration, pose_a, pose_b in CYCLE_SEGMENTS:
        if tc < elapsed + duration:
            return blend(pose_a, pose_b, (tc - elapsed) / duration)
        elapsed += duration

    return POSE_STANCE


# ======================================================================
# 5. Control loop
# ======================================================================

if __name__ == "__main__":
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t0 = time.time()

            q = data.qpos[qadr]       # current angles, in ctrl order
            qvel = data.qvel[vadr]

            tau = KP * (target_angles(data.time) - q) - KD * qvel
            data.ctrl[:] = np.clip(tau, force_min, force_max)

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0, model.opt.timestep - (time.time() - t0)))
