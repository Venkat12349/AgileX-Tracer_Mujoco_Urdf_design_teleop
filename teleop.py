"""Keyboard teleop for the Tracer model.  macOS: mjpython teleop.py"""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

WHEEL_RADIUS = 0.08   # m, must match tracer.urdf
TRACK = 0.52          # m, distance between the drive wheels
MAX_V, MAX_W = 1.0, 1.5  # m/s, rad/s


def build_model():
    spec = mujoco.MjSpec.from_file(str(Path(__file__).with_name("tracer.urdf")))
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    base = spec.body("base_link")
    base.pos = [0, 0, 0.135]
    base.add_freejoint()

    for body in spec.bodies:
        if body.name.startswith("caster_"):
            for geom in body.geoms:          # casters slide freely
                geom.condim = 1
                geom.priority = 1

    world = spec.worldbody
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1],
                   rgba=[0.75, 0.75, 0.78, 1])
    world.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
    for x, y in ((3, 1.5), (-2, 2), (1.5, -2)):   # landmarks
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.15, 0.15, 0.15],
                       pos=[x, y, 0.15], rgba=[0.2, 0.5, 0.8, 1])

    for side in ("left", "right"):           # wheel speed motors
        act = spec.add_actuator(name=f"{side}_motor",
                                target=f"{side}_wheel_joint",
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_velocity(kv=8)
        act.forcerange = [-15, 15]
        act.forcelimited = True
    return spec.compile()


def wheel_speeds(v, w):
    """Differential drive: body velocity -> (left, right) wheel rad/s."""
    return ((v - w * TRACK / 2) / WHEEL_RADIUS,
            (v + w * TRACK / 2) / WHEEL_RADIUS)


def main():
    model = build_model()
    data = mujoco.MjData(model)
    cmd = [0.0, 0.0]  # v, w

    def on_key(key):
        # arrow keys: 265 up, 264 down, 263 left, 262 right; 32 space
        if key == 265: cmd[0] = min(cmd[0] + 0.2, MAX_V)
        elif key == 264: cmd[0] = max(cmd[0] - 0.2, -MAX_V)
        elif key == 263: cmd[1] = min(cmd[1] + 0.3, MAX_W)
        elif key == 262: cmd[1] = max(cmd[1] - 0.3, -MAX_W)
        elif key == 32: cmd[0] = cmd[1] = 0.0
        else: return
        print(f"speed {cmd[0]:+.1f} m/s, turn {cmd[1]:+.1f} rad/s")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        while viewer.is_running():
            start = time.time()
            data.ctrl[:] = wheel_speeds(*cmd)
            for _ in range(8):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0, 8 * model.opt.timestep - (time.time() - start)))


if __name__ == "__main__":
    main()
