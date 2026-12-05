# a2a-robots-sharpa

[Sharpa Wave](https://github.com/sharpa-robotics) hands for [a2a-robots](https://github.com/hybroai/a2a-robots). This release has the MuJoCo backend; the Sharpa SDK backend for the real hands will be added here once the SDK is available.

Install from PyPI: `pip install a2a-robots-sharpa`.

## MuJoCo backend

`SharpaMujocoBackend` runs `dual_sharpa_wave.xml` from [sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) (Apache-2.0): two hands, each on a 6-DoF floating base, with no arm or body model.

- The hand pose is the palm frame (`<hand>_hand_C_MC`) in `world` by default, or the configured `ToolFrame` TCP when `tools=` is passed to `SharpaMujocoBackend` (or `Chain.tool_frame` on `MujocoPlanner`). Each hand has one startup-configured TCP (`supports_tool_selection=False`; advertised via `controller_frames()` / `frames/v1`), and collision geometry must still be modeled in the MuJoCo scene. Work frames can be added on `RobotAdapter(..., frames=...)`. `move_to` and `move_path` ask the planner for a joint trajectory for the base joints and stream it to the model's position actuators, one target per control step, the way a real arm takes joint targets from a host-side planner.
- The default planner is `MujocoPlanner` on the same model (`PathCheck.COLLISION`). It solves inverse kinematics, interpolates (and optionally blends for `move_path`) the joints at up to 5 cm/s and 0.5 rad/s with smooth start and stop, checks every point against configured workspace/zones and the current scene, and rejects a colliding path with `collision` (naming the obstacle) before anything moves. Objects the hand already touches, such as one it holds, are not treated as obstacles. Pass `planner=` to use another `a2a_robots.planning.Planner`.
- A target outside the base joint range returns `unreachable`; a path passing near a kinematic singularity (6×N geometric Jacobian smallest singular value below `min_singular_value`, default `1e-2`—calibrated for the unit-scale floating base near Euler gimbal lock, higher than the `1e-3` default on link-length-scaled revolute arms; pass `min_singular_value=None` to disable) returns `singularity` (while allowing moves that escape an existing singularity); a substep hinge jump exceeding `max_joint_delta_rad` (default `1.0` rad) returns `configuration_change`; a hand or finger motion that does not converge within `settle_time_s` returns `not_settled`.
- `close` bends the flexion joints to `grasp_closure` (default 0.6) of their range and keeps abduction at zero; `open` straightens the fingers. `contact` is the normal force in newtons on each finger (and `palm`) from anything outside the hand. `held` means the thumb and another finger are both in contact. A close that touches something but ends without holding it returns `slipped`.
- The hand bodies have gravity compensation, as if mounted on an arm, so the base does not sag. Objects in the scene still fall.
- The simulation advances only while a skill runs, paced to wall-clock time unless `realtime=False`. Every control step (20 ms) checks the stop flag.

The meshes are about 24 MB, so they are not committed here. `fetch_model()` downloads the model at a pinned commit on first use, checks its digest, and caches it under `~/.cache/a2a-robots/`.

```bash
uv run --directory packages/a2a-robots-sharpa python examples/serve_mujoco.py   # http://127.0.0.1:9100/
```

To add objects, edit the spec before compiling, as the example does:

```python
spec = mujoco.MjSpec.from_file(str(fetch_model()))
# spec.worldbody.add_geom(...) or add_body(...)
backend = SharpaMujocoBackend(load_model(spec))
```

## Tests

The unit tests use `tests/mini_dual_hand.xml`, a mesh-free model with the same joint and body names, so they need no download. `test_real_sharpa_model_moves_and_grasps` runs against the real model when `SHARPA_MODEL_DIR` is set:

```bash
uv run --directory packages/a2a-robots-sharpa python -m a2a_robots_sharpa ~/.cache/a2a-robots/sharpa-wave
SHARPA_MODEL_DIR=~/.cache/a2a-robots/sharpa-wave uv run --directory packages/a2a-robots-sharpa --extra dev pytest
```
