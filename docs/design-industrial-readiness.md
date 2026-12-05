# Design Doc: Industrial-Ready Paths, Controller-Sourced Safety, and Failure Semantics

- **Status:** Implemented (targeting `0.2.0`)
- **Target packages:** `a2a-robots` (`0.2.0`), `a2a-robots-sharpa`, `a2a-robots-lerobot`, `a2a-robots-pollen`
- **Out of scope:** `a2a-robots-ros2` (untyped bring-up bridge)

---

## 1. Motivation & Problem Statement

`a2a-robots` currently exposes a small, uniform A2A skill contract (`observe`, `move_to`, `open`, `close`, `stop`) with adapter-enforced safety limits and one result envelope. That contract works well for desk arms and MuJoCo simulation, but industrial robotics review highlighted four concrete gaps:

1. **Single-step `move_to` does not match industrial motion execution.** [`SafetyLimits`](../src/a2a_robots/limits.py#L30-L36) defaults to `max_step_m = 0.01` (1 cm) and `max_step_rad = 0.05`. Industrial cells send a full validated path to the controller and let it blend and execute smoothly rather than stop-and-settling every centimeter across A2A round-trips.
2. **Duplicated safety limits drift from the controller.** [`RobotAdapter`](../src/a2a_robots/adapter.py#L89-L99) requires a manually constructed `SafetyLimits` copy. On industrial robots, certified safety (safe zones, safety planes, reduced speed, e-stop) lives in the controller/safety PLC. Maintaining a second copy in Python risks drift between what the Agent Card advertises and what the cell actually enforces.
3. **Path checking is documented, not enforced.** [`README.md`](../README.md#L87) notes that `RobotAdapter` only checks the target pose and real hardware needs path checks, yet both real-hardware packages ([`LeRobotKinematicsPlanner`](../packages/a2a-robots-lerobot/src/a2a_robots_lerobot/planner.py#L242-L294) and [`Reachy2Planner`](../packages/a2a-robots-pollen/src/a2a_robots_pollen/planner.py#L142-L186)) currently check only endpoint IK + joint delta with no collision or intermediate-point workspace validation, and neither `RobotController` nor `RobotAdapter` enforces or advertises whether path checking is active.
4. **`unreachable` conflates pre-flight rejection with execution failure.** [`FailureCode.UNREACHABLE`](../src/a2a_robots/skills.py#L38) is returned for IK failure, planned path collision ([`sharpa/planner.py`](../packages/a2a-robots-sharpa/src/a2a_robots_sharpa/planner.py#L87)), post-motion settle failure ([`sharpa`](../packages/a2a-robots-sharpa/src/a2a_robots_sharpa/mujoco_backend.py#L124), [`lerobot`](../packages/a2a-robots-lerobot/src/a2a_robots_lerobot/backend.py#L356), [`pollen`](../packages/a2a-robots-pollen/src/a2a_robots_pollen/backend.py#L275)), and even missing grippers ([`lerobot`](../packages/a2a-robots-lerobot/src/a2a_robots_lerobot/backend.py#L364)). An agent needs to react differently when nothing moved vs. when the robot moved and failed to settle.

---

## 2. Design Principles & Non-Goals

### Principles
- **Preserve the core contract:** one skill at a time, refused before anything moves on pre-flight failure, uniform `SkillResult` envelope.
- **Fail-closed, never silently clamp:** mismatches and missing safety checks fail fast at startup or refuse the request before moving.
- **Zero heavy dependencies in core `a2a-robots`:** stdlib + `a2a-adapter` only (no NumPy, MuJoCo, Pinocchio, or ROS in core).
- **One abstraction across desk arms, simulators, and industrial cells:** keep `move_to` and adapter-supplied `SafetyLimits` working cleanly for simple robots while making industrial patterns first-class.
- **Honest safety boundary:** `a2a-robots` is not a safety-rated PLC (ISO 10218 / ISO 13849). On industrial hardware, certified safety stays in the controller; `a2a-robots` reflects controller limits accurately, pre-validates before motion, and reports controller safety trips cleanly.

### Non-Goals
- Sending vendor-specific robot programs (RAPID, KRL, TP, URScript) over A2A.
- High-rate closed-loop servoing over A2A JSON-RPC.
- Replacing hardware e-stop or safety PLC interlocks.

---

## 3. Architecture Overview

```mermaid
flowchart LR
    Agent["A2A Client / Planner Agent"] -->|"JSON-RPC skill request"| Adapter["RobotAdapter (Agent Card + Parsing)"]
    Adapter --> Controller["RobotController (Busy, Pre-flight, PathCheck, Timeouts, Stop)"]
    Controller -->|"validate + execute + poll stop"| Backend["RobotBackend"]

    subgraph DeskSim["Desk / Simulation Backend (Sharpa, LeRobot, Pollen)"]
        Backend --> HostPlanner["Planner (IK + EE Workspace / Collision Check)"]
        HostPlanner -->|"JointTrajectory"| StreamLoop["Host Streaming Loop (50 Hz)"]
    end

    subgraph Industrial["Industrial Cell Backend (UR, ABB, FANUC, KUKA, MoveIt)"]
        Backend --> CellCheck["Full-Path Reach + Collision Validator"]
        CellCheck -->|"Validated Path / Program"| PLC["Robot Controller + Safety PLC"]
        PLC -.->|"ControllerLimits (startup) + SafetyState (live)"| Backend
    end
```

---

## 4. Phase 1: Clean Failure Semantics & Capability-Gated Skills

### 4.1 Split `FailureCode` into Pre-Flight vs. Execution Outcomes

Every `FailureCode` unambiguously tells the agent whether the robot moved and how to recover.

| `FailureCode` | Phase | Robot Moved? | Meaning | Typical Agent Recovery |
| --- | --- | --- | --- | --- |
| `step_too_large` | Pre-flight | **No** | Single `move_to` exceeds `max_step_m` or `max_step_rad`. Result includes `limits`. | Split move into smaller steps or use `move_path`. |
| `path_too_long` *(new)* | Pre-flight | **No** | `move_path` exceeds `max_waypoints` or `max_path_length_m`. Result includes path `limits`. | Split into multiple shorter `move_path` calls (or thin waypoints). |
| `out_of_workspace` | Pre-flight | **No** | Target pose, waypoint, or swept trajectory exits `workspace` or violates a `keep_out_zone` / `safety_plane`. Result includes `limits`. | Re-target inside safe bounds. |
| `busy` | Pre-flight | **No** | Another skill is running, robot is stopping, or previous motion thread has not finished. | Wait, `observe`, or `stop`. |
| `unreachable` | Pre-flight | **No** | No kinematic/joint solution (IK failed or joint position limits exceeded). | Choose a different pose or orientation. |
| `singularity` *(new)* | Pre-flight | **No** | Target pose or swept path passes too close to a kinematic singularity (low Jacobian singular value / wrist, elbow, or shoulder alignment). | Slightly tilt orientation or add an intermediate detour waypoint around the singular region. |
| `configuration_change` *(new)* | Pre-flight | **No** | IK succeeds, but reaching the target or continuing along the path requires switching arm configuration branch (elbow/shoulder/wrist flip, turn wrap, or joint jump > `max_joint_delta_rad`). | Choose an alternate orientation/approach, reposition through a neutral pose, or split a large move into smaller steps. |
| `collision` *(new)* | Pre-flight | **No** | Planned path collides with an obstacle, fixture, or robot self. | Re-route via intermediate waypoints. |
| `safety_stopped` *(new)* | Pre-flight or Mid-motion | **Check `final_pose` & `safety`** | Safety controller refused or halted motion (e-stop, protective stop, light curtain, safety-config drift). | Stop retrying; inspect `safety` state / alert operator. |
| `stopped` | Mid-motion | **Yes** | `stop` skill was requested during motion. | Inspect `final_pose`; safe to resume. |
| `timeout` | Mid-motion | **Yes** | Motion exceeded controller `skill_timeout_s` and was stopped + held. | Inspect `final_pose`; check for stall or slow path. |
| `not_settled` *(new)* | Post-motion | **Yes** | Command finished its settle window without reaching pose/gripper tolerances (unmodeled contact, sag, jam). Robot is held at its current pose. | Inspect `final_pose` and `contact`; accept, back off, or retry. |
| `slipped` | Mid/Post-motion | **Yes** | Grasp contacted an object during `close` but lost it before settling. | Re-observe object and retry grasp. |

```mermaid
flowchart TD
    Req["Skill Request"] --> Parse{"Schema & Capability Valid?"}
    Parse -- "No" --> ReqErr["A2A Task Failed (RequestError)"]
    Parse -- "Yes" --> SafeState{"Controller Safety OK?"}
    SafeState -- "E-stop / Protective Stop / Drift" --> SafeStop["safety_stopped (nothing moved)"]
    SafeState -- "OK" --> Busy{"Idle?"}
    Busy -- "No" --> BusyCode["busy (nothing moved)"]
    Busy -- "Yes" --> PreCheck{"Limits + Reach + Path Check"}
    PreCheck -- "Step / Path Budget" --> Budget["step_too_large / path_too_long"]
    PreCheck -- "Bounds / Zone" --> OOW["out_of_workspace"]
    PreCheck -- "IK / Joint Limits" --> Unreach["unreachable (nothing moved)"]
    PreCheck -- "Singularity / Branch Flip" --> KinRefuse["singularity / configuration_change (nothing moved)"]
    PreCheck -- "Obstacle / Self" --> Coll["collision (nothing moved)"]
    PreCheck -- "Valid" --> Exec["Execute Motion"]
    Exec --> Outcome{"Execution Outcome"}
    Outcome -- "Converged" --> Success["success: true"]
    Outcome -- "stop() called" --> Stopped["stopped (held)"]
    Outcome -- "skill_timeout_s" --> Timeout["timeout (stopped + held)"]
    Outcome -- "Safety PLC trip" --> SafeTrip["safety_stopped"]
    Outcome -- "Tolerance missed" --> NotSettled["not_settled (held)"]
    Outcome -- "Grasp lost" --> Slipped["slipped"]
```

### 4.2 Freeze on `not_settled` (Hardware Torque Safety)

When `skill_timeout_s` fires, [`RobotController._run_worker`](../src/a2a_robots/controller.py#L149-L150) calls `await self.stop()`, which calls `backend.hold()`. Previously, when a backend's internal settle window expired without converging, `RobotController` returned without calling `hold()`—meaning real-hardware servos stayed powered commanding an unreachable target (potentially continuing to push against an unmodeled obstacle or jammed gripper).

**Rule:** Whenever a motion returns `FailureCode.NOT_SETTLED`, `RobotController` calls `await asyncio.to_thread(self.backend.hold)` before observing and returning the `SkillResult`.
- Verified safe on both [`LeRobotArmBackend.hold()`](../packages/a2a-robots-lerobot/src/a2a_robots_lerobot/backend.py#L464-L474) and [`Reachy2Backend.hold()`](../packages/a2a-robots-pollen/src/a2a_robots_pollen/backend.py#L368-L393): because `_closed_hands` is only updated on successful `close`, `hold()` freezes the arm at its measured joints and holds the gripper at its measured opening (never slamming shut).

### 4.3 `SkillResult.limits` Generalization

Widen [`SkillResult.limits`](../src/a2a_robots/skills.py#L80) from `dict[str, float] | None` to `dict[str, float | int] | None`:
- On `step_too_large` / `out_of_workspace` for `move_to`: include non-`None` step limits (`max_step_m`, `max_step_rad`).
- On `path_too_long` / `out_of_workspace` for `move_path`: include `max_waypoints` and non-`None` `max_path_length_m`.

### 4.4 Per-Backend `supported_skills` & `gripper_hands`

Today [`SKILLS`](../src/a2a_robots/adapter.py#L46-L61) is a module-level constant, forcing gripperless arms (`ArmSpec(gripper_action_key=None)` or welding/spindle industrial arms) to advertise `open`/`close` and fail with `FailureCode.UNREACHABLE` at runtime.

Add capability properties on [`RobotBackend`](../src/a2a_robots/backend.py#L33-L57):

```python
class RobotBackend(ABC):
    @property
    def supported_skills(self) -> frozenset[Skill]:
        """Skills this backend supports. Must include OBSERVE and STOP."""
        return frozenset({Skill.OBSERVE, Skill.MOVE_TO, Skill.OPEN, Skill.CLOSE, Skill.STOP})

    @property
    def gripper_hands(self) -> frozenset[str]:
        """Subset of ``hands`` equipped with a gripper for ``open``/``close``."""
        if Skill.OPEN in self.supported_skills or Skill.CLOSE in self.supported_skills:
            return self.hands
        return frozenset()
```

- `RobotController.__init__` validates that `OBSERVE` and `STOP` are in `supported_skills` and `gripper_hands <= hands`.
- `RobotAdapter.get_metadata()` advertises **only** skills in `backend.supported_skills`.
- `parse_request(payload, hands, supported_skills=..., gripper_hands=...)` rejects unsupported skills or `open`/`close` on gripperless hands with `RequestError` (A2A task `failed`).

### 4.5 Package Updates in Phase 1
- `a2a-robots-sharpa`: `MujocoPlanner` raises `PlanError(FailureCode.COLLISION, ...)` on contact hit; `SharpaMujocoBackend` returns `FailureCode.NOT_SETTLED` when hand or fingers do not settle within `settle_time_s`.
- `a2a-robots-lerobot`: `LeRobotArmBackend` returns `FailureCode.NOT_SETTLED` when arm or gripper fails to settle; sets `gripper_hands` from specs with `gripper_action_key is not None` and omits `OPEN`/`CLOSE` from `supported_skills` when no hand has a gripper.
- `a2a-robots-pollen`: `Reachy2Backend` returns `FailureCode.NOT_SETTLED` when arm or gripper fails to settle.

---

## 5. Phase 2: Mandatory Path Checking (Enforced in `RobotController`)

### 5.1 `PathCheck` Contract

Add an ordered capability level in `a2a_robots.planning` (re-exported from `a2a_robots`):

```python
class PathCheck(StrEnum):
    NONE = "none"  # Only endpoint IK / target pose checked (e.g. FakeBackend)
    EE_WORKSPACE = "ee_workspace"  # Joint limits + intermediate end-effector FK poses verified inside workspace/zones (does NOT check elbow/link collisions)
    COLLISION = "collision"  # Full swept robot + scene/cell collision check before motion
```

> [!NOTE]
> Naming the intermediate tier `ee_workspace` (rather than `workspace`) makes the guarantee honest in the Agent Card and code: end-effector FK along the trajectory verifies that the hand stays inside safe zones, but does **not** guarantee that elbow or upper-arm links stay clear of fixtures or self-collision. Full link-swept safety requires `PathCheck.COLLISION`.

Expose `path_check` on both `Planner` and `RobotBackend`, plus a single-source-of-truth limits hook:

```python
class Planner(ABC):
    @property
    def path_check(self) -> PathCheck:
        return PathCheck.NONE


class RobotBackend(ABC):
    @property
    def path_check(self) -> PathCheck:
        return PathCheck.NONE

    def configure_limits(self, limits: SafetyLimits) -> None:
        """Called once by RobotController with resolved effective limits."""
```

- Planner-backed backends (`SharpaMujocoBackend`, `LeRobotArmBackend`, `Reachy2Backend`) delegate `backend.path_check` to `self._planner.path_check`.
- Industrial backends whose hardware controller or external MoveIt/cuMotion service validates swept collisions before executing return `PathCheck.COLLISION` directly.

### 5.2 Fail-Closed Enforcement in `RobotController` (and `RobotAdapter`)

Enforcement lives in **`RobotController.__init__`** (so direct controller callers cannot bypass it) and is exposed through `RobotAdapter.__init__`:

```python
class RobotController:
    def __init__(
        self,
        backend: RobotBackend,
        limits: SafetyLimits | None = None,
        *,
        require_path_check: PathCheck = PathCheck.COLLISION,
    ) -> None:
```

Startup validation rules (raising `ValueError` with a clear remediation message):
1. **Baseline check:** `backend.path_check >= require_path_check` (`NONE < EE_WORKSPACE < COLLISION`).
   - `SharpaMujocoBackend` (default `MujocoPlanner`) and collision-checked industrial backends pass with zero extra configuration.
   - Desk arms without a 3D scene model (`LeRobotArmBackend`, `Reachy2Backend`) pass `require_path_check=PathCheck.EE_WORKSPACE` (never `NONE` in hardware examples/docs).
   - `FakeBackend` tests and examples explicitly pass `require_path_check=PathCheck.NONE`.
2. **Strict gate for unbounded moves and `move_path`:** Unbounded steps (`max_step_m is None` or `max_step_rad is None`) and `Skill.MOVE_PATH` require `backend.path_check is PathCheck.COLLISION`, **except** when `require_path_check is PathCheck.NONE` (explicitly opting out for test doubles like `FakeBackend`). Lowering `require_path_check` to `EE_WORKSPACE` for a desk arm's bounded `move_to` therefore cannot accidentally enable unbounded jumps or un-collision-checked `move_path`.
3. **Always advertised:** `path_check` is published in the Agent Card's `safety-limits/v2` extension so client agents know what guarantee is active.

### 5.3 Upgrading Existing Real-Hardware Planners

- Add `SafetyLimits.check_pose(pose) -> tuple[FailureCode, str] | None` covering `workspace`, `keep_out_zones`, and `safety_planes`.
- `RobotController.__init__` calls `backend.configure_limits(self.limits)` so backends forward the resolved limits directly to their planner with zero duplication.
- Update `LeRobotKinematicsPlanner` and `Reachy2Planner` to run FK on **every interpolated trajectory point** and check `limits.check_pose(pt)` (raising `PlanError(FailureCode.OUT_OF_WORKSPACE, ...)` if an intermediate point exits the workspace) plus joint limits where available. This upgrades both hardware packages from `PathCheck.NONE` to `PathCheck.EE_WORKSPACE` out of the box.

---

## 6. Phase 3: Controller-Sourced Safety Limits & Live Safety State

### 6.1 Separating `ControllerLimits` (Physical) from `SafetyLimits` (Adapter Execution)

Mixing hardware safety bounds and adapter execution timeouts into a single dataclass creates a conflict: controllers do not own `skill_timeout_s` or `max_step_m`, so merging a controller's default `skill_timeout_s=10.0` with a user's `skill_timeout_s=60.0` would falsely trigger a "looser than controller" error.

Keep the two cleanly separated in [`limits.py`](../src/a2a_robots/limits.py):

```python
@dataclass(frozen=True, slots=True)
class SafetyPlane:
    """Half-space in workspace.frame: dot(normal, position) <= offset_m is allowed."""

    name: str
    normal: tuple[float, float, float]
    offset_m: float


@dataclass(frozen=True, slots=True)
class BoxZone:
    """Axis-aligned box in workspace.frame."""

    name: str
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    max_speed_m_s: float | None = None  # None => forbidden keep-out zone


@dataclass(frozen=True, slots=True)
class ControllerLimits:
    """Physical safety envelope read directly from a robot controller / safety PLC."""

    workspace: (
        Workspace  # Conservative outer AABB in frame (even for plane/sphere controllers like UR)
    )
    keep_out_zones: tuple[BoxZone, ...] = ()
    safety_planes: tuple[SafetyPlane, ...] = ()
    reduced_speed_zones: tuple[BoxZone, ...] = ()
    max_speed_m_s: float | None = None
    max_speed_rad_s: float | None = None
    revision: str | None = None  # Controller safety-config hash/version for drift detection


@dataclass(frozen=True, slots=True)
class SafetyLimits:
    """Effective or adapter-configured limits."""

    workspace: Workspace | None = None  # Required unless backend.controller_limits() provides one
    keep_out_zones: tuple[BoxZone, ...] = ()
    safety_planes: tuple[SafetyPlane, ...] = ()
    reduced_speed_zones: tuple[BoxZone, ...] = ()
    max_step_m: float | None = 0.01
    max_step_rad: float | None = 0.05
    max_speed_m_s: float | None = None
    max_speed_rad_s: float | None = None
    max_path_length_m: float | None = None
    max_waypoints: int = 100
    skill_timeout_s: float = 10.0
    stop_timeout_s: float = 2.0
    source: Literal["adapter", "controller", "merged"] = "adapter"
    revision: str | None = None
```

> [!TIP]
> Existing `SafetyLimits(workspace=Workspace(...))` calls continue working unchanged. For an industrial backend that supplies `ControllerLimits`, integrators can write either:
> - `RobotAdapter(ur_backend)` — pure controller physical limits + default execution limits (with `max_step_m=None, max_step_rad=None` when `COLLISION` + `MOVE_PATH` are active), or
> - `RobotAdapter(ur_backend, SafetyLimits(skill_timeout_s=60.0, max_step_m=None, max_step_rad=None))` — custom execution timeouts/path budgets without duplicating `workspace` or conflicting with controller defaults.

### 6.2 Strict Fail-Fast Resolution (`resolve_limits`)

Add an optional hook on `RobotBackend`:

```python
class RobotBackend(ABC):
    def controller_limits(self) -> ControllerLimits | None:
        """Read static physical safety limits from the controller at startup, if supported."""
        return None
```

Resolution in `RobotController.__init__(backend, limits)`:
1. `ctrl = backend.controller_limits()`.
2. **Neither `ctrl` nor `limits` provides a `workspace`** → raise `ValueError`.
3. **Only `limits` (`ctrl is None`)** → `source="adapter"`.
4. **Only `ctrl` (`limits is None`)** → build `SafetyLimits` from `ctrl` with `source="controller"`, `revision=ctrl.revision`, and `max_step_m=None, max_step_rad=None` if `backend.path_check is PathCheck.COLLISION` and `Skill.MOVE_PATH in backend.supported_skills` (otherwise `0.01` / `0.05`).
5. **Both `ctrl` and `limits` provided** → validate & merge with `source="merged"`:
   - **Never silently clamp physical bounds:**
     - If `limits.workspace is not None`: `frame` must equal `ctrl.workspace.frame`, and `limits.workspace` must be **contained inside** `ctrl.workspace` (`ctrl.min_xyz <= limits.min_xyz` and `limits.max_xyz <= ctrl.max_xyz`). Otherwise raise `ValueError` explaining the mismatch.
     - If `limits.max_speed_m_s is not None` and `ctrl.max_speed_m_s is not None` and `limits.max_speed_m_s > ctrl.max_speed_m_s`: raise `ValueError`. (Same for `max_speed_rad_s`.)
   - **Strictly additive zones:** `keep_out_zones`, `safety_planes`, and `reduced_speed_zones` are the union of `ctrl` and `limits`.
   - **`reduced_speed_zones` enforcement:** advertised on the Agent Card and owned by the robot controller / safety PLC. Live slowdowns appear as `SafetyState.mode=reduced` / `speed_scale`. Host-side planners apply global `max_speed_m_s` / `max_speed_rad_s` only; they do not clamp per reduced-speed zone.
   - **Execution limits:** `max_step_m`, `max_step_rad`, `max_path_length_m`, `max_waypoints`, `skill_timeout_s`, and `stop_timeout_s` come directly from `limits` with no conflict against `ctrl`.
   - **`revision`:** preserved from `ctrl.revision`.

### 6.3 Static Agent Card vs. Dynamic Runtime `SafetyState`

> [!IMPORTANT]
> `a2a_adapter.to_a2a()` invokes `adapter.get_metadata()` **once at server startup** to build the static `AgentCard`, and A2A clients typically cache Agent Cards. Therefore:
> - **Static cell configuration** (`workspace`, `keep_out_zones`, `safety_planes`, `reduced_speed_zones`, speed ceilings, `source`, `path_check`, `revision`) goes in the **Agent Card** extension.
> - **Live safety state** (e-stop, protective stop, active reduced-speed mode, config drift) is surfaced at **runtime** in `observe()` and every `SkillResult`.

Add runtime safety types:

```python
class SafetyMode(StrEnum):
    NORMAL = "normal"
    REDUCED = "reduced"
    PROTECTIVE_STOP = "protective_stop"
    ESTOP = "estop"
    FAULT = "fault"


@dataclass(frozen=True, slots=True)
class SafetyState:
    mode: SafetyMode = SafetyMode.NORMAL
    speed_scale: float = 1.0  # Effective fraction in [0.0, 1.0]
    detail: str | None = None
    limits_revision: str | None = None
```

- Optional method on `RobotBackend`: `safety_state(self) -> SafetyState | None` (default `None`).
- `SkillResult` gains an optional `safety: dict[str, Any] | None = None` field (omitted from JSON when `None`, matching `limits`).
- **Pre-flight enforcement in `RobotController._run_motion`:**
  1. If `state.mode in (SafetyMode.ESTOP, SafetyMode.PROTECTIVE_STOP, SafetyMode.FAULT)` → refuse before motion with `FailureCode.SAFETY_STOPPED`.
  2. **Post-startup drift guard:** if `self.limits.revision is not None` **and** `state.limits_revision is not None` **and** `state.limits_revision != self.limits.revision` → refuse new motion with `FailureCode.SAFETY_STOPPED` (`"controller safety configuration changed since startup; restart adapter"`). A live `SafetyState` that omits `limits_revision` is treated as "not reporting revision" (still useful for e-stop/mode), not as drift.
  3. Mid-motion e-stop / protective stop is **backend-owned**: `RobotController` checks `safety_state()` only before starting a skill. Host-streaming and industrial backends must abort on controller trips while executing and return `FailureCode.SAFETY_STOPPED` (or `STOPPED` when the adapter's stop flag is set).

### 6.4 Agent Card Extension (`safety-limits/v2`)

Bump `SAFETY_LIMITS_EXTENSION` to `v2` once for `0.2.0` with all Phase 3 and Phase 4 fields finalized together:

```json
{
  "uri": "https://github.com/hybroai/a2a-robots/extensions/safety-limits/v2",
  "description": "Safety limits enforced before motion.",
  "required": false,
  "params": {
    "source": "controller",
    "path_check": "collision",
    "revision": "sha256:9f2c...",
    "frame": "world",
    "workspace": {"min_xyz": [-0.8, -0.8, 0.0], "max_xyz": [0.8, 0.8, 1.2]},
    "keep_out_zones": [
      {"name": "fixture_pillar", "min_xyz": [0.2, 0.2, 0.0], "max_xyz": [0.35, 0.35, 0.5]}
    ],
    "safety_planes": [
      {"name": "cell_door", "normal": [1.0, 0.0, 0.0], "offset_m": 0.75}
    ],
    "reduced_speed_zones": [],
    "max_step_m": null,
    "max_step_rad": null,
    "max_speed_m_s": 0.25,
    "max_speed_rad_s": 1.0,
    "max_path_length_m": 3.0,
    "max_waypoints": 100,
    "skill_timeout_s": 30.0,
    "stop_timeout_s": 2.0
  }
}
```

---

## 7. Phase 4: Full-Path Skill (`move_path`)

### 7.1 Wire Contract

Add `Skill.MOVE_PATH = "move_path"` (included in `MOTION_SKILLS`):

```json
{
  "skill": "move_path",
  "args": {
    "hand": "right",
    "waypoints": [
      {
        "frame": "world",
        "units": "m",
        "position": [0.30, -0.20, 0.25],
        "orientation": {"quaternion": [1, 0, 0, 0]}
      },
      {
        "frame": "world",
        "units": "m",
        "position": [0.55, 0.10, 0.25],
        "orientation": {"quaternion": [1, 0, 0, 0]}
      }
    ],
    "blend_radius_m": 0.01,
    "speed_scale": 0.5
  }
}
```

Validation rules in `parse_request`:
- `hand`: required, must be in `backend.hands`.
- `waypoints`: required non-empty list of valid `Pose` objects (`frame`, `units: "m"`, 3 finite numbers, unit quaternion). Empty list → `RequestError`.
- `blend_radius_m`: optional finite float `>= 0.0` (default `0.0`). Applies to interior waypoints only; the robot always stops at `waypoints[-1]`.
- `speed_scale`: optional finite float in `(0.0, 1.0]` (default `1.0`). Scales speed *down* relative to controller/planner limits; never exceeds them.
- Any unknown arg or invalid value raises `RequestError` (A2A task `failed`).

### 7.2 Pre-Flight Check & Execution Semantics

In [`RobotController._run_motion`](../src/a2a_robots/controller.py#L93-L143):
1. All `waypoints[i].frame` must be `workspace.frame` or a registered work frame (else `RequestError`), and are resolved into `workspace.frame` before limit checks.
2. Check busy/stopping flags (`FailureCode.BUSY`) and live `safety_state()` (`FailureCode.SAFETY_STOPPED`).
3. Run `limits.check_path(current, waypoints)`:
   - `len(waypoints) > limits.max_waypoints` → `FailureCode.PATH_TOO_LONG` (with path `limits` included).
   - Every waypoint checked with `limits.check_pose(wp)` → first violation returns `FailureCode.OUT_OF_WORKSPACE` naming the waypoint index (with `limits` included).
   - If `limits.max_path_length_m is not None`, check total polyline chord length `current → w0 → ... → wn` → else `FailureCode.PATH_TOO_LONG` (with path `limits` included).
   - `max_step_m` / `max_step_rad` are **not** applied to `move_path` segments; safety is enforced by mandatory `PathCheck.COLLISION` validation.
4. Call `backend.move_path(hand, waypoints, stop, blend_radius_m=..., speed_scale=...)`:
   - **Atomic pre-validation requirement:** the backend/planner MUST validate reachability, joint limits, singularity avoidance, configuration continuity, workspace/zone containment, and collision across **every segment** (`current → w0 → ... → wn`) before issuing any motion command to hardware. If segment `k` fails, nothing moves and the backend returns `MotionOutcome(FailureCode.UNREACHABLE | SINGULARITY | CONFIGURATION_CHANGE | COLLISION | OUT_OF_WORKSPACE, detail=...)`.
   - **Industrial execution:** send the entire validated path/program to the controller, then monitor controller status in a loop polling `stop` (e.g., 20–50 Hz). If `stop` is set, trigger controller motion abort immediately and return `MotionOutcome(FailureCode.STOPPED, ...)`.
   - **Streaming execution:** host-streaming backends call `Planner.plan_path(...)` to generate one combined smooth `JointTrajectory` (no stop-and-settle between interior waypoints) and stream it in a single `_run()` loop.
5. If the outcome is `FailureCode.NOT_SETTLED`, `RobotController` calls `backend.hold()` before observing and returning.
6. On success (`outcome.failure_code is None and not self._stop.is_set()`), record `self._commanded[hand] = waypoints[-1]`, so a follow-up small `move_to` (e.g., final 1 cm grasp approach) measures smoothly from the path's endpoint.

### 7.3 `RobotBackend` and `Planner` Extensions

```python
# src/a2a_robots/backend.py
class RobotBackend(ABC):
    ...

    def move_path(
        self,
        hand: str,
        waypoints: Sequence[Pose],
        stop: threading.Event,
        *,
        blend_radius_m: float = 0.0,
        speed_scale: float = 1.0,
    ) -> MotionOutcome:
        raise NotImplementedError(f"{type(self).__name__} does not support move_path")
```

```python
# src/a2a_robots/planning.py
class Planner(ABC):
    @property
    def path_check(self) -> PathCheck:
        return PathCheck.NONE

    @abstractmethod
    def plan(
        self, hand: str, start: Mapping[str, float], target: Pose, dt: float
    ) -> JointTrajectory: ...

    def plan_path(
        self,
        hand: str,
        start: Mapping[str, float],
        waypoints: Sequence[Pose],
        dt: float,
        *,
        blend_radius_m: float = 0.0,
        speed_scale: float = 1.0,
    ) -> JointTrajectory:
        raise NotImplementedError(f"{type(self).__name__} does not support plan_path")
```

Reference implementations:
- `a2a-robots-sharpa`: implement `MujocoPlanner.plan_path(...)` (sequential IK seeded from previous waypoint for branch continuity, speed-scaled interpolation/blending, full collision check across every point before returning) and `SharpaMujocoBackend.move_path(...)`, adding `Skill.MOVE_PATH` to `supported_skills`.
- `FakeBackend`: support `move_path` for core controller, A2A, and conformance tests.

---

## 8. Conformance Testing Updates (`a2a_robots.testing`)

Extend [`BackendContract`](../src/a2a_robots/testing.py#L63-L208) so every backend package automatically verifies the updated invariants:

1. **Capabilities & safety hooks:**
   - `OBSERVE` and `STOP` are always in `backend.supported_skills`; `backend.gripper_hands <= backend.hands`.
   - `backend.path_check` is a valid `PathCheck`.
   - `backend.controller_limits()` returns `None` or a valid `ControllerLimits`.
   - `backend.safety_state()` returns `None` or a valid `SafetyState` with `0.0 <= speed_scale <= 1.0`.
2. **Conditional `open`/`close` tests:** run gripper checks only when `Skill.OPEN` / `Skill.CLOSE` are in `backend.supported_skills`, using a hand from `backend.gripper_hands`.
3. **Conditional `move_path` tests** (when `Skill.MOVE_PATH in backend.supported_skills`):
   - Multi-waypoint path reaches `waypoints[-1]` within tolerance.
   - `move_path` stopped before start does not move and returns `FailureCode.STOPPED`.
   - `move_path` polls `stop` during execution and stops partway with `FailureCode.STOPPED`.
   - `observe()` stays non-blocking during `move_path`.
   - Atomic pre-flight check (via overrideable `invalid_path()` hook): if waypoint 1 is unreachable or colliding, waypoint 0 is **never** executed and the hand remains at its starting pose.

---

## 9. Rollout & Versioning Plan

Because `a2a-robots` is pre-1.0 (`0.1.2`), breaking changes bump `MINOR` (`0.2.0`) per [`CONTRIBUTING.md`](../CONTRIBUTING.md#L59-L60). Land all four PRs toward a single `0.2.0` release so `safety-limits/v2` and `FailureCode` ship once without repeated breaking bumps:

| PR / Milestone | Scope | Breaking? |
| --- | --- | --- |
| **PR 1 (Phase 1)** | Split `FailureCode` (`collision`, `not_settled`, `safety_stopped`, `path_too_long`), `hold()` on `not_settled`, `supported_skills` + `gripper_hands`, update `sharpa`/`lerobot`/`pollen` + tests. | Yes (`0.2.0`) |
| **PR 2 (Phase 2)** | Add `PathCheck` (`none`, `ee_workspace`, `collision`), `configure_limits`, `RobotController` enforcement of `require_path_check`, intermediate-point EE workspace checks in `lerobot` & `pollen` planners. | Yes (default `require_path_check=COLLISION`) |
| **PR 3 (Phase 3)** | Add `SafetyPlane`, `BoxZone`, `ControllerLimits`, `SafetyState`, `backend.controller_limits()`, `backend.safety_state()`, strict `resolve_limits()`, drift guard, and `safety-limits/v2` extension (including Phase 4 limit keys). | Yes (`safety-limits/v2`) |
| **PR 4 (Phase 4)** | Add `Skill.MOVE_PATH`, `move_path` / `plan_path`, `SharpaMujocoBackend` + `FakeBackend` reference implementations, `BackendContract` tests, and docs. | Additive on `0.2.0` |

---

## 10. Resolved Design Decisions

| # | Decision | Resolution | Rationale |
| --- | --- | --- | --- |
| 1 | `require_path_check` default & layer | Default `PathCheck.COLLISION`, enforced in `RobotController`. Hardware desk-arm examples opt into `EE_WORKSPACE`; `NONE` reserved for fakes/tests. `move_path` and `max_step_* = None` strictly require `COLLISION` unless `require_path_check is NONE`. | Fail-closed by default; naming `ee_workspace` avoids mistaking end-effector FK checks for full link-swept collision safety. |
| 2 | Controller vs. adapter limits | Separate `ControllerLimits` (hardware physical envelope) from `SafetyLimits` (adapter execution limits + optional narrowing). Raise `ValueError` at startup if adapter physical bounds are looser than controller's. | Avoids false conflicts between controller physical bounds and adapter timeouts/step caps; matches "never silently clamp". |
| 3 | Extension URI | Bump `SAFETY_LIMITS_EXTENSION` to `.../safety-limits/v2` once for `0.2.0` with all Phase 3 + Phase 4 fields. | Nullable `max_step_m` breaks `v1` clients; clean pre-1.0 break with zero `v2` churn. |
| 4 | Gripper settle failures & `hold()` | Use `not_settled` across `move_to`, `move_path`, `open`, and `close`; call `backend.hold()` in `RobotController` on `not_settled`. | Keeps `timeout` strictly for `skill_timeout_s`; calling `hold()` stops real-hardware actuators from continuing to push into unmodeled contact. |
| 5 | Path budget failure code | Add `path_too_long` returning `max_waypoints` and non-`None` `max_path_length_m` in `SkillResult.limits`. | Reusing `step_too_large` misleads agents into adding more waypoints rather than splitting the path. |
| 6 | Singularities & robot configuration (`0.2.1`) | Split `singularity` and `configuration_change` out of `unreachable`, add optional `HandState.configuration` / `SkillResult.configuration`, and check Jacobian singular values + mid-segment continuity in planners (with escape-from-singularity support). | Distinguishes out-of-reach targets from singular paths (tilt/detour) and branch flips (alternate approach/reconfigure). |
| 7 | Tool & work frames (`0.2.1`) | Add pure-stdlib `frames.py` (`WorkFrame`, `ToolFrame`, `FrameCatalog`, `resolve_frames`), `controller_frames()`, `FRAMES_EXTENSION` (`frames/v1`), `frames_revision` drift guard, optional `observe(frame=...)`, and optional `move_to`/`move_path(tool=...)`. | Keeps `safety-limits/v2` decoupled from cell frames; work frames resolve in `RobotController` while tool frames stay strictly backend/controller-owned. |
