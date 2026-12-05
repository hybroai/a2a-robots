"""Tests for SE(3) frame math, WorkFrame, ToolFrame, FrameCatalog, and resolve_frames."""

import math

import pytest

from a2a_robots import FrameCatalog, Pose, ToolFrame, WorkFrame, resolve_frames
from a2a_robots.frames import (
    compose_transform,
    invert_transform,
    quat_inv,
    quat_mul,
    quat_rotate,
    transforms_close,
)

IDENTITY = (1.0, 0.0, 0.0, 0.0)
ROT_Z_90 = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
ROT_X_90 = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)
HANDS = frozenset({"left", "right"})


def test_se3_compose_invert_and_geometric_equality():
    p1 = (0.4, -0.2, 0.1)
    q1 = ROT_Z_90
    p2 = (0.1, 0.05, 0.0)
    q2 = ROT_X_90

    # Rotating (0.1, 0.05, 0) by +90 deg around Z gives (-0.05, 0.1, 0).
    assert quat_rotate(q1, p2) == pytest.approx((-0.05, 0.1, 0.0), abs=1e-9)

    comp_p, comp_q = compose_transform(p1, q1, p2, q2)
    assert comp_p == pytest.approx((0.35, -0.1, 0.1), abs=1e-9)

    inv_p, inv_q = invert_transform(comp_p, comp_q)
    id_p, id_q = compose_transform(comp_p, comp_q, inv_p, inv_q)
    assert id_p == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    assert transforms_close(id_p, id_q, (0.0, 0.0, 0.0), IDENTITY)

    # q and -q represent the exact same rotation.
    neg_q = tuple(-v for v in comp_q)
    assert transforms_close(comp_p, comp_q, comp_p, neg_q)  # type: ignore[arg-type]
    assert quat_mul(q1, quat_inv(q1)) == pytest.approx(IDENTITY, abs=1e-9)


def test_frame_validation_and_catalog_immutability():
    with pytest.raises(ValueError, match="non-empty"):
        WorkFrame("", "world")
    with pytest.raises(ValueError, match="own parent"):
        WorkFrame("a", "a")
    with pytest.raises(ValueError, match="unit quaternion"):
        WorkFrame("a", "world", orientation=(2.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="3 finite"):
        ToolFrame("t", "flange", position=(math.nan, 0.0, 0.0))

    catalog = FrameCatalog(
        base_frame="world",
        work_frames=(WorkFrame("fixture", "world", (0.2, 0.0, 0.0)),),
        tools={"right": (ToolFrame("tip", "flange", (0.0, 0.0, 0.1)),)},
        active_tools={"right": "tip"},
    )
    with pytest.raises(TypeError):
        catalog.tools["left"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        catalog.active_tools["left"] = "tip"  # type: ignore[index]

    with pytest.raises(ValueError, match="shadow base_frame"):
        FrameCatalog(base_frame="world", work_frames=(WorkFrame("world", "other"),))
    with pytest.raises(ValueError, match="duplicate work frame"):
        FrameCatalog(
            base_frame="world",
            work_frames=(WorkFrame("f", "world"), WorkFrame("f", "world")),
        )
    with pytest.raises(ValueError, match="duplicate tool frame"):
        FrameCatalog(
            base_frame="world",
            tools={"right": (ToolFrame("t"), ToolFrame("t"))},
        )


def test_resolve_frames_chains_work_frames_and_detects_cycles_or_missing_parents():
    ctrl = FrameCatalog(
        base_frame="world",
        work_frames=(WorkFrame("table", "world", (0.5, 0.0, 0.1), ROT_Z_90),),
        revision="f-1",
    )
    adapter = FrameCatalog(
        work_frames=(WorkFrame("tray", "table", (0.1, 0.0, 0.02)),),
    )
    resolved = resolve_frames(ctrl, adapter, base_frame="world", hands=HANDS)
    assert resolved.source == "merged"
    assert resolved.revision == "f-1"
    assert resolved.known_work_frames() == frozenset({"world", "table", "tray"})

    # Origin of tray in world: (0.5, 0, 0.1) + R_z(90)*(0.1, 0, 0.02) = (0.5, 0.1, 0.12)
    pose_in_tray = Pose("tray", (0.0, 0.0, 0.0), IDENTITY)
    in_world = resolved.to_base(pose_in_tray)
    assert in_world.frame == "world"
    assert in_world.position == pytest.approx((0.5, 0.1, 0.12), abs=1e-9)
    assert transforms_close(in_world.position, in_world.orientation, (0.5, 0.1, 0.12), ROT_Z_90)

    round_trip = resolved.from_base(in_world, "tray")
    assert round_trip.frame == "tray"
    assert round_trip.position == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    assert transforms_close(round_trip.position, round_trip.orientation, (0.0, 0.0, 0.0), IDENTITY)

    # Cycle detection
    cyclic = FrameCatalog(
        work_frames=(WorkFrame("a", "b"), WorkFrame("b", "a")),
    )
    with pytest.raises(ValueError, match="cycle"):
        resolve_frames(None, cyclic, base_frame="world", hands=HANDS)

    # Unknown parent
    dangling = FrameCatalog(work_frames=(WorkFrame("a", "missing"),))
    with pytest.raises(ValueError, match="unknown parent"):
        resolve_frames(None, dangling, base_frame="world", hands=HANDS)


def test_resolve_frames_enforces_controller_ownership_and_tool_pinning():
    suction = ToolFrame("suction", "tool0", (0.0, 0.0, 0.145), IDENTITY)
    probe = ToolFrame("probe", "tool0", (0.05, 0.0, 0.10), IDENTITY)
    ctrl = FrameCatalog(
        base_frame="world",
        work_frames=(WorkFrame("fixture", "world", (0.4, 0.0, 0.1), ROT_Z_90),),
        tools={"right": (suction,)},
        revision="rev-1",
    )

    # Single tool automatically defaults active_tools["right"] = "suction".
    resolved = resolve_frames(ctrl, None, base_frame="world", hands=HANDS)
    assert resolved.active_tools == {"right": "suction"}

    # Adapter may pin matching work frame (even with -q) and matching tool frame.
    neg_rot = tuple(-v for v in ROT_Z_90)
    pin = FrameCatalog(
        work_frames=(WorkFrame("fixture", "world", (0.4, 0.0, 0.1), neg_rot),),  # type: ignore[arg-type]
        tools={"right": (suction,)},
        active_tools={"right": "suction"},
    )
    merged = resolve_frames(ctrl, pin, base_frame="world", hands=HANDS)
    assert merged.source == "merged"
    assert len(merged.work_frames) == 1

    # Conflicting work frame raises ValueError.
    bad_wf = FrameCatalog(work_frames=(WorkFrame("fixture", "world", (0.5, 0.0, 0.1), ROT_Z_90),))
    with pytest.raises(ValueError, match="conflicts with controller work frame"):
        resolve_frames(ctrl, bad_wf, base_frame="world", hands=HANDS)

    # Adapter cannot invent a ToolFrame not declared by the backend.
    with pytest.raises(ValueError, match="cannot define tool frame"):
        resolve_frames(
            None, FrameCatalog(tools={"right": (suction,)}), base_frame="world", hands=HANDS
        )
    with pytest.raises(ValueError, match="cannot define tool frame"):
        resolve_frames(
            ctrl, FrameCatalog(tools={"right": (probe,)}), base_frame="world", hands=HANDS
        )

    # Conflicting tool geometry raises ValueError.
    wrong_len = ToolFrame("suction", "tool0", (0.0, 0.0, 0.200), IDENTITY)
    with pytest.raises(ValueError, match="conflicts with backend tool frame"):
        resolve_frames(
            ctrl, FrameCatalog(tools={"right": (wrong_len,)}), base_frame="world", hands=HANDS
        )

    # Multi-tool hand requires active_tools, supports_tool_selection=True, and shared mount_frame.
    multi = FrameCatalog(base_frame="world", tools={"right": (suction, probe)})
    with pytest.raises(ValueError, match="must specify active_tools"):
        resolve_frames(multi, None, base_frame="world", hands=HANDS, supports_tool_selection=True)

    multi_active = FrameCatalog(
        base_frame="world",
        tools={"right": (suction, probe)},
        active_tools={"right": "suction"},
    )
    with pytest.raises(ValueError, match="supports_tool_selection=True"):
        resolve_frames(
            multi_active, None, base_frame="world", hands=HANDS, supports_tool_selection=False
        )
    ok_multi = resolve_frames(
        multi_active, None, base_frame="world", hands=HANDS, supports_tool_selection=True
    )
    suction_pose = Pose("world", (0.3, 0.1, 0.245), IDENTITY)
    probe_pose = ok_multi.convert_tool_pose("right", suction_pose, "suction", "probe")
    assert probe_pose.position == pytest.approx((0.35, 0.1, 0.20), abs=1e-9)
    back = ok_multi.convert_tool_pose("right", probe_pose, "probe", "suction")
    assert back.position == pytest.approx(suction_pose.position, abs=1e-9)

    diff_mount = FrameCatalog(
        base_frame="world",
        tools={
            "right": (
                suction,
                ToolFrame("other", "other_mount", (0.0, 0.0, 0.1)),
            )
        },
        active_tools={"right": "suction"},
    )
    with pytest.raises(ValueError, match="share one mount_frame"):
        resolve_frames(
            diff_mount, None, base_frame="world", hands=HANDS, supports_tool_selection=True
        )

    # Adapter revision is preserved when backend controller_frames() has revision=None.
    ctrl_no_rev = FrameCatalog(base_frame="world", tools={"right": (suction,)})
    adapter_with_rev = FrameCatalog(
        work_frames=(WorkFrame("tray", "world", (0.2, 0.0, 0.0)),), revision="cell-v1"
    )
    merged_rev = resolve_frames(ctrl_no_rev, adapter_with_rev, base_frame="world", hands=HANDS)
    assert merged_rev.revision == "cell-v1"
