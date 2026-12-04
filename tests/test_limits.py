"""Tests for physical ControllerLimits, SafetyLimits resolution, zones, and planes."""

import pytest

from a2a_robots import (
    BoxZone,
    ControllerLimits,
    FailureCode,
    Pose,
    SafetyLimits,
    SafetyPlane,
    Workspace,
    resolve_limits,
)

CTRL_WS = Workspace("world", (-1.0, -1.0, 0.0), (1.0, 1.0, 1.5))


def test_resolve_limits_adapter_only():
    limits = SafetyLimits(workspace=CTRL_WS, max_step_m=0.02)
    resolved = resolve_limits(None, limits)
    assert resolved.source == "adapter"
    assert resolved.workspace == CTRL_WS
    assert resolved.max_step_m == 0.02

    with pytest.raises(ValueError, match="workspace is required"):
        resolve_limits(None, None)
    with pytest.raises(ValueError, match="workspace is required"):
        resolve_limits(None, SafetyLimits())


def test_resolve_limits_controller_only():
    ctrl = ControllerLimits(
        workspace=CTRL_WS,
        keep_out_zones=(BoxZone("col", (0.1, 0.1, 0.0), (0.2, 0.2, 0.5)),),
        safety_planes=(SafetyPlane("front", (1.0, 0.0, 0.0), 0.8),),
        max_speed_m_s=0.25,
        revision="r1",
    )
    bounded = resolve_limits(ctrl, None, unbounded_steps_default=False)
    assert bounded.source == "controller"
    assert bounded.max_step_m == 0.01
    assert bounded.revision == "r1"

    unbounded = resolve_limits(ctrl, None, unbounded_steps_default=True)
    assert unbounded.source == "controller"
    assert unbounded.max_step_m is None
    assert unbounded.max_step_rad is None
    assert unbounded.max_speed_m_s == 0.25


def test_resolve_limits_merges_valid_narrowing_and_allows_longer_timeout():
    ctrl = ControllerLimits(
        workspace=CTRL_WS,
        keep_out_zones=(BoxZone("ctrl_zone", (0.1, 0.1, 0.0), (0.2, 0.2, 0.5)),),
        max_speed_m_s=0.5,
        revision="r2",
    )
    adapter = SafetyLimits(
        workspace=None,  # inherit controller workspace without duplicating
        keep_out_zones=(BoxZone("task_zone", (-0.2, -0.2, 0.0), (-0.1, -0.1, 0.5)),),
        max_step_m=None,
        max_step_rad=None,
        max_speed_m_s=0.25,
        skill_timeout_s=60.0,
    )
    merged = resolve_limits(ctrl, adapter)
    assert merged.source == "merged"
    assert merged.workspace == CTRL_WS
    assert len(merged.keep_out_zones) == 2
    assert merged.max_speed_m_s == 0.25
    assert merged.skill_timeout_s == 60.0
    assert merged.max_step_m is None
    assert merged.revision == "r2"


def test_resolve_limits_rejects_looser_adapter_physical_bounds():
    ctrl = ControllerLimits(workspace=CTRL_WS, max_speed_m_s=0.25, max_speed_rad_s=1.0)

    # Workspace extends outside controller workspace
    wider = SafetyLimits(workspace=Workspace("world", (-1.1, -1.0, 0.0), (1.0, 1.0, 1.5)))
    with pytest.raises(ValueError, match="extends outside controller workspace"):
        resolve_limits(ctrl, wider)

    # Frame mismatch
    wrong_frame = SafetyLimits(workspace=Workspace("base", (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0)))
    with pytest.raises(ValueError, match="does not match controller frame"):
        resolve_limits(ctrl, wrong_frame)

    # Faster than controller max speed
    with pytest.raises(ValueError, match="max_speed_m_s"):
        resolve_limits(ctrl, SafetyLimits(max_speed_m_s=0.5))
    with pytest.raises(ValueError, match="max_speed_rad_s"):
        resolve_limits(ctrl, SafetyLimits(max_speed_rad_s=2.0))
    with pytest.raises(ValueError, match="reduced speed zone"):
        resolve_limits(
            ctrl,
            SafetyLimits(
                reduced_speed_zones=(
                    BoxZone("too_fast", (0.0, 0.0, 0.0), (0.2, 0.2, 0.2), max_speed_m_s=0.5),
                )
            ),
        )


def test_zone_and_plane_validation_and_pose_checks():
    with pytest.raises(ValueError, match="unit vector"):
        SafetyPlane("bad", (2.0, 0.0, 0.0), 1.0)
    with pytest.raises(ValueError, match="min_xyz <= max_xyz"):
        Workspace("world", (1.0, 0.0, 0.0), (0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="max_speed_m_s"):
        ControllerLimits(
            workspace=CTRL_WS,
            reduced_speed_zones=(BoxZone("slow", (0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),),
        )
    with pytest.raises(ValueError, match="keep-out zone"):
        SafetyLimits(
            workspace=CTRL_WS,
            keep_out_zones=(BoxZone("oops", (0.0, 0.0, 0.0), (0.1, 0.1, 0.1), max_speed_m_s=0.1),),
        )
    with pytest.raises(ValueError, match="max_waypoints"):
        SafetyLimits(workspace=CTRL_WS, max_waypoints=1.5)  # type: ignore[arg-type]

    limits = SafetyLimits(
        workspace=CTRL_WS,
        keep_out_zones=(BoxZone("box", (0.2, 0.2, 0.0), (0.4, 0.4, 0.5)),),
        safety_planes=(SafetyPlane("ceil", (0.0, 0.0, 1.0), 1.0),),
    )
    q = (1.0, 0.0, 0.0, 0.0)
    assert limits.check_pose(Pose("world", (0.0, 0.0, 0.5), q)) is None
    assert limits.check_pose(Pose("world", (0.3, 0.3, 0.2), q))[0] is FailureCode.OUT_OF_WORKSPACE
    assert limits.check_pose(Pose("world", (0.0, 0.0, 1.1), q))[0] is FailureCode.OUT_OF_WORKSPACE
    with pytest.raises(ValueError, match="does not match workspace frame"):
        limits.check_pose(Pose("tool", (0.0, 0.0, 0.5), q))
    with pytest.raises(ValueError, match="must not be empty"):
        limits.check_path(Pose("world", (0.0, 0.0, 0.5), q), [])
