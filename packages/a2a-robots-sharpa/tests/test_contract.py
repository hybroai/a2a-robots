from test_mujoco_backend import IDENTITY, backend

from a2a_robots import Pose
from a2a_robots.testing import BackendContract


class TestSharpaMujocoContract(BackendContract):
    def make_backend(self):
        return backend()

    def invalid_path_targets(self, backend, hand):
        start = backend.observe()[hand].pose
        x, y, z = start.position
        return [
            Pose(start.frame, (x + 0.01, y, z), IDENTITY),
            Pose(start.frame, (2.5, y, z), IDENTITY),
        ]
