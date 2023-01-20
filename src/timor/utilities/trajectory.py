from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import meshcat
import numpy as np
from pinocchio.visualize import MeshcatVisualizer

from timor import ToleratedPose


@dataclass
class PoseTrajectory:
    """Holds an ordered set of tolerated poses."""

    poses: Tuple[ToleratedPose, ...]

    def __getitem__(self, item) -> ToleratedPose:
        """Get the pose at index."""
        return self.poses[item]

    def __len__(self):
        """Return the number of poses in this trajectory."""
        return len(self.poses)

    def __eq__(self, other):
        """Are same if same type, length and tolerated poses are same."""
        if type(other) is PoseTrajectory and len(self) == len(other) and \
                all(p_self == p_other for p_self, p_other in zip(self.poses, other.poses)):
            return True
        return False

    def to_json_data(self) -> Dict[str, any]:
        """Dumps the Trajectory to a dictionary description."""
        return {"pose": tuple(p.serialized for p in self.poses)}

    def visualize(self, viz: MeshcatVisualizer, *,
                  name_prefix: str,
                  scale: float = .33,
                  count_markers: Optional[int] = 2) -> None:
        """
        Visualize trajectory and add count_markers triads to show orientation.

        :param viz: The visualizer to show the trajectory in
        :param name_prefix: Name of the visualized trajectory.
        :param scale: size of the orientation markers.
        :param count_markers: how many orientation markers to show.
        """
        if count_markers > len(self):
            raise ValueError("Cannot draw more markers then there are poses in the trajectory.")
        for idx in np.linspace(0, len(self) - 1, count_markers, dtype=int):
            self.poses[idx].visualize(viz, name=f"traj_{name_prefix}_{idx}", scale=scale)

        line_positions = np.asarray([p.nominal.translation for ps in zip(self.poses[:-1], self.poses[1:]) for p in ps],
                                    dtype=np.float32).T
        line = meshcat.geometry.LineSegments(
            geometry=meshcat.geometry.PointsGeometry(position=line_positions, color=np.ones(line_positions.shape)),
            material=meshcat.geometry.LineBasicMaterial(vertexColors=True)
        )

        viz.viewer[f"traj_{name_prefix}_position"].set_object(line)


@dataclass
class TimedPoseTrajectory(PoseTrajectory):
    """Holds an ordered set of tolerated poses optionally with time steps."""

    t: Union[np.ndarray, float]
    allowed_deviation: float

    def __post_init__(self):
        """Consistency checks for trajectory."""
        if isinstance(self.t, float):
            self.t = np.cumsum(np.repeat(self.t, len(self.poses))) - self.t
        if isinstance(self.t, list):
            self.t = np.asarray(self.t)

        if len(self.poses) != self.t.shape[0]:
            raise ValueError("TimedPoseTrajectory should either have single time or as many time steps as poses")

    def __eq__(self, other):
        """Are equal if both same type, all times are close together, same length and same tolerated poses."""
        if type(other) is TimedPoseTrajectory and len(self) == len(other) and \
                np.allclose(self.t, other.t) and \
                all(p_self == p_other for p_self, p_other in zip(self.poses, other.poses)):
            return True
        return False

    def get_at_time(self, time) -> ToleratedPose:
        """Returns tolerated pose at desired time."""
        time_idx = np.argmin(np.abs(self.t - time))
        if abs(self.t[time_idx] - time) > self.allowed_deviation:
            raise IndexError(f"Could not find time {time} in TimedPoseTrajectory.")
        return self.poses[time_idx]

    def __getitem__(self, item) -> Tuple[float, ToleratedPose]:
        """Allows to index timestep of trajectory. Returns time + tolerated pose at that time."""
        return self.t[item], self.poses[item]

    @staticmethod
    def from_json_data(data, allowed_deviation: float = 0.01) -> PoseTrajectory:
        """
        Create from stored trajectory data.

        :param data: trajectory data as stored
        :param allowed_deviation: how far from desired time can samples be, e.g. sampling rate of task.
        """
        poses = tuple(ToleratedPose.from_json_data(P) for P in data["pose"])
        if "time" in data:
            return TimedPoseTrajectory(t=data["time"], poses=poses, allowed_deviation=allowed_deviation)
        else:
            return PoseTrajectory(poses=poses)

    def to_json_data(self) -> Dict[str, any]:
        """Dumps the Trajectory to a dictionary description."""
        return {**super().to_json_data(), "time": self.t.tolist()}
