from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Union

import matplotlib.pyplot as plt
import meshcat
import numpy as np
from pinocchio.visualize import MeshcatVisualizer
from roboticstoolbox import mstraj

from timor import ToleratedPose, Transformation
from timor.task import Tolerance
from timor.utilities import spatial
from timor.utilities.errors import TimeNotFoundError
from timor.utilities.visualization import plot_time_series


@dataclass
class Trajectory:
    """Holds an ordered set of states (robot configuration + change or pose) with optional time information."""

    t: Optional[Union[np.ndarray, float]] = None
    q: Optional[np.ndarray] = None
    dq: Optional[np.ndarray] = None
    ddq: Optional[np.ndarray] = None
    pose: Optional[np.ndarray] = None
    goal2time: Dict[str, float] = field(default_factory=lambda: dict())
    # What time difference is considered the same time; should not need to change
    _allowed_deviation_in_time: float = 1e-5
    # eef_wrench

    def __post_init__(self):
        """Check consistency such as same size for t, q, dq, ddq, and / or pose."""
        if not self.is_q and not self.is_poses:
            raise TypeError("Need at least pose or q.")
        self.q = np.asarray(self.q) if self.is_q else None
        self.pose = np.asarray(self.pose) if self.is_poses else None

        """Validity checks time"""
        if self.is_timed:
            self.t = np.asarray(self.t)

            if self.t.size == 1:  # Equidistant time steps
                if self.is_q:
                    if len(self.q.shape) == 2:  # Multi-step q
                        steps = self.q.shape[0]
                    elif len(self.q.shape) == 1:  # Trajectory with single step
                        steps = 1
                    else:
                        raise ValueError("Cannot extend t to all q.")
                elif self.pose.shape[0] >= 1:
                    steps = self.pose.shape[0]
                else:
                    raise ValueError("Cannot use sample size with neither q nor pose given.")
                if steps > 1:
                    self.t = np.arange(steps, dtype=float) * self.t
            else:
                if np.any(self.t[1:] - self.t[:-1] <= 0.):
                    raise ValueError("Expect time to be strictly increasing.")

            assert np.unique(self.t).size == self.t.size, "There cannot be duplicate time steps in a Trajectory"

            if any(t_goal < self.t[0] - self._allowed_deviation_in_time
                   or self.t[-1] + self._allowed_deviation_in_time < t_goal for t_goal in self.goal2time.values()):
                raise ValueError("Expect time of goal to be within time described by this trajectory.")
        else:
            if self.has_goals:
                raise ValueError("Goals needs time information in trajectory.")

        if self.is_q:
            if self.is_poses:
                raise ValueError("q and pose are mutually exclusive")

            if self.is_timed and self.q.shape[0] != self.t.shape[0]:
                raise ValueError("q and t need to be same length")

            if self.dq is None:
                if len(self) > 1:
                    self.dq = np.gradient(self.q, self.t, axis=0)
                else:
                    self.dq = np.zeros_like(self.q)
            else:
                self.dq = np.asarray(self.dq)
            if self.dq.shape != self.q.shape:
                raise ValueError("q and dq need same shape")

            if self.ddq is None:
                if len(self) > 1:
                    self.ddq = np.gradient(self.dq, self.t, axis=0)
                else:
                    self.ddq = np.zeros_like(self.q)
            else:
                self.ddq = np.asarray(self.ddq)
            if self.ddq.shape != self.q.shape:
                raise ValueError("q and ddq need same shape")

        if self.is_poses:
            if self.is_q:
                raise ValueError("q and pose are mutually exclusive")

            if self.is_timed and self.pose.shape != self.t.shape:
                raise ValueError("t and pose must be same length")

        if self._allowed_deviation_in_time < 0.:
            raise ValueError("Allowed Deviation in time should be >= 0. seconds")

    @staticmethod
    def from_mstraj(via_points: np.array, dt: float, t_acc: float, qd_max: float, **kwargs) -> 'Trajectory':
        """
        Create multi-segment multi-axis trajectory.

        See: https://petercorke.github.io/robotics-toolbox-python/arm_trajectory.html?highlight=mstraj

        :param via_points: Via points to connect with PTP trajectory. Start at first row, stop at last
        :param dt: sample time in seconds
        :param t_acc: acceleration time per PTP segment
        :param qd_max: maximum speed in each axis
        :param kwargs: Additional key word arguments piped directly into the mstraj function
        """
        t = mstraj(via_points, dt, t_acc, qd_max, **kwargs)
        dq = np.gradient(t.q, axis=0)
        ddq = np.gradient(dq, axis=0)

        return Trajectory(t=t.t, q=t.q, dq=dq, ddq=ddq, goal2time={})

    @staticmethod
    def stationary(time: float, *, configuration: np.array = None, pose: ToleratedPose = None) -> 'Trajectory':
        """
        Create a trajectory that stays in place for time seconds.

        :param time: Time period to stay at this configuration.
        :param configuration: Configuration to stay in (mutually exclusive with pose).
        :param pose: Tolerated pose to stay in (mutually exclusive with configuration).
        :return: The stationary trajectory, composed of two configurations / pose and a zero velocity / acceleration
        """
        if (pose is None) == (configuration is None):
            raise ValueError("Either configuration or pose required")
        t = np.asarray([0, time])
        if configuration is not None:
            if configuration.ndim > 1:
                raise ValueError("Stationary trajectory expects a single configuration")
            q = np.tile(configuration, (2, 1))
            dq = np.zeros_like(q)
            ddq = np.zeros_like(q)
            return Trajectory(t=t, q=q, dq=dq, ddq=ddq, goal2time={})
        else:
            return Trajectory(t=t, pose=np.asarray((pose, pose)))

    def __len__(self) -> int:
        """Return number of samples in this trajectory"""
        if self.is_timed:
            return self.t.shape[0]
        if self.is_q:
            return self.q.shape[0]
        if self.is_poses:
            return len(self.pose)
        raise ValueError("No length determining part set for this trajectory")

    def __getitem__(self, item: Union[int, Iterable[int], slice]) -> 'Trajectory':
        """Get sub-trajectory via indexing."""
        if isinstance(item, slice):
            pass
        elif np.isscalar(item):
            item = np.asarray((item,))  # Internally need 2D views on q, etc. -> unpack for external
        else:
            item = np.asarray(item)
        return type(self)(
            t=(self.t[item] if self.is_timed else None),
            q=(self.q[item, :] if self.is_q else None),
            dq=(self.dq[item, :] if self.is_q else None),
            ddq=(self.ddq[item, :] if self.is_q else None),
            goal2time={k: v for k, v in self.goal2time.items()
                       if (np.min(self.t[item]) <= v and v <= np.max(self.t[item]))},
            pose=(self.pose[item] if self.is_poses else None)
        )

    def __eq__(self, other) -> bool:
        """Check if two trajectories are equal."""
        if type(self) is type(other):
            return len(self) == len(other) and \
                self.is_q == other.is_q and \
                self.is_poses == other.is_poses and \
                self.is_timed == other.is_timed and \
                (np.allclose(self.t, other.t) if self.is_timed else True) and \
                (np.allclose(self.q, other.q) if self.is_q else True) and \
                (np.allclose(self.dq, other.dq) if self.is_q else True) and \
                (np.allclose(self.ddq, other.ddq) if self.is_q else True) and \
                (all(p_self == p_other for p_self, p_other in zip(self.pose, other.pose))
                    if self.is_poses else True) and \
                self.goal2time.keys() == other.goal2time.keys() and \
                all(abs(self.goal2time[k] - other.goal2time[k]) < 1e-5 for k in self.goal2time.keys())
        return NotImplemented

    def __add__(self, other) -> 'Trajectory':
        """Appends other trajectory to self."""
        if not isinstance(other, Trajectory):
            return NotImplemented

        if self.is_q != other.is_q:
            raise ArithmeticError("Cannot concatenate q and pose trajectories")

        if self.is_timed != other.is_timed:
            raise ArithmeticError("Cannot concatenate timed and untimed trajectories")

        q_new = dq_new = ddq_new = t_new = None
        poses_new = None
        goals_new = {}
        if self.is_timed:
            if len(other) == 0:  # Short circuit adding with empty trajectory
                return self
            if len(self) == 0:
                return other
            if len(self) > 1:
                # dt is the offset between end of self and start of other
                dt = self.t[-1] - self.t[-2]
            else:
                if len(other) < 2:
                    raise ValueError("Adding trajectories needs to deduce step between trajectories "
                                     "and therefore needs at least one with length > 1")
                dt = other.t[-1] - other.t[-2]

            offset_other = self.t[-1] + dt
            t_new = np.hstack((self.t, other.t + offset_other))
            goals_new = {**self.goal2time,
                         **{k: v + offset_other for k, v in other.goal2time.items()}}  # Offset goal times

        if self.is_q:
            q_new = np.vstack((self.q, other.q))
            dq_new = np.vstack((self.dq, other.dq))
            ddq_new = np.vstack((self.ddq, other.ddq))

        if self.is_poses:
            poses_new = np.concatenate((self.pose, other.pose))

        return Trajectory(t=t_new, q=q_new, goal2time=goals_new, dq=dq_new, ddq=ddq_new, pose=poses_new)

    def plot(self, show_goals_reached: bool = False, *args, **kwargs) -> plt.Figure:
        """
        Plot this trajectory

        :param show_goals_reached: If set to true, the time at which goals are reached is highlighted in the plot
        :param args: Passed to plot_time_series
        :param kwargs: Passed to plot_time_series
        :return: Figure with a plot of this trajectory.
        """
        time2goal = {t: (g, "blue") for g, t in self.goal2time.items()} if show_goals_reached else {}
        if self.is_q:
            return plot_time_series(self.t,
                                    ((self.q, "Configuration q"),
                                     (self.dq, "Velocity dq"),
                                     (self.ddq, "Acceleration ddq")),
                                    time2goal, *args, **kwargs)
        elif self.is_poses:
            return plot_time_series(self.t,
                                    ((np.asarray(tuple(p.translation for p in self.nominal_pose)), "Position"),
                                     (np.asarray(tuple(spatial.rot_mat2axis_angle(p.rotation)
                                                       for p in self.nominal_pose)), "Orientation")),
                                    time2goal, *args, **kwargs)
        else:
            raise NotImplementedError("Plot for trajectory with pose not yet implemented")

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
        if not self.is_poses:
            raise NotImplementedError("visualize for joint trajectory not yet implemented.")

        if count_markers > len(self):
            raise ValueError("Cannot draw more markers then there are pose in the trajectory.")
        for idx in np.linspace(0, len(self) - 1, count_markers, dtype=int):
            self.pose[idx].visualize(viz, name=f"traj_{name_prefix}_{idx}", scale=scale)

        line_positions = np.asarray([p.translation for ps in zip(self.nominal_pose[:-1], self.nominal_pose[1:]) for p in ps],
                                    dtype=np.float32).T
        line = meshcat.geometry.LineSegments(
            geometry=meshcat.geometry.PointsGeometry(position=line_positions, color=np.ones(line_positions.shape)),
            material=meshcat.geometry.LineBasicMaterial(vertexColors=True)
        )

        viz.viewer[f"traj_{name_prefix}_position"].set_object(line)

    @property
    def is_timed(self) -> bool:
        """Does this trajectory enforce time."""
        return self.t is not None

    @property
    def is_poses(self) -> bool:
        """Does this trajectory enforce a pose."""
        return self.pose is not None

    @property
    def is_tolerated_poses(self) -> bool:
        return self.is_poses and isinstance(self.pose[0], ToleratedPose)

    @property
    def is_q(self) -> bool:
        """Does this trajectory enforce a configuration"""
        return self.q is not None

    @property
    def has_goals(self) -> bool:
        """Does this trajectory refer to goal2time"""
        return len(self.goal2time) > 0

    @property
    def nominal_pose(self) -> np.array:
        """Return an 1D Array of transformations."""
        if self.is_tolerated_poses:
            return np.asarray(tuple(p.nominal for p in self.pose))
        return self.pose

    def get_at_time(self, time: float) -> 'Trajectory':
        """Returns state at desired time."""
        if not self.is_timed:
            raise ValueError("Non-timed trajectory cannot access via time")

        time_idx = np.argmin(np.abs(self.t - time))
        if abs(self.t[time_idx] - time) > self._allowed_deviation_in_time:
            raise TimeNotFoundError(f"Could not find index for time {time} in timed Trajectory.")
        return self[time_idx]

    def to_json_data(self) -> Dict:
        """Transform into a jsonable dict."""
        ret = {}
        if self.is_timed:
            ret["t"] = self.t.tolist()
        if self.is_q:
            ret["q"] = self.q.tolist()
            ret["dq"] = self.dq.tolist()
            ret["ddq"] = self.ddq.tolist()
        if self.has_goals:
            ret["goal2time"] = self.goal2time
        if self.is_poses:
            ret["pose"] = tuple(p.serialized for p in self.pose)
        for k, v in self.__dict__.items():
            assert k in ret.keys() or k[0] == "_" or v is None or len(v) == 0, \
                "Serialization should mention all non-None, non-private parts"
        return ret

    @staticmethod
    def from_json_data(data) -> 'Trajectory':
        """Load from dict"""
        if "pose" in data:
            data["pose"] = np.asarray(tuple(ToleratedPose.from_json_data(P) for P in data.pop("pose")))
        return Trajectory(**data)

    @staticmethod
    def trapezoidal_poses(via_poses: Iterable[Transformation],
                          v_max: float, a_max: float,
                          sample_time: float, tolerance=Tolerance.DEFAULT_SPATIAL,
                          t_stop_via: float = 1e-10):
        """
        Create a trapezoidal trajectory that stops at each of the via poses

        and limits to v_max and a_max in translation speed.

        :param tolerance:
        :param t_stop_via: How long to stop at each via point (at least one sample time)
        """

        t_acc = v_max / a_max  # Time to accelerate to sampled velocity given sampled acceleration
        trap_traj = Trajectory(t=np.asarray((0., )), pose=np.asarray((ToleratedPose(via_poses[0], tolerance), )))
        for start, stop in zip(via_poses[:-1], via_poses[1:]):
            distance = stop.distance(start).translation_euclidean
            # Pure a/deceleration or with coasting phase?
            if distance < a_max * t_acc ** 2:  # Just a/decelerate if distance <= 2 * 1/2 a t_acc**2
                t_mid = np.sqrt(2 * distance / 2 / a_max)  # during acceleration: s = 1/2 a_max t**2
                t_total = 2 * t_mid
                ts_acc = np.arange(0., t_mid, sample_time)
                ts_coast = np.asarray(())
                ts_decc = np.arange(ts_acc[-1] + sample_time, t_total, sample_time)
            else:  # With coasting
                t_total = 2 * t_acc + (distance - a_max * t_acc ** 2) / v_max
                ts_acc = np.arange(0., t_acc, sample_time)
                ts_coast = np.arange(ts_acc[-1] + sample_time, t_total - t_acc, sample_time)
                if len(ts_coast) >= 1:  # Special case if t_coast < timeStepSize
                    ts_decc = np.arange(ts_coast[-1] + sample_time, t_total, sample_time)
                else:
                    ts_decc = np.arange(ts_acc[-1] + sample_time, t_total, sample_time)

            assert ts_acc[0] == 0., "Expected acceleration to start at 0 sec."
            assert ts_acc[-1] < ts_coast[0] if len(ts_coast) > 0 else ts_acc[-1] < ts_decc[0], \
                "Expected coast / deceleration to start after acceleration."
            assert ts_coast[-1] < ts_decc[0] if len(ts_coast) > 0 else True, "Expected deceleration after coast."

            # Acceleration equ: s * distance = .5 a_max t**2
            s_acc = (.5 * a_max * ts_acc ** 2) / distance
            assert s_acc[0] == 0., "Expected acceleration to start at 0."
            # Coasting equ: s * distance = .5 a_max t_acc**2 + v_max (t-t_acc)
            s_coast = (.5 * a_max * t_acc ** 2 + v_max * (ts_coast - t_acc)) / distance
            assert s_acc[-1] < s_coast[0] if len(s_coast) > 0 else True, "Expected coast to start after acc."
            # Deceleration equ: start + s * distance = stop - .5 a_max (t_total - t)**2
            s_decc = 1 - (.5 * a_max * (t_total - ts_decc) ** 2) / distance
            assert s_coast[-1] < s_decc[0] if len(s_coast) > 0 else s_acc[-1] < s_decc[0], \
                "Expected deceleration after coast or acceleration."
            assert s_decc[-1] <= 1., "Expected deceleration to stop at about 1."

            # locally acc starts at 0. but need to be after previous step
            ts = np.hstack((ts_acc, ts_coast, ts_decc))
            poses = (ToleratedPose(start.interpolate(stop, a), tolerance) for a in np.hstack((s_acc, s_coast, s_decc)))
            trap_traj += Trajectory(t=ts, pose=np.asarray(tuple(poses)))
            t_stop = np.arange(0., t_stop_via, sample_time)
            trap_traj += Trajectory(t=t_stop,
                                    pose=np.repeat(ToleratedPose(stop, tolerance), len(t_stop)))  # Stop at via point

        return trap_traj
