from __future__ import annotations

from dataclasses import dataclass, field
import string
from typing import Dict, Iterable, Optional, Sequence, Union

import matplotlib.pyplot as plt
import meshcat
import numpy as np
from pinocchio.visualize import MeshcatVisualizer
from roboticstoolbox import mstraj

from timor import ModuleAssembly
from timor.task import Tolerance
from timor.utilities import logging
from timor.utilities.dtypes import Lazy
from timor.utilities.errors import TimeNotFoundError
from timor.utilities.jsonable import JSONable_mixin
from timor.utilities import spatial
from timor.utilities.tolerated_pose import ToleratedPose
from timor.utilities.transformation import Transformation
from timor.utilities.visualization import plot_time_series


@dataclass
class Trajectory(JSONable_mixin):
    """
    Holds an ordered set of states (can be any one of these):

    * robot configuration q + change
    * poses

    each with or without time information.
    """

    t: Optional[Union[np.ndarray, float]] = None
    q: Optional[np.ndarray] = None
    dq: np.ndarray = None
    _dq: Union[Lazy, np.ndarray] = field(init=False, repr=False)
    ddq: Optional[np.ndarray] = None
    _ddq: Union[Lazy, np.ndarray] = field(init=False, repr=False)
    pose: Optional[Sequence[Transformation]] = None
    _pose_velocity: Lazy = field(init=False, repr=False)
    _pose_acceleration: Lazy = field(init=False, repr=False)
    goal2time: Dict[str, float] = field(default_factory=lambda: dict())
    # What time difference is considered the same time; should not need to change
    _allowed_deviation_in_time: float = 1e-12

    def __post_init__(self):
        """Check consistency such as same size for t, q, dq, ddq, and / or pose."""
        self.q = None if self.q is None else np.asarray(self.q)
        if self.has_q and len(self.q.shape) == 1:
            logging.info(f"Assuming q with single dimension is multiple steps (shape = {self.q.shape}); "
                         f"to force otherwise please give q as 1 x {self.q.shape[0]} array")
            self.q = self.q[:, None]

        self.pose = None if self.pose is None else np.asarray(self.pose)
        if self.has_poses and not all(isinstance(p, Transformation) for p in self.pose):
            raise ValueError("Trajectory can only be initialized with nominal Transformation without tolerance.")

        if not self.has_q and not self.has_poses:
            raise TypeError("Need at least pose or q.")

        if not self.has_q ^ self.has_poses:
            raise ValueError("q and pose are mutually exclusive")

        """Validity checks time"""
        if self.is_timed:
            self.t = np.asarray(self.t)

            if self.t.size == 1:  # Equidistant time steps
                if self.has_q:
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
                if steps == 0:
                    self.t = np.zeros((0,), dtype=float)
                elif steps == 1:
                    self.t = np.array([self.t], dtype=float).reshape((1,))
                elif steps > 1:
                    self.t = np.arange(steps, dtype=float) * self.t
                else:
                    raise ValueError("Unsupported number of steps for a Trajectory: " + str(steps))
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

        if self.has_q:
            if self.has_poses:
                raise ValueError("q and pose are mutually exclusive")

            if self.is_timed and self.q.shape[0] != self.t.shape[0]:
                raise ValueError("q and t need to be same length")

            if isinstance(self.dq, Iterable):
                self.dq = np.asarray(self.dq)
            elif self.is_timed:
                if len(self) > 1:
                    self._dq = Lazy(lambda: np.gradient(self.q, self.t, axis=0))
                    logging.debug("Created dq by numeric gradient.")
                else:
                    self._dq = Lazy(lambda: np.zeros_like(self.q))
            else:
                self._dq = None

            if isinstance(self.ddq, Iterable):
                self.ddq = np.asarray(self.ddq)
            elif self.is_timed:
                if len(self) > 1:
                    self._ddq = Lazy(lambda: np.gradient(self.dq, self.t, axis=0))
                    logging.debug("Created ddq by numeric gradient.")
                else:
                    self._ddq = Lazy(lambda: np.zeros_like(self.q))
            else:
                self._ddq = None

        if self.has_poses and self.is_timed and self.pose.shape != self.t.shape:
            raise ValueError("t and pose must be same length")

        if self._allowed_deviation_in_time < 0.:
            raise ValueError("Allowed Deviation in time should be >= 0. seconds")

    @classmethod
    def empty(cls) -> Trajectory:
        """Create and return an empty, timed, q-based trajectory"""
        return cls(t=np.zeros((0,)), q=np.zeros((0, 0)))

    @classmethod
    def from_json_data(cls, d: Dict, **kwargs) -> Trajectory:
        """Load from dict"""
        if "pose" in d:
            if isinstance(d["pose"][0], dict):
                logging.warning("Seems you parse tolerated poses try ToleratedTrajectory")
            d["pose"] = np.asarray(tuple(Transformation(P) for P in d.pop("pose")))
        return cls(**d)

    @classmethod
    def from_mstraj(cls, via_points: np.array, dt: float, t_acc: float, qd_max: float, **kwargs) -> Trajectory:
        """
        Create multi-segment multi-axis trajectory.

        See: https://petercorke.github.io/robotics-toolbox-python/arm_trajectory.html?highlight=mstraj

        :param via_points: Via points to connect with PTP trajectory. Start at first row, stop at last
        :param dt: sample time in seconds
        :param t_acc: acceleration time per PTP segment
        :param qd_max: maximum speed in each axis
        :param kwargs: Additional key word arguments piped directly into the mstraj function
        """
        traj = mstraj(via_points, dt, t_acc, qd_max, **kwargs)

        return cls(t=traj.t, q=traj.q, goal2time={})

    @classmethod
    def stationary(cls, time: float, *,
                   q: np.array = None, pose: Transformation = None) -> Trajectory:
        """
        Create a trajectory that stays in place for time seconds.

        :param time: Time period to stay at this configuration.
        :param q: Configuration to stay in (mutually exclusive with pose).
        :param pose: Pose to stay in (mutually exclusive with configuration).
        :return: The stationary trajectory, composed of two configurations / pose and a zero velocity / acceleration
        """
        if (pose is None) == (q is None):
            raise ValueError("Either q or pose required")
        t = np.asarray([0, time])
        if q is not None:
            if q.ndim > 1:
                raise ValueError("Stationary trajectory expects a single q")
            q = np.tile(q, (2, 1))
            dq = np.zeros_like(q)
            ddq = np.zeros_like(q)
            return cls(t=t, q=q, dq=dq, ddq=ddq, goal2time={})
        else:
            if isinstance(pose, ToleratedPose):
                raise ValueError("Use ToleratedTrajectory with tolerated poses")
            return cls(t=t, pose=np.asarray((pose, pose)))

    @property
    def dq(self) -> np.ndarray:
        """The joint velocities."""
        if isinstance(self._dq, Lazy):
            return self._dq()
        return self._dq

    @dq.setter
    def dq(self, dq: np.ndarray):
        if isinstance(dq, np.ndarray):
            if dq.shape != self.q.shape:
                raise ValueError(f"q and dq need same shape {dq.shape} != {self.q.shape}")
            if len(dq.shape) == 1:
                logging.info(f"Assuming dq with single dimension is multiple steps (shape = {dq.shape}); "
                             f"to force otherwise please give dq as 1 x {dq.shape[0]} array")
                dq = dq[:, None]
        self._dq = dq

    @property
    def ddq(self) -> np.ndarray:
        """The joint accelerations."""
        if isinstance(self._ddq, Lazy):
            return self._ddq()
        return self._ddq

    @ddq.setter
    def ddq(self, ddq: np.ndarray):
        if isinstance(ddq, np.ndarray):
            if ddq.shape != self.q.shape:
                raise ValueError(f"q and ddq need same shape {ddq.shape} != {self.q.shape}")
            if len(ddq.shape) == 1:
                logging.info(f"Assuming ddq with single dimension is multiple steps (shape = {ddq.shape}); "
                             f"to force otherwise please give dq as 1 x {ddq.shape[0]} array")
                ddq = ddq[:, None]
        self._ddq = ddq

    @property
    def dof(self):
        """Number of degrees of freedom encoded by this trajectory."""
        if not self.has_q:
            raise ValueError("DoF only defined for joint trajectory with q")
        return self.q.shape[1]

    @property
    def is_timed(self) -> bool:
        """Does this trajectory enforce time."""
        return self.t is not None

    @property
    def has_poses(self) -> bool:
        """Does this trajectory enforce a pose."""
        return self.pose is not None

    @property
    def has_q(self) -> bool:
        """Does this trajectory enforce a configuration"""
        return self.q is not None

    @property
    def has_dq(self) -> bool:
        """Does this trajectory enforce a configuration"""
        return self.has_q and self._dq is not None

    @property
    def has_ddq(self) -> bool:
        """Does this trajectory enforce a configuration"""
        return self.has_q and self._ddq is not None

    @property
    def has_goals(self) -> bool:
        """Does this trajectory refer to goal2time"""
        return len(self.goal2time) > 0

    @property
    def nominal_pose(self) -> np.array:
        """Return an 1D Array of transformations."""
        if not self.has_poses:
            raise ValueError("Nominal pose not defined if pose not given")
        return self.pose

    @property
    def work_space_velocity(self) -> np.ndarray:
        """
        Return the translational velocity of the described pose as :math:`[v_x, v_y, v_z]`

        :note: Velocity in same frame as pose; i.e. if relative to origin this is the velocity in the world frame
        """
        if not self.has_poses:
            raise ValueError("Work space velocity only defined for poses.")
        if not hasattr(self, "_pose_velocity"):
            self._pose_velocity = Lazy(
                lambda: np.gradient(np.asarray(tuple(p.translation for p in self.pose)), self.t, axis=0))
        return self._pose_velocity()

    @property
    def work_space_acceleration(self) -> np.ndarray:
        """
        Return the translational acceleration of the described pose as :math:`[a_x, a_y, a_z]`

        :note: Acceleration in same frame as pose; i.e. if relative to origin this is the acceleration in the world
          frame
        """
        if not self.has_poses:
            raise ValueError("Work space acceleration only defined for poses.")
        if not hasattr(self, "_pose_acceleration"):
            self._pose_acceleration = Lazy(lambda: np.gradient(self.work_space_velocity, self.t, axis=0))
        return self._pose_acceleration()

    def plot(self, show_goals_reached: bool = False, show_figure: bool = True, *args, **kwargs) -> plt.Figure:
        """
        Plot this trajectory

        :param show_goals_reached: If set to true, the time at which goals are reached is highlighted in the plot
        :param show_plot: Call show on figure
        :param args: Passed to plot_time_series
        :param kwargs: Passed to plot_time_series
        :return: Figure with a plot of this trajectory.
        """
        time2goal = {t: (g, "blue") for g, t in self.goal2time.items()} if show_goals_reached else {}
        if self.is_timed:
            x = self.t
        else:
            x = range(len(self))

        if self.has_q:
            if self.is_timed:
                f = plot_time_series(x,
                                     ((self.q, "Configuration q"),
                                      (self.dq, "Velocity dq"),
                                      (self.ddq, "Acceleration ddq")),
                                     time2goal, *args, **kwargs)
                f.axes[1].legend(tuple(r"$\dot{{q}}_{" + str(i) + "}$" for i in range(self.dof)), loc="upper right")
                f.axes[2].legend(tuple(r"$\ddot{{q}}_{" + str(i) + "}$" for i in range(self.dof)), loc="upper right")
            else:
                f = plot_time_series(x, ((self.q, "Configuration q"), ), time2goal, *args, **kwargs)
            f.axes[0].legend(tuple(f"$q_{i}$" for i in range(self.dof)), loc="upper right")
        elif self.has_poses:
            f = plot_time_series(x,
                                 ((np.asarray(tuple(p.translation for p in self.pose)), "Position"),
                                  (np.asarray(tuple(spatial.rot_mat2axis_angle(p.rotation)
                                                    for p in self.pose)), "Orientation")),
                                 time2goal, *args, **kwargs)
            f.axes[0].legend((r"$x$", r"$y$", r"$z$"), loc="upper right")
            f.axes[1].legend((r"$n_x$", r"$n_y$", "$n_z$", r"$\theta_R$"), loc="upper right")
        else:
            raise NotImplementedError("Plot for trajectory with pose not yet implemented")

        if not self.is_timed:
            f.axes[-1].set(ylabel="Time step")

        if show_figure:
            plt.rcParams['text.usetex'] = True
            f.show()

        return f

    def visualize(self, viz: MeshcatVisualizer, *,
                  name_prefix: Optional[str] = None,
                  scale: float = .33,
                  num_markers: Optional[int] = 2,
                  line_color: Optional[np.ndarray] = None,
                  assembly: Optional[ModuleAssembly] = None) -> None:
        """
        Visualize trajectory and add num_markers triads to show orientation.

        :param viz: The visualizer to show the trajectory in
        :param name_prefix: Name of the visualized trajectory.
        :param scale: size of the orientation markers.
        :param num_markers: how many orientation markers to show.
        :param line_color: An optional color (3x1 vector) for each pose (total len(self) x 3); default white
        :param assembly: An assembly to evaluate a joint space trajectory on; plots the end-effector movement
        """
        if self.has_poses:
            if name_prefix is None:
                name_prefix = f"traj-{''.join(np.random.choice(list(string.ascii_letters), 8))}"

            if num_markers > len(self):
                raise ValueError("Cannot draw more markers then there are pose in the trajectory.")
            for idx in np.linspace(0, len(self) - 1, num_markers, dtype=int):
                self.pose[idx].visualize(viz, name=f"traj_{name_prefix}_{idx}", scale=scale)

            line_segments = np.asarray([p.translation for ps in zip(self.pose[:-1], self.pose[1:])
                                        for p in ps], dtype=np.float32).T

        elif self.has_q:
            if assembly is None:
                raise ValueError("Can only visualize joint trajectory with an assembly.")

            line_points = np.asarray([assembly.robot.fk(q).translation for q in self.q])
            line_segments = np.empty((2 * (line_points.shape[0] - 1), line_points.shape[1]), dtype=line_points.dtype)
            line_segments[0::2, :] = line_points[:-1, :]
            line_segments[1::2, :] = line_points[1:, :]
            line_segments = line_segments.T

        else:
            raise NotImplementedError("Cannot visualize trajectory without q or poses.")

        if line_color is None:
            line_color = np.ones(line_segments.shape)
        line = meshcat.geometry.LineSegments(
            geometry=meshcat.geometry.PointsGeometry(position=line_segments, color=line_color),
            material=meshcat.geometry.LineBasicMaterial(vertexColors=True)
        )

        viz.viewer[f"traj_{name_prefix}_position"].set_object(line)

    def get_time_index(self, time: float) -> int:
        """Returns index of desired time."""
        if not self.is_timed:
            raise ValueError("Non-timed trajectory cannot access via time")

        time_idx = np.argmin(np.abs(self.t - time))
        if abs(self.t[time_idx] - time) > self._allowed_deviation_in_time:
            raise TimeNotFoundError(f"Could not find index for time {time} in timed Trajectory.")
        return time_idx

    def get_at_time(self, time: float) -> Trajectory:
        """Returns state at desired time."""
        return self[self.get_time_index(time)]

    def to_json_data(self) -> Dict:
        """Transform into a jsonable dict."""
        ret = {}
        for k in ("t", "q", "dq", "ddq"):
            if hasattr(self, k) and isinstance(getattr(self, k), np.ndarray):
                ret[k] = getattr(self, k).tolist()
        if self.goal2time:
            ret["goal2time"] = self.goal2time
        if self.has_poses:
            ret["pose"] = tuple(p.to_json_data() for p in self.pose)
        for k, v in self.__dict__.items():
            assert k in ret.keys() or k[0] == "_" or v is None or len(v) == 0, \
                "Serialization should mention all non-None, non-private parts"

        if isinstance(self._dq, Lazy):
            ret.pop("dq", None)
        if isinstance(self._ddq, Lazy):
            ret.pop("ddq", None)

        return ret

    def __add__(self, other) -> Trajectory:
        """Appends other trajectory to self."""
        if type(other) is not type(self):
            raise ArithmeticError(f"Cannot concatenate different Trajectory types ({type(other) != type(self)}")

        if self.has_q != other.has_q:
            raise ArithmeticError("Cannot concatenate q and pose trajectories")

        if self.is_timed != other.is_timed:
            raise ArithmeticError("Cannot concatenate timed and untimed trajectories")

        if len(other) == 0:  # Short circuit adding with empty trajectory
            return self
        if len(self) == 0:
            return other

        q_new = dq_new = ddq_new = t_new = None
        poses_new = None
        goals_new = {}
        if self.is_timed:
            if len(self) > 1:
                # dt is the offset between end of self and start of other
                dt = self.t[-1] - self.t[-2]
                logging.info(f"Calculated step between added trajectories as {dt} from left hand trajectory")
            else:
                if len(other) < 2:
                    raise ValueError("Adding trajectories needs to deduce step between trajectories "
                                     "and therefore needs at least one with length > 1")
                dt = other.t[-1] - other.t[-2]
                logging.info(f"Calculated step between added trajectories as {dt} from right hand trajectory")

            offset_other = self.t[-1] + dt
            t_new = np.hstack((self.t, other.t + offset_other))
            goals_new = {**self.goal2time,
                         **{k: v + offset_other for k, v in other.goal2time.items()}}  # Offset goal times

        if self.has_q:
            q_new = np.vstack((self.q, other.q))
            if isinstance(self._dq, np.ndarray) or isinstance(other._dq, np.ndarray):
                dq_new = np.vstack((self.dq, other.dq))
            else:
                dq_new = None
            if isinstance(self._ddq, np.ndarray) or isinstance(other._dq, np.ndarray):
                ddq_new = np.vstack((self.ddq, other.ddq))
            else:
                ddq_new = None

        elif self.has_poses:
            poses_new = np.concatenate((self.pose, other.pose))

        return self.__class__(t=t_new, q=q_new, goal2time=goals_new, dq=dq_new, ddq=ddq_new, pose=poses_new)

    def __eq__(self, other) -> bool:
        """Check if two trajectories are equal."""
        if isinstance(other, self.__class__):
            return len(self) == len(other) \
                and self.has_q == other.has_q \
                and self.has_poses == other.has_poses \
                and self.is_timed == other.is_timed \
                and (np.allclose(self.t, other.t) if self.is_timed else True) \
                and (np.allclose(self.q, other.q) if self.has_q else True) \
                and (np.allclose(self.dq, other.dq) if self.has_dq else True) \
                and (np.allclose(self.ddq, other.ddq) if self.has_ddq else True) \
                and (all(p_self == p_other for p_self, p_other in zip(self.pose, other.pose))
                     if self.has_poses else True)\
                and self.goal2time.keys() == other.goal2time.keys() \
                and all(abs(self.goal2time[k] - other.goal2time[k]) < 1e-5 for k in self.goal2time.keys())
        return NotImplemented

    def __getitem__(self, item: Union[int, Iterable[int], slice]) -> Trajectory:
        """Get sub-trajectory via indexing."""
        if not isinstance(item, slice):
            if np.isscalar(item):
                item = np.asarray((item,))  # Internally need 2D views on q, etc. -> unpack for external
            else:
                item = np.asarray(item)
        if self.is_timed:
            ts = self.t[item]
            t_min, t_max = np.min(ts), np.max(ts)  # Calculate time range to select goals with
        return self.__class__(
            t=(self.t[item] if self.is_timed else None),
            q=(self.q[item, :] if self.has_q else None),
            dq=(self.dq[item, :] if self.has_dq else None),
            ddq=(self.ddq[item, :] if self.has_ddq else None),
            goal2time={goal_id: t_g for goal_id, t_g in self.goal2time.items() if (t_min <= t_g <= t_max)},
            pose=(self.pose[item] if self.has_poses else None)
        )

    def __iter__(self):
        """Explicit iterator over trajectory."""
        return (self[i] for i in range(len(self)))

    def __len__(self) -> int:
        """Return number of samples in this trajectory"""
        if self.is_timed:
            return self.t.shape[0]
        if self.has_q:
            return self.q.shape[0]
        if self.has_poses:
            return len(self.pose)
        raise ValueError("No length determining part set for this trajectory")

    def __getstate__(self):
        """Custom get state, e.g. for pickle / deepcopy."""
        return self.to_json_data()

    def __setstate__(self, state: Dict):
        """Custom set state, e.g. for pickle / deepcopy."""
        cpy = self.__class__.from_json_data(state)
        self.__dict__ = cpy.__dict__


class ToleratedTrajectory(JSONable_mixin):
    """
    Special Trajectory supporting tolerated properties.

    :note: At the moment only tolerated poses are supported.
    """

    def __init__(self,
                 pose: Optional[Union[Sequence[Transformation], Sequence[ToleratedPose]]] = None,
                 trajectory: Optional[Union[Trajectory, ToleratedTrajectory]] = None,
                 tolerance: Optional[Union[Sequence[Tolerance.ToleranceBase], Tolerance.ToleranceBase]] = None,
                 t: Optional[Union[Sequence[float], float]] = None):
        """
        Create a tolerated trajectory from various data sources

        * transformation + tolerance(s) (+ time)
        * tolerated pose (+ time)
        * (nominal) trajectory (incl. time) + tolerance (+ time)

        :param pose: Sequence of transformations or tolerated poses; mutually excl. with trajectory;
          tolerated poses mutually excl. with tolerance
        :param trajectory: (Nominal) trajectory optionally timed; if timed t cannot be given
        :param tolerance: Tolerance to use when judging if poses are fulfilled; either same length as poses or singular
          and then applied to every pose
        :param t: time vector either sequence of same length as pose / trajectory or sampling time if scalar
        """
        if trajectory is not None:
            if trajectory.is_timed and t is not None:
                raise ValueError("Either timed trajectory or t.")
            if pose is not None:
                raise ValueError("Init from Trajectory cannot also respect t / pose; please include in trajectory.")
            if isinstance(trajectory, Trajectory):
                self._nominal = trajectory if t is None else Trajectory(t=t, pose=trajectory.pose)
                self._tolerance = tolerance
            elif isinstance(trajectory, ToleratedTrajectory):
                if tolerance is not None:
                    raise ValueError("Cannot respect tolerance and tolerated trajectory")
                self._nominal = trajectory.nominal if t is None else Trajectory(t=t, pose=trajectory.nominal.pose)
                self._tolerance = trajectory.tolerance
        elif all(isinstance(p, ToleratedPose) for p in pose):
            # Init from tolerated pose
            if tolerance is not None:
                raise ValueError("Init from tolerated pose cannot handle additional tolerance.")
            self._nominal = Trajectory(
                t=t, pose=np.fromiter((p.nominal for p in pose), dtype=Transformation, count=len(pose)))
            self._tolerance = np.fromiter((p.tolerance for p in pose), dtype=Tolerance.ToleranceBase, count=len(pose))
        elif all(isinstance(p, Transformation) for p in pose):
            if tolerance is None:
                raise ValueError("Init from transformation should specify at least one tolerance")
            self._nominal = Trajectory(t=t, pose=np.asarray(pose))
            self._tolerance = np.repeat(tolerance, len(self.nominal)) if \
                isinstance(tolerance, Tolerance.ToleranceBase) else np.asarray(tolerance)
        else:
            raise ValueError("pose should be either ToleratedPose or Transformation not both")

        if len(self.tolerance) != len(self.nominal):
            raise ValueError("Multiple tolerances should have same length as nominal trajectory")

    def valid(self, trajectory: Trajectory) -> bool:
        """Check if the given trajectory is valid with respect to this trajectory."""
        if self.nominal.is_timed:
            raise NotImplementedError
        else:
            return all(ToleratedPose(n, t).valid(trajectory(i))
                       for i, (n, t) in enumerate(zip(self.nominal, self.tolerance)))

    def valid_at(self, index: int, pose: Transformation) -> bool:
        """Check if the given transformation is valid with respect to this trajectory at the given index."""
        return ToleratedPose(self.nominal.pose[index], self.tolerance[index]).valid(pose)

    @property
    def is_timed(self) -> bool:
        """Does this tolerated trajectory enforce timing?"""
        return self.nominal.is_timed

    @property
    def nominal(self) -> Trajectory:
        """Trajectory describing the nominal desired."""
        return self._nominal

    @property
    def tolerance(self) -> Sequence[Tolerance.ToleranceBase]:
        """Tolerance per step of nominal trajectory."""
        return self._tolerance

    @property
    def t(self) -> np.ndarray:
        """Vector of time steps"""
        return self.nominal.t

    @classmethod
    def from_json_data(cls, d: Dict, **kwargs) -> ToleratedTrajectory:
        """Load from dict"""
        if "pose" in d:
            d["pose"] = np.asarray(tuple(ToleratedPose.from_json_data(P) for P in d.pop("pose")))
        return cls(**d)

    @classmethod
    def stationary(cls, t: float, p: ToleratedPose) -> ToleratedTrajectory:
        """Stay still add given tolerated pose p for t seconds."""
        return cls((p, p), t=t)

    @staticmethod
    def trapezoidal_poses_trajectory(via_poses: Sequence[Transformation], v_max: float, a_max: float,
                                     sample_time: float, tolerance=Tolerance.DEFAULT_SPATIAL,
                                     t_stop_via: float = 1e-10) -> ToleratedTrajectory:
        """
        Create a trapezoidal trajectory that stops at each of the via poses and limits to v_max, a_max in translation.

        :param via_poses: Poses to stop at
        :param v_max: Maximum translational velocity (must be >0 otherwise no movement possible)
        :param a_max: Maximum translational acceleration (must be >0 & <inf otherwise no movement possible)
        :param sample_time: Time between samples
        :param tolerance: Applied to every sub-step
        :param t_stop_via: How long to stop at each via point (at least one sample time)
        :note: Based on Ch. 9.2.2.2ff of Lynch et al., Modern Robotics, 2017.
        """
        if a_max == np.inf:
            raise ValueError("Infinite acceleration trajectory is ill-defined; just concatenate goal poses.")
        t_acc = v_max / a_max  # Time to accelerate to sampled velocity given sampled acceleration
        via_poses = tuple(via_poses)

        trap_traj = ToleratedTrajectory(t=np.asarray((0.,)), pose=np.asarray((ToleratedPose(via_poses[0], tolerance),)))
        for start, stop in zip(via_poses[:-1], via_poses[1:]):
            distance = stop.distance(start).translation_euclidean
            # Pure a/deceleration or with coasting phase?
            if distance < a_max * t_acc ** 2:  # Just a/decelerate if distance <= 2 * 1/2 a t_acc**2
                # during acceleration: s = 1/2 a_max t**2; happens twice (accelerate, break)
                t_mid = np.sqrt(distance / a_max)
                t_total = 2 * t_mid
                ts_acc = np.arange(0., t_mid, sample_time)
                ts_coast = np.empty(0)
                ts_decc = np.arange(ts_acc[-1] + sample_time, t_total, sample_time)
            else:  # With coasting
                t_total = 2 * t_acc + (distance - a_max * t_acc ** 2) / v_max
                ts_acc = np.arange(0., t_acc, sample_time)
                ts_coast = np.arange(ts_acc[-1] + sample_time, t_total - t_acc, sample_time)
                if len(ts_coast) >= 1:  # Special case if t_coast < timeStepSize
                    ts_decc = np.arange(ts_coast[-1] + sample_time, t_total, sample_time)
                else:
                    ts_decc = np.arange(ts_acc[-1] + sample_time, t_total, sample_time)

            # Acceleration equ: s * distance = .5 a_max t**2
            s_acc = (.5 * a_max * ts_acc ** 2) / distance
            # Coasting equ: s * distance = .5 a_max t_acc**2 + v_max (t-t_acc)
            s_coast = (.5 * a_max * t_acc ** 2 + v_max * (ts_coast - t_acc)) / distance
            # Deceleration equ: start + s * distance = stop - .5 a_max (t_total - t)**2
            s_decc = 1 - (.5 * a_max * (t_total - ts_decc) ** 2) / distance

            # locally acc starts at 0. but need to be after previous step
            ts = np.hstack((ts_acc, ts_coast, ts_decc))
            poses = (ToleratedPose(start.interpolate(stop, a), tolerance) for a in np.hstack((s_acc, s_coast, s_decc)))
            trap_traj += ToleratedTrajectory(t=ts, pose=np.asarray(tuple(poses)))
            t_stop = np.arange(0., t_stop_via, sample_time)
            trap_traj += ToleratedTrajectory(
                t=t_stop, pose=np.repeat(ToleratedPose(stop, tolerance), len(t_stop)))  # Stop at via point

        return trap_traj

    def plot(self, show_goals_reached: bool = False, show_figure: bool = True, *args, **kwargs) -> plt.Figure:
        """Plot tolerated trajectory."""
        logging.info("Tolerated Trajectory only plots nominal path at the moment.")
        return self.nominal.plot(show_goals_reached, show_figure, *args, **kwargs)

    def visualize(self, viz: MeshcatVisualizer, **kwargs):
        """3D visualize tolerated trajectory."""
        logging.info("Tolerated Trajectory only shows nominal path at the moment.")
        self.nominal.visualize(viz, **kwargs)

    def get_time_index(self, time: float) -> int:
        """Return index of timestep in tolerated trajectory."""
        return self.nominal.get_time_index(time)

    def get_at_time(self, time: float) -> ToleratedTrajectory:
        """Return tolerated trajectory at given time."""
        return self[self.get_time_index(time)]

    def to_json_data(self) -> dict:
        """To jsonable dict."""
        ret = self.nominal.to_json_data()
        if 'pose' in ret:
            ret['pose'] = list(ToleratedPose(p, t).to_json_data() for p, t in zip(self.nominal.pose, self.tolerance))
        return ret

    def __add__(self, other) -> ToleratedTrajectory:
        """Concatenate two tolerated trajectories one after another."""
        if type(other) is not type(self):
            raise ArithmeticError(f"Cannot concatenate different Trajectory types ({type(other) != type(self)}")
        return ToleratedTrajectory(trajectory=self.nominal + other.nominal,
                                   tolerance=np.concatenate((self.tolerance, other.tolerance)))

    def __eq__(self, other) -> bool:
        """Test if two tolerated trajectories are the same."""
        if isinstance(other, self.__class__):
            return self.nominal == other.nominal \
                and all(c_self == c_other for c_self, c_other in zip(self.tolerance, other.tolerance))
        return NotImplemented

    def __getitem__(self, item: Union[int, Iterable[int], slice]) -> ToleratedTrajectory:
        """Get sub-trajectory via indexing."""
        if not isinstance(item, slice):
            if np.isscalar(item):
                item = np.asarray((item,))  # Internally need 2D views on q, etc. -> unpack for external
            else:
                item = np.asarray(item)

        return self.__class__(trajectory=self.nominal[item], tolerance=self.tolerance[item])

    def __iter__(self):
        """Explicit iterator over tolerated trajectory."""
        return (self[i] for i in range(len(self)))

    def __len__(self) -> int:
        """Return number of steps in this trajectory."""
        return len(self.nominal)

    def __getstate__(self):
        """Custom get state, e.g. for pickle / deepcopy."""
        return self.to_json_data()

    def __setstate__(self, state: Dict):
        """Custom set state, e.g. for pickle / deepcopy."""
        cpy = self.__class__.from_json_data(state)
        self.__dict__ = cpy.__dict__
