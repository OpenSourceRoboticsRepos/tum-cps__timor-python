from __future__ import annotations

import abc
from abc import ABC, abstractmethod
import contextlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Collection, Generator, Iterable, List, Tuple, Type, Union

import numpy as np
from timor.Robot import RobotBase
from timor.task import Goals, Task
from timor.utilities import dtypes, logging

GOALS_WITH_POSE = Union[Goals.At, Goals.Reach]


class FilterNotApplicableException(Exception):
    """
    Raise when a filter is called on a solution that does not contain any goal/constraint that could fail the filter.
    """


class InvalidFilterCombinationError(Exception):
    """
    Can be raised when a sequence of filters does not work together.

    Mostly, because requirements of succeeding filters are not given by preceding ones.
    """


class OverwritesIntermediateResult(ValueError):
    """
    Raise this exception whenever someone tries to override an intermediate result, which must be handled with care!

    This exception can be caught to deal with this problem, but it should never pass silently.
    """


class EternalResult(dtypes.EternalDict):
    """An immutable dictionary with a custom error"""

    # Do not change this manually - it partially breaks the safety mechanism of this class!
    __allow_overwriting: bool = False

    def _immutable(self, *args, **kws):
        """This method is called whenever an operation would change the dictionary."""
        raise OverwritesIntermediateResult()

    def __setitem__(self, key, value):
        """The only way possible to change this dictionary: Add new values"""
        if key in self and not self.__allow_overwriting:
            self._immutable()
        dict.__setitem__(self, key, value)


class ResultType(Enum):
    """
    Definition of possible fields in the IntermediatResults dataclass.

    This enum goes hand-in-hand with the IntermediateResults dataclass. It defines the communication interfaces
    between various RobotFilters: Each one has some dependencies and fills one or more fields of an intermediate result.
    The ResultType is the proper way to define, 'which' fields a filter works with.
    Also, it provides some handy aliases.
    """

    q_goal_pose = 0
    tau_static = 1
    trajectory = 2


@dataclass
class IntermediateFilterResults:
    """
    Keeps track of intermediate results for a robot.

    E.g. if the inverse kinematics for certain goals were already calculated, but a complete trajectory was not.
    """

    # Maps a goal ID to final joint positions q (e.g. after solving the inverse kinematics)
    q_goal_pose: EternalResult[str, np.ndarray] = field(default_factory=lambda: EternalResult())
    # Maps a goal ID to static torques calculated at the goalPose
    tau_static: EternalResult[str, float] = field(default_factory=lambda: EternalResult())
    # Maps a tuple of (first_goal, second_goal)-ID to a trajectory combining them
    #   or maps a Follow-goal id on a trajectory
    trajectory: EternalResult[Union[Tuple[str, str], str], dtypes.Trajectory] = \
        field(default_factory=lambda: EternalResult())

    _filters_validated: List[AssemblyFilter] = field(default_factory=lambda: list())
    __allow_overwriting: bool = False

    def allow_changes(self):
        """
        To be used in a context manager. Temporarily sets __allow_overwriting to True.

        Example use:

        .. code-block:: python

            result = my_method_that_returns_result()
            with result.allow_changes():
                result.some_field = another_value
        """
        return _allow_alter_results(self)

    @property
    def filters_validated(self) -> List[AssemblyFilter]:
        """Make this a private attribute, should never be set from the outside, but only be appended to."""
        return self._filters_validated

    def __setattr__(self, key, value):
        """
        Custom __setattr__ behavior to prevent already checked intermediate results:

        Whenever an attribute is set, and it was not None before, at least one filter stated this attribute would
        pose a valid (partial) solution to a goal. Re-setting this attribute cannot guarantee previous checks are still
        valid. This case must be handled with care, which is why a custom exception is raised that can later be caught.

        :raises: OverwritesIntermediateResult
        """
        if key not in self.__dict__:
            pass  # That's fine, it was not set before
        elif key == '_IntermediateFilterResults__allow_overwriting':
            # If the intermediate result allows overwriting, its properties should do so as well
            eternal_properties = tuple(key for key, value in self.__dict__.items() if isinstance(value, EternalResult))
            for ep in eternal_properties:
                # This should be the only place to override this attribute. Access is complex on purpose - you can only
                #  change this if you really know what you're doing.
                self.__dict__[ep]._EternalResult__allow_overwriting = value
        elif self.__getattribute__(key) is not None and not self.__allow_overwriting:
            raise OverwritesIntermediateResult(f'{key} has already been set.')
        super().__setattr__(key, value)


@contextlib.contextmanager
def _allow_alter_results(intermediate_result: IntermediateFilterResults):
    """
    Utility function to allow altering fields of an IntermediateResult using a context manager.

    :param intermediate_result: An IntermediateFilterResults object that should be editable within a context
    """
    logging.debug("Entering context manager to allow changes to intermediate results.")
    try:
        intermediate_result._IntermediateFilterResults__allow_overwriting = True
        yield intermediate_result
    finally:
        intermediate_result._IntermediateFilterResults__allow_overwriting = False


class AssemblyFilter(ABC):
    """
    An interface to define robot filters.

    An idea derived from the paper "Effortless creation of safe robots from Modules through self-programming and
    self-verification" by Althoff, Giusti, Liu, Pereira [2019]

    Assemblies (=partial solutions) to tasks can be piped through a filter that performs specific checks to quickly
    evaluate obviously infeasible robots before applying an expensive full-check and solution generation.

    They are not intended to solve a problem completely but should be combined with a more powerful but most likely
    slower optimizer for all robots/module assemblies not discarded by the hierarchical filter.
    """

    # TODO: Check in Planner that a chain of filters provides coming requirements
    requires: Tuple[ResultType] = ()  # Which previous intermediate results must've been calculated to use this filter?
    provides: Tuple[ResultType] = ()  # Which intermediate results will be provided by this filter
    # A Collection of goal types the filter can work on: Isinstance is not enough - types must be the same!
    goal_types_filtered: Tuple[Type[Goals.GoalBase]] = tuple()
    skip_not_applicable: bool  # Should a non-applicable solution be passed quietly or not?

    def __init__(self, skip_not_applicable: bool = True):
        """
        Instantiate statistic variables as private variables (should not be reset from outside)

        :param skip_not_applicable: If false, the filter raises an Exception when called on a solution it cannot filter.
        """
        self.skip_not_applicable = skip_not_applicable
        self._passed: int = 0
        self._failed: int = 0

    def check(self, robot: RobotBase, task: Task.Task, results: IntermediateFilterResults) -> bool:
        """
        The default use of a AssemblyFilter.

        Instantiate your filter, then you can do:

        .. code-block:: python

            if filter_instance.check(robot):
                go_on
            else:
                discard_solution.

        All intermediate results obtained when checking will be stored

        :param robot: A robot to be checked
        :param task: The task that should be solved by the robot
        :param results: An intermediate results object with previous calculations. New calcualtions by this filter will
          be added to this object.
        :returns: True if the robot is possible valid. False iff the robot is certainly not valid.
        :raises: FilterNotApplicableException
        """
        if any(self._applies(goal) for goal in task.goals):
            passes = self._check(robot, task, results)
        elif len(task.goals) == 0:
            passes = True
        else:  # The filter is not applicable to the solution
            if self.skip_not_applicable:
                logging.debug(f"Filter {self.__class__.__name__} is not applicable to task {task.id}. Skipping.")
                passes = True
            else:
                raise FilterNotApplicableException(f"{self.__class__.__name__} not applicable on task {task.id}.")
        if passes:
            logging.debug(f"Filter {self.__class__.__name__} passed for task {task.id}.")
            self._passed += 1
        else:
            logging.debug(f"Filter {self.__class__.__name__} failed for task {task.id}.")
            self._failed += 1
        return passes

    def goals_applicable(self, task: Task) -> Generator[Goals.GoalBase, None, None]:
        """
        Filters task for goals this filter does work on

        :param task: Any task with goals
        :return: A generator over goals in task that this filter can work with
        """
        return (goal for goal in task.goals if self._applies(goal))

    def reset(self):
        """Resets the failed/passed counts"""
        self._failed = 0
        self._passed = 0

    @property
    def failed(self) -> int:
        """A counter on how many robots were dropped by this filter."""
        return self._failed

    @property
    def passed(self) -> int:
        """A counter on how many robots passed (including were skipped by) this filter."""
        return self._passed

    @property
    def report(self) -> str:
        """Reports filter statistics."""
        total = self.failed + self.passed
        percentage = 100 * self.failed / total if total != 0 else 0
        return f"{self.__class__.__name__} discarded {percentage:.2f}% of {total} checked solutions."

    def _applies(self, goal: Goals.GoalBase) -> bool:
        """Can this goal be filtered? True -> Filter applicable. False -> Goal will always pass this filter"""
        return self._applies_to_type(type(goal))

    def _applies_to_type(self, goal_type: Type[Goals.GoalBase]) -> bool:
        """Utility wrapper: Can this type be filtered by this filter?"""
        try:
            goal_type in self.goal_types_filtered
        except TypeError:
            # This is the case when goal_types_filtered is of UnionType (which cannot be checked prior to python 3.10)
            return goal_type in self.goal_types_filtered.__args__

    @abstractmethod
    def _check(self, robot: RobotBase, task: Task.Task, results: IntermediateFilterResults) -> bool:
        """
        The logic of the filter. Returns False if the robot fails, true else. Used only be self.check
        """


class GoalByGoalFilter(AssemblyFilter, abc.ABC):
    """The superclass for all filters that check a condition in a task goal by goal."""

    def _check(self, robot: RobotBase, task: Task.Task, results: IntermediateFilterResults) -> bool:
        """Perform a validity check on all goals in sequence and interrupts if one fails.

        Takes over the looping and separation of goals that are already solved and just need to be checked
        and those that need some more calculation.
        """
        for goal in self.goals_applicable(task):
            valid = True
            if len(self.provides) > 0 and \
                    all(goal.id in results.__getattribute__(provided.name) for provided in self.provides):
                # In this case, it is sufficient to check already existing intermediate results
                valid &= self._check_given(robot, goal, results)
            else:
                valid &= self._check_goal(robot, goal, results)
            if not valid:
                return False
        return True

    @abstractmethod
    def _check_given(self, robot: RobotBase, goal: Goals.GoalBase, results: IntermediateFilterResults):
        """Checks a predefined solution.

        Called when all required calculations for this filter already have been done: In this case, check if they
        are valid only.
        """

    @abstractmethod
    def _check_goal(self, robot: RobotBase, goal: Goals.GoalBase, results: IntermediateFilterResults):
        """The same logic as _check, but performed on a single goal that this filter can work with."""


class InverseKinematicsSolvable(GoalByGoalFilter):
    """
    Checks whether all goal poses can be theoretically reached by the robot without colliding with itself.

    Does not check for collisions with the environment.
    Does only work with goals that have one pose at most. Filtering robots based on target trajectories needs to be
    done within another class.
    """

    requires: Tuple[ResultType] = ()
    provides: Tuple[ResultType] = (ResultType.q_goal_pose,)
    goal_types_filtered: Collection[Type[Goals.GoalBase]] = GOALS_WITH_POSE
    max_iter: int

    def __init__(self, max_iter: int = 1000, skip_not_applicable: bool = True):
        """Initialize the filter on inverse kinematics

        :param max_iter: Maximum number of iterations within a numeric inverse kinematics calculations to do before
          giving up.
        """
        assert max_iter >= 1
        self.max_iter = int(max_iter)
        super().__init__(skip_not_applicable)

    def _check_given(self, robot: RobotBase, goal: Goals.GoalBase, results: IntermediateFilterResults):
        """Just checks that the goal pose is reached without self collisions"""
        if not self._applies_to_type(type(goal)):
            return True  # Not applicable, so filter is not invalid
        is_pose = robot.fk(results.q_goal_pose[goal.id])
        return goal.goal_pose.valid(is_pose) and not robot.has_self_collision()

    def _check_goal(self, robot: RobotBase, goal: GOALS_WITH_POSE, results: IntermediateFilterResults) -> bool:
        """Performs the check whether the goals are valid.

        Robots pass if and only if, for all goal poses, a self-collision free inverse kinematics solution can be
        found. Writes an inverse kinematics solution for the goal pose to the goal, if it finds one.
        """
        q, valid = robot.ik(goal.goal_pose, q_init=robot.random_configuration(), max_iter=self.max_iter)
        if valid:
            results.q_goal_pose[goal.id] = q
        return valid


class StaticTorquesValid(GoalByGoalFilter):
    """
    Checks whether the static torques for robot joints in a certain configuration are within the torque limits.

    Currently, operates without static forces ==> gravity only.
    """

    requires: Tuple[ResultType] = (ResultType.q_goal_pose,)
    provides: Tuple[ResultType] = (ResultType.tau_static,)
    goal_types_filtered: Collection[Type[Goals.GoalBase]] = GOALS_WITH_POSE

    def _check_given(self, robot: RobotBase, goal: Goals.GoalBase, results: IntermediateFilterResults):
        tau = results.tau_static[goal.id]
        return (np.abs(tau) <= robot.joint_torque_limits).all()

    def _check_goal(self, robot: RobotBase, goal: Goals.GoalBase, results: IntermediateFilterResults):
        """Calculates static torques in a goal position and compares them to the robot limits.

        Writes the static torques to the intermediate results if the filter passes.
        """
        q = results.q_goal_pose[goal.id]
        robot.update_configuration(q)
        tau = robot.static_torque(q)
        passes = (np.abs(tau) <= robot.joint_torque_limits).all()
        if passes:
            results.tau_static[goal.id] = tau
        return passes


class JointLimitsMet(AssemblyFilter):
    """
    Checks whether a robot's joint (position, velocity) and the torque limits are held for a trajectory.
    """

    requires: Tuple[ResultType] = (ResultType.trajectory,)
    provides: Tuple[ResultType] = ()
    goal_types_filtered: Collection[Type[Goals.GoalBase]] = tuple()  # Todo: Replace by Follow goal

    def _check(self, robot: RobotBase, task: Task.Task, results: IntermediateFilterResults) -> bool:
        """Performs the check whether the joint limits are met.

        Returns true if and only if joint limits, velocity limits and torque limits are held for all trajectories in
        the intermediate results.
        """
        # TODO: Access necessary trajectories from goals and then check if they are in the results
        valid = True
        for trajectory in results.trajectory.values():
            q, dq, ddq = trajectory.q, trajectory.dq, trajectory.ddq
            q_valid = robot.q_in_joint_limits(q)
            dq_valid = np.all(np.abs(dq) <= robot.joint_velocity_limits)
            ddq_valid = np.all(np.abs(ddq) <= robot.joint_acceleration_limits)
            valid = valid and q_valid and dq_valid and ddq_valid
            if not valid:
                return False

            tau = np.vstack([robot.id(p, v, a) for p, v, a in zip(q, dq, ddq)])
            valid = valid and (np.abs(tau) < robot.joint_torque_limits).all()

        return valid


def assert_filters_compatible(filters: Iterable[Type[AssemblyFilter]]) -> None:
    """
    Checks that a sequence of filters can be used in this ordering.

    :param filters: A sequence of filter types
    :raises: InvalidFilerCombinationError
    """
    requirements_given = list()
    for filter_class in filters:
        for requirement in filter_class.requires:
            if requirement not in requirements_given:
                raise InvalidFilterCombinationError()
        requirements_given.extend(filter_class.provides)
