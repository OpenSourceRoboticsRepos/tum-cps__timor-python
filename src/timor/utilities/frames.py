#!/usr/bin/env python3
# Author: Matthias Mayer
# Date: 21.07.23
from copy import deepcopy
import itertools
from typing import Dict, Iterator, Optional, Set, Union

import meshcat
import numpy as np
from pinocchio.visualize import MeshcatVisualizer

from timor.utilities.transformation import Transformation, TransformationLike
from timor.utilities.jsonable import JSONable_mixin


class Frame(JSONable_mixin):
    """
    A frame is a position and orientation in a 3D world. It is defined by a transformation from a parent frame.

    All frame's eventual (grand...)parent is the world frame.
    We include two other special frames:
      - The nominal frame can be used to denote the nominal placement of a tolerated pose.
      - The nominal_parallel_to_world frame can be used to denote the nominal placement of a tolerated pose but oriented
        such that its axes are parallel to the world frame.
    """

    _WORLD_FRAME = None  # The world frame is a singleton
    _NOMINAL_FRAME = None  # The nominal frame is a singleton
    _NOMINAL_PARALLEL_TO_WORLD_FRAME = None  # The nominal_parallel_to_world frame is a singleton

    def __init__(self, name: str, transformation: Transformation = None, parent: 'Frame' = None):
        """
        Create a frame with a given transformation relative to its parent frame.

        :param transformation: The transformation from the parent frame to this frame.
        :param parent: The parent frame.
        """
        if transformation is None:
            transformation = Transformation.neutral()
        self._transformation = Transformation(transformation)
        self._parent = parent
        self._name = name

    def __eq__(self, other):
        """Check if two frames are equal by ensuring transformation and parent are equal."""
        if type(self) is not type(other):
            return NotImplemented
        return self.transformation == other.transformation and self.parent == other.parent and self.name == other.name

    def __hash__(self):
        """Return a hash of the frame."""
        return hash(self.name)

    def __repr__(self):
        """Return a debug representation of the frame."""
        return f"Frame {self.name}: ({self.transformation}, {self.parent})"

    def __str__(self):
        """Return a string representation of the frame by giving its absolute pose."""
        if self in Frame.special():
            return f"Special frame {self.name}"
        return self.absolute.__str__()

    @property
    def absolute(self) -> Transformation:
        """Return the transformation from the world frame to this frame."""
        return self.from_world()

    @property
    def name(self) -> str:
        """Return the name of the frame."""
        return self._name

    @property
    def transformation(self) -> Transformation:
        """Return the transformation from the parent frame to this frame."""
        return self._transformation

    @property
    def parent(self) -> 'Frame':
        """Return the parent frame."""
        return self._parent

    def to_json_data(self):
        """Return a json representation of the frame as used by a (tolerated) pose, i.e., without a name."""
        ret = {"transformation": self.transformation.to_json_data()}
        if self.parent is not Frame.world() and self is not Frame.world():
            ret["parent"] = self.parent.name
        return ret

    def from_world(self, nominal: Transformation = None) -> Transformation:
        """
        Return the transformation from the world frame to this frame.

        :param nominal: Must be provided to evaluate the special frames `nominal` and `nominal_parallel_to_world`.
        """
        if self is self.world():
            return Transformation.neutral()
        if self is self.nominal():
            if nominal is None:
                raise ValueError("nominal must be provided to get transformation from nominal to world")
            return nominal
        if self is self.nominal_parallel_to_world():
            if nominal is None:
                raise ValueError("nominal must be provided to get transformation from nominal_parallel_to_world")
            return Transformation.from_translation(nominal.translation)
        return self.parent.from_world() @ self.transformation

    def rotate_to_frame(self, delta: Transformation, nominal: Transformation = None) -> Transformation:
        r"""
        Change the basis of transformation delta from the nominal frame to this frame.

        :param delta: The transformation :math:`\Delta = T_d^{-1} T` from the nominal frame :math:`T_d` to an actual
          frame :math:`T`.
        :param nominal: The nominal transformation from the world frame to the nominal frame.
        :return: delta in the basis of this frame.
        """
        if self is self.nominal():
            return delta
        if self is self.nominal_parallel_to_world() or self is self.world():
            if nominal is None:
                raise ValueError("nominal must be provided to get transformation from nominal_parallel_to_world")
            # Just need to cancel orientation of nominal
            R = Transformation.from_rotation(nominal.rotation)
            return R @ delta @ R.inv
        R = Transformation.from_rotation(self.from_world(nominal).rotation)
        return R.inv @ Frame.world().rotate_to_frame(delta, nominal) @ R

    @classmethod
    def world(cls) -> 'Frame':
        """Return the world frame."""
        if cls._WORLD_FRAME is None:
            cls._WORLD_FRAME = Frame("world", Transformation.neutral(), None)
        return cls._WORLD_FRAME

    @classmethod
    def nominal(cls) -> 'Frame':
        """Return the nominal frame."""
        if cls._NOMINAL_FRAME is None:
            cls._NOMINAL_FRAME = Frame("nominal", Transformation.neutral(), None)
        return cls._NOMINAL_FRAME

    @classmethod
    def nominal_parallel_to_world(cls) -> 'Frame':
        """Return the nominal_parallel_to_world frame."""
        if cls._NOMINAL_PARALLEL_TO_WORLD_FRAME is None:
            cls._NOMINAL_PARALLEL_TO_WORLD_FRAME = Frame("nominal_parallel_to_world", Transformation.neutral(), None)
        return cls._NOMINAL_PARALLEL_TO_WORLD_FRAME

    @classmethod
    def special(cls) -> Set['Frame']:
        """Return the special frames."""
        return {cls.world(), cls.nominal(), cls.nominal_parallel_to_world()}

    def visualize(self, viz: MeshcatVisualizer, name_space: str = None, scale: float = 1., text: Optional[str] = None):
        """Visualize the frame like a transformation"""
        name = f"{name_space}/{self.name}" if name_space is not None else self.name
        self.from_world().visualize(viz, name, scale, text)


class FrameTree(JSONable_mixin):
    """A tree of frames with a single root frame anchored at the world frame."""

    def __init__(self, frames: Dict[str, Dict[str, TransformationLike]]):
        """
        Create a frame tree from a dictionary of frames.

        :param frames: A dictionary with key = frame name and value = dictionary with keys "parent" and "transformation"
          to create each frame from.
        """
        frames = deepcopy(frames)
        if "world" in frames:
            raise ValueError("The world frame is reserved and must not be provided externally.")

        if "nominal" in frames:
            raise ValueError("The nominal frame is reserved and must not be used.")
        if "nominal_parallel_to_world" in frames:
            raise ValueError("The nominal_parallel_to_world frame is reserved and must not be used.")

        self._known_frames = {"world": Frame.world(),
                              "nominal": Frame.nominal(),
                              "nominal_parallel_to_world": Frame.nominal_parallel_to_world()}
        while True:  # Will terminate for finite tree as at least one frame is removed in each iteration
            new_frames = set()
            for name, frame in frames.items():
                if frame["parent"] in self._known_frames:
                    self._known_frames[name] = \
                        Frame(name, frame.get("transformation", Transformation.neutral()),
                              self._known_frames[frame["parent"]])
                    new_frames.add(name)
            for name in new_frames:  # Remove all new frames from the input dictionary
                frames.pop(name)
            if len(new_frames) == 0 and len(frames) > 0:
                raise ValueError(f"Invalid frame tree contains a closed cycle: {frames}.")
            if len(frames) == 0:
                break  # Base case

    def __contains__(self, frame: Union[Frame, str]) -> bool:
        """Returns whether the given frame is known."""
        if isinstance(frame, Frame):
            return frame in self._known_frames.values()
        return frame in self._known_frames

    def __eq__(self, other) -> bool:
        """Returns whether the two frame trees are equal."""
        if type(self) is not type(other):
            return NotImplemented  # pragma: no cover
        return self._known_frames == other._known_frames

    def __getitem__(self, frame_name: str) -> Frame:
        """Returns the given frame."""
        return self._known_frames[frame_name]

    def __iter__(self) -> Iterator[Frame]:
        """Returns an iterator over the frames in the tree."""
        return (v for k, v in self._known_frames.items() if k not in {"nominal", "nominal_parallel_to_world"})

    def __len__(self) -> int:
        """Returns the number of frames in the tree."""
        return len(self._known_frames)

    @classmethod
    def from_json_data(cls, d: Dict, *args, **kwargs) -> 'FrameTree':
        """Create a frame tree from a dictionary of frames."""
        return cls(d)

    def to_json_data(self) -> Dict[str, Dict[str, TransformationLike]]:
        """Return a dictionary of frames."""
        frame2name = {frame: name for name, frame in self._known_frames.items()}
        frames = {name: {"parent": frame2name[frame.parent], "transformation": frame.transformation.to_json_data()}
                  for name, frame in self._known_frames.items()
                  if name not in ["world", "nominal", "nominal_parallel_to_world"]}
        return frames

    def visualize(self, viz: MeshcatVisualizer, name_space: str = "FrameTree", scale: float = 1.,
                  line_color: Optional[np.ndarray] = None):  # pragma: no cover
        """
        Draws this frame tree inside the visualizer object

        :param viz: Visualizer to add frame tree to.
        :param name_space: Name to add geometry of frame tree to the viewer with (overwrites existing!)
        :param scale: Size in meter of each axis of placement
        :param line_color: Color of the line between frames as RGB from 0 to 1
        """
        for frame in self:
            frame.visualize(viz, name_space, scale=scale)

        # Add line between frames
        line_segments = itertools.chain.from_iterable(
            (frame.parent.from_world().translation, frame.from_world().translation)
            for frame in self if frame is not Frame.world())
        line_segments = np.fromiter(line_segments, dtype=np.dtype((np.float32, 3))).T

        if line_color is None:
            line_color = np.ones(line_segments.shape)
        else:
            line_color = np.tile(line_color, (line_segments.shape[1], 1)).T
        line = meshcat.geometry.LineSegments(
            geometry=meshcat.geometry.PointsGeometry(position=line_segments, color=line_color),
            material=meshcat.geometry.LineBasicMaterial(vertexColors=True)
        )
        viz.viewer[f"{name_space}/connectivity"].set_object(line)
