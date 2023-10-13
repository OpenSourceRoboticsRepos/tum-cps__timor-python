#!/usr/bin/env python3
# Author: Matthias Mayer
# Date: 21.07.23
from copy import deepcopy
import itertools
from typing import Dict, Iterator, Optional, Union
import uuid

import meshcat
import numpy as np
from pinocchio.visualize import MeshcatVisualizer

from timor.utilities.transformation import Transformation, TransformationLike
from timor.utilities.jsonable import JSONable_mixin


FRAME_ID_TYPE = str


class Frame(JSONable_mixin):
    """
    A frame is a position and orientation in a 3D world. It is defined by a transformation relative to a parent frame.

    All frame's eventual (grand...)parent is the world frame.
    We include one other special frames:
      - The `nominal` frame can be used to denote the nominal placement of a tolerated pose.
    """

    def __init__(self, ID: FRAME_ID_TYPE, transformation: Transformation = None, parent: 'Frame' = None):
        """
        Create a frame with a given transformation relative to its parent frame.

        :param ID: The ID of the frame as a tuple of strings. IDs with . are special for auto-generation
            (see frame-tree).
        :param transformation: The transformation from the parent frame to this frame.
        :param parent: The parent frame.
        """
        if transformation is None:
            transformation = Transformation.neutral()
        self._transformation = Transformation(transformation)
        self._parent = parent
        self._ID = ID
        # self._placeholder = placeholder  # Could be used to create frames whos parent is not yet in trre

    def __eq__(self, other):
        """Check if two frames are equal by ensuring transformation and parent are equal."""
        if type(self) is not type(other):
            return NotImplemented
        try:
            return self.transformation == other.transformation and self.parent == other.parent and self.ID == other.ID
        except RecursionError:
            raise ValueError("Frame seems to be in a loop of other frames and cannot be compared.")

    def __hash__(self):
        """Return a hash of the frame."""
        return hash(self.ID)

    def __matmul__(self, other: Transformation) -> Transformation:
        """Return the transformation in this frame from the world frame."""
        if isinstance(other, Transformation):
            return self.absolute @ other
        return NotImplemented

    def __repr__(self):
        """Return a debug representation of the frame."""
        return f"Frame {self.ID}: ({self.transformation}, {self.parent})"

    def __str__(self):
        """Return a string representation of the frame by giving its absolute pose."""
        if self in SPECIAL_FRAMES:
            return f"Special frame {self.ID}"
        return self.absolute.__str__()

    @property
    def absolute(self) -> Transformation:
        """Return the transformation from the world frame to this frame."""
        return self.from_world()

    @property
    def ID(self) -> FRAME_ID_TYPE:
        """Return the name of the frame."""
        return self._ID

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
        if self is WORLD_FRAME:
            return {"transformation": Transformation.neutral().to_json_data()}
        ret = {"transformation": self.transformation.to_json_data()}
        if self.parent is not WORLD_FRAME and self is not WORLD_FRAME:
            ret["parent"] = self.parent.ID
        return ret

    def from_world(self, nominal: Transformation = None) -> Transformation:
        """
        Return the transformation from the world frame to this frame.

        :param nominal: Must be provided to evaluate the special frame `nominal`.
        """
        if self is WORLD_FRAME:
            return Transformation.neutral()
        if self is NOMINAL_FRAME:
            if nominal is None:
                raise ValueError("nominal must be provided to get transformation from nominal to world")
            return nominal
        return self.parent.from_world() @ self.transformation

    def rotate_to_frame(self, delta: Transformation, nominal: Transformation = None) -> Transformation:
        r"""
        Change the basis of transformation delta from the nominal frame to this frame.

        :param delta: The transformation :math:`\Delta = T_d^{-1} T` from the nominal frame :math:`T_d` to an actual
          frame :math:`T`.
        :param nominal: The nominal transformation from the world frame to the nominal frame.
        :return: delta in the basis of this frame.
        """
        if self is NOMINAL_FRAME:
            return delta
        if self is WORLD_FRAME:
            if nominal is None:
                raise ValueError("nominal must be provided to get transformation from world")
            # Just need to cancel orientation of nominal
            R = Transformation.from_rotation(nominal.rotation)
            return R @ delta @ R.inv
        R = Transformation.from_rotation(self.from_world(nominal).rotation)
        return R.inv @ WORLD_FRAME.rotate_to_frame(delta, nominal) @ R

    def visualize(self, viz: MeshcatVisualizer, name_space: str = None, *args, **kwargs):
        """
        Visualize the frame like a transformation.

        :param viz: The visualizer to use.
        :param name_space: The prefix in viz to use for the frame.
        :param kwargs: Additional arguments passed to visualize of underlying transformation.
        """
        name = f"{name_space}/{self.ID}" if name_space is not None else self.ID
        self.from_world().visualize(viz, name, *args, **kwargs)


class FrameTree(JSONable_mixin):
    """
    A tree of frames with a single root frame anchored at the world frame.

    Contains all frames of a task and knows their relations.

    :note: . is a reserved keyword in frame IDs to have namespace for auto-generated frames such as goal.goal_ID frame.
        They are especially useful when serializing the frame tree as these can be omitted; they are already
        stored in their parent object, i.e., for the goal.goal_ID frame, the goal object already contains the
        transformation.
    """

    def __init__(self, frames: Dict[FRAME_ID_TYPE, Dict[str, TransformationLike]]):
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
        if any('.' in ID for ID in frames.keys()):
            raise ValueError("Frame names must not contain a dot.")

        self._known_frames: Dict[FRAME_ID_TYPE, Frame] = \
            {"world": WORLD_FRAME, "nominal": NOMINAL_FRAME}
        while True:  # Will terminate for finite tree as at least one frame is removed in each iteration
            new_frames = set()
            for ID, frame in frames.items():
                if frame["parent"] in self._known_frames:
                    self._known_frames[ID] = \
                        Frame(ID, frame.get("transformation", Transformation.neutral()),
                              self._known_frames[frame["parent"]])
                    new_frames.add(ID)
            for ID in new_frames:  # Remove all new frames from the input dictionary
                frames.pop(ID)
            if len(new_frames) == 0 and len(frames) > 0:
                raise ValueError(f"Invalid frame tree contains a closed cycle: {frames}.")
            if len(frames) == 0:
                break  # Base case

    @classmethod
    def empty(cls) -> 'FrameTree':
        """Create an empty frame tree."""
        return cls({})

    def __contains__(self, frame: Union[Frame, FRAME_ID_TYPE]) -> bool:
        """Returns whether the given frame is known."""
        if isinstance(frame, Frame):
            return frame in self._known_frames.values()
        return frame in self._known_frames

    def __eq__(self, other) -> bool:
        """Returns whether the two frame trees are equal."""
        if type(self) is not type(other):
            return NotImplemented  # pragma: no cover
        return self._known_frames == other._known_frames

    def __getitem__(self, frame_name: FRAME_ID_TYPE) -> Frame:
        """Returns the given frame."""
        return self._known_frames[frame_name]

    def __iter__(self) -> Iterator[Frame]:
        """Returns an iterator over the frames in the tree."""
        return (v for k, v in self._known_frames.items() if k not in {"nominal"})

    def __len__(self) -> int:
        """Returns the number of frames in the tree."""
        return len(self._known_frames)

    @classmethod
    def from_json_data(cls, d: Dict, *args, **kwargs) -> 'FrameTree':
        """Create a frame tree from a dictionary of frames."""
        return cls(d)

    def to_json_data(self) -> Dict[str, Dict[str, TransformationLike]]:
        """Return a dictionary of primary frames, i.e., those without a dot in their ID."""
        frame2name = {frame: ID for ID, frame in self._known_frames.items()}
        frames = {ID: {"parent": frame2name[frame.parent], "transformation": frame.transformation.to_json_data()}
                  for ID, frame in self._known_frames.items() if frame not in SPECIAL_FRAMES and '.' not in frame.ID}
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
            for frame in self if frame is not WORLD_FRAME)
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

    def add(self, ID: Optional[FRAME_ID_TYPE], transformation: TransformationLike,
            nominal_parent: Union[FRAME_ID_TYPE, Frame]) -> Frame:
        """Create and add a new frame to the tree."""
        if ID in self:
            raise ValueError(f"Frame {ID} already exists.")
        if ID is None:
            ID = f"unnamed.{uuid.uuid4()}"
        if nominal_parent is not Frame:
            try:
                nominal_parent = self[nominal_parent]
            except KeyError:
                raise ValueError(f"Unknown parent frame {nominal_parent}.")
        frame = Frame(ID, transformation, nominal_parent)
        self._known_frames[ID] = frame
        return frame


WORLD_FRAME = Frame("world", Transformation.neutral(), None)
NOMINAL_FRAME = Frame("nominal", Transformation.neutral(), None)
SPECIAL_FRAMES = {WORLD_FRAME, NOMINAL_FRAME}
