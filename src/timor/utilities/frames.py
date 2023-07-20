from copy import deepcopy
from typing import Any, Dict, Set

import networkx as nx

from timor.utilities.transformation import Transformation
from timor.utilities.jsonable import JSONable_mixin


class Frame:
    """A frame is a coordinate system with a transformation from its parent frame."""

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
        self.transformation = Transformation(transformation)
        self.parent = parent
        self.name = name

    def __eq__(self, other):
        """Check if two frames are equal by ensuring transformation and parent are equal."""
        if type(self) is not type(other):
            return NotImplemented
        return self.transformation == other.transformation and self.parent == other.parent and self.name == other.name

    def __hash__(self):
        """Return a hash of the frame."""
        return hash(self.name)

    def __repr__(self):
        """Return a string representation of the frame."""
        return f"Frame {self.name}: ({self.transformation}, {self.parent})"

    def __str__(self):
        """Return a string representation of the frame."""
        return self.__repr__()

    def from_world(self, nominal: Transformation = None) -> Transformation:
        """Return the transformation from the world frame to this frame."""
        if self is self.world():
            return Transformation.neutral()
        if self is self.nominal():
            return Transformation.neutral()
        if self is self.nominal_parallel_to_world():
            if nominal is None:
                raise ValueError("nominal must be provided to get transformation from nominal_parallel_to_world")
            return Transformation.from_rotation(nominal.rotation).inv
        return self.parent.from_world() @ self.transformation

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


class FrameTree(nx.DiGraph, JSONable_mixin):
    """A tree of frames with a single root frame anchored at the world frame."""

    def __init__(self, frames: Dict[str, Dict[str, Any]]):
        """Create a frame tree from a dictionary of frames."""
        super().__init__()
        super(JSONable_mixin, self).__init__()

        # Verify reserved frames
        frames = deepcopy(frames)
        if "world" in frames:
            if frames["world"].get("parent", None) is not None:
                raise ValueError("The world frame must not have a parent.")
            if frames["world"].get("transformation", Transformation.neutral()) != Transformation.neutral():
                raise ValueError("The world frame must be neutral.")
        frames.pop("world", None)

        if "nominal" in frames:
            raise ValueError("The nominal frame is reserved and must not be used.")
        if "nominal_parallel_to_world" in frames:
            raise ValueError("The nominal_parallel_to_world frame is reserved and must not be used.")

        # Add to underlying graph
        self._nodes_by_name = {"world": Frame.world()}
        self._nodes_by_name.update({name: Frame(name,
                                                frame.get("transformation", Transformation.neutral()),
                                                frame.get("parent", None)) for name, frame in frames.items()})
        self.add_nodes_from(frame for frame in self._nodes_by_name.values())
        for node in self.nodes:
            if node not in Frame.special():
                self.add_edge(self[node.parent], node, transformation=node.transformation)
                node.parent = self[node.parent]

        if not nx.is_tree(self):
            raise ValueError("The frames provided must form a tree.")

        # Add special frames
        self._nodes_by_name.update({frame.name: frame for frame in Frame.special()})
        self.add_nodes_from(Frame.special())

    def __contains__(self, frame_name: str):
        """Returns whether the given frame is known."""
        return frame_name in self._nodes_by_name

    def __getitem__(self, frame_name: str):
        """Returns the given frame."""
        return self._nodes_by_name[frame_name]

    def __iter__(self):
        """Returns an iterator over the frames in the tree."""
        return iter({k: v for k, v in self._nodes_by_name.items() if k not in {"nominal", "nominal_parallel_to_world"}})

    def __len__(self):
        """Returns the number of frames in the tree."""
        return len(self._nodes_by_name)

    @classmethod
    def from_json_data(cls, d: Dict, *args, **kwargs):
        """Create a frame tree from a dictionary of frames."""
        return cls(d)

    def get_world_to_frame(self, frame_name: str, nominal: [str, Transformation] = None) -> Transformation:
        """
        Returns the transformation from the world frame to the given frame.

        :param frame_name: The name of the frame. Special cases:
          * "nominal" returns the identity transformation.
          * "nominal_parallel_to_world" returns the transformation from a frame parallel to the world frame located at
            the nominal to the nominal frame.
        :param nominal: The nominal transformation or frame for which the special frame_name should be evaluated.
        :return: The transformation from the world frame to the given frame.
        """
        if isinstance(nominal, str):
            nominal = self.get_world_to_frame(nominal)

        return self._nodes_by_name[frame_name].from_world(nominal)

    def to_json_data(self):
        """Return a dictionary of frames."""
        frame2name = {frame: name for name, frame in self._nodes_by_name.items()}
        frames = {name: {"parent": frame2name[frame.parent], "transformation": frame.transformation}
                  for name, frame in self._nodes_by_name.items()
                  if name not in ["world", "nominal", "nominal_parallel_to_world"]}
        return frames
