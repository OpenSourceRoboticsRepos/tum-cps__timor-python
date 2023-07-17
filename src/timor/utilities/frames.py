from copy import deepcopy
from typing import Any, Dict

from timor.utilities.transformation import Transformation
from timor.utilities.jsonable import JSONable_mixin


class Frame:
    """A frame is a coordinate system with a transformation from its parent frame."""

    def __init__(self, transformation: Transformation = None, parent: 'Frame' = None):
        """
        Create a frame with a given transformation relative to its parent frame.

        :param transformation: The transformation from the parent frame to this frame.
        :param parent: The parent frame.
        """
        if transformation is None:
            transformation = Transformation.neutral()
        self.transformation = Transformation(transformation)
        self.parent = parent

    def __eq__(self, other):
        """Check if two frames are equal by ensuring transformation and parent are equal."""
        if type(self) is not type(other):
            return NotImplemented
        return self.transformation == other.transformation and self.parent == other.parent

    def __hash__(self):
        """Return a hash of the frame."""
        return hash((self.transformation.homogeneous.sum(), self.parent))

    def __repr__(self):
        """Return a string representation of the frame."""
        return f"Frame({self.transformation}, {self.parent})"

    def __str__(self):
        """Return a string representation of the frame."""
        return self.__repr__()


class FrameTree(JSONable_mixin):
    """A tree of frames with a single root frame anchored at the world frame."""

    def __init__(self, frames: Dict[str, Dict[str, Any]]):
        """Create a frame tree from a dictionary of frames."""
        frames = deepcopy(frames)
        if "world" in frames:
            if frames["world"].get("parent", None) is not None:
                raise ValueError("The world frame must not have a parent.")
            if frames["world"].get("transformation", Transformation.neutral()) != Transformation.neutral():
                raise ValueError("The world frame must be neutral.")
        else:
            frames["world"] = {"parent": None, "transformation": Transformation.neutral().homogeneous}

        if "nominal" in frames:
            raise ValueError("The nominal frame is reserved and must not be used.")
        if "nominal_parallel_to_world" in frames:
            raise ValueError("The nominal_parallel_to_world frame is reserved and must not be used.")

        frames.pop("world")
        self._known_frames = {"world": Frame()}
        while True:  # Will terminate for finite tree as at least one frame is removed in each iteration
            new_frames = set()
            for name, frame in frames.items():
                if frame["parent"] in self._known_frames:
                    self._known_frames[name] = \
                        Frame(frame.get("transformation", Transformation.neutral()),
                              self._known_frames[frame["parent"]])
                    new_frames.add(name)
            for name in new_frames:  # Remove all new frames from the input dictionary
                frames.pop(name)
            if len(new_frames) == 0 and len(frames) > 0:
                raise ValueError(f"Invalid frame tree contains a closed cycle: {frames}.")
            if len(frames) == 0:
                break  # Base case

    def __contains__(self, frame_name: str):
        """Returns whether the given frame is known."""
        return frame_name in self._known_frames

    def __eq__(self, other):
        """Returns whether the two frame trees are equal."""
        if type(self) is not type(other):
            return NotImplemented  # pragma: no cover
        return self._known_frames == other._known_frames

    def __getitem__(self, frame_name: str):
        """Returns the given frame."""
        if frame_name in {"nominal", "nominal_parallel_to_world"}:
            raise ValueError(
                "The nominal and nominal_parallel_to_world frames are reserved and only work with get_world_to_frame.")
        return self._known_frames[frame_name]

    def __iter__(self):
        """Returns an iterator over the frames in the tree."""
        return iter(self._known_frames)

    def __len__(self):
        """Returns the number of frames in the tree."""
        return len(self._known_frames)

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
        if frame_name == "nominal":
            return Transformation.neutral()
        if frame_name == "nominal_parallel_to_world":
            if nominal is None:
                raise ValueError("The nominal transformation must be given if nominal_parallel_to_world wanted.")
            if isinstance(nominal, str):
                return Transformation.from_rotation(self.get_world_to_frame(nominal).rotation)
            else:
                return Transformation.from_rotation(nominal.rotation)

        ret = Transformation.neutral()
        frame = self._known_frames[frame_name]
        while frame.parent is not None:
            ret = frame.transformation @ ret
            frame = frame.parent
        return ret

    def to_json_data(self):
        """Return a dictionary of frames."""
        frame2name = {frame: name for name, frame in self._known_frames.items()}
        frames = {name: {"parent": frame2name[frame.parent], "transformation": frame.transformation}
                  for name, frame in self._known_frames.items() if name != "world"}
        return frames
