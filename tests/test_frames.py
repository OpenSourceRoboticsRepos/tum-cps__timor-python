import json
import unittest

from timor.task import Tolerance
from timor.task.Task import Task
from timor.utilities.file_locations import get_test_tasks
from timor.utilities.transformation import Transformation
from timor.utilities.frames import FrameTree


class TestFrames(unittest.TestCase):
    def setUp(self) -> None:
        self.data = {
            "1": {"transformation": Transformation.random(), "parent": "world"},
            "2": {"transformation": Transformation.random(), "parent": "1"},
            "3": {"transformation": Transformation.random(), "parent": "2"},
            "2a": {"transformation": Transformation.random(), "parent": "1"},
            "3a": {"transformation": Transformation.random(), "parent": "2a"}
        }

    def test_frame_tree_transformations(self):
        ft = FrameTree(self.data)
        # Check world
        self.assertEqual(ft["world"].transformation, Transformation.neutral())
        self.assertEqual(ft["world"].parent, None)
        # Check other frames
        for name, frame in self.data.items():
            self.assertTrue(name in ft)
            self.assertEqual(ft[name].transformation, frame["transformation"])
            self.assertEqual(ft[name].parent, ft[frame["parent"]])
            # Check world_to_frame consistent with parent
            self.assertEqual(ft.get_world_to_frame(name),
                             ft.get_world_to_frame(frame["parent"]) @ ft[name].transformation)
        self.assertEqual(ft["world"].transformation, Transformation.neutral())
        self.assertEqual(ft["world"].parent, None)

    def test_frame_circle(self):
        data = {
            "1": {"transformation": Transformation.random(), "parent": "2"},
            "2": {"transformation": Transformation.random(), "parent": "3"},
            "3": {"transformation": Transformation.random(), "parent": "1"}
        }
        with self.assertRaises(ValueError):
            _ = FrameTree(data)

    def test_special_frames(self):
        """Make sure nominal and nominal_parallel_to_world work as expected."""
        ft = FrameTree(self.data)
        with self.assertRaises(ValueError):
            _ = ft.get_world_to_frame("nominal_parallel_to_world")
        self.assertEqual(ft.get_world_to_frame("nominal"), Transformation.neutral())
        for name in ft:
            self.assertEqual(ft.get_world_to_frame("nominal_parallel_to_world", name),
                             Transformation.from_rotation(ft.get_world_to_frame(name).rotation))
            self.assertEqual(ft.get_world_to_frame("nominal_parallel_to_world", ft.get_world_to_frame(name)),
                             Transformation.from_rotation(ft.get_world_to_frame(name).rotation))

        # Ensure that special frames are singletons
        ft2 = FrameTree(self.data)
        self.assertTrue(ft["world"] is ft2["world"])
        self.assertTrue(ft["nominal"] is ft2["nominal"])
        self.assertTrue(ft["nominal_parallel_to_world"] is ft2["nominal_parallel_to_world"])

    def test_frame_tree_reserved_keywords(self):
        with self.assertRaises(ValueError):
            FrameTree({
                "world": {  # Reserved keyword for the world frame; should have None parent
                    "transformation": Transformation.neutral(), "parent": "some_parent"
                },
                "another": {
                    "transformation": Transformation.from_translation((0, 0, 1)), "parent": "world"
                }
            })

        with self.assertRaises(ValueError):
            FrameTree({
                "world": {  # Reserved keyword for the world frame; should have neutral transformation
                    "transformation": Transformation.random(), "parent": None
                },
                "another": {
                    "transformation": Transformation.from_translation((0, 0, 1)), "parent": "world"
                }
            })

        with self.assertRaises(ValueError):
            FrameTree({
                "nominal": {},  # Reserved keyword for the nominal frame; cannot be a parent
                "another": {
                    "transformation": Transformation.from_translation((0, 0, 1)), "parent": "world"
                }
            })

        with self.assertRaises(ValueError):
            FrameTree({
                "nominal_parallel_to_world": {},  # Reserved keyword for the nominal frame; cannot be a parent
                "another": {
                    "transformation": Transformation.from_translation((0, 0, 1)), "parent": "world"
                }
            })

    def test_eq(self):
        ft1 = FrameTree(self.data)
        ft2 = FrameTree(self.data)
        self.assertEqual(ft1, ft2)

    def test_serialization(self):
        ft = FrameTree(self.data)
        ft2 = FrameTree.from_json_data(ft.to_json_data())
        self.assertEqual(ft, ft2)

    def test_frames_in_task(self):
        task_files = get_test_tasks()["task_files"]
        description = json.load(open(task_files[0]))
        description["frames"] = self.data
        task = Task.from_json_data(description, validate=False)  # TODO: needs patched CoBRA schema
        self.assertEqual(task.frames, FrameTree(self.data))
        task2 = Task.from_json_data(task.to_json_data(), validate=False)  # TODO: needs patched CoBRA schema
        self.assertEqual(task, task2)

        # TODO Test frame reference in graspPose for object
        # TODO Test frame reference in goalPose for reach, at, ... goals
        # TODO Test frame reference in pose for trajectory
        # TODO Test frame reference in pose for geometry

    def test_frames_with_tolerated_poses(self):
        frames = {
            "1": {
                "transformation": Transformation.from_translation((1, 2, 3)), "parent": "world"
            }
        }
        ft = FrameTree(frames)

        tolerance = Tolerance.CartesianXYZ((-.1, .2), (-.3, .4), (-.5, .6), frame=ft["1"])
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1.2, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((.9, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 1.7, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2.4, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 2.5))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 3.6))))
