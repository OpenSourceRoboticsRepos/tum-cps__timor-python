import json
import unittest

import numpy as np

from timor.task import Tolerance
from timor.task.Task import Task
from timor.utilities import spatial
from timor.utilities.file_locations import get_test_tasks
from timor.utilities.tolerated_pose import ToleratedPose
from timor.utilities.transformation import Transformation
from timor.utilities.frames import Frame, FrameTree


class TestFrames(unittest.TestCase):
    def setUp(self) -> None:
        self.data = {
            "1": {"transformation": Transformation.random().homogeneous.tolist(), "parent": "world"},
            "2": {"transformation": Transformation.random().homogeneous.tolist(), "parent": "1"},
            "3": {"transformation": Transformation.random().homogeneous.tolist(), "parent": "2"},
            "2a": {"transformation": Transformation.random().homogeneous.tolist(), "parent": "1"},
            "3a": {"transformation": Transformation.random().homogeneous.tolist(), "parent": "2a"}
        }  # keep to list such that compatible with bare json data

    def test_frame_tree_transformations(self):
        ft = FrameTree(self.data)
        # Check world
        self.assertEqual(ft["world"].transformation, Transformation.neutral())
        self.assertEqual(ft["world"].parent, None)
        # Check other frames
        for name, frame in self.data.items():
            self.assertTrue(name in ft)
            self.assertEqual(ft[name].transformation, Transformation(frame["transformation"]))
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
        # Parallel to world should cancel absolute rotation of any frame
        for frame in ft:
            self.assertEqual(ft.get_world_to_frame("nominal_parallel_to_world", frame.from_world()),
                             Transformation.from_rotation(ft.get_world_to_frame(frame.name).inv.rotation))
            self.assertEqual(ft.get_world_to_frame("nominal_parallel_to_world", ft.get_world_to_frame(frame.name)),
                             Transformation.from_rotation(ft.get_world_to_frame(frame.name).inv.rotation))

        # Ensure that nominal_parallel_to_world is rotating to unit rotation
        for _ in range(10):
            rand_T = Transformation.random()
            self.assertEqual(rand_T @ ft.get_world_to_frame("nominal_parallel_to_world", rand_T),
                             Transformation.from_translation(rand_T.translation))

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

        # Check PTP_1 for handling of constraint and goal with frames
        PTP_1_task_file = [file for file in task_files if "PTP_1" in file.name][0]
        description = json.load(open(PTP_1_task_file))
        description["frames"] = self.data
        task = Task.from_json_data(description)
        self.assertEqual(task.frames, FrameTree(self.data))
        self.assertIsInstance(task.base_constraint.base_pose.nominal, Frame)
        for g in task.goals:
            self.assertIsInstance(g.goal_pose.nominal, Frame)
        task_data = task.to_json_data()
        for f in task_data["frames"].values():
            self.assertIsInstance(f["transformation"], list)
            self.assertIsInstance(f["parent"], str)
        task2 = Task.from_json_data(task_data)
        self.assertEqual(task, task2)

        # Check PTP_2 for handling of geometry with frames
        PTP_2_task_file = [file for file in task_files if "PTP_2.json" in file.name][0]
        description = Task.from_json_file(PTP_2_task_file).to_json_data()  # Generate valid local asset paths
        description["frames"] = self.data
        task = Task.from_json_data(description)
        task2 = Task.from_json_data(task.to_json_data())
        self.assertEqual(task, task2)

    def test_frames_with_tolerated_poses(self):
        ft = FrameTree(self.data)
        T1 = ToleratedPose(Frame("", Transformation.random(), Frame.world()))
        self.assertTrue(T1.valid(T1.nominal.from_world()))
        T2 = ToleratedPose(Frame("", Transformation.random(), ft["1"]))
        self.assertTrue(T2.valid(T2.nominal.from_world()))
        self.assertFalse(T2.valid(T1.nominal.from_world()))
        T3 = ToleratedPose.from_json_data({
            "nominal": {
                "transformation": [
                    [1, 0, 0, -0.5],
                    [0, 1, 0, -1.1],
                    [0, 0, 1, 0.5],
                    [0, 0, 0, 1]
                ],
                "parent": "world"
            }})
        self.assertTrue(T3.valid(T3.nominal.from_world()))
        with self.assertRaises(ValueError):
            _ = ToleratedPose.from_json_data({
                "nominal": {
                    "transformation": [
                        [1, 0, 0, -0.5],
                        [0, 1, 0, -1.1],
                        [0, 0, 1, 0.5],
                        [0, 0, 0, 1]
                    ],
                    "parent": "another-non-world-frame"
                }})

    def test_frames_with_tolerances(self):
        frames = {
            "1": {
                "transformation": Transformation.from_translation((1, 2, 3)), "parent": "world"
            },
            "2": {
                "transformation": spatial.rotX(np.pi / 2), "parent": "1"
            },
        }
        ft = FrameTree(frames)

        # Check simple translated frame
        tolerance = Tolerance.CartesianXYZ((-.1, .2), (-.3, .4), (-.5, .6), frame=ft["1"])
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1.2, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((.9, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 1.7, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2.4, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 2.5))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 3.6))))

        # Check translated + rotated frame "2"
        tolerance = Tolerance.CartesianXYZ((-.1, .2), (-.3, .4), (-.5, .6), frame=ft["2"])
        # Center same as "1"
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2.5, 3))))
        self.assertFalse(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2.51, 3))))
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 2.7))))
        self.assertFalse(tolerance.valid(Transformation.neutral(), Transformation.from_translation((1, 2, 2.69))))

        # Check world frame
        tolerance = Tolerance.CartesianXYZ((-.1, .2), (-.3, .4), (-.5, .6), frame=ft["world"])
        self.assertTrue(tolerance.valid(Transformation.neutral(), Transformation.from_translation((0, 0, 0))))
        self.assertFalse(tolerance.valid(Transformation.neutral(), Transformation.from_translation((-.11, 0, 0))))
        self.assertFalse(tolerance.valid(Transformation.neutral(), Transformation.from_translation((0, .41, 0))))
        self.assertFalse(tolerance.valid(Transformation.neutral(), Transformation.from_translation((0, 0, .61))))

        # Check nominal frame
        tolerance = Tolerance.CartesianXYZ((-.1, .2), (-.3, .4), (-.5, .6), frame=ft["nominal"])
        # RotX means y = z_world, z = -y_world
        self.assertTrue(tolerance.valid(spatial.rotX(np.pi / 2), Transformation.from_translation((0, 0, 0))))
        self.assertTrue(tolerance.valid(spatial.rotX(np.pi / 2), Transformation.from_translation((0, -.6, 0.))))
        self.assertFalse(tolerance.valid(spatial.rotX(np.pi / 2), Transformation.from_translation((0, .51, 0.))))
        self.assertTrue(tolerance.valid(spatial.rotX(np.pi / 2), Transformation.from_translation((0, 0, .4))))
        self.assertFalse(tolerance.valid(spatial.rotX(np.pi / 2), Transformation.from_translation((0, 0, -.31))))

        # Check frame parallel to world
        tolerance = Tolerance.CartesianXYZ((-.1, .2), (-.3, .4), (-.5, .6), frame=ft["nominal_parallel_to_world"])
        # This should ignore any rotation
        self.assertTrue(tolerance.valid(spatial.rotX(np.pi / 2), Transformation.from_translation((0, 0, 0))))
        self.assertTrue(tolerance.valid(spatial.rotY(np.pi / 2), Transformation.from_translation((0, 0, .6))))
        self.assertFalse(tolerance.valid(spatial.rotZ(np.pi / 2), Transformation.from_translation((0, 0, -.51))))
        self.assertTrue(tolerance.valid(spatial.rotX(np.pi / 2), Transformation.from_translation((0, .4, 0))))
        self.assertFalse(tolerance.valid(spatial.rotY(np.pi / 2), Transformation.from_translation((0, -.31, 0))))
        # But respect translation
        self.assertTrue(tolerance.valid(Transformation.from_translation((1, 2, 3)),
                                        Transformation.from_translation((1, 2, 3))))
        self.assertTrue(tolerance.valid(Transformation.from_translation((1, 2, 3)),
                                        Transformation.from_translation((1, 2, 3.6))))
        self.assertFalse(tolerance.valid(Transformation.from_translation((1, 2, 3)),
                                         Transformation.from_translation((1, 2, 3.61))))

    def test_visualization(self):
        task_files = get_test_tasks()["task_files"]
        PTP_1_task_file = [file for file in task_files if "PTP_1" in file.name][0]
        description = json.load(open(PTP_1_task_file))
        description["frames"] = self.data
        task = Task.from_json_data(description)
        task.visualize()
        print("Visualize task")
