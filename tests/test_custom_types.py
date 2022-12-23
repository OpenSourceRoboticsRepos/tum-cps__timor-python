from dataclasses import dataclass
import datetime
import math
import random
import unittest

import numpy as np
import numpy.testing as np_test

from timor.utilities import logging
from timor.utilities.dtypes import EternalDict, SingleSet, Trajectory, TypedHeader
import timor.utilities.errors as err


class CustomTypeUnitTests(unittest.TestCase):
    """Tests dtypes in utilities."""
    def setUp(self) -> None:
        # Fix random seeds to have deterministic tests
        random.seed(123)
        np.random.seed(123)

    def test_EternalDict(self):
        d = EternalDict()
        d['first'] = 1
        with self.assertRaises(TypeError):
            d['first'] = 2
        d[2] = 2
        with self.assertRaises(TypeError):
            d[2.] = 2  # lol, python
        d_1 = EternalDict(name='bond', long_name='james bond')
        d_2 = EternalDict(name='bond', profession='agent')
        with self.assertRaises(TypeError):
            d_3 = d_1.update(d_2)
        with self.assertRaises(TypeError):
            del d[2]

    def test_SingleSet(self):
        robots = SingleSet()
        robots.add('Panda')
        robots.update(['R2D2', 'Marvin', 'ModRob'])

        names = SingleSet(['Dimitrij', 'Svetlana', 'Marvin'])
        places = SingleSet(['NYC', 'Garching Forschungszentrum', 'Tokyo'])

        original_robots = robots.copy()
        with self.assertRaises(err.UniqueValueError):
            robots.update(names)  # The name "Marvin" is contained in robots and names
        with self.assertRaises(err.UniqueValueError):
            robots.union(names)
        self.assertEqual(robots, original_robots)  # If update fails, it must fail completely

        self.assertIsNone(robots.update(places))  # This however must work
        self.assertEqual(robots, set(robots).union(places))
        self.assertEqual(set(robots), set(robots).union(places))

        self.assertIsInstance(original_robots.union(places), SingleSet)  # Check if union returns the right dtype

        # Finally, a test with random numbers:
        for _ in range(100):
            numbers = np.random.randint(0, 20, (20,))
            original_set = set(numbers)
            if len(numbers) == len(original_set):  # No duplicates
                self.assertIsNone(SingleSet(numbers))
            else:
                with self.assertRaises(err.UniqueValueError):
                    SingleSet(numbers)

    def test_StronglyTypedHeader(self):
        @dataclass
        class TestHeader(TypedHeader):
            name: str
            number: int = 2
            date: datetime.datetime = datetime.datetime(1970, 1, 1)

        header = TestHeader(name='test')
        with self.assertRaises(TypeError):
            header.name = 'new_name'
        with self.assertRaises(TypeError):
            header.__delattr__('name')

        header = TestHeader(name=666)
        self.assertIsInstance(header.name, str)
        self.assertEqual(header.name, '666')

        first_date = TestHeader(name='test', date='1970-01-01')
        second_date = TestHeader(name='test', date='1970/1/1')
        self.assertEqual(header.date, first_date.date)
        self.assertEqual(header.date, second_date.date)

    def test_Trajectory(self):
        t = np.linspace(0, 1, 1001)
        q = np.random.random((1001, 6))
        t_goal = .51
        goals = {'Epic': t_goal}

        traj = Trajectory(t, q, goals)

        self.assertEqual(traj.t.size, t.size)
        self.assertEqual(traj.q.size, traj.dq.size)
        self.assertEqual(traj.q.size, traj.ddq.size)

        traj = Trajectory(1 / 1000, q.tolist(), goals)  # Not best practice, but giving a list should be possible
        self.assertEqual(traj.t.size, t.size)
        np_test.assert_array_equal(traj.t, t)

        self.assertEqual(traj[0].t, t[0])
        np_test.assert_array_equal(q, traj[:].q)
        includes_goal = int(np.where(t == t_goal)[0])
        self.assertEqual(dict(), traj[:includes_goal].goals)
        self.assertIn('Epic', traj[includes_goal:].goals.keys())

        with self.assertRaises(AssertionError):
            traj = Trajectory(t * 0, q, goals)
        with self.assertRaises(TypeError):
            traj = Trajectory()
        with self.assertRaises(IndexError):
            traj = traj[len(t)]

        empty = Trajectory([], [], {})
        self.assertEqual(traj, traj + empty)

    def test_KunzTrajectory(self, num_tests=100):
        t = Trajectory.from_kunz_trajectory([np.asarray((1., 1.)), np.asarray((0., 0.))], 0.01,
                                            np.asarray((2., 2.)), np.asarray((2., 2.)))
        self.assertLessEqual(0., np.min(t.t))
        # Manually calc: Pure a/deceleration - 2*0.5 a_max t^2; here t = sqrt(2)
        self.assertLessEqual(np.max(t.t), math.sqrt(2) * 1.01)

        for _ in range(num_tests):
            rand_path = np.random.random((10, 8))  # 8 intermediate points, 8 DoF
            rand_allowed_distance = 10**np.random.randint(-4, -1)
            v_lim = 1 + np.random.random((8,))
            a_lim = 1 + np.random.random((8,))
            try:
                t = Trajectory.from_kunz_trajectory(rand_path, 1e-4, v_lim, a_lim, rand_allowed_distance)
            except ValueError:
                logging.info(f"Invalid combination: {rand_path}, {rand_allowed_distance}, {v_lim}, {a_lim}")

            # Add slight leeway such that equal is accepted
            np_test.assert_array_less(np.max(np.abs(t.dq), axis=0), v_lim * 1.001)
            np_test.assert_array_less(np.max(np.abs(t.ddq), axis=0), a_lim * 1.001)

            # Check that integration kind of consistent
            self.assertLessEqual(np.linalg.norm(np.trapz(t.ddq, t.t, axis=0) - t.dq[-1, :]) / t.t.shape[0], 1e-6)
            self.assertLessEqual(np.linalg.norm(np.trapz(t.dq, t.t, axis=0) - t.q[-1, :]) / t.t.shape[0], 1e-3)


if __name__ == '__main__':
    unittest.main()
