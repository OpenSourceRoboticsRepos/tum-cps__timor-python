import unittest

import itertools
import numpy as np

from timor.Volume import Volume, BoxVolume, CylinderVolume, SphereVolume
from timor.utilities.transformation import Transformation


def is_convex_sampling(num_samples: int, intersection: int, vol: Volume) -> bool:
    """
    Check whether the volume is convex based on sampling approach.

    :param num_samples: The number of uniformly sampled points within the volume.
    :param intersection: The number of line segments between two points to check.
    :param vol: The volume to check.
    :return: True if the volume is convex, False otherwise.
    """
    flag = 0
    samples = []
    lambda_ = np.linspace(0, 1, intersection)
    for _ in range(num_samples):
        samples.append(vol.sample_uniform())
    s = len(samples)

    for (i, j) in itertools.product(range(s), range(s)):
        if i < j:
            for la in lambda_:
                if not vol.contains(samples[i] * la + samples[j] * (1 - la)):
                    return False
                else:
                    flag += 1
    if flag == s * (s - 1) / 2 * intersection:
        return True


def random_limit(min_val, max_val):
    """
    Generate a random limit tuple (lower_limit, upper_limit). Serves as a helper function for the randomness.

    :param min_val: Minimum possible value for the limits.
    :param max_val: Maximum possible value for the limits.
    :return: Tuple (lower_limit, upper_limit)
    """
    random_vals = np.random.rand(2) * (max_val - min_val) + min_val
    lower_limit, upper_limit = np.sort(random_vals)
    return lower_limit, upper_limit


class TestVolumeProperties(unittest.TestCase):
    """Test different volume properties"""

    def setUp(self) -> None:
        np.random.seed(2022)
        self.r_default = 2
        self.dz_default = 2

        # initial full volumes
        self.sphere = SphereVolume(limits=np.array(((0, self.r_default), (0, np.pi), (-np.pi, np.pi))))
        self.cylinder = CylinderVolume(limits=np.array(((0, self.r_default), (-np.pi, np.pi),
                                                        (-self.dz_default, self.dz_default))))
        self.box = BoxVolume(limits=np.array((((-self.dz_default, self.dz_default),) * 3)))

        # initial two half-spheres, where s_1 is the inverse of s_2 w.r.t \theta
        self.s_1 = SphereVolume(limits=np.array(((0, self.r_default), (0, np.pi / 2), (-np.pi, np.pi))),
                                offset=Transformation.neutral())
        self.s_2 = SphereVolume(limits=np.array(((0, self.r_default), (np.pi / 2, np.pi), (-np.pi, np.pi))),
                                offset=Transformation.from_rotation(np.array(((1, 0, 0),
                                                                              (0, -1, 0),
                                                                              (0, 0, -1)))))

        # initial a sphere, which radius is halved
        self.s_3 = SphereVolume(limits=np.array(((0, 0.5 * self.r_default), (0, np.pi), (-np.pi, np.pi))))

        # initial a quarter sphere
        self.s_4 = SphereVolume(limits=np.array(((0, self.r_default), (0, np.pi / 2), (0, np.pi))))

        # initial two half-cylinders, where c_1 is the inverse of c_2 w.r.t \phi
        self.c_1 = CylinderVolume(limits=np.array(((0, self.r_default), (-np.pi, 0),
                                                   (-self.dz_default, self.dz_default))))
        self.c_2 = CylinderVolume(limits=np.array(((0, self.r_default), (0, np.pi),
                                                   (-self.dz_default, self.dz_default))),
                                  offset=Transformation.from_rotation(np.array(((1, 0, 0),
                                                                                (0, -1, 0),
                                                                                (0, 0, -1)))))
        # initial partial cylinders, which should not be convex
        self.c_3_4 = CylinderVolume(limits=np.array(((0, self.r_default), (-np.pi, np.pi / 2),
                                                     (-self.dz_default, self.dz_default))))
        self.c_2_3 = CylinderVolume(limits=np.array(((0, self.r_default), (-np.pi, np.pi / 3),
                                                     (-self.dz_default, self.dz_default))))

    def test_actual_volume(self):
        """Test the formular of the actual volume"""
        self.assertAlmostEqual(4 / 3 * np.pi * self.r_default ** 3, self.sphere.vol, places=5)
        self.assertAlmostEqual(4 * np.pi * self.r_default ** 2, self.cylinder.vol, places=5)
        self.assertAlmostEqual((2 * self.dz_default) ** 3, self.box.vol)
        self.assertEqual(self.s_1.vol, self.s_2.vol)
        self.assertEqual(self.sphere.vol, 8 * self.s_3.vol)
        self.assertEqual(self.sphere.vol, 4 * self.s_4.vol)
        self.assertEqual(self.c_1.vol, self.c_2.vol)

    def test_contains(self):
        """Test whether a given point is contained in the volume"""
        zero = np.zeros(3)
        x_max = np.array((self.dz_default, 0, 0))
        y_max = np.array((0, self.dz_default, 0))
        z_max = np.array((0, 0, self.dz_default))
        xz_max = np.array((self.dz_default, 0, self.dz_default))
        xyz_max = np.array((self.dz_default, self.dz_default, self.dz_default))

        # test sphere
        self.assertTrue(self.sphere.contains(zero))  # test center of the sphere
        self.assertTrue(self.sphere.contains(x_max))  # test the border point in x-direction
        self.assertTrue(self.sphere.contains(y_max))  # test the border point in y-direction
        self.assertTrue(self.sphere.contains(z_max))  # test the border point in z-direction
        self.assertFalse(self.sphere.contains(xyz_max))  # test point outside the sphere

        # test cylinder
        self.assertTrue(self.cylinder.contains(zero))  # test center of the cylinder
        self.assertTrue(self.cylinder.contains(x_max))  # test border points
        self.assertTrue(self.cylinder.contains(xz_max))  # test border points
        self.assertFalse(self.cylinder.contains(xyz_max))  # test point outside the cylinder

        # test box
        self.assertTrue(self.box.contains(zero))  # test center of the box
        self.assertTrue(self.box.contains(x_max))  # test border points
        self.assertTrue(self.box.contains(x_max + y_max + z_max))  # test border points
        self.assertFalse(self.box.contains(1.01 * x_max))  # test points outside the box

        # test partial sphere
        for _ in range(50):
            point = np.random.random((3,)) * self.r_default
            self.assertEqual(self.s_1.contains(point), self.s_2.contains(point))
            self.assertEqual(self.c_1.contains(point), self.c_2.contains(point))

    def test_sample_uniform(self):
        """Test uniform sampler"""
        num_samples = 10000
        samples = {'sphere': [], 'cylinder': [], 'box': []}
        in_partial = 0
        for _ in range(num_samples):
            s, c, b = self.sphere.sample_uniform(), self.cylinder.sample_uniform(), self.box.sample_uniform()
            samples['sphere'].append(s)
            samples['cylinder'].append(c)
            samples['box'].append(b)
            self.assertTrue(self.sphere.contains(s))
            self.assertTrue(self.cylinder.contains(c))
            self.assertTrue(self.box.contains(b))

            if self.s_1.contains(s):
                self.assertTrue(self.s_2.contains(s))
                in_partial += 1

        # Some basic checks on uniformity
        self.assertAlmostEqual(float(np.mean(samples['sphere'])), 0, places=1)
        self.assertAlmostEqual(float(np.mean(samples['cylinder'])), 0, places=1)
        self.assertAlmostEqual(float(np.mean(samples['box'])), 0, places=1)
        self.assertAlmostEqual(self.s_1.vol / self.sphere.vol, in_partial / num_samples, places=1)

    def test_sample_volume_grid(self):
        """Test grid sampler"""
        grid_size = (25, 25, 25)
        # Volume samples correct number of grid points.
        for vol in self.sphere, self.cylinder, self.box:
            samples = vol.discretize(grid_size=grid_size)
            vol_hypercuboid = np.prod(vol.limit_rectangular_cuboid[:, 1] - vol.limit_rectangular_cuboid[:, 0])
            self.assertAlmostEqual(vol.vol / vol_hypercuboid, (~np.isnan(samples)).sum() / samples.size, places=2)

            for idx in np.ndindex(samples.shape[:3]):
                sample = samples[idx]
                if np.isnan(sample).any():
                    self.assertTrue(np.isnan(sample).all())
                    continue
                self.assertTrue(vol.contains(sample))

    def test_convexity(self):
        """Testing the convexity of the volume."""
        # Several manual checks for corner cases of the sampling-based method.
        self.assertEqual(is_convex_sampling(10, 10, self.sphere), True)
        self.assertEqual(is_convex_sampling(10, 10, self.cylinder), True)
        self.assertEqual(is_convex_sampling(10, 10, self.box), True)

        self.assertEqual(is_convex_sampling(10, 10, self.s_1), True)
        self.assertEqual(is_convex_sampling(10, 10, self.s_2), True)
        self.assertEqual(is_convex_sampling(10, 10, self.s_3), True)
        self.assertEqual(is_convex_sampling(10, 10, self.s_4), True)
        self.assertEqual(is_convex_sampling(10, 10, self.c_1), True)
        self.assertEqual(is_convex_sampling(10, 10, self.c_2), True)

        self.assertEqual(is_convex_sampling(10, 10, self.c_3_4), False)
        self.assertEqual(is_convex_sampling(10, 10, self.c_2_3), False)

        # Randomized checks
        def random_sphere() -> SphereVolume:
            """Generate a random sphere volume."""
            lim_r = random_limit(0, self.r_default)
            lim_theta = random_limit(0, np.pi)
            lim_phi = random_limit(-np.pi, np.pi)
            return SphereVolume(limits=np.array((lim_r, lim_theta, lim_phi)))

        def random_cylinder() -> CylinderVolume:
            """Generate a random cylinder volume."""
            lim_r = random_limit(0, self.r_default)
            lim_phi = random_limit(-np.pi, np.pi)
            dz = np.random.uniform(0.1, self.dz_default)
            return CylinderVolume(limits=np.array((lim_r, lim_phi, (-dz, dz))))

        def random_box() -> BoxVolume:
            """Generate a random box volume."""
            x = np.random.uniform(0.1, self.dz_default)
            y = np.random.uniform(0.1, self.dz_default)
            z = np.random.uniform(0.1, self.dz_default)
            return BoxVolume(limits=np.array(((-x, x), (-y, y), (-z, z))))

        for _ in range(5):  # or however many random tests you want to run
            volume = np.random.choice((random_sphere(), random_cylinder(), random_box()))

            # Compare the result of your is_convex_sampling with the volume's internal check
            self.assertEqual(is_convex_sampling(200, 20, volume), volume.is_convex())


if __name__ == '__main__':
    unittest.main()
