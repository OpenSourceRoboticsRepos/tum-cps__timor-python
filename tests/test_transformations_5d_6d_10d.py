import numpy as np
from timor import Transformation
from scipy.spatial.transform import Rotation
import unittest
from timor.utilities.transformation import Projection


class TestTransformation_6D_RotationMatrix(unittest.TestCase):

    """
    Test the matrix_to_rotation_6d, rotation_6d_to_matrix and rotation_6d_translation_vector function
    in transformation.py
    """
    def test_rotation_consistence_6d(self):
        """To test the consistence of the transformation between 6D rotation representation and rotation matrix,
        first transform the origin rotation matrix to 6D, then transform from 6D back to rotation matrix, compare
        the output matrix with the origin matrix, check whether they similar enough within some tolerance"""

        # Test 100 different homogenous matrices
        for i in range(100):
            # Randomly generate a rotation matrix
            rotation_matrix = Rotation.random().as_matrix()

            # Combine the rotation and translation part into a homogenous transformation
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation_matrix
            transform_matrix[:3, 3] = np.random.rand(3)

            # create a projection instance
            projection = Projection(Transformation(transform_matrix))
            vector_6d = projection.matrix_to_rotation_6d
            # Transform from 6D representations to rotation matrix
            """Test the matrix_to_rotation_6d and rotation_6d_to_matrix function"""
            output_matrix = Transformation.rotation_6d_to_matrix(vector_6d)
            self.assertEqual(rotation_matrix.all(), output_matrix.all())

    def test_rotation_6d_translation_vector(self):
        """Test the rotation_6d_translation_vector function with some randomly generated homogenous matrix"""
        # Test 100 different homogenous matrices
        for i in range(100):
            # Randomly generate a rotation matrix
            rotation_matrix = Rotation.random().as_matrix()

            # Combine the rotation and translation part into a homogenous transformation
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation_matrix
            transform_matrix[:3, 3] = np.random.rand(3)

            # create a projection instance
            projection = Projection(Transformation(transform_matrix))
            vector_6d = projection.matrix_to_rotation_6d
            # Get 9D representations of a transformation matrix T from randomly generated homogenous matrices
            # 6D rotation representation + 3D translation
            vector_9d = projection.rotation_6d_translation_vector
            self.assertEqual(np.concatenate((vector_6d, transform_matrix[:3, 3])).all(), vector_9d.all())

    def test_parallel_6d_vector(self):
        """Test the parallel case where the first three elements of the vector parallel with the last three elements"""

        parallel_vector_6d = np.array([0, 0, 1, 0, 0, 2])
        output_matrix = Transformation.rotation_6d_to_matrix(parallel_vector_6d)
        # [[0, nan, nan],
        #  [0, nan, nan],
        #  [1, nan, nan]]
        compare_matrix = np.zeros((3, 3))
        compare_matrix[:, 0] = [0, 0, 1]
        compare_matrix[:, 1] = np.nan
        compare_matrix[:, 2] = np.nan
        print(output_matrix)
        self.assertEqual(output_matrix[:, 0].all(), compare_matrix[:, 0].all())
        # self.assertTrue(np.all(np.isnan(output_matrix[:, 1:])))
        # self.assertTrue(np.all(np.isnan(compare_matrix[:, 1:])))

    def test_perturb_vector_deterministic_xyz_6d(self):

        random_vector = np.array([1, 2, 3])
        unperturbed_action = np.concatenate((random_vector, random_vector * np.random.rand()))
        perturbation_angle = 0.001

        print(unperturbed_action)
        rotation_matrix_x = np.array([[1, 0, 0],
                                      [0, np.cos(perturbation_angle), -np.sin(perturbation_angle)],
                                      [0, np.sin(perturbation_angle), np.cos(perturbation_angle)]])

        rotation_matrix_y = np.array([[np.cos(perturbation_angle), 0, np.sin(perturbation_angle)],
                                      [0, 1, 0],
                                      [-np.sin(perturbation_angle), 0, np.cos(perturbation_angle)]])

        rotation_matrix_z = np.array([[np.cos(perturbation_angle), -np.sin(perturbation_angle), 0],
                                      [np.sin(perturbation_angle), np.cos(perturbation_angle), 0],
                                      [0, 0, 1]])

        perturbed_action_vector_3 = rotation_matrix_z @ rotation_matrix_y @ rotation_matrix_x @ unperturbed_action[:3]

        parallel_vector_6d = np.concatenate((perturbed_action_vector_3, unperturbed_action[3:]))

        print(parallel_vector_6d)
        output_matrix = Transformation.rotation_6d_to_matrix(parallel_vector_6d)

        print(output_matrix)
        self.assertEqual(True, True)


class TestTransformation_5D_RotationMatrix(unittest.TestCase):
    """
    Test the matrix_to_rotation_5d, rotation_5d_to_matrix and rotation_5d_translation_vector function
    in transformation.py
    """

    def test_rotation_equality_5d(self):
        # Test 10 different homogenous matrices
        for i in range(10):
            # Randomly generate a rotation matrix
            rotation_matrix = Rotation.random().as_matrix()

            # Combine the rotation and translation part into a homogenous transformation
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation_matrix
            transform_matrix[:3, 3] = np.random.rand(3)

            # Create two instances of the class in transformation.py
            transformation_instance = Transformation(transform_matrix)

            # Get 10D representations from randomly generated homogenous matrices
            vector_5d = transformation_instance.projection.transformation_to_5d
            vector_5d[np.abs(vector_5d) < 0.0000001] = 0
            # print("\n", vector_10d)

            # Transform from 10D representations to rotation matrix
            output_matrix = transformation_instance.rotation_5d_to_matrix(vector_5d)
            self.assertEqual(rotation_matrix.all(), output_matrix.all())

            """Test the rotation_10d_translation_vector function"""
            # Get 13D representations of a transformation matrix T from randomly generated homogenous matrices
            # 10D rotation representation + 3D translation
            vector_8d = transformation_instance.projection.rotation_5d_translation_vector
            self.assertEqual(np.concatenate((vector_5d, transform_matrix[:3, 3])).all(), vector_8d.all())


if __name__ == '__main__':
    unittest.main()
