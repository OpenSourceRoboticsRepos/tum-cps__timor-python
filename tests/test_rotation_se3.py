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
    def test_rotation_consistence(self):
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


if __name__ == '__main__':
    unittest.main()
