import numpy as np
from timor import Transformation
from timor.utilities import transformation
from scipy.spatial.transform import Rotation
import unittest


class TestTransformation_6D_RotationMatrix(unittest.TestCase):

    """
    Test the matrix_to_rotation_6d, rotation_6d_to_matrix and rotation_6d_translation_vector function
    in transformation.py
    """
    def test_rotation_equality(self):
        # Test 100 different homogenous matrices
        for i in range(100):
            # Randomly generate a rotation matrix
            rotation_matrix = Rotation.random().as_matrix()

            # Combine the rotation and translation part into a homogenous transformation
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation_matrix
            transform_matrix[:3, 3] = np.random.rand(3)

            # Create two instances of the class in transformation.py
            transformation_instance = Transformation(transform_matrix)
            projection_instance = transformation.Projection(transformation_instance)

            # Get 6D representations from randomly generated homogenous matrices
            vector_6d = projection_instance.matrix_to_rotation_6d()

            # Transform from 6D representations to rotation matrix
            """Test the matrix_to_rotation_6d and rotation_6d_to_matrix function"""
            output_matrix = transformation_instance.rotation_6d_to_matrix(vector_6d)
            self.assertEqual(rotation_matrix.all(), output_matrix.all())

            """Test the rotation_6d_translation_vector function"""
            # # Get 9D representations of a transformation matrix T from randomly generated homogenous matrices
            # 6D rotation representation + 3D translation
            vector_9d = projection_instance.rotation_6d_translation_vector()

            self.assertEqual(np.concatenate((vector_6d, transform_matrix[:3, 3])).all(), vector_9d.all())


if __name__ == '__main__':
    unittest.main()
