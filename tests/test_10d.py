import numpy as np

import numpy as np
from timor import Transformation
from scipy.spatial.transform import Rotation
import unittest


class TestTransformation_10D_RotationMatrix(unittest.TestCase):
    """
    Test the 10D Transformation functions in Proxies.py
    in transformation.py
    """

    def test_rotation_equality(self):
        # Test 10 different homogenous matrices
        for i in range(1000):
            # Randomly generate a rotation matrix
            rotation_matrix = Rotation.random().as_matrix()

            # Combine the rotation and translation part into a homogenous transformation
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation_matrix
            transform_matrix[:3, 3] = np.random.rand(3)

            # Create two instances of the class in transformation.py
            transformation_instance = Transformation(transform_matrix)

            # Get 10D representations from randomly generated homogenous matrices
            vector_10d = transformation_instance.projection.transformation_to_10d
            vector_10d[np.abs(vector_10d) < 0.0000001] = 0
            # print("\n", vector_10d)

            # Transform from 10D representations to rotation matrix
            output_matrix = transformation_instance.rotation_10d_to_matrix(vector_10d)
            self.assertEqual(rotation_matrix.all(), output_matrix.all())

            """Test the rotation_10d_translation_vector function"""
            # Get 13D representations of a transformation matrix T from randomly generated homogenous matrices
            # 10D rotation representation + 3D translation
            vector_13d = transformation_instance.projection.rotation_10d_translation_vector
            self.assertEqual(np.concatenate((vector_10d, transform_matrix[:3, 3])).all(), vector_13d.all())


if __name__ == '__main__':
    unittest.main()
