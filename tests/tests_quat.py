import numpy as np
from timor import Transformation
from scipy.spatial.transform import Rotation


"""Define Quaternion Transformation Test"""

# Generating 1000 random Rotation Matrix and apply transform
test_cases = []
for i in range(0, 1000):

    R_input = Rotation.random().as_matrix()
    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = R_input
    transform_matrix[:3, 3] = np.random.rand(3)
    transformation_instance = Transformation(transform_matrix)

    q = transformation_instance.projection.transformation_to_quaternion
    R_output = Transformation.quaternion_to_rotation_matrix(q)
    test_cases.append(np.allclose(R_input, R_output, rtol=1e-7, atol=1e-7))

print(len(test_cases), all(test_cases))

# Generating 1000 random Rotation Matrix and apply transform
test_cases = []
for i in range(0, 1000):

    q_input = Rotation.random().as_quat(canonical=True)
    R = Transformation.quaternion_to_rotation_matrix(q_input)
    transformation = Transformation(R)
    q_output = transformation.projection.transformation_to_quaternion
    test_cases.append(np.allclose(q_input, q_output, rtol=1e-7, atol=1e-7) or np.allclose(-1*q_input, q_output,
                                                                                          rtol=1e-7, atol=1e-7))
print(len(test_cases), all(test_cases))



def convert_A_to_Avec(A):
    """ Convert a NxN symmetric matrix to a M vector encoding unique values.

    Args:
    - A (numpy.ndarray): A NxN symmetric matrix.

    Returns:
    - A_vec (numpy.ndarray): A vector encoding the unique elements of A.
    """
    if A.ndim != 2:
        raise ValueError("Input must be a 2-dimensional matrix.")
    if A.shape[0] != A.shape[1]:
        raise ValueError("Input matrix must be square.")
    if not np.allclose(A, A.T, atol=1e-8):
        raise ValueError("Input matrix must be symmetric.")

    # Get the indices for the upper triangle of the matrix
    idx = np.triu_indices(A.shape[0])

    # Extract the elements from the upper triangle of the matrix
    A_vec = A[idx]

    return A_vec


def rotation_10d_to_matrix(d10: np.ndarray) -> np.ndarray:
    """Maps a 10d rotation vector to a rotation matrix.

        Args:
        - 10d (numpy.ndarray): A 10d rotation vector of size (10,).
        Returns:
        - R (numpy.ndarray): A 3x3 rotation matrix.
     """
    # 1. covert 10d vector to 4x4 sym. Matrix A
    A = np.zeros((4, 4))
    A[np.triu_indices(4)] = d10
    i_lower = np.tril_indices(4, -1)
    A[i_lower] = A.T[i_lower]
    return A


"""Define 10D to 4x4 A-Matrix Transformation test"""

# Create a symmetric 4x4 matrix for testing
b = np.random.randint(-2000, 2000, size=(4, 4))
in_A = (b + b.T) / 2
# Apply transformations
d = convert_A_to_Avec(in_A)
out_A = rotation_10d_to_matrix(d)

d10_test = np.allclose(in_A, out_A, rtol=1e-7, atol=1e-7)

# print("Passed quaternion test: " + str(quat_test) + "\nPassed A to 10D test: " + str(d10_test))
