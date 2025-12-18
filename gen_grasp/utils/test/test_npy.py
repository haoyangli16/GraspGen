# /home/sulab/project/gen_grasp/third_party/contact_graspnet/test_data/0.npy
# /home/sulab/project/gen_grasp/gen_grasp/experiments/contact_grasp/test.npy
import numpy as np
import matplotlib.pyplot as plt

# Load the .npy file
file_path = '/home/sulab/project/gen_grasp/third_party/contact_graspnet/test_data/0.npy'  # Replace with your file path
data = np.load(file_path, allow_pickle=True).item()

print(type(data))

# Print basic information
print("Array Contents:\n", data)

print(20*'*')
print('seg_shape:', data['seg'].shape)