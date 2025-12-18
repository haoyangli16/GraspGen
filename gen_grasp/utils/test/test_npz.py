import numpy as np

file = '/home/sulab/project/gen_grasp/third_party/pytorch_contactnet/data/acronym/mesh_contacts/1Shelves_2b9d60c74bc0d18ad8eae9bce48bbeed_0.00614208274225087.npz'
data = np.load(file, allow_pickle=True)
# print("Array Contents:\n", data)
# print the keys and values:
# print(data['scores'])
# print(data['scores'].item())
print("Keys:", data.files)
# print("Values:",[data[key] for key in data.files])
print(20*'*')
# print("arr_0:", data['arr_0'].shape)
# print("arr_2:", data['arr_2'].shape)