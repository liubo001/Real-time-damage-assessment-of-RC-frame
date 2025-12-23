import numpy as np
import h5py


with h5py.File('RealtimeData.h5', 'r') as f:
    data = f['/Data'][:].T

# PGAs = data[:, 10]

# DI = data[:, 9]
gms = data[:, 3]
str_nums = data[:, 4]

# ====== Unique IDs & index mapping ======
unique_gms, gms_map = np.unique(gms, return_inverse=True)
unique_str, str_map = np.unique(str_nums, return_inverse=True)

np.random.seed(5)

# ====== Split GMS ======
n_gms = len(unique_gms)
idx_gms = np.random.permutation(n_gms)

train_gms = idx_gms[:int(0.8 * n_gms)]
val_gms   = idx_gms[int(0.8 * n_gms):int(0.9 * n_gms)]
test_gms  = idx_gms[int(0.9 * n_gms):]

# ====== Split Structures ======
n_str = len(unique_str)
idx_str = np.random.permutation(n_str)

train_str = idx_str[:int(0.8 * n_str)]
val_str   = idx_str[int(0.8 * n_str):int(0.9 * n_str)]
test_str  = idx_str[int(0.9 * n_str):]

# ====== Nine subsets (Fig. 11) ======
subset1 = np.isin(gms_map, train_gms) & np.isin(str_map, train_str)  # 1 64%
subset2 = np.isin(gms_map, val_gms)   & np.isin(str_map, train_str)  # 2 8%
subset3 = np.isin(gms_map, train_gms) & np.isin(str_map, val_str)    # 3 8%
subset4 = np.isin(gms_map, val_gms)   & np.isin(str_map, val_str)    # 4 1%

subset5 = np.isin(gms_map, test_gms)  & np.isin(str_map, train_str)  # 5 1%
subset6 = np.isin(gms_map, train_gms) & np.isin(str_map, test_str)   # 6 1%
subset7 = np.isin(gms_map, val_gms)   & np.isin(str_map, test_str)   # 7 1%
subset8 = np.isin(gms_map, test_gms)  & np.isin(str_map, val_str)    # 8 1%
subset9 = np.isin(gms_map, test_gms)  & np.isin(str_map, test_str)   # 9 1%

# ====== Merge to 3 datasets ======
train_data = data[subset1, :]
val_data   = data[subset2 | subset3 | subset4, :]
test_data  = data[subset5 | subset6 | subset7 | subset8 | subset9, :]

# ====== Print sizes ======
print(f"Train: {train_data.shape[0]}")
print(f"Val:   {val_data.shape[0]}")
print(f"Test:  {test_data.shape[0]}")

# ====== Save ======
with h5py.File('RealtimeData_train.h5', 'w') as f:
    f.create_dataset('/Data', data=train_data)

with h5py.File('RealtimeData_val.h5', 'w') as f:
    f.create_dataset('/Data', data=val_data)

with h5py.File('RealtimeData_test.h5', 'w') as f:
    f.create_dataset('/Data', data=test_data)
