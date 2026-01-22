import numpy as np
import scipy.io as sio  # For reading the matlab .mat format

# Function that loads the multivariate time series from different formats
def load_data(path_single_file):
    extension_file = path_single_file.split('.')[-1]
    if extension_file == 'mat':
        data = load_data_mat(path_single_file)
    elif extension_file == 'txt_kaneko':
        data = load_data_synthetic_kaneko(path_single_file)
    elif extension_file == 'txt':
        data = load_normaltxt(path_single_file)
    # print(np.shape(data))
    return(data)

# Load data in .mat format (rows are ROI, columns are the time instants)
def load_data_mat(path_single_file):
    file_to_open = path_single_file
    data = sio.loadmat(file_to_open)
    key_data = list(data.keys())[-1]
    data = data[key_data]
    return(data)

# Load the synthetic data generated from the Kaneko maps (coupled map lattices)
def load_data_synthetic_kaneko(path_single_file):
    file_to_open = path_single_file
    data = np.loadtxt(file_to_open)
    data_cleaned = []
    eps_list = []
    eps_list.append([0, data[0][-1]])
    counter = 0
    for i in data[1:]:
        # If the data are in the shape of t 0 0 0... 0 eps then save the value of eps
        if i[0] == 0 and i[1] == 0:
            N = counter
            counter = 0
            c = len(eps_list)
            eps_list.append([c * N, i[-1]])
        else:
            counter += 1
            data_cleaned.append(i)
    M = len(data[0]) - 1
    return(np.transpose(np.array(data_cleaned)[:, 1:]))

# Load synthetic data (format: columns represents independent time series )
def load_normaltxt(path_single_file):
    file_to_open = path_single_file
    data = np.loadtxt(file_to_open)
    return(np.transpose(data))

# Sliding windows (temporal modeling)
def sliding_windows(Z, fs, L_sec, S_sec):
    """
    Z: [n_regions, time]
    return: list of [n_regions, L]
    """
    L = int(L_sec * fs)
    S = int(S_sec * fs)

    T = Z.shape[1]
    starts = np.arange(0, T - L + 1, S)

    windows = [Z[:, s:s + L] for s in starts]
    return windows

