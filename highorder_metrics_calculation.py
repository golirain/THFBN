import pandas as pd
from THFBN import *
import pickle
import os
import re
from scipy.io import loadmat

def compute_highorder_metrics(W_th, eps=1e-8):

    # driving
    D = np.sum(np.maximum(W_th, 0), axis=2)
    # Inhibitory
    I = np.sum(np.abs(np.minimum(W_th, 0)), axis=2)
    # balance
    B = (D - I) / (D + I + eps)
    return D, I, B

def analyze_one_period(windows, I=20, sparsity=0.6, K=5):

    H_states = []
    for X in windows:
        simplicial = simplicial_complex_mvts(X, I, sparsity)
        simplices = simplicial.create_simplicial_complex()
        H, w = build_incidence_matrix(X.shape[0], simplices)
        h = highorder_state(H, w)
        H_states.append(h)

    W = build_temporal_highorder_fcn(H_states, K)
    D, I_idx, B = compute_highorder_metrics(W)

    return {
        "W": W,
        "D": D,
        "I": I_idx,
        "B": B
    }

def analyze_one_seizure(data, fs, Pre, Episode, End, win_L, step, win_N, I, sparsity, K):

    data_pre = data[:, (Pre - Pre) * fs: (Episode - Pre) * fs]
    data_ictal = data[:, (Episode - Pre) * fs: (End - Pre) * fs]
    data_post = data[:, (End - Pre) * fs: data.shape[1]]

    windows_pre = sliding_windows(data_pre, fs, win_L, step)
    n_use = min(win_N, len(windows_pre))
    windows_pre = windows_pre[:n_use]

    windows_ictal = sliding_windows(data_ictal, fs, win_L, step)
    n_use = min(win_N, len(windows_ictal))
    windows_ictal = windows_ictal[:n_use]

    windows_post = sliding_windows(data_post, fs, win_L, step)
    n_use = min(win_N, len(windows_post))
    windows_post = windows_post[:n_use]

    results = {}

    results["pre"] = analyze_one_period(windows_pre, I, sparsity, K)
    results["ictal"] = analyze_one_period(windows_ictal, I, sparsity, K)
    results["post"] = analyze_one_period(windows_post, I, sparsity, K)

    return results

if __name__ == "__main__":
    data_dir = "./processed_data/ictal"
    save_dir = "./results/metrics"

    os.makedirs(save_dir, exist_ok=True)
    pattern = re.compile(r"P(?P<pid>\d+)_SZ(?P<sz>\d+)_Gamma\.mat")

    excel_path = "./processed_data/ictal/Patient_Information_Table.xlsx"
    df_ictal = pd.read_excel(excel_path, sheet_name="ictal")
    df_ictal["Pxxx"] = df_ictal["Pxxx"].ffill()
    df_ictal["patient"] = df_ictal["Pxxx"].str.extract(r"P(\d+)").astype(int)
    df_ictal["seizure"] = df_ictal["SZxx"].str.extract(r"SZ(\d+)").astype(int)
    df_ictal = df_ictal[["patient", "seizure", "Pre", "Episode", "End", "fs"]]
    time_dict = {(row.patient, row.seizure): {"Pre": int(row.Pre), "Episode": int(row.Episode), "End": int(row.End), "fs": int(row.fs)} for _, row in df_ictal.iterrows()}

    for fname in os.listdir(data_dir):
        match = pattern.match(fname)
        if not match:
            continue
        pid = int(match.group("pid"))
        sz = int(match.group("sz"))
        print(f"Processing Patient {pid}, Seizure {sz}")

        key = (pid, sz)
        if key not in time_dict:
            print(f"[WARNING] No time info for P{pid:03d} SZ{sz:02d}")
            continue

        # load data
        fpath = os.path.join(data_dir, fname)
        mat = loadmat(fpath)
        data = mat["data"]

        # parameter
        fs = time_dict[key]["fs"]  # sample rate
        Pre, Episode, End = time_dict[key]["Pre"], time_dict[key]["Episode"], time_dict[key]["End"]

        win_L = 1  # windows length
        step = 0.25  # step length
        I = 20
        sparsity = 0.6
        K = 5
        win_N = 60  # the number of time windows

        results = analyze_one_seizure(data, fs, Pre, Episode, End, win_L, step, win_N, I, sparsity, K)
        print(results)

        # save results
        save_name = f"P{pid:03d}_SZ{sz:02d}_Gamma_result.pkl"
        save_path = os.path.join(save_dir, save_name)

        with open(save_path, "wb") as f:
            pickle.dump(results, f)