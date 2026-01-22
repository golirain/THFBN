from THFBN import *
import pickle
import numpy as np

def build_static_pairwise_fcn(ts_all):
    """
    ts_all: N × T_all
    """
    N = ts_all.shape[0]
    W = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            W[i, j] = np.corrcoef(ts_all[i], ts_all[j])[0, 1]
            W[j, i] = W[i, j]
    return W

def build_static_highorder_fcn(N, simplices):
    """
    ts_all: N × T_all
    simplices: [(nodes, weight), ...]
    """
    H, weights = build_incidence_matrix(N, simplices)
    h = highorder_state(H, weights)  # N × 1
    W = np.outer(h, h)
    return W

def build_temporal_pairwise_fcn(windows):
    Ws = []
    for t in range(len(windows)-1):
        W_prev = build_static_pairwise_fcn(windows[t])
        W_next = build_static_pairwise_fcn(windows[t+1])

        W = 0.5*(W_prev + W_next)
        Ws.append(W)
    return Ws

def build_temporal_highorder_fcn(H_states, K=5, lam=1e-3):
    """
    H_states: list of h(t), each shape (N,)
    return: list of W(k), each shape (N, N)
    """
    Ws = []
    T = len(H_states)
    for k in range(T - K):
        H_win = H_states[k:k + K + 1]

        H_minus = np.stack(H_win[:-1], axis=1)  # N x K
        H_plus  = np.stack(H_win[1:], axis=1)   # N x K

        N = H_minus.shape[0]
        W = H_plus @ H_minus.T @ np.linalg.inv(
            H_minus @ H_minus.T + lam * np.eye(N)
        )
        Ws.append(W)
    return Ws

# Evaluation metrics
def adjacency_similarity(W1, W2):
    iu = np.triu_indices_from(W1, k=1)
    a = W1[iu]
    b = W2[iu]

    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0

    return np.corrcoef(a, b)[0, 1]

def compute_S_t(W_list):
    """
    W_list: list of adjacency matrices
    return: S(t), length = len(W_list)-1
    """
    S = []
    for t in range(len(W_list) - 1):
        S.append(adjacency_similarity(W_list[t], W_list[t+1]))
    return np.array(S)

def gini_coefficient(x):
    x = np.array(x)
    x = x[~np.isnan(x)]
    x = x[x >= 0]

    if len(x) == 0:
        return np.nan

    x = np.sort(x)
    n = len(x)
    index = np.arange(1, n + 1)

    return (2 * np.sum(index * x)) / (n * np.sum(x)) - (n + 1) / n

if __name__ == "__main__":
    filename = "./processed_data/ictal/P010_SZ03_Gamma.mat"
    data = load_data_mat(filename)

    save_path = "./results/baseline/P010_SZ03_Gamma_baseline.pkl"

    # parameter
    fs = 256       # sample rate
    win_L = 1       # windows length
    step = 0.25     # step length
    I = 20
    sparsity = 0.6
    K = 5
    N = data.shape[0] # the number of time nodes
    win_N = 60  # the number of time windows

    Pre, Episode, End = 148, 200, 351

    data_ = data[:, (Episode - Pre) * fs: (End - Pre) * fs]
    windows = sliding_windows(data_, fs, win_L, step)[:win_N]

    # containers
    W_static_pairwise_list = []
    W_static_highorder_list = []
    H_states = []
    simplices_all = []

    for t, X in enumerate(windows):
        # 1. static pairwise
        W_static_pairwise_list.append(build_static_pairwise_fcn(X))

        simplicial = simplicial_complex_mvts(X, I, sparsity)
        simplices = simplicial.create_simplicial_complex()
        simplices_all.append(simplices)

        H, w = build_incidence_matrix(N, simplices)
        h = highorder_state(H, w)
        H_states.append(h)

        # 2. static high-order
        W_static_highorder_list.append(build_static_highorder_fcn(N, simplices))

    # 3. temporal pairwise
    W_temporal_pairwise = build_temporal_pairwise_fcn(windows)

    # 4. temporal high-order
    W_temporal_highorder = build_temporal_highorder_fcn(H_states, K)

    # evaluation
    T = len(windows)
    T_eff = T - K

    S_SP = compute_S_t(W_static_pairwise_list[:T_eff])
    S_SH = compute_S_t(W_static_highorder_list[:T_eff])
    S_TP = compute_S_t(W_temporal_pairwise[:T_eff])
    S_TH = compute_S_t(W_temporal_highorder)

    gini_SP = gini_coefficient(S_SP)
    gini_SH = gini_coefficient(S_SH)
    gini_TP = gini_coefficient(S_TP)
    gini_TH = gini_coefficient(S_TH)

    results = {
        "S": {
            "SP": S_SP,
            "SH": S_SH,
            "TP": S_TP,
            "TH": S_TH,
        },
        "Gini": {
            "SP": gini_SP,
            "SH": gini_SH,
            "TP": gini_TP,
            "TH": gini_TH,
        }
    }

    print(results)

    with open(save_path, "wb") as f:
        pickle.dump(results, f)