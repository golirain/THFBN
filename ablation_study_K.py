from THFBN import *
import pickle

def relative_stability(W_list):
    diffs = []
    for i in range(len(W_list)-1):
        num = np.linalg.norm(W_list[i+1] - W_list[i], 'fro')
        den = np.linalg.norm(W_list[i], 'fro') + 1e-8
        diffs.append(num / den)
    return np.mean(diffs), np.std(diffs)

def node_strength(W):
    return np.sum(np.abs(W), axis=1)

def hub_consistency(Ws):
    strengths = np.array([node_strength(W) for W in Ws])  # T x N
    corr_mat = np.corrcoef(strengths.T)
    return np.nanmean(corr_mat)

if __name__ == "__main__":
    filename = "./processed_data/ictal/P001_SZ03_Gamma.mat"
    data = load_data_mat(filename)

    save_path = "./results/ablation/P001_SZ03_Gamma_K.pkl"

    # parameter
    fs = 1024  # sample rate
    win_L = 1  # windows length
    step = 0.25  # step length
    I = 20
    sparsity = 0.6
    K_list = [2, 3, 4, 5, 6, 7]

    Pre = 2634
    Episode = 2668
    End = 2780

    N = data.shape[0]
    win_N = 60  # 窗口数量

    data_ = data[:, (Episode - Pre) * fs: (End - Pre) * fs]
    windows = sliding_windows(data_, fs, win_L, step)

    n = 0
    H_states = []
    for t, X in enumerate(windows):
        if n == win_N:
            break
        else:
            n = n + 1
            simplicial = simplicial_complex_mvts(X, I, sparsity)
            list_simplices = simplicial.create_simplicial_complex()

            H, w = build_incidence_matrix(N, list_simplices)
            h = highorder_state(H, w)
            H_states.append(h)

    results = {K: [] for K in K_list}
    for K in K_list:
        W = build_temporal_highorder_fcn(H_states, K)

        stab_mean, stab_std = relative_stability(W)
        hub_corr = hub_consistency(W)

        results[K].append({
            'stability_mean': stab_mean,
            'stability_std': stab_std,
            'hub_consistency': hub_corr
        })

    print(results)

    with open(save_path, 'wb') as f:
        pickle.dump(results, f)