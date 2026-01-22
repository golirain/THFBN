from construct_simplicial_complexes import *
from utils import *

if __name__ == "__main__":
    filename = "./processed_data/ictal/P010_SZ03_Gamma.mat"
    data = load_data_mat(filename)

    save_path = "./results/ablation/P010_SZ03_Gamma_RHO.npz"

    # parameter
    fs = 256       # sample rate
    win_L = 1
    step = 0.25

    Pre = 148
    Episode = 200
    End = 351

    I_list = [12, 16, 20, 24, 28]
    sparsity_list = [0.5, 0.6, 0.7, 0.8, 0.9]

    data_ = data[:, (Episode - Pre) * fs : (End - Pre) * fs]
    windows = sliding_windows(data_, fs, win_L, step)

    win_N = 30
    tim = 5
    n_param = len(I_list) * len(sparsity_list)
    RHO_all = np.zeros((win_N, n_param))
    col_idx = 0  # 控制列顺序

    for sparsity in sparsity_list:  # 外层：sparsity
        for I in I_list:

            n = 0
            RHO_list = []
            for t, X in enumerate(windows):
                if n == win_N:
                    break
                if t % tim == 0:
                    n = n + 1
                    simplicial = simplicial_complex_mvts(X, I, sparsity)
                    list_simplices = simplicial.create_simplicial_complex()

                    edge_num = 0
                    triangle_num = 0
                    for index, simplices in enumerate(list_simplices):
                        if len(simplices) == 2:
                            edge_num = edge_num + 1
                        if len(simplices) == 3:
                            triangle_num = triangle_num + 1

                    if edge_num > 0:
                        RHO = triangle_num / edge_num
                    else:
                        RHO = np.nan
                    RHO_list.append(RHO)

            RHO_all[:, col_idx] = np.array(RHO_list)
            col_idx += 1

    print(RHO_all)

    np.savez(save_path,RHO_all)