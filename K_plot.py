import numpy as np
import matplotlib.pyplot as plt
import pickle
from matplotlib.lines import Line2D

if __name__ == "__main__":
    # 读取数据
    with open('./results/ablation/P001_SZ01_Gamma_K.pkl', 'rb') as f:
        data1 = pickle.load(f)
    with open('./results/ablation/P001_SZ02_Gamma_K.pkl', 'rb') as f:
        data2 = pickle.load(f)
    with open('./results/ablation/P001_SZ03_Gamma_K.pkl', 'rb') as f:
        data3 = pickle.load(f)

    with open('./results/ablation/P003_SZ01_Gamma_K.pkl', 'rb') as f:
        data4 = pickle.load(f)
    with open('./results/ablation/P003_SZ02_Gamma_K.pkl', 'rb') as f:
        data5 = pickle.load(f)
    with open('./results/ablation/P003_SZ03_Gamma_K.pkl', 'rb') as f:
        data6 = pickle.load(f)
    with open('./results/ablation/P003_SZ04_Gamma_K.pkl', 'rb') as f:
        data7 = pickle.load(f)

    with open('./results/ablation/P004_SZ01_Gamma_K.pkl', 'rb') as f:
        data8 = pickle.load(f)
    with open('./results/ablation/P004_SZ02_Gamma_K.pkl', 'rb') as f:
        data9 = pickle.load(f)
    with open('./results/ablation/P004_SZ03_Gamma_K.pkl', 'rb') as f:
        data10 = pickle.load(f)
    with open('./results/ablation/P004_SZ04_Gamma_K.pkl', 'rb') as f:
        data11 = pickle.load(f)

    with open('./results/ablation/P006_SZ14_Gamma_K.pkl', 'rb') as f:
        data12 = pickle.load(f)
    with open('./results/ablation/P006_SZ16_Gamma_K.pkl', 'rb') as f:
        data13 = pickle.load(f)
    with open('./results/ablation/P006_SZ17_Gamma_K.pkl', 'rb') as f:
        data14 = pickle.load(f)

    with open('./results/ablation/P010_SZ01_Gamma_K.pkl', 'rb') as f:
        data15 = pickle.load(f)
    with open('./results/ablation/P010_SZ02_Gamma_K.pkl', 'rb') as f:
        data16 = pickle.load(f)
    with open('./results/ablation/P010_SZ03_Gamma_K.pkl', 'rb') as f:
        data17 = pickle.load(f)

    all_results = [data1, data2, data3, data4, data5, data6, data7, data8, data9, data10, data11, data12, data13, data14, data15, data16, data17]

    ks = sorted(all_results[0].keys())  # [2,3,4,5,6,7]

    stability_mean_matrix = [
        [res[k][0]['stability_mean'] for res in all_results]
        for k in ks
    ]

    hub_consistency_matrix = [
        [res[k][0]['hub_consistency'] for res in all_results]
        for k in ks
    ]

    stability_mean_matrix = np.array(stability_mean_matrix)
    hub_consistency_matrix = np.array(hub_consistency_matrix)

    stab_mean = stability_mean_matrix.mean(axis=1)
    hub_mean = hub_consistency_matrix.mean(axis=1)

    stability_mean = np.column_stack((stability_mean_matrix[:, 0:2].mean(axis=1),stability_mean_matrix[:, 3:6].mean(axis=1),stability_mean_matrix[:, 7:10].mean(axis=1),
                                      stability_mean_matrix[:, 11:13].mean(axis=1),stability_mean_matrix[:, 14:16].mean(axis=1)))
    hub_consistency = np.column_stack((hub_consistency_matrix[:, 0:2].mean(axis=1), hub_consistency_matrix[:, 3:6].mean(axis=1),hub_consistency_matrix[:, 7:10].mean(axis=1),
                                       hub_consistency_matrix[:, 11:13].mean(axis=1), hub_consistency_matrix[:, 14:16].mean(axis=1)))

    # colors = ["#E7724F", "#A21A54", "#36659E", "#40B7AD", "#32183C"]
    # #############################################
    # plt.figure(figsize=(6, 4))
    #
    # legend_handles = []
    # for i in range(stability_mean.shape[1]):  # 5 个病人
    #     plt.plot(ks, stability_mean[:, i], marker='o', markersize=8, color = colors[i], linewidth=2, alpha=1, label=f'Patient {i + 1}')
    #     legend_handles.append(Line2D([0], [0], marker='o', linestyle='None', markerfacecolor=colors[i], markeredgecolor=colors[i], markersize=8))
    #
    # ax = plt.gca()
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    # ax.spines['left'].set_position(('outward', 10))
    # ax.spines['bottom'].set_position(('outward', 10))
    # ax.spines["bottom"].set_bounds(2, 7)
    #
    # plt.xticks([2, 3, 4, 5, 6, 7], fontfamily="Times New Roman", fontsize=18)
    # plt.yticks([0.6, 1.0, 1.4, 1.8], fontfamily="Times New Roman", fontsize=18)
    # plt.tick_params(axis='both', which='both', direction='out', top=False, right=False)
    # plt.xlim(1.8, 7.2)
    # plt.ylim(0.6, 1.8)
    #
    # leg = ax.legend(handles=legend_handles, labels=["P1", "P3", "P4", "P6", "P10"], frameon=False, prop={'family': 'Times New Roman', 'size': 16}, handletextpad=-0.25)
    # plt.tight_layout()
    # plt.savefig("./figures/stability_mean.png", dpi=300)
    # plt.show()
    #
    # ##############################################
    # plt.figure(figsize=(6, 4))
    #
    # legend_handles = []
    # for i in range(hub_consistency.shape[1]):  # 5 个病人
    #     plt.plot(ks, hub_consistency[:, i], marker='o', markersize=8, color=colors[i], linewidth=2, alpha=1,
    #              label=f'Patient {i + 1}')
    #     legend_handles.append(
    #         Line2D([0], [0], marker='o', linestyle='None', markerfacecolor=colors[i], markeredgecolor=colors[i],
    #                markersize=8))
    #
    # ax = plt.gca()
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    # ax.spines['left'].set_position(('outward', 10))
    # ax.spines['bottom'].set_position(('outward', 10))
    # ax.spines["bottom"].set_bounds(2, 7)
    #
    # plt.xticks([2, 3, 4, 5, 6, 7], fontfamily="Times New Roman", fontsize=18)
    # plt.yticks([0, 0.2, 0.4, 0.6, 0.8], fontfamily="Times New Roman", fontsize=18)
    # plt.tick_params(axis='both', which='both', direction='out', top=False, right=False)
    # plt.xlim(1.8, 7.2)
    # plt.ylim(0, 0.8)
    #
    # leg = ax.legend(handles=legend_handles, labels=["P1", "P3", "P4", "P6", "P10"], frameon=False,
    #                 prop={'family': 'Times New Roman', 'size': 16}, handletextpad=-0.25)
    # plt.tight_layout()
    # plt.savefig("./figures/hub_consistency.png", dpi=300)
    # plt.show()

    ##############################################
    # ---------- Step 1: normalize metrics ----------
    stab_norm = (stab_mean - stab_mean.min()) / (stab_mean.max() - stab_mean.min())
    hub_norm = (hub_mean - hub_mean.min()) / (hub_mean.max() - hub_mean.min())

    # RS 越小越好，HC 越大越好
    score = stab_norm + (1 - hub_norm)
    best_idx = np.argmin(score)
    best_k = ks[best_idx]

    for i, k in enumerate(ks):
        print(stab_mean[i])
    for i, k in enumerate(ks):
        print(hub_mean[i])

    print(score)
    print(best_idx)
    print(best_k)

    # plt.figure(figsize=(5, 5))
    # colors = ["#6EAADA","#DC6133","#3DB991","#D7191C","#F2B044","#B797B5"]
    # for i, k in enumerate(ks):
    #     if i == best_idx:
    #         plt.scatter(stab_mean[i], hub_mean[i], marker='*', s=500, color="#D7191C", edgecolor='black', linewidth=0.7, zorder=3)
    #     else:
    #         plt.scatter(stab_mean[i], hub_mean[i], s=120, color = colors[i], edgecolor='black', linewidth=0.7, zorder=2)
    #     plt.text(stab_mean[i] - 0.030, hub_mean[i] + 0.0015, f'K={k}', fontfamily="Times New Roman", fontsize=16)
    #
    # plt.xticks([0.8, 0.9, 1.0, 1.1, 1.2], fontfamily="Times New Roman", fontsize=18)
    # plt.yticks([0.22, 0.23, 0.24, 0.25, 0.26], fontfamily="Times New Roman", fontsize=18)
    # plt.tick_params(axis='both', which='both', direction='in', top=True, right=True)
    # plt.xlim(0.7, 1.3)
    # plt.ylim(0.21, 0.27)
    # plt.grid(True, linestyle='--', alpha=0.4)
    # plt.tight_layout()
    # # plt.savefig("./figures/Stability_Consistency.png", dpi=300)
    # plt.show()
