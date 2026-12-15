"""超参数。默认值严格按论文 Sec. VII-A "Hyperparameter settings"；论文未给出的取值在注释中标注 [自定]。"""
import argparse, torch

METHODS = ['fedavg', 'fedprox', 'fededge', 'fedsage', 'p2fms', 'fltrust', 'raga', 'si', 'sichainfl']


def get_args(argv=None):
    p = argparse.ArgumentParser()
    a = p.add_argument
    # ---------------- 实验 ----------------
    a('--dataset', default='pems03', choices=['mnist', 'cifar10', 'cifar100', 'pems03', 'pems07', 'hsr'])
    a('--method', default='sichainfl', choices=METHODS)          # si = 消融: 仅 Shapley, 无区块链共识
    a('--attack', default='none', choices=['none', 'fr', 'pa'])  # FR 搭便车 / PA 标签翻转投毒
    a('--mal_frac', type=float, default=0.1)    # 恶意客户端比例 10%
    a('--rounds', type=int, default=100)        # 通信轮数 100
    a('--n_clients', type=int, default=100)     # 客户端数 100
    a('--frac', type=float, default=0.7)        # 每轮随机选 70% 客户端
    a('--local_epochs', type=int, default=5)    # "local iterations = 5"（按本地 epoch 解释）
    a('--batch', type=int, default=32)          # [自定]
    a('--lr', type=float, default=0.01)         # SGD 学习率 0.01
    a('--server_lr', type=float, default=1.0)   # Alg.3 中 θ←θ⊕ηΔ 的 η [自定]
    a('--dir_alpha', type=float, default=0.5)   # Dirichlet α=0.5
    a('--lognorm_sigma', type=float, default=0.5)  # 客户端样本量对数正态分布 σ [自定]
    a('--val_size', type=int, default=1000)     # 验证节点持有的验证集大小 (Fig.11 取 500/1000/3000/10000)
    a('--model', default='auto', choices=['auto', 'resnet18', 'cnn', 'stgcn'])
    # ---------------- 差分隐私 (Sec. VI-C) ----------------
    a('--dp', default='local', choices=['none', 'local'])  # local: 客户端裁剪+高斯噪声 (Eq.36)
    a('--clip', type=float, default=1.0)        # 裁剪阈值 C=1.0
    a('--noise_mult', type=float, default=8.0)  # μ=σ/C=8
    a('--dp_delta', type=float, default=1e-5)   # δ_DP=1e-5
    a('--target_eps', type=float, default=None)  # Fig.6: 给定 ε 反推 μ
    # ---------------- 多目标 Shapley (Sec. V-B/C) [均为自定] ----------------
    a('--lam', type=float, nargs=3, default=[0.6, 0.2, 0.2])  # (λAcc, λDiv, λQua)
    a('--alpha', type=float, default=0.5)       # Eq.7 AUPRC 与 MCC 的几何权重
    a('--fpr_budget', type=float, default=0.2)  # Eq.5 FPR 上限 ρ
    a('--eps_log', type=float, default=0.05)    # Eq.8 ε
    a('--gammas', type=float, nargs=4, default=[1., 1., 1., 2.])  # Eq.11-12 γ1..γ4
    a('--neg_ratio', type=float, default=3.0)   # 每个场景保留负样本数 = ρ·|P|
    a('--M', type=int, default=20)              # 困难正样本数
    a('--H', type=int, default=20)              # 关键负样本数
    a('--delta_q', type=float, default=0.2)     # τ_r^δ 取负样本 (1-δ) 分位数
    a('--lam_fp', type=float, default=1.0)      # Eq.19 λfp
    a('--topk', type=int, default=10)           # Top-K 高影响客户端单独计算
    a('--kappa', type=float, default=0.9)       # 合并相似度阈值 κ
    a('--n_perm', type=int, default=20)         # 置换采样次数 K
    a('--gamma', type=float, default=0.9)       # 时间衰减 Φ←γΦ+(1-γ)φ
    a('--coal_agg', default='mean', choices=['mean', 'sum'])  # Eq.18 联盟预测近似: 论文写 sum, mean 与 FedAvg 一致
    a('--shapley_est', default='pos', choices=['pos', 'perm'])  # pos=本文 Alg.2; perm=随机置换采样基线 (Fig.12)
    # ---------------- 区块链共识 (Sec. V-D) ----------------
    a('--n_validators', type=int, default=10)   # 验证节点 10
    a('--byz_frac', type=float, default=0.2)    # 拜占庭验证者比例 (<1/3, Assumption 3) [自定]
    a('--zeta', type=float, default=0.1)        # Eq.28 准入阈值 ζ [自定]
    a('--tau', type=float, default=2 / 3)       # 门限签名阈值 τ
    # ---------------- PeMS03 聚合层改进（默认全关=论文原式） ----------------
    a('--adaptive_clip', action='store_true')   # C_t = 当轮全部选中更新范数的中位数
    a('--adm', default='original', choices=['original', 'mad'])
    a('--k_adm', type=float, default=2.0)
    a('--vote', default='original', choices=['original', 'rel'])
    a('--k_vote', type=float, default=3.0)
    a('--w_mode', default='original', choices=['original', 'size', 'shrink'])
    a('--rho_max', type=float, default=1.0)
    a('--warmup', type=int, default=0)           # 0=关闭；改进版建议 3 轮
    a('--client_samples', type=int, default=0)   # 0=用完整本地数据；快速实验建议 256
    # ---------------- V2 文件兼容（默认全关，不改变 V1 行为） ----------------
    # 云端若残留 V2 的 fl.py/shapley.py，这些字段可避免 Namespace 缺失报错。
    a('--server_mom', type=float, default=0.0)
    a('--broadcast', default='admitted', choices=['admitted', 'all'])
    a('--stale_align', action='store_true')
    a('--ema_debias', action='store_true')
    a('--antithetic', action='store_true')
    a('--sel', default='random', choices=['random', 'shapley'])
    a('--sel_eps', type=float, default=0.5)
    a('--dir_consistency', action='store_true')
    a('--dir_power', type=float, default=1.0)
    # ---------------- 基线方法 [自定] ----------------
    a('--prox_mu', type=float, default=0.01)    # FedProx μ
    a('--n_edges', type=int, default=10)        # FedEdge 边缘服务器数
    a('--edge_iters', type=int, default=2)      # FedEdge 每轮边缘聚合次数
    a('--root_size', type=int, default=100)     # FLTrust 根数据集大小
    # ---------------- 其他 ----------------
    a('--seed', type=int, default=0)
    a('--eval_every', type=int, default=1)
    a('--data_dir', default='data')
    a('--hsr_csv', default='data/ChengduEast_daily.csv')
    a('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a('--amp', dest='amp', action='store_true')      # CUDA 混合精度（RTX 3080 Ti 默认开启）
    a('--no_amp', dest='amp', action='store_false')  # 数值调试时可关闭
    p.set_defaults(amp=True)
    a('--out', default='results')
    return p.parse_args(argv)
