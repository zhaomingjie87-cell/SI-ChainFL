"""多目标 Shapley 贡献评估 (Sec. V-B) 与正样本驱动的快速近似 (Sec. V-C, Alg.2)。
所有联盟用成员矩阵 C∈{0,1}^{n_coal×n} 表示, ν(S) 在 GPU 上批量向量化计算。"""
import numpy as np, torch, torch.nn.functional as F


def ap_score(s, lab, mask):
    """AUPRC (平均精度)。s/lab/mask 形状 (..., L) → (...)"""
    order = s.masked_fill(~mask, -1e9).argsort(-1, descending=True)
    l = torch.gather((lab & mask).float(), -1, order)
    prec = l.cumsum(-1) / torch.arange(1, l.shape[-1] + 1, device=s.device)
    return (prec * l).sum(-1) / l.sum(-1).clamp_min(1)


def mcc_star(s, lab, mask, fpr_budget, n_thr=21):
    """Eq.5: 在阈值集合 T 上、满足 FPR ≤ ρ 的最大 MCC"""
    thr = torch.cat([torch.linspace(0, 1, n_thr, device=s.device), torch.tensor([1.01], device=s.device)])
    pred = (s[..., None] >= thr) & mask[..., None]
    pos, neg = (lab & mask)[..., None], (~lab & mask)[..., None]
    TP, FP = (pred & pos).sum(-2).float(), (pred & neg).sum(-2).float()
    P, N = pos.sum(-2).float(), neg.sum(-2).float()
    FN, TN = P - TP, N - FP
    den = ((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)).sqrt()
    mcc = torch.where(den > 0, (TP * TN - FP * FN) / den.clamp_min(1e-12), torch.zeros_like(den))
    return mcc.masked_fill(FP / N.clamp_min(1) > fpr_budget, -1.).max(-1).values


class Valuer:
    """ν(S) = λAcc·ν_Acc(S) + λDiv·ν_Div(S) + λQua·ν_Qua(S)   (Eq.14)"""

    def __init__(s, cfg, s0, ds, lab, mask, z, q):
        # s0 (R,L): 全局模型在评估样本上的正类概率; ds (n,R,L): 客户端 i 引起的变化 Δs_i (Eq.17)
        # lab/mask (R,L): 正样本/有效位; z (n,d): 摘要向量; q (n,): C_i·L_i
        s.cfg, s.s0, s.ds, s.lab, s.mask = cfg, s0, ds, lab, mask
        zn = F.normalize(z, dim=1)
        s.K = (1 + zn @ zn.T) / 2                                         # Eq.9 相似度矩阵
        s.logq = torch.log1p(-q.clamp(max=1 - 1e-6))
        npos = (lab & mask).sum(-1)
        s.pi = npos / mask.sum(-1).clamp_min(1)                           # π_r
        s.beta = (npos > 0).float() / (npos > 0).sum().clamp_min(1)       # β_r: 有正样本的场景均匀加权

    def acc_from_scores(s, sc, mask):
        """Eq.4-8: 归一化 AUPRC 与 FPR 约束 MCC 的几何组合, 再跨场景对数加权平均"""
        cfg, lab = s.cfg, s.lab.expand_as(sc)
        mask = mask.expand_as(sc)
        A = ((ap_score(sc, lab, mask) - s.pi) / (1 - s.pi).clamp_min(1e-6)).clamp(0, 1)
        M = (mcc_star(sc, lab, mask, cfg.fpr_budget) + 1) / 2
        v = A ** cfg.alpha * M ** (1 - cfg.alpha)
        return torch.exp((s.beta * torch.log(v + cfg.eps_log)).sum(-1))

    def acc(s, C, sub=None):
        """用 Eq.18 近似联盟模型的预测: s_S = clip(s0 + Σ/mean_{i∈S} Δs_i)"""
        agg = torch.einsum('cn,nrl->crl', C, s.ds)
        if s.cfg.coal_agg == 'mean':
            agg = agg / C.sum(1).clamp_min(1)[:, None, None]
        return s.acc_from_scores((s.s0 + agg).clamp(0, 1), s.mask if sub is None else s.mask & sub)

    def div_qua(s, C):
        k = C.sum(1)
        Kbar = (torch.einsum('cn,nm,cm->c', C, s.K, C) - k) / (k * (k - 1)).clamp_min(1)
        div = torch.where(k >= 2, 1 - Kbar, torch.zeros_like(k))          # Eq.10
        qua = 1 - torch.exp(C @ s.logq)                                   # Eq.13
        return div, qua

    def __call__(s, C, sc=None, chunk=128):
        out, lam = [], s.cfg.lam
        for j, Cb in enumerate(C.split(chunk)):
            acc = s.acc(Cb) if sc is None else s.acc_from_scores(sc[j * chunk: j * chunk + len(Cb)], s.mask)
            div, qua = s.div_qua(Cb)
            out.append(lam[0] * acc + lam[1] * div + lam[2] * qua)
        return torch.cat(out)


def make_permutations(n_players, n_perm, rng, antithetic=False):
    """生成置换；对偶置换使用原序/逆序对，奇数 K 的末项独立采样。"""
    if not antithetic:
        return np.stack([rng.permutation(n_players) for _ in range(n_perm)])
    out = []
    for _ in range(n_perm // 2):
        p = rng.permutation(n_players)
        out.extend([p, p[::-1].copy()])
    if n_perm % 2:
        out.append(rng.permutation(n_players))
    return np.stack(out)


def perm_shapley(value, G, n_perm, rng, antithetic=False, return_std=False):
    """Eq.23: K 次随机置换估计玩家 Shapley 值。G (P,n): 玩家(单客户端或合并组)→客户端 成员矩阵"""
    P, dev = G.shape[0], G.device
    perms = torch.as_tensor(make_permutations(P, n_perm, rng, antithetic), device=dev)
    pref = torch.cat([torch.zeros(n_perm, 1, P, device=dev), F.one_hot(perms, P).float().cumsum(1)], 1)
    v = value((pref @ G).reshape(-1, G.shape[1])).view(n_perm, P + 1)  # 所有前缀联盟的 ν
    marginal = v[:, 1:] - v[:, :-1]
    phi = torch.zeros(P, device=dev).scatter_add_(0, perms.flatten(), marginal.flatten()) / n_perm
    if not return_std:
        return phi
    by_player = torch.zeros_like(marginal).scatter_(1, perms, marginal)
    # 现有 K 个边际贡献样本对重复估计标准差的一阶近似。
    std = by_player.std(0, unbiased=n_perm > 1) / max(n_perm, 1) ** 0.5
    return phi, std


class ShapleyEstimator:
    """Alg.2 正样本驱动的近似 Shapley"""

    def __init__(s, cfg, d, rng):
        s.cfg, s.rng = cfg, rng
        # Step 1: 每个场景 r 保留全部正样本 P^(r) 与 |Ñ^(r)| = min(ρ|P|, |N|) 个负样本
        s.sets = []
        for r in range(d.val_pos.shape[1]):
            P = np.where(d.val_pos[:, r])[0]
            N = np.where(d.val_member[:, r] & ~d.val_pos[:, r])[0]
            s.sets.append((P, rng.choice(N, min(len(N), int(cfg.neg_ratio * max(len(P), 1))), replace=False)))
        s.union = np.unique(np.concatenate([np.r_[P, N] for P, N in s.sets]))

    def _pad(s, lists, n_pos):
        """把每个场景的样本索引补齐成 (R,L) 数组"""
        L = max(len(x) for x in lists)
        idx, lab, mask = (np.zeros((len(lists), L), t) for t in (int, bool, bool))
        for r, (x, npos) in enumerate(zip(lists, n_pos)):
            idx[r, :len(x)], lab[r, :npos], mask[r, :len(x)] = x, True, True
        return idx, lab, mask

    def hard_set(s, s0u):
        """Step 2: 困难正样本 (s0 最低 M 个) + 关键负样本 (s0 最高 H 个) 及阈值 τ_r^δ"""
        lists, npos, tau = [], [], []
        for r, (P, N) in enumerate(s.sets):
            sp, sn = s0u[np.searchsorted(s.union, P), r], s0u[np.searchsorted(s.union, N), r]
            hp, hn = P[np.argsort(sp)[:s.cfg.M]], N[np.argsort(-sn)[:s.cfg.H]]
            lists.append(np.r_[hp, hn]); npos.append(len(hp))
            tau.append(np.quantile(sn, 1 - s.cfg.delta_q) if len(sn) else 0.5)
        return (*s._pad(lists, npos), np.array(tau))

    def gather(s, S, rows, idx):
        """S (..., len(rows), R) → (..., R, L): 取第 r 个场景第 l 个样本的得分"""
        pos = torch.as_tensor(np.searchsorted(rows, idx), device=S.device)
        return S[..., pos, torch.arange(idx.shape[0], device=S.device)[:, None]]

    def __call__(s, theta, U, pred, z, q):
        """返回本轮客户端 Shapley 值 φ̂_i^(t) 以及 Valuer (供验证者投票)"""
        cfg, dev = s.cfg, U.device
        s0u = pred(theta, s.union)
        idx, lab, mask, tau = s.hard_set(s0u.cpu().numpy())
        rows = np.unique(idx[mask])                                        # 评估集规模 R(M+H)
        s0 = s.gather(s0u[np.searchsorted(s.union, rows)], rows, idx)
        ds = s.gather(torch.stack([pred(theta + u, rows) for u in U]), rows, idx) - s0  # Eq.17
        lab, mask = torch.as_tensor(lab, device=dev), torch.as_tensor(mask, device=dev)
        V = Valuer(cfg, s0, ds, lab, mask, z, q)
        # Eq.19: 单客户端对困难正样本的提升 − λfp × 对关键负样本的误报
        h = ((s0 + ds).clamp(0, 1) - torch.as_tensor(tau, device=dev, dtype=torch.float)[:, None]).clamp_min(0)
        pm, nm = (lab & mask).float(), (~lab & mask).float()
        imp = (h * pm).sum(-1) / pm.sum(-1).clamp_min(1) - cfg.lam_fp * (h * nm).sum(-1) / nm.sum(-1).clamp_min(1)
        eta = (V.beta * imp.clamp_min(0)).sum(-1)                          # Eq.24 η_i
        if cfg.dir_consistency:                                            # v2 改十二（未验证）
            ref = torch.quantile(U.float(), 0.5, dim=0)
            consistency = F.cosine_similarity(U.float(), ref[None], dim=1).clamp_min(0).pow(cfg.dir_power)
            eta = eta * consistency
        # Step 3: Top-K 客户端单独作为玩家; 其余按影响向量余弦相似度 ≥ κ 贪心合并 (Eq.20)
        order = eta.argsort(descending=True).tolist()
        vec = F.normalize((ds * mask).flatten(1), dim=1)
        groups, leaders, null = [[i] for i in order[:cfg.topk]], [], []
        for i in order[cfg.topk:]:
            if vec[i].abs().sum() == 0: null.append(i); continue           # 零更新 (如搭便车首轮)
            gi = next((g for g, l in leaders if vec[i] @ vec[l] >= cfg.kappa), None)
            if gi is None: leaders.append((len(groups), i)); groups.append([i])
            else: groups[gi].append(i)
        if null: groups.append(null)
        G = torch.zeros(len(groups), len(U), device=dev)
        for p, g in enumerate(groups): G[p, g] = 1
        phiG, phiG_std = perm_shapley(V, G, cfg.n_perm, s.rng, cfg.antithetic, return_std=True)  # Step 4
        # Step 5: 组内按 η 比例再分配 (Eq.24-25); 组内 η 全 0 时均分
        eg = (G @ eta)[:, None]
        alpha = torch.where(eg > 0, G * eta / eg.clamp_min(1e-12), G / G.sum(1, keepdim=True))
        s.n_players = len(groups)
        s.last_phi_std = float((alpha * phiG_std[:, None]).sum(0).mean())
        return (alpha * phiG[:, None]).sum(0), V

    def perm_baseline(s, theta, U, pred, z, q):
        """Fig.12 基线: 对全部 n_t 个客户端随机置换采样, 每个前缀联盟真实聚合模型并在完整验证集上评估"""
        cfg, dev, n = s.cfg, U.device, len(U)
        s.last_phi_std = 0.0
        idx, lab, mask = s._pad([np.r_[P, N] for P, N in s.sets], [len(P) for P, _ in s.sets])
        lab, mask = torch.as_tensor(lab, device=dev), torch.as_tensor(mask, device=dev)
        V = Valuer(cfg, None, None, lab, mask, z, q)
        base = s.gather(pred(theta, s.union), s.union, idx)
        phi = torch.zeros(n, device=dev)
        for _ in range(cfg.n_perm):
            perm = s.rng.permutation(n)
            cum, sc = torch.zeros_like(theta), [base]
            for j, i in enumerate(perm):                                   # O(K·n_t·C_v) 次前向
                cum += U[i]
                sc.append(s.gather(pred(theta + cum / (j + 1), s.union), s.union, idx))
            C = torch.cat([torch.zeros(1, n, device=dev), F.one_hot(torch.as_tensor(perm, device=dev), n).float().cumsum(0)])
            v = V(C, torch.stack(sc))
            phi[torch.as_tensor(perm, device=dev)] += v[1:] - v[:-1]
        return phi / cfg.n_perm
