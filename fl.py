"""联邦训练主流程: 7 个基线 + SI (消融) + SI-ChainFL (Alg.1)。
用法: python fl.py --dataset pems03 --device cuda:0 --method sichainfl --attack pa --mal_frac 0.5"""
from contextlib import nullcontext
import json, time, numpy as np, torch, torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p
from config import get_args
from data import load_data
from models import build_model
from shapley import ShapleyEstimator
from chain import Committee


def clip(U, C):
    """ℓ2 裁剪 (Assumption 1)"""
    return U * (C / U.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1)


def rdp_eps(mu, T, delta):
    """高斯机制 T 次组合的 RDP → (ε,δ) 转换 (Theorem 1-2 的数值实现)"""
    a = np.linspace(1.01, 256, 20000)
    return float(np.min(T * a / (2 * mu ** 2) + np.log(1 / delta) / (a - 1)))


def noise_for_eps(eps, T, delta):
    """二分求满足目标 ε 的噪声倍数 μ (Fig.6)"""
    lo, hi = 1e-2, 1e4
    for _ in range(100):
        mid = (lo * hi) ** .5
        lo, hi = (mid, hi) if rdp_eps(mid, T, delta) > eps else (lo, mid)
    return hi


def geomed(U, w, iters=10):
    """RAGA: Weiszfeld 迭代近似几何中位数"""
    z = (w[:, None] * U).sum(0) / w.sum()
    for _ in range(iters):
        b = w / (U - z).norm(dim=1).clamp_min(1e-6)
        z = (b[:, None] * U).sum(0) / b.sum()
    return z


class FL:
    def __init__(s, cfg):
        s.cfg, s.dev = cfg, torch.device(cfg.device)
        cfg.device = str(s.dev)
        if s.dev.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('指定了 CUDA，但 PyTorch 未检测到 GPU。请安装 CUDA 版 PyTorch 并检查 NVIDIA 驱动。')
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision('high')
        s.use_amp = bool(cfg.amp and s.dev.type == 'cuda')
        try:
            s.scaler = torch.amp.GradScaler('cuda', enabled=s.use_amp)
        except (AttributeError, TypeError):                            # 兼容较旧 PyTorch
            s.scaler = torch.cuda.amp.GradScaler(enabled=s.use_amp)
        s.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        s.d = load_data(cfg, s.rng)
        s.model = build_model(cfg, s.d).to(s.dev)
        s.theta = p2v(s.model.parameters()).detach()
        n = cfg.n_clients
        s.n_i = np.array([len(c) for c in s.d.clients], dtype=np.float32)
        s.mal = set(s.rng.choice(n, int(round(cfg.mal_frac * n)), replace=False).tolist()) if cfg.attack != 'none' else set()
        s.base = [s.theta] * n                      # 各客户端最近收到的全局模型 (SI-ChainFL 只向 A(t) 广播)
        s.last_global = torch.zeros_like(s.theta)   # 上一轮全局更新 (FR 攻击者复制)
        s.Phi = torch.zeros(n, device=s.dev)        # 时间衰减累计 Shapley 分数 Φ̂_i
        s.trend = torch.zeros_like(s.theta)         # P2FMS 全局趋势
        s.edges = s.rng.integers(0, cfg.n_edges, n)  # FedEdge 客户端→边缘服务器
        s.root = s.rng.choice(s.d.n['val'], min(cfg.root_size, s.d.n['val']), replace=False)  # FLTrust 根数据集
        if cfg.target_eps:
            cfg.noise_mult = noise_for_eps(cfg.target_eps, cfg.rounds, cfg.dp_delta)
        s.eps = rdp_eps(cfg.noise_mult, cfg.rounds, cfg.dp_delta)
        if cfg.method in ('si', 'sichainfl'):
            s.shap, s.chain = ShapleyEstimator(cfg, s.d, s.rng), Committee(cfg, s.rng)
            s.z = torch.as_tensor(s.d.summary, dtype=torch.float32, device=s.dev)
            s.vshard = s.rng.choice(s.d.n['val'], min(512, s.d.n['val']), replace=False)   # 验证者评估样本
            s.vmask = torch.as_tensor(s.rng.random((cfg.n_validators, len(s.vshard))) < 0.7, device=s.dev)
            s.fp_idx = torch.as_tensor(s.rng.choice(len(s.theta), min(1024, len(s.theta)), replace=False), device=s.dev)

    def autocast(s):
        return torch.autocast(device_type='cuda', dtype=torch.float16) if s.use_amp else nullcontext()

    # ------------------------------------------------------------------ 客户端
    def local_train(s, start, idx, split='train', flip=False, prox=False, alt=False, gen=False):
        cfg, m = s.cfg, s.model
        v2p(start.clone(), m.parameters()); m.train()   # clone: v2p 会让参数成为输入向量的视图
        opt = torch.optim.SGD(m.parameters(), lr=cfg.lr)
        for e in range(cfg.local_epochs):
            for b in np.array_split(s.rng.permutation(idx), max(1, len(idx) // cfg.batch)):
                inp, t = s.d.get(split, b)
                with s.autocast():
                    loss = s.d.loss(m(*inp, gen=True) if gen else m(*inp), s.d.flip(t) if flip else t)
                    if prox:   # FedProx 近端项 μ/2‖w − w_g‖²
                        loss = loss + cfg.prox_mu / 2 * (p2v(m.parameters()) - start).pow(2).sum()
                opt.zero_grad(set_to_none=True)
                s.scaler.scale(loss).backward()
                if alt:    # P2FMS 交替训练: 第 1 个 epoch 只训头部, 之后只训主干
                    for name, p in m.named_parameters():
                        if ('fc' in name) != (e == 0): p.grad = None
                s.scaler.step(opt)
                s.scaler.update()
        return p2v(m.parameters()).detach() - start

    def client_update(s, i, start):
        cfg, bad = s.cfg, i in s.mal
        if bad and cfg.attack == 'fr':
            return s.last_global.clone()             # 搭便车: 不训练, 复制之前轮次的更新
        idx = s.d.clients[i]
        return s.local_train(start, idx, flip=bad and cfg.attack == 'pa', prox=cfg.method == 'fedprox',
                             alt=cfg.method == 'p2fms', gen=cfg.method == 'fedsage' and s.d.kind == 'graph')

    @torch.no_grad()
    def quality(s, i):
        """Eq.11-12: C_i·L_i, 其中 ℓ_i 为本地标签与全局模型预测的均方差 (客户端本地计算后上报)"""
        v2p(s.base[i], s.model.parameters()); s.model.eval()
        idx = s.rng.choice(s.d.clients[i], min(512, len(s.d.clients[i])), replace=False)
        inp, t = s.d.get('train', idx)
        t = s.d.flip(t) if i in s.mal and s.cfg.attack == 'pa' else t
        ell = s.d.sq_err(s.model(*inp), t).mean().item()
        g = s.cfg.gammas
        return np.exp(-np.dot(g[:3], s.d.quality[i])) * np.exp(-g[3] * ell)

    # ------------------------------------------------------------------ 服务器 / 验证节点
    @torch.no_grad()
    def pred(s, theta, idx, split='val'):
        v2p(theta, s.model.parameters()); s.model.eval()
        return torch.cat([s.d.scores(s.model(*s.d.get(split, b)[0]))
                          for b in np.array_split(np.asarray(idx), max(1, len(idx) // 1024))])

    @torch.no_grad()
    def evaluate(s):
        v2p(s.theta, s.model.parameters()); s.model.eval()
        outs, ts = [], []
        for b in np.array_split(np.arange(s.d.n['test']), max(1, s.d.n['test'] // 2048)):
            inp, t = s.d.get('test', b)
            outs.append(s.model(*inp)); ts.append(t)
        return s.d.metrics(outs, ts)

    def round(s, t):
        cfg, m = s.cfg, s.cfg.method
        sel = np.sort(s.rng.choice(cfg.n_clients, max(1, int(round(cfg.frac * cfg.n_clients))), replace=False))
        info = {}
        if m == 'fededge':
            delta = s.fededge(sel)
        else:
            U = torch.stack([s.client_update(i, s.base[i]) for i in sel])
            w = torch.as_tensor(s.n_i[sel], device=s.dev)
            if m in ('fedavg', 'fedprox', 'fedsage'):
                delta = (w[:, None] * U).sum(0) / w.sum()
            elif m == 'p2fms':   # 按客户端更新与全局趋势的一致性调整权重
                if s.trend.any():
                    w = w * (1 + F.cosine_similarity(U, s.trend[None], dim=1)) / 2
                delta = (w[:, None] * U).sum(0) / w.sum().clamp_min(1e-12)
                s.trend = 0.9 * s.trend + 0.1 * delta
            elif m == 'fltrust':  # 信任分 ReLU(cos) + 模长对齐根数据集更新
                g0 = s.local_train(s.theta, s.root, split='val')
                ts = F.relu(F.cosine_similarity(U, g0[None], dim=1))
                Un = U * (g0.norm() / U.norm(dim=1, keepdim=True).clamp_min(1e-12))
                delta = (ts[:, None] * Un).sum(0) / ts.sum().clamp_min(1e-12)
            elif m == 'raga':
                delta = geomed(U, w)
            else:
                delta, info = s.si_round(t, sel, U)
        s.theta = s.theta + cfg.server_lr * delta
        s.last_global = cfg.server_lr * delta
        for i in (info['A'] if m == 'sichainfl' else range(cfg.n_clients)):
            s.base[i] = s.theta                      # 广播新全局模型
        return info

    def fededge(s, sel):
        """FedEdge: 客户端→边缘服务器聚合 edge_iters 次 → 云端按样本量聚合"""
        new, tot = torch.zeros_like(s.theta), 0.
        for e in np.unique(s.edges[sel]):
            cl = sel[s.edges[sel] == e]
            we = torch.as_tensor(s.n_i[cl], device=s.dev)
            th = s.theta
            for _ in range(s.cfg.edge_iters):
                U = torch.stack([s.client_update(i, th) for i in cl])
                th = th + (we[:, None] * U).sum(0) / we.sum()
            new, tot = new + we.sum() * th, tot + we.sum()
        return new / tot - s.theta

    def si_round(s, t, sel, U):
        """Alg.1 Stage 2-3 / Alg.3"""
        cfg = s.cfg
        if cfg.dp == 'local':                        # Eq.36: 客户端裁剪后加高斯噪声再上传
            U = clip(U, cfg.clip) + torch.randn_like(U) * cfg.noise_mult * cfg.clip
        q = torch.as_tensor([s.quality(i) for i in sel], dtype=torch.float32, device=s.dev)
        # Stage 2: 近似 Shapley + 时间衰减累计
        t0 = time.time()
        phi, V = s.shap(s.theta, U, s.pred, s.z[sel], q)
        if cfg.shapley_est == 'perm':
            t0 = time.time()
            phi = s.shap.perm_baseline(s.theta, U, s.pred, s.z[sel], q)
        if s.dev.type == 'cuda': torch.cuda.synchronize(s.dev)
        dt = time.time() - t0
        s.Phi[sel] = cfg.gamma * s.Phi[sel] + (1 - cfg.gamma) * phi
        Phi = s.Phi[sel].clamp_min(0)                # Φ̃ = max(Φ̂, 0)
        psi = Phi / Phi.max().clamp_min(1e-12)       # ψ(·): 线性激活, 归一化到 [0,1]
        admit = (Phi > 0).cpu().numpy()               # 论文原式 Filter
        if cfg.method == 'sichainfl':                # Stage 3: 验证者独立评估 → 质押投票准入
            admit &= s.chain.admit(s.votes(V, U), psi.cpu().numpy())
        a = torch.as_tensor(admit, device=s.dev)
        w = psi * a
        w = w / (w.sum() + 1e-12)                    # Eq.30 原始 Shapley 聚合权重
        delta = (w[:, None] * clip(U, cfg.clip)).sum(0)
        if cfg.method == 'sichainfl':
            digest = U[a][:, s.fp_idx].cpu().numpy().tobytes()   # 更新摘要 (随机坐标指纹)
            if not s.chain.commit(t, sel[admit], digest, (s.theta + delta)[s.fp_idx].cpu().numpy().tobytes()):
                delta, admit = torch.zeros_like(delta), np.zeros_like(admit)
        A = sel[admit].tolist()
        return delta, dict(A=A, shapley_time=dt, n_admit=len(A), mal_admit=len(set(A) & s.mal))

    @torch.no_grad()
    def votes(s, V, U):
        """验证者 v 独立判定 b_{v,i}=1 当且仅当: 在自己的验证子集(自助采样 70%)上
        ① 稀有事件效用 ν_Acc({i}) > ν_Acc(∅) 且 ② 完整任务损失 (Eq.12 平方误差) 不上升"""
        n, dev = len(U), s.dev
        C = torch.cat([torch.zeros(1, n), torch.eye(n)]).to(dev)
        inp, t = s.d.get('val', s.vshard)
        lossf = lambda th: (v2p(th, s.model.parameters()), s.model.eval(), s.d.sq_err(s.model(*inp), t))[-1]
        l0, li = lossf(s.theta), torch.stack([lossf(s.theta + u) for u in U])   # (L,), (n, L)
        out = []
        for v in range(s.cfg.n_validators):
            acc = V.acc(C, torch.rand(V.mask.shape, device=dev) < 0.7)
            m = s.vmask[v]
            vote = (acc[1:] > acc[0]) & (li[:, m].mean(1) <= l0[m].mean())
            out.append(vote.cpu().numpy())
        return np.stack(out)

    def run(s, log=print):
        hist, times = [], []
        for t in range(s.cfg.rounds):
            info = s.round(t)
            if 'shapley_time' in info: times.append(info['shapley_time'])
            if (t + 1) % s.cfg.eval_every == 0 or t + 1 == s.cfg.rounds:
                h = dict(round=t + 1, **s.evaluate(),
                         **{k: info[k] for k in ('n_admit', 'mal_admit') if k in info})
                hist.append(h); log(h)
        return dict(history=hist, final=hist[-1], shapley_time=float(np.mean(times)) if times else None,
                    eps=s.eps, noise_mult=s.cfg.noise_mult)


if __name__ == '__main__':
    cfg = get_args()
    if str(cfg.device).startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('无法使用 CUDA：请在服务器上安装 CUDA 版 PyTorch 并检查 NVIDIA 驱动。')
        print(f'GPU: {torch.cuda.get_device_name(torch.device(cfg.device))} | AMP: {cfg.amp}')
    res = FL(cfg).run(log=lambda h: print({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
    print(json.dumps({k: v for k, v in res.items() if k != 'history'}, indent=1))
