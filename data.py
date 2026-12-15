"""数据集与联邦划分 (Sec. VII-A)。所有数据集提供统一接口:
    d.clients[i]              客户端 i 的训练样本索引
    d.get(split, idx)         -> (模型输入 tuple, 标签 dict)
    d.loss / flip / scores / sq_err / metrics   任务相关函数
    d.val_pos, d.val_member   (n_val, R) 稀有正样本/场景归属, 供 Shapley 验证子集使用 (Sec. V-C)
    d.quality[i]              (r_miss, r_out, r_sync)  Eq.11
    d.summary[i]              本地摘要向量 z_i         Eq.9
"""
from pathlib import Path

import numpy as np, pandas as pd, torch, torch.nn.functional as F, torchvision as tv
from shapley import ap_score


def lognormal_sizes(total, n, sigma, rng, min_size):
    """客户端样本量服从对数正态分布, 总和为 total"""
    p = rng.lognormal(0, sigma, n)
    return min_size + rng.multinomial(total - n * min_size, p / p.sum())


def load_data(cfg, rng):
    return GraphData(cfg, rng) if cfg.dataset in ('hsr', 'pems03', 'pems07') else ImageData(cfg, rng)


class ImageData:
    """MNIST / CIFAR-10 / CIFAR-100; 稀有事件场景 r = 第 r 类 (one-vs-rest, 正样本占比 1/C)"""
    kind = 'img'

    def __init__(s, cfg, rng):
        D = dict(mnist=tv.datasets.MNIST, cifar10=tv.datasets.CIFAR10, cifar100=tv.datasets.CIFAR100)[cfg.dataset]
        tr, te = D(cfg.data_dir, True, download=True), D(cfg.data_dir, False, download=True)

        def prep(ds):
            x = torch.as_tensor(np.asarray(ds.data)).float() / 255
            return (x[:, None] if x.ndim == 3 else x.permute(0, 3, 1, 2)), torch.as_tensor(np.asarray(ds.targets))
        (xtr, ytr), (xte, yte) = prep(tr), prep(te)
        mu, sd = xtr.mean((0, 2, 3), keepdim=True), xtr.std((0, 2, 3), keepdim=True)
        xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
        s.n_cls, s.in_ch, s.hw, y = int(ytr.max()) + 1, xtr.shape[1], xtr.shape[-1], ytr.numpy()
        # 验证节点持有的分层验证集 (从训练集划出, 不参与客户端划分)
        vidx = np.concatenate([rng.choice(np.where(y == c)[0], max(1, cfg.val_size // s.n_cls), replace=False)
                               for c in range(s.n_cls)])
        rest = np.setdiff1d(np.arange(len(y)), vidx)
        s.X = {'train': xtr[rest], 'val': xtr[vidx], 'test': xte}
        s.Y = {'train': ytr[rest], 'val': ytr[vidx], 'test': yte}
        s.X = {k: v.to(cfg.device) for k, v in s.X.items()}
        s.Y = {k: v.long().to(cfg.device) for k, v in s.Y.items()}
        s.n = {k: len(v) for k, v in s.Y.items()}
        # 非 IID 划分: 样本量 ~ LogNormal, 各客户端类别比例 ~ Dir(α)
        yr = y[rest]
        pools = [rng.permutation(np.where(yr == c)[0]) for c in range(s.n_cls)]
        ptr = np.zeros(s.n_cls, int)
        s.clients = []
        for n_i in lognormal_sizes(len(yr), cfg.n_clients, cfg.lognorm_sigma, rng, 10):
            idx = []
            for c, k in enumerate(rng.multinomial(n_i, rng.dirichlet([cfg.dir_alpha] * s.n_cls))):
                idx.append(pools[c][(ptr[c] + np.arange(k)) % len(pools[c])])  # 类池耗尽后循环复用
                ptr[c] += k
            s.clients.append(np.concatenate(idx))
        s.summary = np.stack([np.bincount(yr[c], minlength=s.n_cls) / len(c) for c in s.clients])  # 标签分布摘要
        s.quality = np.zeros((cfg.n_clients, 3))  # 图像数据无缺失/时间对齐问题
        s.val_pos = F.one_hot(s.Y['val'], s.n_cls).bool().cpu().numpy()
        s.val_member = np.ones_like(s.val_pos)

    def get(s, split, idx):
        idx = torch.as_tensor(idx, device=s.Y[split].device)
        return (s.X[split][idx],), {'y': s.Y[split][idx]}

    def loss(s, out, t): return F.cross_entropy(out, t['y'])
    def flip(s, t): return {'y': s.n_cls - 1 - t['y']}                 # 标签翻转投毒
    def scores(s, out): return out.softmax(-1)                          # 各场景(类)的正类概率
    def sq_err(s, out, t): return ((F.one_hot(t['y'], s.n_cls) - out.softmax(-1)) ** 2).sum(-1)  # Eq.12

    def metrics(s, outs, ts):
        pred, y = torch.cat(outs).argmax(-1), torch.cat([t['y'] for t in ts])
        return dict(acc=(pred == y).float().mean().item() * 100)


class GraphData:
    """HSR / PeMS03 / PeMS07 客流预测。客户端 = 若干车站(传感器); 样本 = 以某站为中心的 ego 子图时间窗口,
    模型 (STGCN) 同时输出下一时刻归一化客流 (回归) 与突增概率 (稀有事件分类)。"""
    kind = 'graph'

    def __init__(s, cfg, rng, k=4):
        X, miss, cal, scen, A, s.w, split, (th, inc) = (s._hsr if cfg.dataset == 'hsr' else s._pems)(cfg, rng)
        # Rare-event entry points provide independent dataset-level streams.
        # Legacy entry points that do not define these options retain their
        # original shared-RNG behavior exactly.
        eval_rng = (np.random.default_rng(cfg.eval_seed)
                    if hasattr(cfg, 'eval_seed') else rng)
        partition_rng = (np.random.default_rng(cfg.partition_seed)
                         if hasattr(cfg, 'partition_seed') else rng)
        T, N = X.shape
        tr = split['train']
        mn, mx = X[tr].min(0), X[tr].max(0)
        Xn = (X - mn) / (mx - mn + 1e-9)                                 # 训练期 min-max 归一化
        mean_w = np.stack([Xn[max(0, t - s.w):max(1, t)].mean(0) for t in range(T)])
        surge = (Xn >= (1 + th) * mean_w) & (Xn - mean_w >= inc)        # 客流突增 = 稀有正样本
        feats = np.concatenate([Xn[..., None], np.repeat(cal[:, None], N, 1)], -1)
        # ego 子图: 中心站 + k 个最强关联邻居, 对称归一化邻接 D^-1/2 (A+I) D^-1/2
        A = np.nan_to_num(A); np.fill_diagonal(A, -np.inf)
        ego = np.concatenate([np.arange(N)[:, None], np.argsort(-A, 1)[:, :k]], 1)
        np.fill_diagonal(A, 1)
        Ae = np.clip(A[ego[:, :, None], ego[:, None, :]], 0, None)
        dinv = 1 / np.sqrt(Ae.sum(-1))
        Ae = dinv[:, :, None] * Ae * dinv[:, None, :]
        dev, f32 = cfg.device, lambda a: torch.as_tensor(a, dtype=torch.float32, device=cfg.device)
        s.feats, s.flow, s.surge, s.ego, s.adj = f32(feats), f32(Xn), f32(surge), torch.as_tensor(ego, device=dev), f32(Ae)
        s.F, s.k1 = feats.shape[-1], k + 1
        s.pos_weight = torch.tensor((1 - surge[tr].mean()) / max(surge[tr].mean(), 1e-3), device=dev)
        # 样本 = (中心站 c, 目标时刻 t)
        s.S = {}
        for sp, ts in split.items():
            c, t = np.meshgrid(np.arange(N), ts)
            c, t = c.ravel(), t.ravel()
            if sp == 'val' and len(c) > cfg.val_size:                    # Fig.11 验证集规模
                keep = eval_rng.choice(
                    len(c), cfg.val_size, replace=False)
                c, t = c[keep], t[keep]
            s.S[sp] = (c, t)
        s.temporal_split = {
            name: np.asarray(times, dtype=np.int64).copy()
            for name, times in split.items()}
        s.n = {sp: len(v[0]) for sp, v in s.S.items()}
        # 客户端划分: 车站随机分组, 组大小服从对数正态 (站点天然异构 → 非 IID)
        groups = np.split(
            partition_rng.permutation(N),
            np.cumsum(lognormal_sizes(
                N, cfg.n_clients, cfg.lognorm_sigma,
                partition_rng, 1))[:-1])
        s.client_sensors = [np.asarray(group, dtype=np.int64).copy()
                            for group in groups]
        ctr, ttr = s.S['train']
        s.clients = [np.where(np.isin(ctr, g))[0] for g in groups]
        # 数据质量 Eq.11: r_miss=窗口含缺失日比例, r_out=|z|>3 异常值比例, r_sync=时间对齐误差(日粒度数据为 0)
        miss_win = np.array([miss[max(0, t - s.w):t + 1].any() for t in range(T)])
        z = np.abs(X - X[tr].mean(0)) / (X[tr].std(0) + 1e-9)
        s.quality = np.array([[miss_win[ttr[i]].mean(), (z[ttr[i], ctr[i]] > 3).mean(), 0.] for i in s.clients])
        # 本地摘要 z_i: 客流均值/标准差/突增率 + 8 桶客流直方图
        s.summary = np.array([np.r_[Xn[ttr[i], ctr[i]].mean(), Xn[ttr[i], ctr[i]].std(), surge[ttr[i], ctr[i]].mean(),
                                    np.histogram(np.clip(Xn[ttr[i], ctr[i]], 0, 1), 8, (0, 1))[0] / len(i)] for i in s.clients])
        vc, vt = s.S['val']
        s.val_member = np.eye(scen.max() + 1, dtype=bool)[scen[vt]]      # 场景 r (工作日/周末/节假日 等)
        s.val_pos = s.val_member & surge[vt, vc][:, None]

    @staticmethod
    def _hsr(cfg, rng):
        """成都东站日粒度 OD 客流 (列=目的站)。全零日视为缺失并线性插值。"""
        df = pd.read_csv(cfg.hsr_csv, parse_dates=['date'])
        X = df.iloc[:, 1:].astype(float)
        miss = (X.sum(axis=1) == 0).values
        X[miss] = np.nan
        X = X.interpolate(limit_direction='both').fillna(0).values
        d, w = df['date'], 7
        dow = d.dt.dayofweek.values
        chunyun = ((d >= '2023-01-07') & (d <= '2023-02-15')).values    # 2023 春运
        holiday = d.isin(pd.to_datetime(['2023-01-01', '2023-01-02'] + [f'2023-01-{x}' for x in range(21, 28)])).values
        cal = np.stack([np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), chunyun, holiday], 1)
        scen = np.where(chunyun | holiday, 2, (dow >= 5).astype(int))
        ts = rng.permutation(np.arange(w, len(X)))                       # 按目标日随机 70/15/15 划分
        a, b = int(.7 * len(ts)), int(.85 * len(ts))
        split = dict(train=np.sort(ts[:a]), val=np.sort(ts[a:b]), test=np.sort(ts[b:]))
        A = np.clip(np.corrcoef(X[split['train']].T), 0, None)          # 训练期客流相关性构图
        return X, miss, cal, scen, A, w, split, (0.5, 0.1)               # 突增: y ≥ 1.5×近 7 日均值 且增量 ≥ 0.1

    @staticmethod
    def _pems(cfg, rng, stride=12):
        """PeMS03 / PeMS07 (STSGCN 版 .npz + .csv), 5 分钟粒度, 12 步输入预测下一步"""
        dataset_name = 'PEMS03' if cfg.dataset == 'pems03' else 'PEMS07'
        data_dir = Path(cfg.data_dir)
        npz_path, edge_path = data_dir / f'{dataset_name}.npz', data_dir / f'{dataset_name}.csv'
        ids_path = data_dir / f'{dataset_name}.txt'
        if not npz_path.is_file():
            raise FileNotFoundError(
                f'未找到 {npz_path}。请将 {dataset_name}.npz 放入 {data_dir} 目录，'
                f'或通过 --data_dir 指定数据目录。'
            )
        X = np.load(npz_path)['data'][..., 0].astype(float)
        T, N = X.shape
        tod, dow = np.arange(T) % 288, (np.arange(T) // 288) % 7        # 2017-05-01 为周一
        cal = np.stack([np.sin(2 * np.pi * tod / 288), np.cos(2 * np.pi * tod / 288),
                        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], 1)
        hr = tod / 12
        scen = np.where((hr >= 7) & (hr < 9), 1, np.where((hr >= 17) & (hr < 19), 2, 0))  # 场景: 平峰/早高峰/晚高峰
        try:
            e = pd.read_csv(edge_path).iloc[:, :3]
            if cfg.dataset == 'pems03':
                if not ids_path.is_file():
                    raise FileNotFoundError(
                        f'{edge_path} 中是 PeMS03 原始传感器 ID，还需要 {ids_path} 映射到 0..{N - 1}。'
                    )
                ids = pd.read_csv(ids_path, header=None).iloc[:, 0]
                def norm_id(v):
                    text = str(v).strip()
                    try:
                        number = float(text)
                        return str(int(number)) if number.is_integer() else text
                    except ValueError:
                        return text
                id_to_idx = {norm_id(v): i for i, v in enumerate(ids)}
                src = e.iloc[:, 0].map(lambda v: id_to_idx.get(norm_id(v), -1)).to_numpy()
                dst = e.iloc[:, 1].map(lambda v: id_to_idx.get(norm_id(v), -1)).to_numpy()
                valid = (src >= 0) & (dst >= 0)
                src, dst, dist = src[valid], dst[valid], e.iloc[:, 2].astype(float).to_numpy()[valid]
                if not len(dist):
                    raise ValueError(f'{edge_path} 与 {ids_path} 之间没有可匹配的传感器 ID。')
            else:
                src, dst, dist = e.iloc[:, 0].astype(int).to_numpy(), e.iloc[:, 1].astype(int).to_numpy(), e.iloc[:, 2].astype(float).to_numpy()
            A = np.zeros((N, N)); sd = dist.std()
            A[src, dst] = np.exp(-(dist / max(sd, 1e-12)) ** 2)
            A = np.maximum(A, A.T)
        except FileNotFoundError:
            if edge_path.is_file():
                raise
            A = np.clip(np.corrcoef(X[: int(.6 * T)].T), 0, None)
        ts, w = np.arange(12, T, stride), 12                             # 按时间顺序 60/20/20
        a, b = int(.6 * len(ts)), int(.8 * len(ts))
        return X, X.sum(1) == 0, cal, scen, A, w, dict(train=ts[:a], val=ts[a:b], test=ts[b:]), (0.2, 0.05)

    def get(s, split, idx):
        c, t = (torch.as_tensor(a[np.asarray(idx)], device=s.feats.device) for a in s.S[split])
        tw = t[:, None] + torch.arange(-s.w, 0, device=t.device)         # (B, w) 历史窗口
        x = s.feats[tw[:, :, None], s.ego[c][:, None, :]]                # (B, w, k+1, F)
        return (x, s.adj[c]), {'y': s.flow[t, c], 's': s.surge[t, c]}

    def loss(s, out, t):
        return F.mse_loss(out[0], t['y']) + F.binary_cross_entropy_with_logits(out[1], t['s'], pos_weight=s.pos_weight) + out[2]

    def flip(s, t): return {'y': 1 - t['y'], 's': 1 - t['s']}          # 回归标签翻转 + 突增标签翻转
    def scores(s, out): return out[1].sigmoid()[:, None].expand(-1, s.val_pos.shape[1])
    def sq_err(s, out, t): return ((out[0] - t['y']) ** 2 + (out[1].sigmoid() - t['s']) ** 2) / 2

    def metrics(s, outs, ts):
        p, lg = torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
        y, z = torch.cat([t['y'] for t in ts]), torch.cat([t['s'] for t in ts]).bool()
        return dict(acc=max(0., 1 - ((p - y).norm() / y.norm()).item()) * 100,   # T-GCN 定义: 1-‖Y-Ŷ‖F/‖Y‖F
                    mae=(p - y).abs().mean().item(), rmse=(p - y).pow(2).mean().sqrt().item(),
                    auprc=ap_score(lg.sigmoid(), z, torch.ones_like(z)).item(),
                    surge_acc=((lg > 0) == z).float().mean().item() * 100)
