"""复现论文全部实验 (Fig.4-12, Table I-III)。
每次运行按完整配置哈希缓存到 results/<key>.json, 不同图表共享同一配置时自动复用。
示例:
    python experiments.py --exp table2 fig12 --datasets pems03 --device cuda
其余参数 (如 --dp local, --local_epochs 1) 原样传给 config.py, 作用于所有运行。
注意: 主实验默认 --dp none (论文 μ=8 的逐坐标噪声会使训练崩溃, 见 README); Fig.6 始终开启 DP。
"""
import argparse, hashlib, json, os, sys, time
from config import get_args, METHODS

BASE8 = [m for m in METHODS if m != 'si']        # Table I/II 与 Fig.9-10 的 8 个方法
IMG, TAB_PCT, ATT = ['mnist', 'cifar10', 'cifar100'], [0.1, 0.5, 0.9], ['fr', 'pa']


def grid(exp, D):
    """返回某个实验需要的全部运行配置 (相对默认值的覆盖项)"""
    g = {
        'fig4': [dict(dataset=d, method=m, attack='none', rounds=200) for d in D if d not in ('pems03', 'pems07') for m in ('fedavg', 'sichainfl')],
        'fig5': [dict(dataset=d, method='sichainfl', attack='none', n_clients=c, rounds=20) for d in D if d not in ('pems03', 'pems07') for c in (5, 10, 15, 20)],
        'fig6': [dict(dataset=d, method='sichainfl', attack='none', dp='local', target_eps=e, rounds=20) for d in D if d not in ('pems03', 'pems07') for e in (1, 3, 5, 7)],
        'fig7': [dict(dataset=d, method='sichainfl', attack='fr', mal_frac=p, rounds=20) for d in D if d not in ('pems03', 'pems07') for p in (0, .2, .4, .6)],
        'fig8': [dict(dataset=d, method='sichainfl', attack='pa', mal_frac=p, rounds=20) for d in D if d not in ('pems03', 'pems07') for p in (0, .2, .4, .6)],
        'fig9_10': [dict(dataset='hsr', method=m, attack=a, mal_frac=p / 10) for m in BASE8 for a in ATT for p in range(10)] if 'hsr' in D else [],
        'fig11': [dict(dataset=d, method='sichainfl', attack=a, val_size=v) for d in D if d not in ('pems03', 'pems07') for v in (500, 1000, 3000, 10000) for a in ATT],
        'fig12': [dict(dataset=d, method='sichainfl', attack='none', shapley_est=e, rounds=3) for d in D for e in ('pos', 'perm')],
        'table1': [dict(dataset=d, method=m, attack=a, mal_frac=p) for d in D if d not in ('pems03', 'pems07') for p in TAB_PCT for a in ATT for m in BASE8],
        'table2': [dict(dataset=d, method=m, attack=a, mal_frac=p) for d in D if d in ('pems03', 'pems07', 'hsr') for p in TAB_PCT for a in ATT for m in BASE8],
        'table3': [dict(dataset='hsr', method=m, attack=a, mal_frac=p) for p in TAB_PCT for a in ATT for m in ('fedavg', 'si', 'sichainfl')] if 'hsr' in D else [],
    }
    return g[exp]


def make_cfg(over, extra, max_rounds=None):
    cfg = get_args(extra)
    for k, v in over.items(): setattr(cfg, k, v)
    if 'dp' not in over and '--dp' not in extra: cfg.dp = 'none'
    if max_rounds: cfg.rounds = min(cfg.rounds, max_rounds)
    return cfg


def key(cfg):
    ignore = {'device', 'out', 'data_dir', 'hsr_csv', 'eval_every'}
    s = json.dumps({k: v for k, v in sorted(vars(cfg).items()) if k not in ignore}, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:12]


def load(cfg):
    p = f'{cfg.out}/{key(cfg)}.json'
    return json.load(open(p)) if os.path.exists(p) else None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', nargs='+', default=['all'])
    ap.add_argument('--datasets', nargs='+', default=['pems03'])
    ap.add_argument('--max_rounds', type=int, default=None)
    args, extra = ap.parse_known_args()
    exps = ['fig4', 'fig5', 'fig6', 'fig7', 'fig8', 'fig9_10', 'fig11', 'fig12', 'table1', 'table2', 'table3'] if args.exp == ['all'] else args.exp
    todo, seen = [], set()
    for e in exps:
        for over in grid(e, args.datasets):
            cfg = make_cfg(over, extra, args.max_rounds)
            if key(cfg) not in seen and load(cfg) is None:
                seen.add(key(cfg)); todo.append(cfg)
    print(f'{len(todo)} runs to go')
    from fl import FL
    for j, cfg in enumerate(todo):
        os.makedirs(cfg.out, exist_ok=True)
        t0, k = time.time(), key(cfg)          # 先算 key: FL 可能改写 cfg.noise_mult (target_eps)
        res = FL(cfg).run(log=lambda h: None)
        res.update(cfg=vars(cfg), wall_time=time.time() - t0)
        json.dump(res, open(f'{cfg.out}/{k}.json', 'w'))
        print(f'[{j + 1}/{len(todo)}] {cfg.dataset} {cfg.method} {cfg.attack} {cfg.mal_frac} -> '
              f'{ {k: round(v, 4) for k, v in res["final"].items() if isinstance(v, float)} } ({res["wall_time"]:.0f}s)', flush=True)
