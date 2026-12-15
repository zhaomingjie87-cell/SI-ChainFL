"""区块链共识层 (Sec. V-D, Alg.3): Shapley 加权质押投票 → 门限签名 → 出块广播。
签名用 HMAC-SHA256 模拟门限签名份额; 拜占庭验证者投反票且拒绝签名 (Assumption 3)。"""
import hashlib, hmac, numpy as np


class Committee:
    def __init__(s, cfg, rng):
        m = cfg.n_validators
        s.cfg, s.chain = cfg, []
        s.stake = rng.uniform(0.5, 1.5, m)                                 # 质押权重 s_v
        s.W = s.stake.sum()
        s.byz = np.zeros(m, bool)
        s.byz[rng.choice(m, int(round(cfg.byz_frac * m)), replace=False)] = True
        s.keys = [rng.bytes(32) for _ in range(m)]                         # 门限密钥份额

    def admit(s, votes, psi):
        """Eq.27-28: B_i = Σ_v s_v·b_{v,i}·ψ(Φ̃_i) ≥ ζ·W。votes (m,n) 为各验证者独立评估结果"""
        b = np.where(s.byz[:, None], ~votes, votes)                       # 拜占庭节点反向投票
        return (s.stake[:, None] * b).sum(0) * psi >= s.cfg.zeta * s.W

    def commit(s, t, A, digest, theta_fp):
        """Eq.29: msg_t = H(t ‖ A ‖ digest); 赞成质押 ≥ τW 时聚合签名 σ_t 并打包区块"""
        msg = hashlib.sha256(f'{t}|{list(map(int, A))}|'.encode() + digest).digest()
        signers = [v for v in range(len(s.stake)) if not s.byz[v]]
        if s.stake[signers].sum() < s.cfg.tau * s.W:
            return False                                                   # 共识失败, 本轮不更新
        shares = [hmac.new(s.keys[v], msg, hashlib.sha256).digest() for v in signers]
        sigma = hashlib.sha256(b''.join(shares)).digest()
        # Verify(PK_Θ, msg, σ): 逐份额校验后重算聚合签名
        ok = all(hmac.compare_digest(sh, hmac.new(s.keys[v], msg, hashlib.sha256).digest())
                 for v, sh in zip(signers, shares)) and sigma == hashlib.sha256(b''.join(shares)).digest()
        prev = s.chain[-1]['hash'] if s.chain else b'genesis'
        s.chain.append(dict(t=t, A=list(map(int, A)), hash=hashlib.sha256(prev + msg + sigma + theta_fp).digest()))
        return ok
