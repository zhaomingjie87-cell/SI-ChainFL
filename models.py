"""本地模型: 图像用 ResNet18 / CNN, 交通数据用 STGCN (Sec. VII-A)。
头部参数统一命名含 'fc' (P2FMS 交替训练时区分主干/头部)。"""
import torch, torch.nn as nn, torch.nn.functional as F, torchvision


class CNN(nn.Module):
    def __init__(s, in_ch, n_cls, hw):
        super().__init__()
        s.body = nn.Sequential(nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(64 * (hw // 4) ** 2, 256), nn.ReLU())
        s.fc = nn.Linear(256, n_cls)

    def forward(s, x): return s.fc(s.body(x))


def resnet18(in_ch, n_cls):
    """CIFAR 风格 ResNet18; BN 换成 GroupNorm (联邦学习中 BN 统计量无法可靠聚合)"""
    m = torchvision.models.resnet18(num_classes=n_cls, norm_layer=lambda c: nn.GroupNorm(2, c))
    m.conv1, m.maxpool = nn.Conv2d(in_ch, 64, 3, 1, 1, bias=False), nn.Identity()
    return m


class TConv(nn.Module):
    """门控时间卷积 (GLU): (P + 残差) ⊙ σ(Q)"""
    def __init__(s, ci, co, kt):
        super().__init__()
        s.conv, s.res, s.kt = nn.Conv2d(ci, 2 * co, (kt, 1)), nn.Conv2d(ci, co, 1), kt

    def forward(s, x):                                   # x: (B, C, T, N)
        p, q = s.conv(x).chunk(2, 1)
        return (p + s.res(x)[:, :, s.kt - 1:]) * torch.sigmoid(q)


class STBlock(nn.Module):
    """ST-Conv 块: 时间卷积 → 一阶图卷积 Â·X·Θ → 时间卷积 → 归一化"""
    def __init__(s, ci, h, kt):
        super().__init__()
        s.t1, s.g, s.t2, s.norm = TConv(ci, h, kt), nn.Conv2d(h, h, 1), TConv(h, h, kt), nn.GroupNorm(1, h)

    def forward(s, x, A):
        h = s.t1(x)
        h = F.relu(s.g(torch.einsum('bctn,bmn->bctm', h, A))) + h
        return s.norm(s.t2(h))


class STGCN(nn.Module):
    def __init__(s, f_in, w, k1, hid=32, kt=3):
        super().__init__()
        nb = max(1, min(2, (w - 1) // (2 * (kt - 1))))   # w=7 → 1 块; w=12 → 2 块
        s.blocks = nn.ModuleList([STBlock(f_in if i == 0 else hid, hid, kt) for i in range(nb)])
        s.out = TConv(hid, hid, w - nb * 2 * (kt - 1))   # 把剩余时间维压到 1
        s.fc = nn.Linear(hid, 2)                          # [归一化客流, 突增 logit]
        s.gen = nn.Linear(w * f_in, w * (k1 - 1) * f_in)  # FedSage+ 的 NeighGen (仅 FedSage 使用)

    def forward(s, x, A, gen=False):                      # x: (B, w, k+1, F), A: (B, k+1, k+1)
        aux = x.new_zeros(())
        if gen:   # FedSage+: 由中心站特征生成邻居特征, 以 50% 概率替换真实邻居 (模拟缺失邻居)
            B, T, N, Fi = x.shape
            fake = s.gen(x[:, :, 0].reshape(B, -1)).view(B, T, N - 1, Fi)
            aux = F.mse_loss(fake, x[:, :, 1:])
            hide = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
            x = torch.cat([x[:, :, :1], torch.where(hide, fake, x[:, :, 1:])], 2)
        h = x.permute(0, 3, 1, 2)
        for blk in s.blocks:
            h = blk(h, A)
        o = s.fc(s.out(h)[:, :, 0, 0])                    # 取中心节点表示
        return o[:, 0], o[:, 1], aux


def build_model(cfg, d):
    m = cfg.model if cfg.model != 'auto' else ('stgcn' if d.kind == 'graph' else 'resnet18')
    if m == 'stgcn': return STGCN(d.F, d.w, d.k1)
    if m == 'cnn': return CNN(d.in_ch, d.n_cls, d.hw)
    return resnet18(d.in_ch, d.n_cls)
