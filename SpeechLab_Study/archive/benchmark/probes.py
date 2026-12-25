"""诊断题与主比赛分开存放。运行 python probes.py。"""

from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from gradient_report import Recorder
from corpus import ROOT, write_csv
from cache_budget import state_bytes
from models import impl
from digits import sequences

OUT = ROOT / "diagnostics"


def gradient():
    # 同一批 50 位输入，目标为第一位，随机初始化。单向网络避免末位直接看见首位。
    rec = Recorder(OUT)
    batch = torch.from_numpy(sequences(n=48, length=50, seed=42)).long()
    for seed in [7, 17, 27]:
        torch.manual_seed(seed)
        emb = nn.Embedding(10, 16)
        head = nn.Linear(32, 10)
        for name, kind in [("RNN", nn.RNN), ("LSTM", nn.LSTM), ("GRU", nn.GRU)]:
            torch.manual_seed(seed + 101)
            cell = kind(16, 32, batch_first=True)
            x = emb(batch).detach().requires_grad_(True)
            pred, _ = cell(x)
            loss = F.cross_entropy(head(pred[:, -1]), batch[:, 0])
            grad = torch.autograd.grad(loss, x)[0]
            rec.add(name, seed, grad.detach().numpy())
    rec.report()
    print("PASS  50-step gradients at initialization. No task training in this probe.")


@torch.inference_mode()
def kv():
    # 单层注意力，逐位追加 K/V，检查位置与 mask。与实际 GPT 模型测速相互独立。
    torch.manual_seed(19)
    b, h, t, d = 2, 4, 32, 16
    q, k, v = torch.randn(3, b, h, t, d).unbind()
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    keys = []
    values = []
    errors = []
    for j in range(t):
        keys.append(k[:, :, j : j + 1])
        values.append(v[:, :, j : j + 1])
        # 没有未来键。长度 1 的查询不再套用从左上角起的三角掩码。
        one = F.scaled_dot_product_attention(
            q[:, :, j : j + 1], torch.cat(keys, 2), torch.cat(values, 2)
        )
        torch.testing.assert_close(one, ref[:, :, j : j + 1], rtol=1e-5, atol=2e-6)
        errors.append((one - ref[:, :, j : j + 1]).abs().max().item())
    rows = []
    for n in (16, 64, 128, 256, 512, 1024, 2048, 4096):
        a, s = state_bytes(n)
        rows.append({"length": n, "full_kv_KiB_theory": a / 1024, "ssm_KiB_theory": s / 1024})
    write_csv(OUT / "cache_theory.csv", rows)
    print("PASS  single-layer cached attention. Max absolute error", max(errors))


def route():
    torch.manual_seed(31)
    x = torch.randn(32, 16)
    lin = nn.Linear(16, 4)
    experts = nn.ModuleList(nn.Linear(16, 16) for i in range(4))
    mixed, counts = impl("top2")(x, lin, experts)
    s, k = lin(x).topk(2, -1)
    dense = torch.stack([e(x) for e in experts], 1)
    full = torch.zeros_like(lin(x)).scatter(1, k, s.softmax(-1))
    torch.testing.assert_close(mixed, (dense * full.unsqueeze(-1)).sum(1))
    assert int(counts.sum()) == 2 * len(x)
    print("PASS  Top-2 counts for 32 valid tokens:", counts.tolist())


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    gradient()
    route()
    kv()
    print(OUT)
