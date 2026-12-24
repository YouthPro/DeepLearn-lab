"""手写单步、变长状态、反向传播与上下文诊断。"""

from contextlib import contextmanager

import torch
from torch import nn
import student
from models import Net, recurrent
from corpus import encode, write_csv


@contextmanager
def path(step=None):
    """只在当前进程接入函数，退出时恢复 DL05 的状态。"""
    old, old_step = student.ACTIVE, student.rnn_step
    try:
        student.ACTIVE = set() if step is None else {"rnn_step"}
        if step is not None:
            student.rnn_step = step
        yield
    finally:
        student.ACTIVE, student.rnn_step = old, old_step


def check(step, device):
    torch.manual_seed(61)
    # double 测数学公式。H != D 可暴露方向错用。
    for b, d, h in [(1, 7, 3), (4, 5, 8), (3, 64, 32)]:
        cell = nn.RNNCell(d, h).to(device=device, dtype=torch.float64)
        x = torch.randn(d, b, device=device, dtype=torch.float64).T.requires_grad_()
        prev = torch.randn(b, h, device=device, dtype=torch.float64, requires_grad=True)
        args = [x, prev, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
        copies = [v.detach().clone() for v in args]
        y = step(*args)
        if not torch.is_tensor(y) or tuple(y.shape) != (b, h):
            raise ValueError(f"单步应返回形状为 [{b}, {h}] 的张量")
        for v, v0 in zip(args, copies):
            torch.testing.assert_close(v, v0)
        ref = cell(x, prev)
        torch.testing.assert_close(y, ref, atol=1e-9, rtol=1e-7)
        g = torch.randn_like(y)
        for u, v in zip(torch.autograd.grad(y, args, g), torch.autograd.grad(ref, args, g)):
            torch.testing.assert_close(u, v, atol=1e-9, rtol=1e-7)
    print("PASS  单步、非零初态、六项梯度、输入未改写")
    # 打乱长度，非零的补齐内容不应影响有效位置。
    x = encode(["cat", "pronunciation", "city", "phone"]).to(device)
    valid = x.ne(0)
    r = nn.RNN(7, 5, batch_first=True, bidirectional=True).to(device=device, dtype=torch.float64)
    u = torch.randn(4, 14, 7, device=device, dtype=torch.float64, requires_grad=True)
    with path():
        expected, he = recurrent(r, u, valid, "rnn")
    with path(step):
        actual, ha = recurrent(r, u, valid, "rnn")
        noisy, hn = recurrent(r, torch.where(valid[..., None], u, u + 99), valid, "rnn")
    for one, two in [(expected, actual), (he, ha), (actual, noisy), (ha, hn)]:
        torch.testing.assert_close(one, two, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(actual[~valid], torch.zeros_like(actual[~valid]))
    rows = torch.arange(len(x), device=device)
    torch.testing.assert_close(ha[:, :5], actual[rows, valid.sum(1) - 1, :5])
    torch.testing.assert_close(ha[:, 5:], actual[:, 0, 5:])
    v = torch.randn_like(actual)
    params = (u, *r.parameters())
    for g1, g2 in zip(
        torch.autograd.grad((expected * v).sum(), params),
        torch.autograd.grad((actual * v).sum(), params),
    ):
        torch.testing.assert_close(g1, g2, rtol=1e-6, atol=1e-8)
    print("PASS  变长双向序列、逐位置状态、双向末状态、PAD 扰动、时间反传")
    m = Net("rnn").to(device)
    with torch.no_grad(), path():
        a = m.ctc(x)[0]
    with torch.no_grad(), path(step):
        b = m.ctc(x)[0]
    torch.testing.assert_close(a, b, rtol=3e-4, atol=5e-5)
    print(f"PASS  真实 CTC 头 {list(a.shape)}，最大绝对差 {(a-b).abs().max().item():.3g}")


def mask_test(fn, device):
    v = torch.tensor([True, False, True], device=device)
    h = torch.randn(3, 5, device=device, requires_grad=True)
    cand = torch.randn_like(h, requires_grad=True)
    nxt, written = fn(v, h, cand)
    torch.testing.assert_close(nxt, torch.where(v[:, None], cand, h))
    torch.testing.assert_close(written, cand * v[:, None])
    a, b = torch.autograd.grad((nxt + written).sum(), (h, cand))
    torch.testing.assert_close(a, torch.ones_like(h) * (~v[:, None]))
    torch.testing.assert_close(b, 2 * torch.ones_like(h) * v[:, None])
    print("PASS  变长掩码的状态、输出与梯度")


@torch.inference_mode()
def context(device):
    torch.manual_seed(7)
    ids = encode(["cat", "cats", "city"]).to(device)
    cnn = Net("cnn").to(device)
    rnn = Net("rnn").to(device)
    with path():
        scores = cnn.ctc(ids)[0]
        states, _ = recurrent(rnn.rec, rnn.emb(ids), ids.ne(0), "rnn")
    print("随机初始化，首字母位置的最大绝对差。不同列的数值尺度不同。")
    print("对照词          CNN两帧分数    RNN正向状态    RNN反向状态")
    for i, word in enumerate(("cats", "city"), 1):
        changes = [
            (z[i] - z[0]).abs().max().item()
            for z in [scores[:, :2], states[:, 0, :32], states[:, 0, 32:]]
        ]
        print(f"cat / {word:4s}     " + "      ".join(f"{v:.6f}" for v in changes))
    print("cat 有效字母", ids[0].ne(0).int().tolist())
    print("cat 有效帧  ", ids[0].ne(0).repeat_interleave(2).int().tolist())


def gradient_probe(dest):
    """固定单向 CPU float64，测末步对各输入步的敏感度。与正式发音榜分开。"""
    with torch.random.fork_rng(devices=[]):
        gen = torch.Generator().manual_seed(61)
        torch.random.default_generator.manual_seed(61)
        r = nn.RNN(16, 32, batch_first=True).double()
        x = torch.randn(8, 50, 16, generator=gen, dtype=torch.float64, requires_grad=True)
        z = r(x)[0][:, -1, :]
        g = torch.autograd.grad(z.square().mean(), x)[0].norm(dim=-1).mean(0)
        rows = [dict(step=k + 1, distance=49 - k, grad_norm=float(g[k])) for k in range(50)]
    write_csv(dest, rows)
    return rows
