"""快速检查。只用训练/验证集，不读取留出标签。"""

import torch
from torch import nn
import student
import reference as ref
from corpus import Split, score, distance, encode
from models import Net, impl, NAMES, REC, recurrent


def close(a, b):
    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


def check(device):
    torch.manual_seed(19)
    known = {
        "rnn_step",
        "lstm_step",
        "gru_step",
        "residual",
        "shift",
        "bahdanau",
        "multihead",
        "block",
        "greedy",
        "top2",
        "scan",
    }
    if set(student.ACTIVE) - known:
        raise ValueError("ACTIVE 中有未知函数")
    train = Split("train")
    dev = Split("dev")
    assert not set(train.words) & set(dev.words)
    assert distance([1, 2, 3], [2, 4]) == 2 and distance([], []) == 0
    assert score(dev, dev.refs)[0]["per"] == 0
    print("PASS  数据校验、训练与验证分离、编辑距离")
    x = dev.x[:6].to(device)
    y = dev.y[:6].to(device)
    valid = x.ne(0)
    u = torch.randn(6, 14, 16, device=device)
    for name in REC:
        m = Net(name, 16).to(device)
        kind = name + "_step"
        # 逐步递推与框架双向输出对齐，包括变长补齐。
        old = student.ACTIVE
        try:
            student.ACTIVE = set()
            packed = recurrent(m.rec, u, valid, name)
            student.ACTIVE = old
            if kind in old:
                manual = recurrent(m.rec, u, valid, name)
            else:
                original = getattr(student, kind)
                try:
                    setattr(student, kind, getattr(ref, kind))
                    student.ACTIVE = {kind}
                    manual = recurrent(m.rec, u, valid, name)
                finally:
                    setattr(student, kind, original)
            close(manual, packed)
        finally:
            student.ACTIVE = old
        print("PASS ", kind, "student" if kind in student.ACTIVE else "reference")
    # 在非零初态上单独测试 LSTM 的两个返回量，避免只测输出 h。
    cell = nn.LSTMCell(16, 8).to(device)
    state = (u[:, 0, :8], u[:, 0, 8:])
    close(
        impl("lstm_step")(
            u[:, 1], state, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh
        ),
        cell(u[:, 1], state),
    )
    qkv = nn.Linear(16, 48).to(device)
    out = nn.Linear(16, 16).to(device)
    n1, n2 = nn.LayerNorm(16).to(device), nn.LayerNorm(16).to(device)
    funcs = {
        "residual": (u, -u),
        "shift": (y,),
        "bahdanau": (u, u[:, 0], valid, nn.Linear(16, 1).to(device)),
        "multihead": (u, qkv, out, 4, valid[:, None, None, :]),
        "block": (u, out, out, n1, n2),
        "top2": (
            u[valid],
            nn.Linear(16, 4).to(device),
            [nn.Linear(16, 16).to(device) for i in range(4)],
        ),
        "scan": (u, u.abs(), -torch.rand(16, 4, device=device), u[:, :, :4], u[:, :, 4:8]),
    }
    scores = torch.randn(6, 6, 41, device=device)
    scores[0, 0, 40] = 100
    scores[1, 2, 40] = 100
    funcs["greedy"] = (lambda p: scores[:, p.size(1)], 6, 6, device)
    for name, args in funcs.items():
        expected = getattr(ref, name)(*args)
        result = impl(name)(*args)
        close(result, expected)
        print("PASS ", name, "student" if name in student.ACTIVE else "reference")
    a = Net("gpt", 16).to(device).eval()
    prefix = y.clone()
    prefix[:, 0] = 42
    for k in (2, 4, 7):
        modified = prefix.clone()
        modified[:, k:] = prefix[:, k:].remainder(39) + 1
        close(a.gpt_logits(x, prefix)[:, :k], a.gpt_logits(x, modified)[:, :k])
    assert not torch.allclose(a.gpt_logits(x, prefix)[:, k:], a.gpt_logits(x, modified)[:, k:])
    print("PASS  3 个因果切点与有效扰动")
    for name in NAMES:
        m = Net(name, 16).to(device)
        loss = m.loss(x, y)
        loss.backward()
        assert loss.isfinite() and all(
            p.grad is not None and p.grad.isfinite().all()
            for p in m.parameters()
            if p.requires_grad
        ), name
        m.eval()
        with torch.inference_mode():
            ids = m.tokens(x)
            assert len(m.unpack(ids)) == 6
            if name == "moe":
                for layer in m.blocks:
                    assert layer.last_counts.sum() > 0
        print("PASS ", name, "loss / backward / greedy")
    print("通过。未启用的 student 函数没有参与测试。")
