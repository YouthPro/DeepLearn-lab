"""可直接训练的参考函数。独立实现后再对照。"""

import torch
import torch.nn.functional as F


def residual(x, branch):
    return x + branch


def rnn_step(x, h, wi, wh, bi, bh):
    return torch.tanh(F.linear(x, wi, bi) + F.linear(h, wh, bh))


def lstm_step(x, state, wi, wh, bi, bh):
    h, c = state
    i, f, g, o = (F.linear(x, wi, bi) + F.linear(h, wh, bh)).chunk(4, -1)
    c = f.sigmoid() * c + i.sigmoid() * g.tanh()
    return o.sigmoid() * c.tanh(), c


def gru_step(x, h, wi, wh, bi, bh):
    ir, iz, inn = F.linear(x, wi, bi).chunk(3, -1)
    hr, hz, hn = F.linear(h, wh, bh).chunk(3, -1)
    r, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
    n = (inn + r * hn).tanh()
    return (1 - z) * n + z * h


def shift(y):
    a = F.pad(y[:, :-1], (1, 0), value=41)
    b = y.clone().scatter(1, (y != 0).sum(1, keepdim=True), 40)
    return a, b


def bahdanau(keys, query, valid, v):
    e = v(torch.tanh(keys + query[:, None])).squeeze(-1)
    return e.masked_fill(~valid, float("-inf")).softmax(-1)


def multihead(x, qkv, out, heads, allowed):
    b, t, d = x.shape
    q, k, v = qkv(x).reshape(b, t, 3, heads, d // heads).permute(2, 0, 3, 1, 4).unbind(0)
    z = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    return out(z.transpose(1, 2).reshape(b, t, d))


def block(x, attend, ff, norm1, norm2):
    x = x + attend(norm1(x))
    return x + ff(norm2(x))


def greedy(step, batch, limit, device):
    ids = torch.empty(batch, 0, dtype=torch.long, device=device)
    done = torch.zeros(batch, dtype=torch.bool, device=device)
    for t in range(limit):
        nxt = (step(ids)[:, 1:].argmax(-1) + 1).masked_fill(done, 0)
        ids = torch.cat([ids, nxt[:, None]], 1)
        done = done | (nxt == 40)
    return ids


def top2(x, router, experts):
    scores, idx = router(x).topk(2, -1)
    weights = scores.softmax(-1)
    y = torch.zeros_like(x)
    for i, expert in enumerate(experts):
        rows, cols = torch.where(idx == i)
        output = expert(x.index_select(0, rows))
        y = y.index_add(0, rows, output * weights[rows, cols, None])
    counts = F.one_hot(idx, len(experts)).sum((0, 1))
    return y, counts


def scan(u, dt, A, B, C):
    state = u.new_zeros(u.size(0), u.size(2), A.size(1))
    values = []
    for t in range(u.size(1)):
        delta = dt[:, t, :, None]
        decay = (delta * A).exp()
        state = decay * state + delta * u[:, t, :, None] * B[:, t, None, :]
        values.append((state * C[:, t, None, :]).sum(-1))
    return torch.stack(values, 1)
