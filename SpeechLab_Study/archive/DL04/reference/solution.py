"""DL04 参考答案。建议先用手算验证小例子，再运行 python check.py all --ref。"""
import torch


def geometry(layers):
    r, j, left = 1, 1, 0
    for k, s, p, d in layers:
        r += (k - 1) * d * j
        left -= p * j
        j *= s
    return r, j, left


def trace(length, layers, out_index):
    history = []
    for k, s, p, d in layers:
        history.append((length, k, s, p, d))
        length = (length + 2*p - d*(k - 1) - 1) // s + 1
    indices = {out_index}
    for size, k, s, p, d in reversed(history):
        previous = set()
        for t in indices:
            for q in range(k):
                u = t*s - p + q*d
                if 0 <= u < size:
                    previous.add(u)
        indices = previous
    return indices


@torch.no_grad()
def probe(forward, x, target):
    h, w = x.shape[-2:]
    row, col = target
    delta = x.new_zeros((h, w))
    baseline = forward(x)[0, 0, row, col]
    for u in range(h):
        for v in range(w):
            changed = x.clone()
            changed[0, 0, u, v] += 1
            delta[u, v] = forward(changed)[0, 0, row, col] - baseline
    return delta
