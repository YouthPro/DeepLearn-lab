"""可复现的数字任务。只需 NumPy。源序列中的 0 是合法数字，不用它填充。"""
from hashlib import blake2s
from random import Random

import numpy as np

PAD, SEP, EOS, BOS, MASK = range(10, 15)
IGNORE = -100
VOCAB_SIZE = 15
GLYPHS = (
    "111101101101111", "010110010010111", "111001111100111", "111001111001111",
    "101101111001001", "111100111001111", "111100111101111", "111001010010010",
    "111101111101111", "111101111001111",
)


def glyph(digit, dx=0, dy=0):
    """9×9 单通道小图，正 x 向右，正 y 向下。"""
    if not (0 <= digit <= 9 and abs(dx) <= 3 and abs(dy) <= 2):
        raise ValueError("数字需为 0–9，|dx| ≤ 3，|dy| ≤ 2")
    x = np.zeros((9, 9), dtype=np.float32)
    x[2+dy:7+dy, 3+dx:6+dx] = np.array(list(GLYPHS[digit]), dtype=np.float32).reshape(5, 3)
    return x


def images(dx=0, dy=0):
    """返回 [10,1,9,9] 图像和 [10] 标签，用作成对平移探针。"""
    return np.stack([glyph(i, dx, dy) for i in range(10)])[:, None], np.arange(10)


def sequences(n=32, length=6, split="train", seed=42):
    """[n,length] 的数字。按内容散列固定分组，改变 seed 也不跨组。"""
    if not (1 <= n <= 100000 and 3 <= length <= 512 and split in ("train", "test")):
        raise ValueError("n 为 1–100000，length 为 3–512，split 为 train 或 test")
    rng, result, seen = Random(seed), [], set()
    for _ in range(max(500, 24*n)):
        row = tuple(rng.randrange(10) for _ in range(length))
        bucket = blake2s(bytes(row), digest_size=1).digest()[0] < 51
        if (split == "test") != bucket or row in seen:
            continue
        seen.add(row)
        result.append(row)
        if len(result) == n:
            return np.array(result, dtype=np.int64)
    raise ValueError("当前长度下可用的不同样本过少，请减少 n 或增大 length")


def _rows(rows):
    out = []
    for row in rows:
        a = np.asarray(row)
        if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu" or (a < 0).any() or (a > 9).any():
            raise ValueError("每行是一条非空的 0–9 整数序列")
        out.append(a.tolist())
    if not out:
        raise ValueError("至少需要一行")
    return out


def _pad(rows, fill):
    out = np.full((len(rows), max(map(len, rows))), fill, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


def seq2seq(rows):
    """返回源、有效源掩码（True 表示真实位置）、解码器输入和监督标签。"""
    rows = _rows(rows)
    src = _pad(rows, PAD)
    dec = _pad([[BOS] + row[::-1] for row in rows], PAD)
    labels = _pad([row[::-1] + [EOS] for row in rows], IGNORE)
    return src, src != PAD, dec, labels


def causal(rows):
    """GPT 训练用 x,y。标签已左移，交叉熵直接对齐。未来遮挡请自己实现。"""
    rows = _rows(rows)
    x = _pad([row + [SEP] + row[::-1] for row in rows], PAD)
    y = _pad([[IGNORE]*len(row) + row[::-1] + [EOS] for row in rows], IGNORE)
    return x, y


def exact_match(rows, outputs):
    """outputs 只含生成部分，必须在正确位置首次发出 EOS，之后可有填充。"""
    rows, outputs = _rows(rows), list(outputs)
    if len(rows) != len(outputs):
        raise ValueError("输入和输出的样本数不同")
    hits = 0
    for row, out in zip(rows, outputs):
        hits += list(out)[:len(row)+1] == row[::-1] + [EOS]
    return hits/len(rows)


def prefix_error(forward, tokens, cut):
    """改变 cut 及以后的真实数字，检查更早位置的 logits。forward 返回 NumPy [B,T,V]。"""
    a = np.asarray(tokens)
    if a.ndim != 2 or not 0 < cut < a.shape[1]:
        raise ValueError("输入应为 [B,T]，cut 需至少留出一个前缀位置与一个后缀位置")
    b = a.copy()
    suffix = b[:, cut:]
    keep = (suffix >= 0) & (suffix < 10)
    if not keep.any():
        raise ValueError("后缀没有可供替换的数字")
    suffix[keep] = (suffix[keep] + 1) % 10
    p, q = np.asarray(forward(a.copy())), np.asarray(forward(b))
    if p.shape != q.shape or p.ndim != 3 or p.shape[:2] != a.shape:
        raise ValueError("forward 应返回形状为 [B,T,V] 的数组")
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("模型输出出现非有限值")
    return float(np.max(np.abs(p[:, :cut].astype(float) - q[:, :cut].astype(float))))


if __name__ == "__main__":
    sample = [[2, 7, 4], [9, 0, 8, 1]]
    print("输入样本", sample)
    print("Seq2Seq 的源、有效掩码、解码器输入和标签", *seq2seq(sample), sep="\n")
    print("GPT 的输入与已移位标签", *causal(sample), sep="\n")
    print("整串正确率示例", exact_match(sample, [[4, 7, 2, EOS], [1, 8, 0, 9]]))
