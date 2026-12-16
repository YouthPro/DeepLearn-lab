"""只给输入和参数。手算题与交互页使用相同数据。"""
import torch

DTYPE = torch.float64


def grid(groups=2):
    c = torch.arange(4)[:, None, None]
    h = torch.arange(5)[None, :, None]
    w = torch.arange(7)[None, None, :]
    x = ((2 * c + 3 * h + w) % 7 - 3).unsqueeze(0).to(DTYPE)
    o = torch.arange(8)[:, None, None, None]
    q = torch.arange(4 // groups)[None, :, None, None]
    r = torch.arange(2)[None, None, :, None]
    s = torch.arange(3)[None, None, None, :]
    weight = ((o + q + 2 * r + s) % 5 - 2).to(DTYPE)
    bias = torch.arange(8, dtype=DTYPE) - 3
    return x, weight, bias, dict(stride=(2, 2), padding=(1, 1), dilation=(2, 1), groups=groups)


# 名称、阶段、NCHW、Cout、核、步幅、填充、膨胀、组数、有无偏置
CASES = [
    ("asymmetric", "basic", (1, 2, 4, 5), 3, (2, 3), 1, 0, 1, 1, True),
    ("pointwise", "basic", (2, 3, 3, 4), 5, (1, 1), 1, 0, 1, 1, False),
    ("stride_floor", "basic", (1, 2, 6, 8), 2, (3, 3), (2, 3), (1, 0), 1, 1, True),
    ("dilated", "basic", (1, 2, 6, 7), 2, (2, 3), (1, 2), (0, 1), (2, 2), 1, False),
    ("exact_fit", "basic", (1, 1, 3, 4), 1, (3, 4), 1, 0, 1, 1, True),
    ("padded_zeros", "basic", (1, 2, 2, 2), 2, (1, 1), 1, 1, 1, 1, True),
    ("grouped_pair", "group", (2, 4, 5, 6), 6, (3, 2), (2, 1), (1, 0), (1, 2), 2, True),
    ("grouped_1x1", "group", (1, 6, 3, 4), 9, (1, 1), 1, 0, 1, 3, False),
    ("depthwise_m1", "group", (1, 3, 4, 6), 3, (3, 3), 1, 1, 1, 3, False),
    ("depthwise_m2", "group", (1, 3, 5, 5), 6, (2, 3), (2, 1), (1, 0), (2, 1), 3, True),
]


def tensors(case, seed):
    name, stage, shape, cout, kernel, stride, padding, dilation, groups, bias = case
    rng = torch.Generator().manual_seed(seed)
    def rnd(*dims):
        return torch.randn(*dims, generator=rng, dtype=DTYPE)
    return (rnd(*shape), rnd(cout, shape[1] // groups, *kernel),
            rnd(cout) if bias else None,
            dict(stride=stride, padding=padding, dilation=dilation, groups=groups))
