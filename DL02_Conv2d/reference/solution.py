"""小张量教学参考实现。只做前向核对，不追求速度。"""
from itertools import product


def pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def output_hw(hw, kernel, stride=1, padding=0, dilation=1):
    def count(length, k, s, p, d):
        extent = 1 + (k - 1) * d
        return (length + 2 * p - extent) // s + 1
    axes = zip(hw, pair(kernel), pair(stride), pair(padding), pair(dilation))
    return tuple(count(*axis) for axis in axes)


def pixel(x, weight, bias, index, stride, padding, dilation, groups):
    n, o, i, j = index
    _, _, h, w = x.shape
    cout, local_channels, kh, kw = weight.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    group = o // (cout // groups)
    base = group * local_channels
    acc = x.new_zeros(()) if bias is None else bias[o].clone()
    for q, r, s in product(range(local_channels), range(kh), range(kw)):
        ih = i * sh - ph + r * dh
        iw = j * sw - pw + s * dw
        if 0 <= ih < h and 0 <= iw < w:
            acc = acc + x[n, base + q, ih, iw] * weight[o, q, r, s]
    return acc


def manual_conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """已搭好遍历输出的骨架。可以先自己默写一遍再对照。"""
    stride, padding, dilation = map(pair, (stride, padding, dilation))
    n_batch, cin, h, w = x.shape
    cout, local_channels, kh, kw = weight.shape
    if groups < 1 or cin != groups * local_channels or cout % groups:
        raise ValueError("分组或 weight 形状不合法")
    oh, ow = output_hw((h, w), (kh, kw), stride, padding, dilation)
    if min(oh, ow) <= 0:
        raise ValueError("窗口放不下")
    y = x.new_empty((n_batch, cout, oh, ow))
    for index in product(range(n_batch), range(cout), range(oh), range(ow)):
        y[index] = pixel(x, weight, bias, index, stride, padding, dilation, groups)
    return y


def separable(x, dw, pw, b_dw=None, b_pw=None, stride=1, padding=0, dilation=1):
    spatial = manual_conv2d(x, dw, b_dw, stride, padding, dilation, groups=x.shape[1])
    return manual_conv2d(spatial, pw, b_pw)


def cost(cin, cout, kernel, out_hw, groups=1, bias=False, batch=1):
    kh, kw = pair(kernel)
    oh, ow = out_hw
    weights = cout * (cin // groups) * kh * kw
    return weights + (cout if bias else 0), batch * oh * ow * weights
