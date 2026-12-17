"""DL03 参考实现。按几何关系直接写入输出，无自动微分。"""
from itertools import product


def pair(value):
    return (value, value) if isinstance(value, int) else tuple(value)


def output_hw(hw, kernel, stride=1, padding=0, output_padding=0, dilation=1):
    def length(size, k, s, p, a, d):
        return (size - 1) * s - 2 * p + (k - 1) * d + 1 + a

    axes = zip(hw, pair(kernel), pair(stride), pair(padding),
               pair(output_padding), pair(dilation))
    return tuple(length(*axis) for axis in axes)


def write_patch(dst, value, kernel, ij, stride, padding, dilation):
    i, j = ij
    kh, kw = kernel.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    oh, ow = dst.shape
    for r, s in product(range(kh), range(kw)):
        u = i * sh - ph + r * dh
        v = j * sw - pw + s * dw
        if 0 <= u < oh and 0 <= v < ow:
            dst[u, v] += value * kernel[r, s]


def manual_conv_transpose2d(x, weight, bias=None, stride=1, padding=0,
                            output_padding=0, groups=1, dilation=1):
    stride, padding, dilation = map(pair, (stride, padding, dilation))
    n, cin, h, w = x.shape
    wc, local_out, kh, kw = weight.shape
    if cin != wc or groups <= 0 or cin % groups != 0:
        raise ValueError("请检查输入通道、权重和分组数")
    cout = local_out * groups
    oh, ow = output_hw((h, w), (kh, kw), stride, padding, output_padding, dilation)
    out = x.new_zeros((n, cout, oh, ow))
    for b, c in product(range(n), range(cin)):
        g = c // (cin // groups)
        for q, i, j in product(range(local_out), range(h), range(w)):
            o = g * local_out + q
            write_patch(out[b, o], x[b, c, i, j], weight[c, q],
                        (i, j), stride, padding, dilation)
    if bias is not None:
        out += bias.reshape(1, cout, 1, 1)
    return out
