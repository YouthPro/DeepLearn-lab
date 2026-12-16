"""DL 02 | 只改这个文件的四处 TODO。先完成 1 和 2，再做 3 和 4。
契约：实数、NCHW、非空、零填充，stride/padding/dilation 传整数或二元组。
测试只提供合法形状。允许基本张量运算，不调用任何现成卷积、unfold 或 im2col。
"""

from itertools import product


def pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def output_hw(hw, kernel, stride=1, padding=0, dilation=1):
    """给定 (H, W)、核大小及采样参数，返回整数二元组 (Ho, Wo)。"""
    h, w = hw
    kh, kw = pair(kernel)
    sh, sw = pair(stride)
    ph, pw = pair(padding)
    dh, dw = pair(dilation)
    # TODO 1 从最后一个合法窗口推导，注意不能向上取整。
    oh = (h + 2 * ph - (1 + (kh - 1) * dh)) // sh + 1
    ow = (w + 2 * pw - (1 + (kw - 1) * dw)) // sw + 1
    return (oh, ow)


def pixel(x, weight, bias, index, stride, padding, dilation, groups):
    """只算一个标量 y[n,o,i,j]。这里三个空间参数都已经转为二元组。"""
    n, o, i, j = index
    _, cin, h, w = x.shape
    cout, channels_per_group, kh, kw = weight.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    # TODO 2 分两步写。先让 groups=1 跑通，再分清全局输入通道和组内下标。
    # 注意：负索引在 Python 里会从末尾取值，访问前先检查边界。
    # bias 可能为 None。不要原地修改 bias[o] 或 x。

    g = o // (cout // groups)

    acc = x.new_zeros(())
    for q in range(channels_per_group):
        for r in range(kh):
            ar = i * sh - ph + r * dh
            if not (0 <= ar < h):
                continue
            for s in range(kw):
                bs = j * sw - pw + s * dw
                if 0 <= bs < w:
                    acc = (
                        acc
                        + weight[o, q, r, s] * x[n, g * channels_per_group + q, ar, bs]
                    )
    if bias is not None:
        acc = acc + bias[o]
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
    """dw: [m*Cin, 1, Kh, Kw]，pw: [Cout, m*Cin, 1, 1]。中间无激活。"""
    ydw = manual_conv2d(x, dw, b_dw, stride, padding, dilation, groups=x.shape[1])
    end = manual_conv2d(ydw, pw, b_pw)

    return end


def cost(cin, cout, kernel, out_hw, groups=1, bias=False, batch=1):
    """单层卷积。返回 (含可选偏置的参数量, 整批MACs)，偏置加法不计入MAC。"""
    kh, kw = pair(kernel)
    oh, ow = out_hw
    params = (cin // groups) * kh * kw * cout + (cout if bias else 0)
    macs = batch * cout * oh * ow * (cin // groups) * kh * kw
    return params, macs
