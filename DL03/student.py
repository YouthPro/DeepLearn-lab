"""DL03 | 手写转置卷积前向。仅改本文件。Python 3.10+，CPU 实数 NCHW。
先做 TODO 1、2 和 3。groups 与 dilation 的综合案例在 extra 阶段。
请用基础张量操作，暂时不用框架卷积、fold、矩阵自动求导等捷径。
"""

from itertools import product


def pair(value):
    """允许整数或 (height, width) 二元组。"""
    return (value, value) if isinstance(value, int) else tuple(value)


def output_hw(hw, kernel, stride=1, padding=0, output_padding=0, dilation=1):
    """返回 (H_out, W_out)。输入合法，每轴 0 <= output_padding < stride。"""
    h, w = hw
    kh, kw = pair(kernel)
    sh, sw = pair(stride)
    ph, pw = pair(padding)
    ah, aw = pair(output_padding)
    dh, dw = pair(dilation)
    # TODO 1 先在纸上标出最后一个输入点写出的最远坐标。
    H_out = (h - 1) * sh - 2 * ph + ah + 1 + dh * (kh - 1)
    W_out = (w - 1) * sw - 2 * pw + aw + 1 + dw * (kw - 1)
    return (H_out, W_out)


def write_patch(dst, value, kernel, ij, stride, padding, dilation):
    """把一个输入标量的窗口累加到二维 dst。原地更新 dst，返回 None。
    ij 是该标量在粗网格的位置。三个空间参数均已转成二元组。
    """
    i, j = ij
    kh, kw = kernel.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    oh, ow = dst.shape
    # TODO 2 遍历核位置。先检查行列边界，再写入，注意窗口可能相交。
    for u in range(kh):
        r = i * sh + u * dh - ph
        if r < 0 or r >= oh:
            continue
        for v in range(kw):
            c = j * sw + v * dw - pw
            if c < 0 or c >= ow:
                continue
            dst[r, c] += value * kernel[u, v]


def manual_conv_transpose2d(
    x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1
):
    """x: (N, Cin, H, W)，weight: (Cin, Cout/groups, Kh, Kw)，bias: (Cout,) 或 None。"""
    stride, padding, dilation = map(pair, (stride, padding, dilation))
    n, cin, h, w = x.shape
    wc, local_out, kh, kw = weight.shape
    if cin != wc or groups <= 0 or cin % groups != 0:
        raise ValueError("请检查输入通道、权重和分组数")
    cout = local_out * groups
    oh, ow = output_hw((h, w), (kh, kw), stride, padding, output_padding, dilation)
    out = x.new_zeros((n, cout, oh, ow))
    # TODO 3 遍历样本、输入通道、空间坐标、组内输出通道。调用 write_patch。
    # 先写 groups=1，再考虑组的起点。bias 对每个输出位置只加一次。
    # 提示：用 product(range(...), range(...)) 代替多层缩进。
    local_in = cin // groups

    # 外层：处理前两个维度（样本 b、通道 c 和组内输出 q）
    for b, c, q in product(range(n), range(cin), range(local_out)):
        g = c // local_in
        o = g * local_out + q

        dst = out[b, o]  # 变成二维 (oh, ow)
        kernel = weight[c, q]  # 变成二维 (kh, kw)
        x_2d = x[b, c]  # 变成二维 (h, w)

        # 内层：只看后两个空间维度 (h, w)，逐点调用 write_patch
        for i, j in product(range(h), range(w)):
            write_patch(dst, x_2d[i, j], kernel, (i, j), stride, padding, dilation)

    if bias is not None:
        out += bias.reshape(1, -1, 1, 1)

    return out
