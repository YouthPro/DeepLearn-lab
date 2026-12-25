"""DL04 感受野。只改本文件的三个 TODO。先独立做，再对照 reference。
所有坐标从 0 开始。单轴每层用 (k, s, p, d) 表示，layers 从输入排到输出。
本课处理合法、非空、对称零填充的卷积。单点实验不需要梯度。
"""

import torch


def geometry(layers):
    """返回整数三元组 (r, j, left)。
    r 是含两端的理论跨度，j 是相邻输出映射到原输入的间隔，
    left 是最终输出下标 0 的理论左端点，允许为负数，不裁剪。
    """
    r, j, left = 1, 1, 0
    for layer in layers:
        k, s, p, d = layer
        r = r + (k - 1) * d * j
        left = left - p * j
        j = j * s
    # TODO 1：按输入到输出的顺序扫描。留意何时才能更新 j。
    return r, j, left


def trace(length, layers, out_index):
    """返回实际输入下标的 set[int]。只考虑架构上的连接，不看权重。
    length 是原图在这个轴上的长度，out_index 是最后一层的合法下标。
    需要逐层排除补零区。不能直接将整个外框转成集合。
    """
    cur_len = length
    L_in = []
    for layer in layers:
        k, s, p, d = layer
        L_in.append(cur_len)
        L_out = (cur_len + 2 * p - d * (k - 1) - 1) // s + 1
        cur_len = L_out

    active = {out_index}
    for layer, Length in reversed(list(zip(layers, L_in))):
        k, s, p, d = layer
        prev_active = set()
        for u in active:
            for m in range(k):
                pos = u * s - p + m * d
                if 0 <= pos < Length:
                    prev_active.add(pos)
        active = prev_active
    return active


@torch.no_grad()
def probe(forward, x, target):
    """返回二维 float64 张量，记录每个输入像素加 1 后目标值的有符号变化。
    x 为 [1,1,H,W]，target 是输出的 (row,col)。forward 接收 NCHW，
    返回 [N,1,Hout,Wout]。不能原地修改 x，不用 autograd。
    """
    h, w = x.shape[-2:]
    row, col = target

    base = forward(x)[0, 0, row, col]
    delta = x.new_zeros((h, w))
    for i in range(h):
        for j in range(w):
            x_pert = x.clone()
            x_pert[0, 0, i, j] += 1
            out = forward(x_pert)[0, 0, row, col]
            delta[i, j] = out - base
    return delta
