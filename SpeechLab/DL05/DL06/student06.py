"""DL06 练习模板。请改 intro 自动创建的 student06.py，不用改本模板。"""

import torch
import torch.nn.functional as F


def rnn_step(x, h, wi, wh, bi, bh):
    """必做。返回单向 RNN 在本时间步更新后的状态，形状为 [B,H]。

    x [B,D]，h [B,H]。wi [H,D]，wh [H,H]，bi 和 bh 都是 [H]。
    使用两次线性变换和一次 tanh。前一个状态可以非零，D 不一定等于 H。
    这里不需要循环、转到 CPU、创建新参数或处理 PAD。
    """
    # TODO 1  用基本的张量运算写出本步更新，保留两条梯度通路。
    raise NotImplementedError("请完成 DL06/student06.py 的 rnn_step")


def masked_step(valid, previous, candidate):
    """选做。valid [B] 为布尔张量，其余两个输入均为 [B,H]。
    返回一对张量 (传给下一步的状态, 写入当前时间位置的输出)。
    有效位置接受新值。补齐位置保留旧状态，当前输出为零。
    不使用 Python 循环或原地操作。主榜使用 DL05 已有的变长处理。
    """
    # TODO 2  注意广播的维度。
    raise NotImplementedError("选做：完成 masked_step 后运行 mask")
