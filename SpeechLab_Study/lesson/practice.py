"""今天只改这两个函数。先写出 cat 的预期形状，再执行 bash start.sh check。"""

import torch


def to_frames(raw: torch.Tensor) -> torch.Tensor:
    """输入 [B, T, 80]，输出 [B, 2*T, 40]，不改变分数的先后顺序。
    每个字母位置的前 40 个分数放入第一帧，后 40 个放入第二帧。
    不要写死批大小 B、序列长 T，也不用 softmax。提示：raw.shape、reshape。
    """
    # TODO 1
    raise NotImplementedError


def valid_frames(x: torch.Tensor) -> torch.Tensor:
    """x 是字母 ID，形状 [B, T]。0 是右侧填充。返回形状 [B] 的整数张量。
    例如 [[3, 1, 20, 0], [3, 1, 20, 19]] 对应 [6, 8]。
    提示：先标记哪些字母不等于 0，再想清楚对哪一个维度求和。
    """
    # TODO 2
    raise NotImplementedError
