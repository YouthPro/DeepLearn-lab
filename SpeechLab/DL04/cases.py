"""DL04 实验约定。层参数依次为核长 k、步幅 s、单侧填充 p、膨胀率 d。"""
from pathlib import Path
from datetime import datetime
import sys

try:
    import torch
    from torch.nn.functional import conv2d
except ImportError:
    sys.exit("此 Python 环境不能导入 torch。请切换到已有 PyTorch 的解释器。")

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
DT = torch.float64
BASE = (3,1,0,1)
FAST = (3,2,0,1)
DIL = (3,1,0,2)
PAD = (3,1,1,1)
# 标签、层、核内容。A-D 是必做对照，E-F 是机制检验。
EXPERIMENTS = [
  ("A", (BASE,BASE,BASE), "ones"),
  ("B", (FAST,BASE,BASE), "ones"),
  ("C", (BASE,DIL,BASE), "ones"),
  ("D", (DIL,DIL,DIL), "ones"),
  ("E", (BASE,BASE,FAST), "ones"),
  ("F", (BASE,BASE,BASE), "center"),
]


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def network(layers, mode="ones"):
    """固定标量单通道网络。沿两轴使用相同参数。无偏置、无随机性。"""
    ops = []
    for i,(k,s,p,d) in enumerate(layers):
        w = torch.ones(1,1,k,k,dtype=DT)
        if mode == "center":
            w.zero_()
            w[0,0,k//2,k//2] = 1
        elif mode == "signed":
            w = (torch.arange(k*k,dtype=DT).reshape_as(w)+i) % 5 - 2
        ops.append((w,s,p,d))

    def forward(z):
        for w,s,p,d in ops:
            z = conv2d(z,w,stride=s,padding=p,dilation=d)
        return z
    return forward
