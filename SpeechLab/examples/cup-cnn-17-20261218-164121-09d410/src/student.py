"""只在这里写自己的模块。默认用完整参考实现，逐项打开即可。
例如完成 rnn_step 后，改成 ACTIVE = {"rnn_step"}，运行 python lab.py check。
保持签名和返回值，先不要看 reference.py。训练代码自动接入已开启的函数。
"""

import torch
import torch.nn.functional as F

ACTIVE = set()


def residual(x, branch):
    """DL05。对齐等宽残差块，返回相加结果，先不做末端 ReLU。"""
    raise NotImplementedError


def rnn_step(x, h, wi, wh, bi, bh):
    """DL06。x [B,D]，h [B,H]，参数顺序同 PyTorch RNN，返回 tanh 后的 h。"""
    raise NotImplementedError


def lstm_step(x, state, wi, wh, bi, bh):
    """DL07。state=(h,c)，门顺序 i,f,g,o，返回 (新 h, 新 c)。"""
    raise NotImplementedError


def gru_step(x, h, wi, wh, bi, bh):
    """DL08。门顺序 r,z,n。遵循 PyTorch 的重置门位置，返回新 h。"""
    raise NotImplementedError


def shift(y):
    """DL09。输入为右侧填零的音素编号 [B,T]，每行至少留一个空位。
    返回两个 [B,T]，解码输入用 41 开始，目标在最后一个音素后放 40，其余补零。"""
    raise NotImplementedError


def bahdanau(keys, query, valid, v):
    """DL10。keys [B,S,D] 和 query [B,D] 已线性投影。v 是 D 到 1 的打分层。
    返回 [B,S]，只在 valid 为真的源位置归一化。"""
    raise NotImplementedError


def multihead(x, qkv, out, heads, allowed):
    """DL11。x [B,T,D]，qkv 为融合投影层，out 为输出层。
    allowed [B,1,T,T] 或 [B,1,1,T]，True 代表允许。返回 [B,T,D]。"""
    raise NotImplementedError


def block(x, attend, ff, norm1, norm2):
    """DL12。组装两条 Pre-LN 残差支路，attend 和 ff 均为单输入的可调用对象。"""
    raise NotImplementedError


def greedy(step, batch, limit, device):
    """DL13。step(prefix) 接受已生成的 [B,t]，返回 [B,41] logits。
    从空前缀开始，0 不可输出，40 是结束符。结束后补零，固定返回 [B,limit]，保留首个 40。"""
    raise NotImplementedError


def top2(x, router, experts):
    """DL14。x 为 [N,D] 有效行。只算每行选中的两个专家，返回 (混合输出, 各专家收到的行数)。"""
    raise NotImplementedError


def scan(u, dt, A, B, C):
    """DL15。u,dt [N,T,D]，A [D,H] 为负，B,C [N,T,H]。
    初值全零，按时刻做选择性递推，返回 [N,T,D]。公式见 README。"""
    raise NotImplementedError
