"""DL05 只编辑这里。保存后执行 python dl05.py check，不需要手动打开 ACTIVE。"""

import torch
import torch.nn.functional as F

ACTIVE = set()  # dl05.py 会设置。保留这行，供原版 SpeechLab 读取。


def residual(x, branch):
    """必做。x 和 branch 是形状相同的 [B,T,D] 张量。
    branch 是两层卷积已经算好的输出。返回合并后、外层 ReLU 之前的张量。
    输入可能有负数或不连续。不能修改输入，不能切断任意一条梯度路径。
    """
    if "plain" in ACTIVE:  # 对照 A 关闭捷径，勿改
        return branch

    return x + branch


def collapse(path):
    """选做。path 是有效帧的非负整数列表，0 表示 blank。返回音素编号列表。
    [7, 7, 0, 7] 应得到 [7, 7]。保存后执行 python dl05.py ctc。
    这段只用于练习，比赛评分仍走统一解码器。
    """
    result = []
    prev = None
    for curr in path:
        if curr != prev:
            prev = curr
            if curr != 0:
                result.append(curr)
    return result


# 以下保留原项目的后续课程接口，今天不用动。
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
