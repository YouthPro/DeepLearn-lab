"""课设模型。先看 forward。B/C/D 只换注意力分支，其余共享同一套结构。"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

VARIANTS = {"A": "BiRNN", "B": "BiLSTM", "C": "BiLSTM + 1 head", "D": "BiLSTM + 4 heads"}


class Pronouncer(nn.Module):
    def __init__(self, variant="B", width=64):
        super().__init__()
        if variant not in VARIANTS or width % 4:
            raise ValueError("模型应为 A/B/C/D，宽度须为 4 的倍数")
        self.variant = variant
        self.embedding = nn.Embedding(27, width, padding_idx=0)
        recurrent = nn.RNN if variant == "A" else nn.LSTM
        self.encoder = recurrent(width, width // 2, batch_first=True, bidirectional=True)
        # 先创建所有共用层，相同种子下 B/C/D 的共用权重初值一致。
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 80)
        heads = {"C": 1, "D": 4}.get(variant)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True) if heads else None

    def forward(self, x, *, inspect=False):
        valid = x.ne(0)
        emb = self.embedding(x)  # [B,T,D]
        lengths = valid.sum(1).cpu()
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.encoder(packed)
        h, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        context = torch.zeros_like(h)
        weights = None
        if self.attn is not None:
            # True 表示该 key 是 PAD。每个真实 query 只读取真实字母。
            context, weights = self.attn(
                h, h, h, key_padding_mask=~valid, need_weights=inspect, average_attn_weights=False
            )
        z = self.norm(h + context).masked_fill(~valid.unsqueeze(-1), 0.0)
        raw = self.head(z)  # [B,T,80]
        frames = raw.reshape(x.size(0), -1, 40)  # [B,2T,40]
        if inspect:
            return frames, dict(
                embedding=emb, encoded=h, context=context, features=z, raw=raw, attention=weights
            )
        return frames


def ctc_loss(frames, x, y):
    # 标准 PyTorch 自动求导。目标音素不含 blank，尾部 0 由长度排除。
    logp = frames.log_softmax(dim=-1).transpose(0, 1)
    return nn.functional.ctc_loss(logp, y, 2 * x.ne(0).sum(1), y.ne(0).sum(1), blank=0)


def greedy(frames, x):
    ids = frames.argmax(-1)
    valid = x.ne(0).repeat_interleave(2, dim=1)
    prev = nn.functional.pad(ids[:, :-1], (1, 0), value=0)
    return ids.masked_fill(~valid | ids.eq(prev), 0)


def decode_rows(tokens):
    return [[p for p in row if p] for row in tokens.tolist()]
