import torch
from torch import nn
from torch.nn import functional as F
import student
import reference as ref
from corpus import MAX_X, MAX_Y, BOS, EOS, SEP

NAMES = (
    "cnn",
    "rnn",
    "lstm",
    "gru",
    "seq",
    "bahdanau",
    "mha",
    "encoder",
    "mlm",
    "gpt",
    "moe",
    "ssm",
)
REC = ("rnn", "lstm", "gru")


def impl(name):
    return getattr(student if name in student.ACTIVE else ref, name)


def recurrent(rnn, x, mask, kind):
    """快速路径使用框架双向层。开启自己的单步后，以同一组参数双向展开并跳过右侧填充。"""
    if kind + "_step" not in student.ACTIVE:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False
        )
        out, last = rnn(packed)
        out = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=x.size(1)
        )[0]
        if kind == "lstm":
            last = last[0]
        return out, torch.cat([last[0], last[1]], -1)
    fn = impl(kind + "_step")
    results = []
    ends = []
    for reverse in [False, True]:
        suffix = "_reverse" if reverse else ""
        args = [
            getattr(rnn, k + "_l0" + suffix)
            for k in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"]
        ]
        h = x.new_zeros(x.size(0), rnn.hidden_size)
        c = torch.zeros_like(h)
        steps = []
        for j in reversed(range(x.size(1))) if reverse else range(x.size(1)):
            valid = mask[:, j, None]
            if kind == "lstm":
                ht, ct = fn(x[:, j], (h, c), *args)
                c = torch.where(valid, ct, c)
            else:
                ht = fn(x[:, j], h, *args)
            h = torch.where(valid, ht, h)
            steps.append(h * valid)
        results.append(torch.stack(steps[::-1] if reverse else steps, 1))
        ends.append(h)
    return torch.cat(results, -1), torch.cat(ends, -1)


class Net(nn.Module):
    def __init__(self, name, d=64):
        super().__init__()
        self.name = name
        self.d = d
        self.is_ctc = name not in ("seq", "bahdanau", "gpt", "moe")
        if name not in NAMES:
            raise ValueError(name)
        self.emb = nn.Embedding(27 if name != "mlm" else 28, d, padding_idx=0)
        if name in REC or name in ("seq", "bahdanau"):
            typ = {"rnn": nn.RNN, "lstm": nn.LSTM}.get(name, nn.GRU)
            self.rec = typ(d, d // 2, batch_first=True, bidirectional=True)
        if name == "cnn":
            self.cnn = nn.Sequential(
                nn.Conv1d(d, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, d, 3, padding=1)
            )
        if self.is_ctc:
            self.classify = nn.Linear(d, 2 * 40)
        if name not in REC and name != "cnn":
            self.extra()

    def loss(self, x, y):
        if self.is_ctc:
            logits, aux = self.ctc(x)
            # 只把实际字母对应的帧送入 CTC。0 是路径空白。
            return (
                F.ctc_loss(
                    logits.log_softmax(-1).transpose(0, 1),
                    y,
                    (x != 0).sum(1) * 2,
                    (y != 0).sum(1),
                    blank=0,
                )
                + aux
            )
        return self.ar_loss(x, y)

    def ctc(self, x):
        mask = x.ne(0)
        z = self.emb(x)
        aux = 0.0
        if self.name in REC:
            z, _ = recurrent(self.rec, z, mask, self.name)
        elif self.name == "cnn":
            z = impl("residual")(z, self.cnn(z.transpose(1, 2)).transpose(1, 2)).relu()
        else:
            z, aux = self.features(x, z, mask)
        return self.classify(z).reshape(len(x), -1, 40), aux

    def tokens(self, x):
        if self.is_ctc:
            ids = self.ctc(x)[0].argmax(-1)
            ids = ids.masked_fill(~x.ne(0).repeat_interleave(2, 1), 0)
            return ids.masked_fill(ids == F.pad(ids[:, :-1], (1, 0)), 0)
        return self.generate(x)

    def unpack(self, tokens):
        rows = tokens.tolist()
        if self.is_ctc:
            return [[j for j in r if j] for r in rows]
        return [[j for j in (r[: r.index(EOS)] if EOS in r else r) if j] for r in rows]

    def extra(self):
        d = self.d
        n = self.name
        if n in ("seq", "bahdanau", "gpt", "moe"):
            self.tgt = nn.Embedding(43, d, padding_idx=0)
            self.out = nn.Linear(d, 41)
        if n in ("seq", "bahdanau"):
            self.decoder = nn.GRUCell(2 * d, d)
            if n == "bahdanau":
                self.k = nn.Linear(d, d)
                self.q = nn.Linear(d, d)
                self.v = nn.Linear(d, 1, bias=False)
        elif n == "ssm":
            self.ssm = Selective(d)
        else:
            self.pos = nn.Parameter(torch.randn(1, MAX_X + MAX_Y, d) * 0.05)
            if n == "mlm":
                self.restore = nn.Linear(d, 27)
            self.blocks = nn.ModuleList(
                [
                    Layer(d, only_attn=n == "mha", moe=n == "moe")
                    for _ in range(1 if n == "mha" else 2)
                ]
            )
            self.norm = nn.LayerNorm(d)

    def transformer(self, z, valid, causal):
        t = z.shape[1]
        allowed = valid[:, None, None, :]
        if causal:
            allowed = (
                allowed & torch.ones(t, t, device=z.device, dtype=torch.bool).tril()
            )
        h = z + self.pos[:, :t]
        for b in self.blocks:
            h = b(h, allowed, valid)
        return self.norm(h)

    def features(self, x, z, valid):
        if self.name == "ssm":
            return self.ssm(z) * valid.unsqueeze(-1), 0.0
        h = self.transformer(z, valid, False)
        if self.name == "mlm" and self.training:
            masked = (torch.rand_like(x, dtype=torch.float) < 0.15) & valid
            damaged = self.emb(x.masked_fill(masked, 27))
            pred = self.restore(self.transformer(damaged, valid, False))
            aux = F.cross_entropy(
                pred.flatten(0, 1),
                x.masked_fill(~masked, 0).flatten(),
                ignore_index=0,
                reduction="sum",
            ) / masked.sum().clamp_min(1)
            return h, 0.2 * aux
        return h, 0.0

    def encode_seq(self, x):
        valid = x.ne(0)
        memory, h = recurrent(self.rec, self.emb(x), valid, "gru")
        keys = self.k(memory) if self.name == "bahdanau" else None
        return h, (memory, h, valid, keys)

    def decode_one(self, prev, h, cache):
        memory, context, valid, keys = cache
        if keys is not None:
            weights = impl("bahdanau")(keys, self.q(h), valid, self.v)
            context = torch.bmm(weights[:, None], memory).squeeze(1)
        h = self.decoder(torch.cat([self.tgt(prev), context], -1), h)
        return self.out(h), h

    def gpt_logits(self, x, inputs):
        # 词源固定占 14 个位置，目标从分隔符开始。填充位置不可作 key。
        z = torch.cat([self.emb(x), self.tgt(inputs)], 1)
        valid = torch.cat([x.ne(0), inputs.ne(0)], 1)
        return self.out(self.transformer(z, valid, True)[:, x.shape[1] :])

    def ar_loss(self, x, y):
        inputs, target = impl("shift")(y)
        if self.name in ("seq", "bahdanau"):
            h, cache = self.encode_seq(x)
            scores = []
            for prev in inputs.unbind(1):
                s, h = self.decode_one(prev, h, cache)
                scores.append(s)
            logits = torch.stack(scores, 1)
        else:
            inputs = inputs.clone()
            inputs[:, 0] = SEP
            logits = self.gpt_logits(x, inputs)
        return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=0)

    def generate(self, x):
        if self.name in ("seq", "bahdanau"):
            h, cache = self.encode_seq(x)

            def step(prefix):
                nonlocal h
                prev = prefix[:, -1] if prefix.shape[1] else x.new_full((len(x),), BOS)
                scores, h = self.decode_one(prev, h, cache)
                return scores

        else:

            def step(prefix):
                inputs = F.pad(prefix, (1, 0), value=SEP)
                return self.gpt_logits(x, inputs)[:, -1]

        return impl("greedy")(step, len(x), MAX_Y, x.device)


class Layer(nn.Module):
    def __init__(self, d, only_attn=False, moe=False):
        super().__init__()
        self.only = only_attn
        self.moe = moe
        self.qkv = nn.Linear(d, d * 3)
        self.out = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)

        def expert():
            return nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

        if not only_attn:
            self.norm2 = nn.LayerNorm(d)
            if moe:
                self.router = nn.Linear(d, 4)
                self.experts = nn.ModuleList([expert() for _ in range(4)])
            else:
                self.ff = expert()

    def forward(self, x, allowed, valid):
        def attn(z):
            return impl("multihead")(z, self.qkv, self.out, 4, allowed)

        if self.only:
            return x + attn(self.norm1(x))

        def feed(z):
            if not self.moe:
                return self.ff(z)
            vals, counts = impl("top2")(z[valid], self.router, self.experts)
            self.last_counts = counts.detach()
            result = torch.zeros_like(z)
            result[valid] = vals
            return result

        return impl("block")(x, attn, feed, self.norm1, self.norm2)


class Selective(nn.Module):
    """教学版 Mamba-1 风格单向块。逐步扫描，无融合内核。"""

    def __init__(self, d, state=8):
        super().__init__()
        self.state = state
        self.inp = nn.Linear(d, d * 2)
        self.conv = nn.Conv1d(d, d, 4, padding=3, groups=d)
        self.proj = nn.Linear(d, d + 2 * state)
        self.log_A = nn.Parameter(
            torch.arange(1, state + 1).float().log().expand(d, -1).clone()
        )
        self.skip = nn.Parameter(torch.ones(d))
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        u, g = self.inp(self.norm(x)).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2))
        dt, B, C = self.proj(u).split([u.size(-1), self.state, self.state], -1)
        y = impl("scan")(u, F.softplus(dt), -self.log_A.exp(), B, C)
        return x + self.out((y + self.skip * u) * F.silu(g))
