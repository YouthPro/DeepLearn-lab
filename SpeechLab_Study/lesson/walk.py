"""从 DL05 抽出 CNN 的前向过程。教学用 CPU 小批量，只看 3 个训练词。"""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from corpus import PHONES, Split, decode


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(27, 64, padding_idx=0)
        self.cnn = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=1)
        )
        self.head = nn.Linear(64, 80)

    def forward(self, x, show=False):
        emb = self.emb(x)
        branch = self.cnn(emb.transpose(1, 2)).transpose(1, 2)
        hidden = (emb + branch).relu()  # 你在 DL05 写的两路相加，外层再激活
        raw = self.head(hidden)
        frames = raw.reshape(x.size(0), -1, 40)
        if show:
            for name, data in [
                ("IDs", x),
                ("Embedding", emb),
                ("Conv1d x2", branch),
                ("Residual + ReLU", hidden),
                ("Linear", raw),
                ("Frames", frames),
            ]:
                print(f"{name:18} {list(data.shape)}")
            print("cat 的 c：第 0 帧第 0 类和第 1 帧第 0 类，分别来自 raw[0,0,0] 和 raw[0,0,40]")
            print("拆分前", raw[0, 0, [0, 40]].tolist(), "拆分后", frames[0, :2, 0].tolist())
        return frames


def samples():
    data = Split("train")
    words = ["cat", "through", "school"]
    idx = [data.words.index(word) for word in words]
    return words, data.x[idx], data.y[idx]


def collapse(ids):
    # 和你在 DL05 写的 collapse 相同。blank 也会隔断重复音素。
    result = []
    previous = None
    for current in ids:
        if current != previous and current != 0:
            result.append(current)
        previous = current
    return result


def objective(logits, x, y):
    logp = logits.log_softmax(dim=-1).transpose(0, 1)
    input_lengths = x.ne(0).sum(dim=1) * 2
    target_lengths = y.ne(0).sum(dim=1)
    return nn.CTCLoss(blank=0)(logp, y, input_lengths, target_lengths)


@torch.no_grad()
def observe(model, words, x, y):
    model.eval()
    logits = model(x, show=True)
    for i, word in enumerate(words):
        n = int(x[i].ne(0).sum())
        print(
            f"{word:8} 字母 {n} | 有效帧 {2 * n:2} / {logits.size(1)} | 目标 {decode(y[i][y[i] != 0].tolist())}"
        )
    print("送入 CTC 的 logp", list(logits.log_softmax(-1).transpose(0, 1).shape))
    print(f"随机初始化的 CTC loss = {objective(logits, x, y).item():.5f}")
    print("构造一条合法示例路径（不是模型预测）")
    toy = [PHONES.index(p) for p in ["K", "K", "_", "AE", "T", "T"]]
    print(decode(toy), " -> ", decode(collapse(toy)))
    print("下一步  只改 lesson/practice.py，执行 bash start.sh check")


def train_small_batch(model, words, x, y):
    print("只重复学习 3 个训练词，不计验证成绩。本演示不会写入 results。")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(1, 31):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = objective(logits, x, y)
        old = model.head.weight.detach().clone()
        loss.backward()  # PyTorch 自动计算梯度，此时参数值未更新
        if step == 1:
            print("backward 后权重有变化吗？", not torch.equal(old, model.head.weight))
        optimizer.step()
        if step == 1:
            print("step 后权重有变化吗？", not torch.equal(old, model.head.weight))
        if step in (1, 2, 5, 10, 20, 30):
            model.eval()
            with torch.no_grad():
                post = model(x)
                print(
                    f"step {step:2d}  loss  更新前 {loss.item():.5f}  更新后 {objective(post, x, y).item():.5f}"
                )
    for word, row, scores in zip(words, x, post):
        path = scores[: 2 * int(row.ne(0).sum())].argmax(-1).tolist()
        print(word, " | ", decode(path), " -> ", decode(collapse(path)) or "空串")
    print("请解释：同一批上的 loss 下降，为什么还需要 dev？")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(7)
    group = samples()
    network = TinyCNN()
    if sys.argv[1:] == ["step"]:
        train_small_batch(network, *group)
    else:
        observe(network, *group)
