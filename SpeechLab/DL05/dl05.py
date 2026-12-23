"""DL05 的单次实验和两组对照。所有训练调用原版 SpeechLab 引擎。"""

import argparse
import csv
import shutil
import sys

import torch
import torch.nn.functional as F

import student
import engine
from board import board
from corpus import ROOT, RUNS, Split, encode, decode, read, write_csv
from compare import compare
from lab import rescore
from models import Net
from report import render


def intro(device, extra=()):
    print(engine.environment(device))
    tr, dev = Split("train", 4096), Split("dev", 512)
    assert not set(tr.words) & set(dev.words)
    print("PASS  fast 训练与验证划分", len(tr), len(dev))
    torch.manual_seed(7)
    net = Net("cnn", 64).to(device).eval()
    print("随机初始化的字符探针。先预测第一个 c 在哪一层开始不同。")
    with torch.inference_mode():
        words = ["cat", "cats", "city", *[w.lower() for w in extra]]
        x = encode(words).to(device)
        z = net.emb(x)
        direct = F.one_hot(x, num_classes=27).to(z.dtype) @ net.emb.weight
        torch.testing.assert_close(direct, z)
        hidden = net.cnn(z.transpose(1, 2)).transpose(1, 2)
        out = (z + hidden).relu()
        logits = net.classify(out).reshape(len(x), -1, 40)
        print("PASS  one-hot @ W 与查表一致，PAD 向量的范数", z[0, -1].norm().item())
        for k, v in [
            ("字母 ID", x),
            ("查表", z),
            ("卷积分支", hidden),
            ("合并与激活", out),
            ("帧分数", logits),
        ]:
            print(k, list(v.shape))
        for i, word in enumerate(words[1:], 1):
            print("cat vs", word, "第一个位置的最大绝对差")
            print(
                "  查表 %.6f  卷积后 %.6f  残差激活后 %.6f"
                % tuple((a[0, 0] - a[i, 0]).abs().max().item() for a in [z, hidden, out])
            )
        torch.testing.assert_close(out[0, 0], out[1, 0], atol=1e-5, rtol=1e-5)
        print("思考  把 cats 改成 cuts，哪个结果会变？")


def check(device):
    student.ACTIVE = {"residual"}
    torch.manual_seed(73)
    for mode in ("zero", "cancel", "random", "negative"):
        x = torch.randn(3, 8, 5, device=device, dtype=torch.float64).transpose(1, 2)
        if mode == "negative":
            x = -x.abs() - 1
        b = {
            "zero": torch.zeros_like(x),
            "cancel": -x,
            "random": torch.randn_like(x),
            "negative": -torch.ones_like(x),
        }[mode]
        x, b = x.detach().requires_grad_(), b.detach().requires_grad_()
        before = (x.detach().clone(), b.detach().clone())
        y = student.residual(x, b)
        if not torch.is_tensor(y):
            raise ValueError("必须返回一个张量")
        torch.testing.assert_close(x, before[0])
        torch.testing.assert_close(b, before[1])
        torch.testing.assert_close(y, sum(before))
        g = torch.randn_like(y)
        for grad in torch.autograd.grad(y, (x, b), g):
            torch.testing.assert_close(grad, g)
        print("PASS  前向、输入不被改写、两条梯度路径", mode)
    student.ACTIVE = {"plain", "residual"}
    torch.testing.assert_close(student.residual(x, b), b)
    student.ACTIVE = {"residual"}
    print("PASS  对照 A 已保留原卷积分支")
    # 同一网络与同一批样本下的真实输出检查
    m = Net("cnn").to(device)
    x = encode(["cat", "cats", "city", "phone"]).to(device)
    with torch.inference_mode():
        y = m.ctc(x)[0]
        student.ACTIVE = set()
        expected = m.ctc(x)[0]
        torch.testing.assert_close(y, expected)
    student.ACTIVE = {"residual"}
    print("PASS  student.residual 接入 CNN，输出形状", list(y.shape))


def ctc():
    for path, target in [
        ([], []),
        ([0, 0], []),
        ([7, 7], [7]),
        ([7, 7, 0, 7], [7, 7]),
        ([0, 1, 1, 3, 0, 3, 3], [1, 3, 3]),
        ([39, 0, 0, 39], [39, 39]),
    ]:
        actual = student.collapse(path.copy())
        if actual != target:
            raise ValueError(f"路径 {path}，你的输出 {actual}，预期 {target}")
    print("PASS  6 组 CTC 路径")


def train_one(profile, seed, device, variant):
    student.ACTIVE = {"A": {"residual", "plain"}, "B": {"residual"}, "ref": set()}[variant]
    print("DL05", variant, sorted(student.ACTIVE) or "reference", flush=True)
    folder = engine.train(
        "cnn",
        profile,
        seed,
        device.type,
        64,
        0.003,
        {"A": "A  无捷径", "B": "B  手写残差", "ref": "B  参考残差"}[variant],
    )
    for name in ("dl05.py", "report.py", "compare.py"):
        shutil.copyfile(ROOT / name, folder / "src" / name)
    stats = rescore(folder / "submission.csv", profile)
    if stats != {k: read(folder / "dev.json")[k] for k in stats}:
        raise RuntimeError("提交文件的独立评分不一致")
    print("PASS  已从 submission.csv 重算成绩")
    return folder


@torch.inference_mode()
def trace(path, device, words):
    model, cfg = engine.get_model(path, device)
    ids = encode(words).to(device)
    raw = model.ctc(ids)[0].argmax(-1).tolist()
    outs = model.unpack(model.tokens(ids))
    rows = []
    for word, frames, out in zip(words, raw, outs):
        kept = frames[: 2 * len(word)]
        rows.append(dict(word=word, frames=decode(kept), prediction=decode(out)))
        print(word, "  ", decode(kept), "  ->  ", decode(out))
    return rows


def pair(profile, seed, device, ref=False, reverse=False):
    # 控制随机初始化、训练顺序和优化超参数，两次从头训练。
    second = "ref" if ref else "B"
    order = [second, "A"] if reverse else ["A", second]
    paths = {k: train_one(profile, seed, device, k) for k in order}
    a, b = paths["A"], paths[second]
    board()
    diff = compare(a, b)
    folder = ROOT / "comparisons" / (a.name[-6:] + "-vs-" + b.name[-6:])
    with (folder / "words.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r["delta"] = int(r["delta"])
    examples = list(dict.fromkeys(["phone", rows[0]["word"], rows[-1]["word"]]))
    tracing = trace(b, device, examples)
    write_csv(folder / "trace.csv", tracing)
    result = render(a, b, folder, rows, diff, tracing)
    print("本次报告", result)
    return diff


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("intro", "check", "ctc", "demo", "run", "repeat", "cup", "trace")
    )
    p.add_argument("words", nargs="*")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    d = engine.init(args.device)
    if args.action == "intro":
        intro(d, args.words)
    elif args.action == "check":
        check(d)
    elif args.action == "ctc":
        ctc()
    elif args.action == "trace":
        last = ROOT / "latest.json"
        if not last.exists():
            raise ValueError("请先运行 run 或 demo")
        trace(
            RUNS / read(last)["after"],
            d,
            [w.lower() for w in args.words] or ["phone", "cat", "cats", "city"],
        )
    elif args.action == "demo":
        pair("fast", 7, d, ref=True)
    else:
        check(d)
        if args.action == "cup":
            for seed in (7, 17, 27):
                train_one("cup", seed, d, "B")
                board()
            print("cup 仅为 B 的三种子验证成绩。比较 A 与 B 请使用 fast。")
        elif args.action == "repeat":
            results = [pair("fast", s, d, reverse=(s == 17)) for s in (7, 17, 27)]
            write_csv(
                ROOT / "repeat.csv", [dict(seed=s, **r) for s, r in zip((7, 17, 27), results)]
            )
            print(
                "三个种子的 B-A 平均 PER 差值 %.3f 个百分点"
                % (sum(r["delta_per_pp"] for r in results) / 3)
            )
        else:
            pair("fast", 7, d)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, ValueError, RuntimeError) as exc:
        print("未通过", str(exc) or "检查数据和输入", file=sys.stderr)
        sys.exit(1)
