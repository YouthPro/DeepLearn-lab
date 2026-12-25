"""课设统一入口。训练只使用 train 和 dev。所有结果分批保存，避免覆盖。"""

import argparse
import math
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from corpus import (
    BATCH,
    PHONES,
    PROFILES,
    ROOT,
    RUNS,
    VERSION,
    Split,
    decode,
    digest,
    dump,
    encode,
    meta,
    read,
    score,
    write_csv,
)
from evidence import curves, summarize
from model import VARIANTS, Pronouncer, ctc_loss, decode_rows, greedy


def environment(d):
    return dict(
        system=platform.platform(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=str(d),
        accelerator=torch.cuda.get_device_name() if d.type == "cuda" else platform.machine(),
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
    )


def sync(d):
    if d.type == "cuda":
        torch.cuda.synchronize(d)


def doctor(d):
    print(environment(d))
    train, dev = Split("train"), Split("dev")
    assert not set(train.words).intersection(dev.words)
    print(VERSION, len(train), "train |", len(dev), "dev")
    x, y = train.x[:4].to(d), train.y[:4].to(d)
    for name in VARIANTS:
        torch.manual_seed(7)
        net = Pronouncer(name).to(d)
        net.eval()
        with torch.no_grad():
            z, parts = net(x, inspect=True)
            assert z.shape == (4, 28, 40)
            torch.testing.assert_close(z, net(x), atol=2e-5, rtol=2e-4)
            for i, length in enumerate(x.ne(0).sum(1).tolist()):
                short = net(x[i : i + 1, :length])
                torch.testing.assert_close(z[i, : 2 * length], short[0], atol=2e-5, rtol=2e-4)
                a = parts["attention"]
                if a is not None:
                    valid = a[i, :, :length]
                    assert not torch.count_nonzero(valid[:, :, length:])
                    torch.testing.assert_close(valid.sum(-1), torch.ones_like(valid.sum(-1)))
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        old = net.head.weight.detach().clone()
        loss = ctc_loss(net(x), x, y)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        assert not torch.equal(old, net.head.weight)
        print(f"PASS {name}  {VARIANTS[name]}  |  前向、PAD、CTC、自动更新")
    fake = torch.nn.functional.one_hot(torch.tensor([[7, 7, 0, 7, 0, 8, 2, 2]]), 40).float()
    assert decode_rows(greedy(fake, torch.tensor([[1, 2, 3, 0]]))) == [[7, 7, 8]]
    print("PASS 重复音素、blank 和尾部 PAD")


@torch.inference_mode()
def evaluate(model, data, d):
    model.eval()
    predictions = []
    for x in data.x.split(BATCH):
        x = x.to(d)
        predictions.extend(decode_rows(greedy(model(x), x)))
    return score(data, predictions)


@torch.inference_mode()
def speed(model, dev, d):
    model.eval()
    x = dev.x[:64].to(d)
    for _ in range(5):
        greedy(model(x), x)
        greedy(model(x[:1]), x[:1])
    times = []
    for i in range(100):
        row = x[i % 64 : i % 64 + 1]
        sync(d)
        start = time.perf_counter()
        greedy(model(row), row)
        sync(d)
        times.append((time.perf_counter() - start) * 1000)
    sync(d)
    start = time.perf_counter()
    for _ in range(20):
        greedy(model(x), x)
    sync(d)
    elapsed = time.perf_counter() - start
    return dict(p95_ms=float(np.percentile(times, 95)), words_s=20 * len(x) / elapsed)


def fit(args, d, root, train, dev, name, seed):
    torch.manual_seed(seed)
    net = Pronouncer(name, args.width).to(d)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    order = torch.Generator().manual_seed(seed + 101)
    tx, ty = train.x.to(d), train.y.to(d)
    history = []
    epochs = PROFILES[args.profile][2]
    folder = root / f"{name}_{seed}"
    folder.mkdir()
    best = math.inf
    peak = 0
    print(f"\n{name}  {VARIANTS[name]} | seed={seed} | {args.profile}", flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        if d.type == "cuda":
            torch.cuda.reset_peak_memory_stats(d)
        sync(d)
        start = time.perf_counter()
        losses = []
        indices = torch.randperm(len(train), generator=order).to(d)
        for idx in indices.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            frames = net(tx[idx])
            loss = ctc_loss(frames, tx[idx], ty[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.detach())
        sync(d)
        secs = time.perf_counter() - start
        if d.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(d))
        value = torch.stack(losses).mean().item()
        if not math.isfinite(value):
            raise ValueError("出现无效 loss，请核对学习率和输入长度")
        scores, _ = evaluate(net, dev, d)
        history.append(
            dict(epoch=epoch, loss=value, per=scores["per"], exact=scores["exact"], train_s=secs)
        )
        write_csv(folder / "epochs.csv", history)
        print(
            f"{epoch:02}/{epochs}  loss {value:.4f}  dev PER {scores['per']:.2f}%  exact {scores['exact']:.2f}%  {secs:.2f}s",
            flush=True,
        )
        if scores["per"] < best:
            best = scores["per"]
            best_epoch = epoch
            torch.save(net.state_dict(), folder / "best.pt")
    net.load_state_dict(torch.load(folder / "best.pt", map_location=d, weights_only=True))
    scores, rows = evaluate(net, dev, d)
    record = dict(
        model=name,
        seed=seed,
        best_epoch=best_epoch,
        per=scores["per"],
        exact=scores["exact"],
        short_per=scores["lengths"]["3-5"]["per"],
        long_per=scores["lengths"]["9-14"]["per"],
        params=sum(p.numel() for p in net.parameters()),
        train_s=sum(r["train_s"] for r in history),
        peak_mib=peak / 2**20 if d.type == "cuda" else None,
        **speed(net, dev, d),
    )
    dump(
        folder / "dev.json",
        dict(**record, lengths=scores["lengths"], weights=digest(folder / "best.pt")),
    )
    write_csv(folder / "predictions.csv", rows)
    curves(folder / "curves.svg", folder.name, history)
    print(
        f"最佳轮 {best_epoch} | PER {record['per']:.2f}% | P95 {record['p95_ms']:.2f} ms | {record['words_s']:.0f} 词/秒"
    )
    return record, rows


def train_all(args, d):
    n, m, epochs = PROFILES[args.profile]
    train, dev = Split("train", n), Split("dev", m)
    group = RUNS / (args.profile + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    group.mkdir(parents=True)
    print("实验目录", group, flush=True)
    src = group / "src"
    src.mkdir()
    for f in ROOT.glob("*.py"):
        shutil.copyfile(f, src / f.name)
    dump(
        group / "config.json",
        dict(
            **vars(args),
            batch=BATCH,
            train_n=n,
            dev_n=m,
            epochs=epochs,
            optimizer="AdamW",
            weight_decay=0.01,
            clip=1,
            protocol=VERSION,
            data=meta(),
            env=environment(d),
            code={p.name: digest(p) for p in src.glob("*.py")},
        ),
    )
    records, preds = [], {}
    for seed in args.seeds:
        for name in args.models:
            row, words = fit(args, d, group, train, dev, name, seed)
            records.append(row)
            preds[seed, name] = words
            summarize(group, records, preds)
    print("\n汇总", group / "summary.csv")
    print(
        "查看一个词：bash start.sh trace",
        (group / (f"{args.models[-1]}_{args.seeds[-1]}")).relative_to(ROOT.parent),
        "cat",
    )


@torch.inference_mode()
def trace(args, d):
    folder = Path(args.run).resolve()
    cfg = read(folder.parent / "config.json")
    info = read(folder / "dev.json")
    if digest(folder / "best.pt") != info["weights"]:
        raise ValueError("权重文件与记录不匹配")
    for name in ["model.py", "corpus.py"]:
        if cfg["code"][name] != digest(ROOT / name):
            raise ValueError("当前代码和训练版本不一致。请在副本中恢复本轮 src。")
    net = Pronouncer(info["model"], cfg["width"]).to(d).eval()
    net.load_state_dict(torch.load(folder / "best.pt", map_location=d, weights_only=True))
    word = args.word.lower()
    x = encode([word]).to(d)
    t = len(word)
    scores, parts = net(x, inspect=True)
    out = folder / ("trace_" + word)
    out.mkdir(exist_ok=True)
    for k in ["embedding", "encoded", "context", "features", "raw"]:
        np.savetxt(out / (k + ".csv"), parts[k][0, :t].cpu().numpy(), delimiter=",", fmt="%.9g")
    np.savetxt(out / "head_weight.csv", net.head.weight.cpu().numpy(), delimiter=",", fmt="%.9g")
    np.savetxt(out / "head_bias.csv", net.head.bias.cpu().numpy(), delimiter=",", fmt="%.9g")
    if parts["attention"] is not None:
        # 额外导出每头的 Q/K/V，便于用单个词核对点积和注意力权重。
        h = parts["encoded"][0, :t]
        qkv = torch.nn.functional.linear(h, net.attn.in_proj_weight, net.attn.in_proj_bias)
        heads = net.attn.num_heads
        q, k, v = (m.reshape(t, heads, -1).transpose(0, 1) for m in qkv.chunk(3, dim=-1))
        check = ((q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))).softmax(-1)
        torch.testing.assert_close(
            check, parts["attention"][0, :, :t, :t], rtol=0.002, atol=0.0005
        )
        for i, a in enumerate(parts["attention"][0]):
            for name, tensor in [("q", q), ("k", k), ("v", v)]:
                np.savetxt(
                    out / f"head_{i + 1}_{name}.csv",
                    tensor[i].cpu().numpy(),
                    delimiter=",",
                    fmt="%.9g",
                )
            np.savetxt(
                out / f"head_{i + 1}.csv", a[:t, :t].cpu().numpy(), delimiter=",", fmt="%.9g"
            )
    logit = scores[0, : 2 * t]
    np.savetxt(out / "logits.csv", logit.cpu().numpy(), delimiter=",", fmt="%.9g")
    p, ids = logit.softmax(-1).max(-1)
    write_csv(
        out / "path.csv",
        [
            dict(frame=j, letter_position=j // 2, top=PHONES[k], prob=prob)
            for j, (k, prob) in enumerate(zip(ids.tolist(), p.tolist()))
        ],
    )
    print(
        word, "|", decode(ids.tolist()), "->", decode(decode_rows(greedy(scores, x))[0]) or "空串"
    )
    print("已保存单词的前向数据", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("doctor")
    train = sub.add_parser("train")
    train.add_argument("models", nargs="+", choices=list(VARIANTS))
    train.add_argument("--profile", choices=list(PROFILES), default="fast")
    train.add_argument("--seeds", nargs="+", type=int, default=[7])
    train.add_argument("--lr", type=float, default=0.003)
    train.add_argument("--width", type=int, choices=[32, 64, 96, 128], default=64)
    show = sub.add_parser("trace")
    show.add_argument("run", help="含 best.pt 的模型目录，如 results/fast_日期时间/D_7")
    show.add_argument("word", nargs="?", default="cat")
    for cmd in (check, train, show):
        cmd.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = p.parse_args()
    if args.cmd == "train":
        if not 0 < args.lr < 1 or min(args.seeds) < 0 or max(args.seeds) > 2**31 - 1:
            p.error("学习率须在 (0,1) 内，种子须为 0 到 2^31-1 的整数")
        for seq in [args.models, args.seeds]:
            if len(seq) != len(set(seq)):
                p.error("同一组中不要重复填写模型或种子")
    torch.set_num_threads(2)
    d = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if d.type == "cuda" and not torch.cuda.is_available():
        p.error("此环境未检测到 CUDA。请先运行 bash start.sh doctor --device cpu。")
    if args.cmd == "doctor":
        doctor(d)
    elif args.cmd == "train":
        train_all(args, d)
    else:
        trace(args, d)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"运行失败  {exc}") from exc
