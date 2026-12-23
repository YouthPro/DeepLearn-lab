"""命令行入口。运行 python lab.py --help 查看子命令。"""

import argparse, csv, sys, os
from pathlib import Path
import torch
from corpus import (
    ROOT,
    RUNS,
    PROFILES,
    PHONES,
    VERSION,
    Split,
    encode,
    decode,
    score,
    read,
    dump,
    write_csv,
    prepare,
    digest,
    meta,
)
from engine import train, init, environment, get_model, evaluate
from models import NAMES
from board import board
import student


def locate(name):
    path = Path(name)
    if not path.is_dir():
        path = RUNS / name
    if not (path / "dev.json").exists():
        raise ValueError("请提供含 dev.json 的运行目录")
    return path.resolve()


def final(paths, device):
    if (ROOT / "final" / "locked.json").exists():
        raise ValueError("本地留出评测已封存，请查看 final 文件夹")
    if len(paths) != 3:
        raise ValueError("请一次提交同一配置的 7、17、27 三次 cup 运行目录")
    inputs = []
    signature = None
    for p in paths:
        path = locate(p)
        m, c = get_model(path, device)
        if c["profile"] != "cup" or c["split"] != meta()["split"] or c["protocol"] != VERSION:
            raise ValueError("仅接受同一当前版本的 cup 正式运行")
        keys = ["model", "width", "lr", "active", "environment", "epochs", "batch"]
        s = [c[k] for k in keys] + [
            c["code"][k]
            for k in ["models.py", "engine.py", "corpus.py", "reference.py"]
            + (["student.py"] if c["active"] else [])
        ]
        if signature is not None and signature != s:
            raise ValueError("三个运行的模型、环境、配置和核心代码须一致")
        signature = s
        inputs.append((m, c, path))
    if sorted(c["seed"] for m, c, p in inputs) != [7, 17, 27]:
        raise ValueError("须齐备 7、17、27")
    dest = ROOT / "final"
    dest.mkdir(exist_ok=True)
    import json, statistics

    freeze = [
        dict(run=c["run"], seed=c["seed"], weights=digest(p / "best.pt")) for m, c, p in inputs
    ]
    with (dest / "locked.json").open("x", encoding="utf-8") as f:
        json.dump(freeze, f, indent=2)
    complete_final(inputs, dest)


def complete_final(inputs, dest):
    import statistics

    data = Split("holdout")
    scores = []
    for m, c, p in inputs:
        s, rows = evaluate(m, data, next(m.parameters()).device)
        scores.append(dict(seed=c["seed"], run=c["run"], **s))
        write_csv(
            dest / f"test_{c['seed']}.csv",
            [dict(word=r["word"], prediction=r["prediction"]) for r in rows],
        )
    summary = dict(
        runs=scores,
        per_mean=statistics.mean(s["per"] for s in scores),
        per_sd=statistics.stdev(s["per"] for s in scores),
        exact_mean=statistics.mean(s["exact"] for s in scores),
    )
    dump(dest / "report.json", summary)
    print(
        "留出集 PER %.3f ± %.3f%%，整词命中 %.3f%%"
        % (summary["per_mean"], summary["per_sd"], summary["exact_mean"])
    )


def recover(device):
    dest = ROOT / "final"
    if (dest / "report.json").exists() or not (dest / "locked.json").exists():
        raise ValueError("没有待恢复的封存评测")
    inputs = []
    for row in read(dest / "locked.json"):
        p = locate(row["run"])
        if digest(p / "best.pt") != row["weights"]:
            raise ValueError("权重已改变")
        m, c = get_model(p, device)
        inputs.append((m, c, p))
    complete_final(inputs, dest)


def rescore(path, profile):
    data = Split("dev", PROFILES[profile][1])
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["word"] for r in rows] != data.words:
        raise ValueError("单词或顺序不匹配，请核对预算档")
    preds = [[PHONES.index(i) for i in r["prediction"].split()] for r in rows]
    metrics, _ = score(data, preds)
    print(metrics)
    return metrics


def main():
    cli = argparse.ArgumentParser(description="SpeechLab · 拼写到发音")
    sub = cli.add_subparsers(dest="cmd", required=True)

    def add(name, help, dev=False):
        p = sub.add_parser(name, help=help)
        if dev:
            p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        return p

    add("doctor", "检查设备", True)
    add("prepare", "从本地原词典重建固定划分")
    add("check", "检查当前实现与全部模型的前后向", True)
    t = add("train", "训练并提交验证结果，自动更新榜单", True)
    t.add_argument("models", choices=NAMES, nargs="+")
    t.add_argument("--profile", choices=list(PROFILES), default="fast")
    t.add_argument("--seeds", nargs="+", type=int, default=[7])
    t.add_argument("--width", type=int, choices=[32, 64, 96, 128], default=64)
    t.add_argument("--lr", type=float, default=0.003)
    t.add_argument("--note", default="")
    t.add_argument("--ref", action="store_true", help="忽略 student.ACTIVE，运行参考基线")
    p = add("predict", "用最佳权重预测单词", True)
    p.add_argument("run")
    p.add_argument("words", nargs="+")
    add("board", "更新本地验证榜单")
    s = add("score", "独立复核验证集 submission.csv")
    s.add_argument("csv")
    s.add_argument("--profile", choices=list(PROFILES), default="fast")
    p = add("final", "锁定三个种子后仅做一次留出评测", True)
    p.add_argument("runs", nargs=3)
    add("recover", "仅恢复被中断的封存评测", True)
    args = cli.parse_args()
    if args.cmd == "doctor":
        d = init(args.device)
        print(environment(d))
        print("GPU available:", torch.cuda.is_available())
        print("Active:", student.ACTIVE)
        print("Data:", meta()["eligible"])
    elif args.cmd == "prepare":
        print(prepare())
    elif args.cmd == "check":
        from checks import check

        check(init(args.device))
    elif args.cmd == "board":
        board()
    elif args.cmd == "train":
        if args.ref:
            student.ACTIVE = set()
        if not 0 < args.lr < 1:
            raise ValueError("learning rate should be within (0,1)")
        if not args.ref and student.ACTIVE:
            from checks import check

            check(init(args.device))
        for seed in args.seeds:
            for name in args.models:
                train(name, args.profile, seed, args.device, args.width, args.lr, args.note)
                board()
    elif args.cmd == "score":
        rescore(args.csv, args.profile)
    elif args.cmd == "predict":
        device = init(args.device)
        model, cfg = get_model(locate(args.run), device)
        x = encode([s.lower() for s in args.words]).to(device)
        with torch.inference_mode():
            for w, ids in zip(args.words, model.unpack(model.tokens(x))):
                print(w, "->", decode(ids))
    elif args.cmd == "final":
        final(args.runs, init(args.device))
    elif args.cmd == "recover":
        recover(init(args.device))


if __name__ == "__main__":
    main()
