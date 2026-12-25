"""DL05 的 DL06 增量实验。请在 WSL2 Ubuntu 内运行。"""

import argparse
import csv
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime
import statistics as stats
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "DL05"
if not all(
    (BASE / name).is_file()
    for name in (
        "dl05.py",
        "models.py",
        "engine.py",
        "student.py",
        "../../data/manifest.json",
        "board.py",
        "compare.py",
    )
):
    raise SystemExit("目录不对。请保留同级的 DL05、DL06 和根目录的 data。")
sys.path.insert(0, str(BASE))
try:
    import torch
    import numpy as np
except ImportError as exc:
    raise SystemExit(f"当前 Python 缺少实验依赖。请激活 WSL 中的 PyTorch 环境。{exc}")
import engine, reference, student
from models import Net
from corpus import (
    RUNS,
    Split,
    PROFILES,
    VERSION,
    BATCH,
    digest,
    dump,
    read,
    write_csv,
    score,
    PHONES,
)
from board import board
from probes06 import check, path, mask_test, context, gradient_probe
from report06 import report


def setup():
    for src, target in (("exercise.py", "student06.py"), ("worksheet.txt", "notes06.txt")):
        try:
            with (HERE / target).open("xb") as f:
                f.write((HERE / src).read_bytes())
        except FileExistsError:
            pass
    if not hasattr(student, "rnn_step") or not hasattr(student, "ACTIVE"):
        raise ValueError(
            "DL05/student.py 缺少 rnn_step 或 ACTIVE 接口。保留你的文件，先从原包补回缺少的接口。"
        )
    if PROFILES["fast"] != (4096, 512, 5) or VERSION != "cmu39-v1" or BATCH != 128:
        raise ValueError("原项目的 fast 预算或协议已变，请用 DL05 默认设置。")


def load_student():
    import student06

    return student06


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify(p, dev):
    rows = read_csv(p / "submission.csv")
    if [r["word"] for r in rows] != dev.words:
        raise ValueError("验证词或行顺序不匹配")
    preds = [[PHONES.index(x) for x in r["prediction"].split()] for r in rows]
    metrics, canonical = score(dev, preds)
    saved = read(p / "dev.json")
    if any(saved[k] != v for k, v in metrics.items()):
        raise ValueError("提交复算不一致")
    return canonical


def candidate(p, seed, dev, d):
    """只接受符合本轮条件的残差版 B。按模型实际输出再次核验历史成绩。"""
    cfg = read(p / "config.json")
    want = dict(
        model="cnn",
        batch=128,
        profile="fast",
        width=64,
        lr=0.003,
        seed=seed,
        epochs=5,
        train_n=4096,
        dev_n=512,
        protocol=VERSION,
        environment=engine.environment(d),
    )
    if any(cfg[k] != v for k, v in want.items()):
        return
    if cfg["active"] not in ([], ["residual"]) or cfg["note"].startswith("A "):
        return
    if cfg["split"] != engine.meta()["split"]:
        return
    if any(
        cfg["code"][n] != digest(BASE / n)
        for n in ("engine.py", "models.py", "reference.py", "corpus.py")
    ):
        return
    if read(p / "dev.json")["sha256"] != digest(p / "best.pt"):
        return
    # 只读 state_dict。旧 student.py 即使后来保存过别的练习，也不需要运行旧脚本。
    with path():
        model = Net("cnn").to(d)
        model.load_state_dict(torch.load(p / "best.pt", weights_only=True, map_location=d))
        met, rows = engine.evaluate(model, dev, d)
    if verify(p, dev) != rows:
        return
    return model


def find_cnn(seed, dev, d, fresh):
    if not fresh:
        for f in sorted(RUNS.glob(f"fast-cnn-{seed}-*/config.json"), reverse=True):
            try:
                model = candidate(f.parent, seed, dev, d)
                if model is not None:
                    print("复用已核验的残差 CNN", f.parent.name)
                    return f.parent, model, "复用本机已有成绩"
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                RuntimeError,
                EOFError,
                csv.Error,
            ) as exc:
                print("略过不可复用的旧记录", f.parent.name, str(exc)[:120])
    print("按同一预算新训参考残差 CNN。原有实验不变。")
    with path():
        p = engine.train("cnn", "fast", seed, d.type, note="B  DL06 参考残差基线")
        model, _ = engine.get_model(p, d)
    return p, model, "本轮重新训练"


@contextmanager
def manual_folder(folder):
    # 把独立的手写训练放在本课报告目录，避免与共享榜的原生 RNN 混排。
    old = engine.RUNS
    try:
        engine.RUNS = folder
        yield
    finally:
        engine.RUNS = old


def train_manual(folder, seed, d, step, mode):
    with manual_folder(folder / "manual"), path(step):
        p = engine.train("rnn", "fast", seed, d.type, note="DL06 " + mode + "单步，单独训练")
    src = p / "src"
    for name in ["dl06.py", "report06.py", "probes06.py"] + (
        [] if mode == "参考" else ["student06.py"]
    ):
        shutil.copy2(HERE / name, src / name)
    cfg = read(p / "config.json")
    cfg["dl06_impl"] = mode
    cfg["code"].update({f.name: digest(f) for f in src.glob("*.py")})
    dump(p / "config.json", cfg)
    return p


@torch.inference_mode()
def timing(cnn, net, dev, d, step):
    # 同一设备反复测量。第二轮倒序，取三轮中位数。
    result = []
    for rep, order in enumerate(("ABC", "CBA", "BAC"), 1):
        for k in order:
            with path(step if k == "C" else None):
                perf = engine.perf(cnn if k == "A" else net, dev, d)
            result.append(dict(round=rep, variant=k, **perf))
    med = {
        key: {
            metric: stats.median(v[metric] for v in result if v["variant"] == key)
            for metric in ("p50_ms", "p95_ms", "words_s")
        }
        for key in "ABC"
    }
    return result, med


@torch.inference_mode()
def same_weights(net, dev, d, step):
    maxdiff = 0.0
    changes = 0
    pred = []
    for batch in dev.x.split(BATCH):
        x = batch.to(d)
        with path():
            a = net.ctc(x)[0]
            orig = net.unpack(net.tokens(x))
        with path(step):
            b = net.ctc(x)[0]
            alt = net.unpack(net.tokens(x))
        valid = x.ne(0).repeat_interleave(2, 1)
        if not bool(torch.isfinite(b).all()):
            raise ValueError("手写输出出现非有限值")
        maxdiff = max(maxdiff, (a[valid] - b[valid]).abs().max().item())
        changes += sum(u != v for u, v in zip(orig, alt))
        pred.extend(alt)
    metric, rows = score(dev, pred)
    return metric, rows, maxdiff, changes


def paired(a, b):
    rows = []
    for x, y in zip(a, b, strict=True):
        if (x["word"], x["truth"]) != (y["word"], y["truth"]):
            raise ValueError("两次验证不匹配")
        rows.append(
            dict(
                word=x["word"],
                truth=x["truth"],
                cnn=x["prediction"],
                rnn=y["prediction"],
                delta=y["edits"] - x["edits"],
                phones=x["phones"],
                letters=x["letters"],
            )
        )
    delta = np.array([r["delta"] for r in rows])
    n = np.array([r["phones"] for r in rows])
    rng = np.random.default_rng(52)
    ids = rng.integers(0, len(rows), size=(2000, len(rows)))
    boots = 100 * delta[ids].sum(1) / n[ids].sum(1)
    return sorted(rows, key=lambda r: r["delta"]), dict(
        better=int((delta < 0).sum()),
        worse=int((delta > 0).sum()),
        tied=int((delta == 0).sum()),
        delta_pp=float(100 * delta.sum() / n.sum()),
        ci95=np.percentile(boots, [2.5, 97.5]).tolist(),
    )


def one(seed, d, step, mode, fresh):
    dev = Split("dev", 512)
    a, cnn, source = find_cnn(seed, dev, d, fresh)
    rows_a = verify(a, dev)
    with path():
        b = engine.train("rnn", "fast", seed, d.type, note="DL06 框架双向 RNN")
        net, _ = engine.get_model(b, d)
    rows_b = verify(b, dev)
    board()
    folder = HERE / "results" / b.name
    folder.mkdir(parents=True)
    m = train_manual(folder, seed, d, step, mode)
    verify(m, dev)
    native, manual, baseline = [read(p / "dev.json") for p in (b, m, a)]
    alt, alt_rows, diff, changed = same_weights(net, dev, d, step)
    write_csv(
        folder / "same_weights.csv",
        [dict(word=r["word"], prediction=r["prediction"]) for r in alt_rows],
    )
    print("固定 RNN 权重，复测三种执行方式…", flush=True)
    samples, speed = timing(cnn, net, dev, d, step)
    write_csv(folder / "timing.csv", samples)
    records = []
    for k, title, summary in (
        ("A", "残差 CNN", baseline),
        ("B", "框架 RNN", native),
        ("C", mode + " RNN（复用 B 权重）", alt),
    ):
        records.append(
            dict(
                variant=k,
                name=title,
                seed=seed,
                per=summary["per"],
                exact=summary["exact"],
                short_per=summary["lengths"]["3-5"]["per"],
                medium_per=summary["lengths"]["6-8"]["per"],
                long_per=summary["lengths"]["9-14"]["per"],
                params=(baseline if k == "A" else native)["params"],
                **speed[k],
            )
        )
    write_csv(folder / "metrics.csv", records)
    training = [
        dict(
            model=label,
            run=folder_.name,
            **{k: res[k] for k in ("best_epoch", "per", "train_s", "peak_mib", "params")},
        )
        for label, folder_, res in (
            ("CNN", a, baseline),
            ("RNN", b, native),
            (mode + " RNN", m, manual),
        )
    ]
    write_csv(folder / "training.csv", training)
    words, delta = paired(rows_a, rows_b)
    write_csv(folder / "words.csv", words)
    grad = gradient_probe(folder / "gradient.csv")
    info = dict(
        seed=seed,
        profile="fast",
        mode=mode,
        source=source,
        cnn=a.name,
        rnn=b.name,
        manual=m.name,
        max_logit_diff=diff,
        changed=changed,
        environment=engine.environment(d),
        **delta,
    )
    dump(folder / "summary.json", info)
    # 所有成果使用相对路径。复用旧分数时，以本次重新测得的延迟为准。
    report(folder, info, records, training, words, grad)
    dump(
        HERE / "latest06.json",
        dict(report=str((folder / "report.html").relative_to(HERE)), **info),
    )
    # 最新入口使用原报告的位置以保持链接有效。
    link = f"results/{b.name}/report.html"
    (HERE / "report06.html.tmp").write_text(
        f'<!doctype html><meta charset="utf-8"><title>DL06</title><meta http-equiv="refresh" content="0; url={link}"><a href="{link}">打开最新报告</a>',
        encoding="utf-8",
    )
    (HERE / "report06.html.tmp").replace(HERE / "report06.html")
    print(f"DL06 {mode} | B-A {delta['delta_pp']:+.3f} 个百分点 | 同权重不同预测 {changed}/512")
    print("报告", folder / "report.html")
    return info


def pack():
    latest = HERE / "latest06.json"
    if not latest.is_file() or read(latest)["mode"] != "手写":
        raise ValueError("请先执行 run，参考演示不能作为手写提交。")
    info = read(latest)
    for k in ["cnn", "rnn", "manual"]:
        name = info[k]
        if not name.startswith("fast-") or Path(name).name != name:
            raise ValueError("运行编号异常")
    folder = HERE / "results" / info["rnn"]
    manual = folder / "manual" / info["manual"]
    snap = manual / "src" / "student06.py"
    if digest(snap) != read(manual / "config.json")["code"]["student06.py"]:
        raise ValueError("手写训练的代码快照校验失败")
    if digest(snap) != digest(HERE / "student06.py"):
        print("注意：当前实现已修改。提交包使用训练时的代码快照。")
    target = HERE / ("DL06_submit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".zip")
    with ZipFile(target, "x", ZIP_DEFLATED) as z:
        z.write(HERE / "notes06.txt", "notes06.txt")
        z.write(snap, "student06.py")
        for f in [
            "metrics.csv",
            "training.csv",
            "timing.csv",
            "gradient.csv",
            "summary.json",
            "words.csv",
            "same_weights.csv",
        ]:
            z.write(folder / f, f)
        for key, directory in [
            ("cnn", RUNS / info["cnn"]),
            ("rnn", RUNS / info["rnn"]),
            ("manual", manual),
        ]:
            for f in ("epochs.csv", "submission.csv", "dev.json"):
                z.write(directory / f, key + "/" + f)
    print("仅在本地生成，未上传", target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        nargs="?",
        default="intro",
        choices=["intro", "check", "mask", "demo", "run", "repeat", "pack"],
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--fresh-cnn", action="store_true", help="忽略历史 CNN，重新训练")
    p.add_argument("--seed", type=int, default=7, choices=(7, 17, 27))
    a = p.parse_args()
    setup()
    if a.action == "pack":
        pack()
        return
    d = engine.init(a.device)
    print("环境", engine.environment(d), flush=True)
    if a.action == "intro":
        train, dev = Split("train", 4096), Split("dev", 512)
        if set(train.words) & set(dev.words):
            raise ValueError("数据划分重叠")
        print("PASS  数据校验，fast 4096/512，5 轮，批量 128")
        context(d)
        print("下一步  如需继续旧课，在 archive/DL06 中编辑 student06.py，再运行 bash start.sh check")
        return
    if a.action == "mask":
        mask_test(load_student().masked_step, d)
        return
    demo = a.action == "demo"
    step = reference.rnn_step if demo else load_student().rnn_step
    mode = "参考" if demo else "手写"
    print("正在检查", mode, "实现")
    check(step, d)
    if a.action == "check":
        return
    results = [
        one(seed, d, step, mode, a.fresh_cnn)
        for seed in ((7, 17, 27) if a.action == "repeat" else [a.seed])
    ]
    if a.action == "repeat":
        write_csv(
            HERE / "repeat06.csv",
            [
                {
                    k: r[k]
                    for k in (
                        "seed",
                        "cnn",
                        "rnn",
                        "delta_pp",
                        "better",
                        "worse",
                        "tied",
                        "changed",
                    )
                }
                for r in results
            ],
        )
        print("三个种子平均 B-A %.3f 个百分点" % stats.mean(r["delta_pp"] for r in results))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, AssertionError, TypeError) as e:
        raise SystemExit("未通过  " + (str(e) or "请检查形状、掩码与梯度"))
