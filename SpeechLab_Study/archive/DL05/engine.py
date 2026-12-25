"""固定训练预算、无答案解码、计时、checkpoint 与一次性留出评测。"""

import math, os, platform, shutil, sys, time, uuid
from pathlib import Path
from datetime import datetime
import torch
import numpy as np
from corpus import (
    ROOT,
    RUNS,
    VERSION,
    PROFILES,
    BATCH,
    Split,
    score,
    write_csv,
    dump,
    read,
    digest,
    meta,
)
from models import Net
import student


def init(device):
    torch.set_num_threads(2)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前环境无法使用 CUDA，运行 python lab.py doctor")
    return torch.device(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def environment(device):
    return dict(
        torch=str(torch.__version__),
        python=platform.python_version(),
        device=(
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else (platform.processor() or platform.machine()) + " CPU"
        ),
        threads=torch.get_num_threads(),
        cuda=torch.version.cuda,
        dtype="float32",
        platform=platform.system(),
    )


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    preds = []
    for x in data.x.split(BATCH):
        preds.extend(model.unpack(model.tokens(x.to(device))))
    return score(data, preds)


@torch.inference_mode()
def perf(model, data, device, quick=False):
    """固定 14 位填充。只计算设备上的前向与贪心解码，起止同步，排除 I/O 和字符串转换。"""
    model.eval()
    x = data.x[:64].to(device)
    counts = (8, 2) if quick else (100, 20)
    for _ in range(3 if quick else 10):
        model.tokens(x[:1])
        model.tokens(x)
    times = []
    for i in range(counts[0]):
        row = x[i % 64 : i % 64 + 1]
        sync(device)
        start = time.perf_counter()
        model.tokens(row)
        sync(device)
        times.append((time.perf_counter() - start) * 1000)
    sync(device)
    start = time.perf_counter()
    for _ in range(counts[1]):
        model.tokens(x)
    sync(device)
    return dict(
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        words_s=counts[1] * len(x) / (time.perf_counter() - start),
    )


def code_snapshot(folder):
    src = folder / "src"
    src.mkdir()
    for name in (
        "reference.py",
        "student.py",
        "models.py",
        "engine.py",
        "corpus.py",
        "lab.py",
        "checks.py",
        "board.py",
    ):
        if (ROOT / name).is_file():
            shutil.copyfile(ROOT / name, src / name)
    return {p.name: digest(p) for p in sorted(src.glob("*.py"))}


def get_model(path, device):
    cfg = read(path / "config.json")
    student.ACTIVE = set(cfg["active"])
    for name in ("reference.py", "student.py", "models.py", "corpus.py"):
        if name == "student.py" and not student.ACTIVE:
            continue
        # 只在共享目录这处改动完全可逆时，兼容归档前的源码校验。
        if name == "corpus.py":
            import hashlib
            old = (ROOT / name).read_bytes().replace(
                'DATA = ROOT.parents[1] / "data"  # 各课共用数据'.encode(), b'DATA = ROOT / "data"')
            if cfg["code"].get(name) == hashlib.sha256(old).hexdigest():
                continue
        if cfg["code"].get(name) != digest(ROOT / name):
            raise ValueError(
                f"当前 {name} 与训练快照不同。先备份修改，再恢复运行目录 src 内的版本。"
            )
    if digest(path / "best.pt") != read(path / "dev.json")["sha256"]:
        raise ValueError("权重校验失败")
    model = Net(cfg["model"], cfg["width"]).to(device)
    model.load_state_dict(torch.load(path / "best.pt", map_location=device, weights_only=True))
    model.eval()
    return model, cfg


def train(name, profile="fast", seed=7, device="auto", width=64, lr=0.003, note=""):
    device = init(device)
    torch.manual_seed(seed)
    n, m, epochs = PROFILES[profile]
    train = Split("train", n)
    dev = Split("dev", m)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    folder = RUNS / f"{profile}-{name}-{seed}-{stamp}"
    folder.mkdir(parents=True)
    model = Net(name, width).to(device)
    cfg = dict(
        run=folder.name,
        model=name,
        profile=profile,
        seed=seed,
        width=width,
        lr=lr,
        batch=BATCH,
        epochs=epochs,
        train_n=n,
        dev_n=m,
        protocol=VERSION,
        split=meta()["split"],
        active=sorted(student.ACTIVE),
        environment=environment(device),
        code=code_snapshot(folder),
        note=note,
    )
    dump(folder / "config.json", cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    order = torch.Generator().manual_seed(101 + seed)
    tx = train.x.to(device)
    ty = train.y.to(device)
    history = []
    total = 0.0
    best = math.inf
    peak = 0
    wall = time.perf_counter()
    print("RUN", folder.name, device, flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        losses = []
        sync(device)
        start = time.perf_counter()
        ix = torch.randperm(n, generator=order).to(device)
        for i in ix.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(tx[i], ty[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
        sync(device)
        secs = time.perf_counter() - start
        total += secs
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        loss = torch.stack(losses).mean().item()
        if not math.isfinite(loss):
            raise ValueError("训练出现非有限值，检查输入、CTC 对齐及学习率")
        scores, rows = evaluate(model, dev, device)
        history.append(
            dict(epoch=epoch, loss=loss, train_s=secs, per=scores["per"], exact=scores["exact"])
        )
        write_csv(folder / "epochs.csv", history)
        print(
            f"{epoch:02d}/{epochs}  loss {loss:.3f}  dev PER {scores['per']:.2f}%  exact {scores['exact']:.2f}%  {secs:.2f}s",
            flush=True,
        )
        if scores["per"] < best:
            best = scores["per"]
            best_epoch = epoch
            torch.save(model.state_dict(), folder / "best.pt")
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    scores, rows = evaluate(model, dev, device)
    write_csv(folder / "dev_errors.csv", sorted(rows, key=lambda r: -r["edits"]))
    write_csv(
        folder / "submission.csv", [dict(word=r["word"], prediction=r["prediction"]) for r in rows]
    )
    result = dict(
        **scores,
        **perf(model, dev, device, profile == "smoke"),
        params=sum(p.numel() for p in model.parameters()),
        train_s=total,
        wall_s=time.perf_counter() - wall,
        peak_mib=peak / 2**20 if device.type == "cuda" else None,
        best_epoch=best_epoch,
        sha256=digest(folder / "best.pt"),
    )
    dump(folder / "dev.json", result)
    print(f"BEST epoch {best_epoch}  PER {best:.2f}  {result['words_s']:.0f} words/s", flush=True)
    return folder
