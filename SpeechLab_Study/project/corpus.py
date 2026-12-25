"""冻结数据与评测协议。只在第一次准备时解析词典。"""

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"  # 各课共用数据
RUNS = ROOT.parent / "results"
VERSION = "cmu39-v1"
SOURCE = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
PHONES = ["_"] + [
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
]
EOS, BOS, SEP = 40, 41, 42
MAX_X, MAX_Y = 14, 16
# 训练样本，验证样本，轮数。各组使用同一数据划分中的前 N 行。
PROFILES = {"smoke": (256, 64, 1), "fast": (4096, 512, 5), "cup": (32768, 2048, 10)}
BATCH = 128


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, keys=None):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare():
    path = DATA / "cmudict.dict"
    if digest(path) != SOURCE:
        raise ValueError("词典校验失败，请重新解压原始数据")
    d = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        raw, *ps = line.split("#")[0].split()
        w = raw.split("(")[0]
        if re.fullmatch("[a-z]{3,14}", w):
            d[w].add(tuple(p.rstrip("012") for p in ps))
    rows = []
    for w, p in d.items():
        if len(p) != 1:
            continue
        seq = next(iter(p))
        assert all(s in PHONES[1:] for s in seq)
        need = len(seq) + sum(a == b for a, b in zip(seq, seq[1:]))
        if need <= 2 * len(w) and 0 < len(seq) < MAX_Y:
            rows.append([w, " ".join(seq)])
    rows.sort(key=lambda r: hashlib.sha256((VERSION + "|" + r[0]).encode()).digest())
    selected = {"train": rows[:32768], "dev": rows[32768:34816], "holdout": rows[34816:38912]}
    out = {"version": VERSION, "source_sha256": SOURCE, "eligible": len(rows), "split": {}}
    for part, items in selected.items():
        name = DATA / (part + ".tsv")
        name.write_bytes("".join(w + "\t" + s + "\n" for w, s in items).encode())
        out["split"][part] = {"size": len(items), "sha256": digest(name)}
    dump(DATA / "manifest.json", out)
    return out


def meta():
    if not (DATA / "manifest.json").exists():
        prepare()
    obj = read(DATA / "manifest.json")
    if obj["version"] != VERSION or obj["source_sha256"] != SOURCE:
        raise ValueError("数据版本不符")
    return obj


def encode(words):
    x = torch.zeros(len(words), MAX_X, dtype=torch.long)
    for i, w in enumerate(words):
        if not re.fullmatch("[a-z]{3,14}", w):
            raise ValueError("请输入 3 到 14 个英文字母")
        x[i, : len(w)] = torch.tensor([ord(c) - 96 for c in w])
    return x


def decode(ids):
    return " ".join(PHONES[k] for k in ids)


class Split:
    def __init__(self, part, n=None):
        p = DATA / (part + ".tsv")
        info = meta()["split"][part]
        if digest(p) != info["sha256"]:
            raise ValueError(f"{part} 数据被修改，请重新 prepare")
        records = [line.split("\t") for line in p.read_text(encoding="utf-8").splitlines()][:n]
        self.words = [w for w, s in records]
        self.refs = [[PHONES.index(s) for s in ref.split()] for w, ref in records]
        self.x = encode(self.words)
        self.y = torch.zeros(len(records), MAX_Y, dtype=torch.long)
        for i, ref in enumerate(self.refs):
            self.y[i, : len(ref)] = torch.tensor(ref)

    def __len__(self):
        return len(self.words)


def distance(a, b):
    """按音素计编辑距离，不能对拼接后的字符串做字符距离。"""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(data, preds):
    if len(data) != len(preds):
        raise ValueError("预测行数不匹配")
    rows = []
    for w, a, b in zip(data.words, data.refs, preds):
        if not all(1 <= k <= 39 for k in b):
            raise ValueError("出现非法音素")
        rows.append(
            dict(
                word=w,
                truth=decode(a),
                prediction=decode(b),
                edits=distance(a, b),
                phones=len(a),
                letters=len(w),
            )
        )

    def stats(rows):
        if not rows:
            return {"n": 0, "per": None, "exact": None}
        return dict(
            n=len(rows),
            per=100 * sum(r["edits"] for r in rows) / sum(r["phones"] for r in rows),
            exact=100 * sum(r["edits"] == 0 for r in rows) / len(rows),
        )

    metrics = stats(rows)
    metrics["lengths"] = {
        f"{lo}-{hi}": stats([r for r in rows if lo <= r["letters"] <= hi])
        for lo, hi in [(3, 5), (6, 8), (9, 14)]
    }
    return metrics, rows


if __name__ == "__main__":
    print(prepare())
