"""同一批单词上的配对比较。置信区间只反映验证词重采样波动。"""

import sys, csv
import numpy as np
from lab import locate
from corpus import read, write_csv, dump, ROOT


def compare(first, second):
    a, b = locate(first), locate(second)
    ca, cb = [read(d / "config.json") for d in [a, b]]
    for key in ["profile", "dev_n", "split", "protocol", "seed"]:
        if ca[key] != cb[key]:
            raise ValueError("只配对同档、同一数据和同种子的提交")

    def readrows(d):
        with (d / "dev_errors.csv").open(encoding="utf-8-sig", newline="") as f:
            return {r["word"]: r for r in csv.DictReader(f)}

    ra, rb = readrows(a), readrows(b)
    if ra.keys() != rb.keys():
        raise ValueError("两次验证集不一致")
    rows = []
    for w in sorted(ra):
        old, new = ra[w], rb[w]
        if old["truth"] != new["truth"]:
            raise ValueError("参考发音不同")
        diff = int(new["edits"]) - int(old["edits"])
        rows.append(
            dict(
                word=w,
                truth=old["truth"],
                before=old["prediction"],
                after=new["prediction"],
                delta=diff,
                phones=int(old["phones"]),
            )
        )
    delta = np.array([r["delta"] for r in rows])
    counts = np.array([r["phones"] for r in rows])
    rng = np.random.default_rng(52)
    estimates = []
    for _ in range(20):
        ix = rng.integers(0, len(rows), (100, len(rows)))
        estimates.extend(100 * delta[ix].sum(1) / counts[ix].sum(1))
    out = dict(
        before=a.name,
        after=b.name,
        better=int((delta < 0).sum()),
        worse=int((delta > 0).sum()),
        tied=int((delta == 0).sum()),
        delta_per_pp=100 * delta.sum() / counts.sum(),
        paired_bootstrap_95_pp=np.percentile(estimates, [2.5, 97.5]).tolist(),
    )
    target = ROOT / "comparisons" / (a.name[-6:] + "-vs-" + b.name[-6:])
    target.mkdir(parents=True, exist_ok=True)
    write_csv(target / "words.csv", sorted(rows, key=lambda r: r["delta"]))
    dump(target / "summary.json", out)
    print("音素错误数减少、持平、增加", out["better"], out["tied"], out["worse"])
    print(
        "后者减前者 PER 差值 %.3f 个百分点。按词配对抽样 95%% 区间 [%.3f, %.3f]"
        % (out["delta_per_pp"], *out["paired_bootstrap_95_pp"])
    )
    print("区间只覆盖验证词重采样，不含种子和调参影响。", target)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("python compare.py <baseline directory> <new directory>")
    compare(*sys.argv[1:])
