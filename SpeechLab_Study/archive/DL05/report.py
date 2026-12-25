"""把一次配对实验写成本地 HTML，并为下一课留存一行基线。"""

import csv
from html import escape as esc
import shutil
from corpus import read, dump, ROOT, write_csv
from board import STYLE


def chart(paths):
    pieces = [
        '<svg viewBox="0 0 660 184" width="100%" style="max-width:800px" role="img" aria-label="逐轮验证音素错误率">'
    ]
    values = []
    for path in paths:
        with (path / "epochs.csv").open(encoding="utf-8-sig", newline="") as f:
            values.append([float(r["per"]) for r in csv.DictReader(f)])
    high = max(max(line) for line in values)
    low = min(min(line) for line in values)
    scale = lambda y: 138 - 116 * (y - low) / max(high - low, 0.001)
    for k in [low, (low + high) / 2, high]:
        pieces.append(
            f'<path d="M72 {scale(k)}H606" stroke="#dce5e5"/><text x="5" y="{scale(k)+5:.1f}">{k:.1f}%</text>'
        )
    for i, (vals, col) in enumerate(zip(values, ["#ad471b", "#02736b"])):
        pts = [(76 + j * 524 / (len(vals) - 1), scale(v)) for j, v in enumerate(vals)]
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        pieces.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.7" points="{coords}"/>'
        )
        for j, (x, y) in enumerate(pts):
            pieces.append(
                f'<circle cx="{x}" cy="{y}" r="4" fill="{col}"><title>{vals[j]:.3f}%</title></circle>'
            )
            if not i:
                pieces.append(f'<text text-anchor="middle" x="{x}" y="169">第 {j+1} 轮</text>')
    return "".join(pieces) + "</svg>"


def render(a, b, folder, rows, diff, trace):
    ca, cb = [read(p / "config.json") for p in (a, b)]
    for k in ("protocol", "split", "seed", "lr", "batch", "width", "epochs", "environment"):
        if ca[k] != cb[k]:
            raise ValueError("对照配置不一致 " + k)
    da, db = [read(p / "dev.json") for p in (a, b)]
    if da["params"] != db["params"]:
        raise ValueError("参数量不一致")
    ci = diff["paired_bootstrap_95_pp"]
    path = lambda f: f.relative_to(ROOT).as_posix()
    variant = "手写残差" if cb["active"] else "参考残差"
    parts = [
        f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DL05 · 一条捷径的影响</title><style>{STYLE}
main{{max-width:1100px}}h2{{font-size:21px}}td:first-child{{font-weight:600}}th,td{{padding:10px 12px}}
table{{min-width:640px}}small{{font-size:13px}}.cases td,.cases th{{text-align:left}}
svg{{font-family:inherit;fill:#516670;font-size:13px}}a{{display:inline-block}}
.link{{display:block;padding-top:8px}}.pair{{display:flex;gap:24px;flex-wrap:wrap}}.pair>div{{flex:1;min-width:250px}}
</style><main><header><div><b>SPEECHLAB &nbsp; / &nbsp; DL05　·　FAST　/　种子 {ca['seed']}</b>
<h1>加上捷径后，发音改变了多少？</h1><p>A 无捷径　·　B {variant}　/　{esc(ca['environment']['device'])}　/　{ca['dev_n']} 个验证词</p></div>
<div>验证 PER 变化（B − A）<h1>{diff['delta_per_pp']:+.2f} 个百分点</h1></div></header>
<section><h2>01　错误率与计算代价</h2><p>负的 PER 差值表示 B 错得更少。按词配对重采样 2,000 次，差值的 95% 区间为 [{ci[0]:+.2f}, {ci[1]:+.2f}] 个百分点。区间只描述验证词的抽样波动。</p>
<div class="wrap"><table><tr><th>指标</th><th>A　无捷径</th><th>B　{variant}</th><th>B − A</th></tr>"""
    ]
    summary = []

    def pack(metrics):
        short, middle, long = [metrics["lengths"][i]["per"] for i in ["3-5", "6-8", "9-14"]]
        return dict(
            per=metrics["per"],
            exact=metrics["exact"],
            short=short,
            middle=middle,
            long=long,
            gap=long - short,
            p95=metrics["p95_ms"],
            throughput=metrics["words_s"],
            time=metrics["train_s"],
            peak=metrics["peak_mib"],
            params=metrics["params"],
            epoch=metrics["best_epoch"],
        )

    m, n = pack(da), pack(db)
    for k, label, digits in [
        ("per", "PER (%) ↓", 2),
        ("exact", "整词全对 (%) ↑", 2),
        ("short", "短词 PER (%) · 3–5", 2),
        ("middle", "中词 PER (%) · 6–8", 2),
        ("long", "长词 PER (%) · 9–14", 2),
        ("gap", "长词 − 短词 (百分点)", 2),
        ("p95", "单词 P95 (ms) ↓", 3),
        ("throughput", "吞吐 (词/s) ↑", 0),
        ("time", "训练时间 (s)", 3),
        ("peak", "训练峰值显存 (MiB)", 1),
        ("params", "参数量", 0),
        ("epoch", "最佳轮次", 0),
    ]:
        x, y = m[k], n[k]
        if x is None or y is None:
            values = "<td>—</td>" * 3
        else:
            values = (
                f"<td>{x:,.{digits}f}</td><td>{y:,.{digits}f}</td><td>{y-x:+,.{digits}f}</td>"
            )
        parts.append(f"<tr><td>{label}</td>{values}</tr>")
    parts.append(
        """</table></div><p>百分数相减的单位为百分点。单词测速含前向与张量解码，不含文件、字符串和设备传输。CPU 无显存读数。单次计时受预热和系统负载影响。</p>
    <h3>每轮验证 PER　<span style="color:#ad471b">A 无捷径</span>　<span style="color:#02736b">B 有捷径</span></h3>"""
    )
    parts.append(chart((a, b)))
    parts.append(
        f"""</section><section><h2>02　逐词看得失</h2>
<p>错误数减少 <b>{diff['better']}</b> 个词，持平 <b>{diff['tied']}</b> 个，增加 <b>{diff['worse']}</b> 个。持平表示编辑距离相同，读音仍可能不同。</p>"""
    )
    for title, select in [
        ("B 改善的词", [r for r in rows if r["delta"] < 0]),
        ("B 退步的词", [r for r in rows[::-1] if r["delta"] > 0]),
    ]:
        parts.append(
            f'<h3>{title} · 最多 5 个</h3><div class="wrap"><table class="cases"><tr><th>拼写</th><th>参考</th><th>A</th><th>B</th><th>编辑数变化</th></tr>'
        )
        for r in select[:5]:
            fields = [esc(r[k] or "∅") for k in ["word", "truth", "before", "after"]] + [
                str(r["delta"])
            ]
            parts.append("<tr>" + "".join(f"<td>{v}</td>" for v in fields) + "</tr>")
        if not select:
            parts.append('<tr><td colspan="5">本轮没有此类样本</td></tr>')
        parts.append("</table></div>")
    parts.append(
        f'<p><a href="{path(folder)}/words.csv">全部逐词差值</a><a href="{path(folder)}/summary.json">配对统计</a></p></section>'
    )
    parts.append(
        '<section><h2>03　还原 B 的贪心解码</h2><p>下划线代表空白。先合并连续重复的帧，再删空白。试着用纸遮住最右一列。</p><div class="wrap"><table class="cases"><tr><th>单词</th><th>有效帧</th><th>预测</th></tr>'
    )
    for r in trace:
        parts.append(
            "<tr>" + "".join(f"<td>{esc(k or '∅')}</td>" for k in r.values()) + "</tr>"
        )
    parts.append("</table></div></section><section><h2>04　保留可复算的成绩</h2>")
    for name, p, metrics, cfg in [("A", a, m, ca), ("B", b, n, cb)]:
        parts.append(f'<p><b>{name}</b>　{esc(p.name)}<span class="link">')
        for title, fn in [
            ("提交", "submission.csv"),
            ("逐词错误", "dev_errors.csv"),
            ("每轮数据", "epochs.csv"),
            ("配置", "config.json"),
        ]:
            parts.append(f'<a href="{path(p)}/{fn}">{title}</a>')
        parts.append("</span></p>")
        summary.append(
            dict(group=name, run=p.name, seed=cfg["seed"], variant=cfg["note"], **metrics)
        )
    write_csv(folder / "metrics.csv", summary)
    parts.append(
        f'<a href="{path(folder)}/metrics.csv">本次指标 CSV</a><a href="runs/leaderboard.html">历史验证榜</a></section></main></html>'
    )
    # 旧报告放在根目录以保持所有链接都可用。
    result = ROOT / ("pair_" + a.name[-6:] + "_" + b.name[-6:] + ".html")
    result.write_text("".join(parts), encoding="utf-8")
    shutil.copyfile(result, ROOT / "report.html")
    dump(
        ROOT / "latest.json",
        dict(**diff, report=result.name, metrics=path(folder / "metrics.csv")),
    )
    return result
