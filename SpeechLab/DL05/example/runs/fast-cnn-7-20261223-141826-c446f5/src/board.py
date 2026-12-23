"""只读验证集成绩，不触碰留出集。按环境和预算分组生成离线报告。"""

from collections import defaultdict
import html, statistics, json, re
from pathlib import Path
from corpus import RUNS, read, write_csv
from urllib.parse import quote

STYLE = """
*{box-sizing:border-box}body{background:#f1f5f5;color:#193144;margin:0;font-family:Inter,"Microsoft YaHei",system-ui,sans-serif;font-size:14px}
main{max-width:1440px;margin:auto;padding:30px 4% 60px}
header{display:flex;align-items:center;justify-content:space-between;gap:28px;flex-wrap:wrap;padding:26px 34px;background:#142f43;color:white;border-radius:16px}
header b{font-size:12px;letter-spacing:2px;color:#7bd9c0}h1{font-size:28px;margin:7px 0}header p{font-size:13px;color:#dbebef;margin:4px 0}
section{margin:22px 0;background:white;border-radius:14px;padding:22px;box-shadow:0 1px 3px #0a30400a}
h2{font-size:19px;margin:3px 0 10px}h3{font-size:15px;margin-top:24px}p{line-height:1.7;color:#486574}a{color:#00776b;text-underline-offset:4px}
.wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
th,td{padding:11px 9px;border-bottom:1px solid #e4eeee}th{font-size:12px;background:#f2f7f8;color:#476072}th:first-child,td:first-child{text-align:left}
tr:hover{background:#f5faf9}.best{font-weight:700;color:#006958;background:#ebf8f4}.tag{border-radius:5px;padding:4px 7px;margin-right:8px;background:#ddf4ed;color:#047363;font-size:12px}small{color:#62808c}
details{margin-top:12px}summary{cursor:pointer;padding:9px 0;color:#006a62}b.em{color:#006b63}a+a{margin-left:14px}
"""


def board(root=RUNS):
    root.mkdir(parents=True, exist_ok=True)
    sections = defaultdict(list)
    for f in sorted(root.glob("*/dev.json")):
        c = read(f.parent / "config.json")
        d = read(f)
        env = c["environment"]
        group = (
            c["profile"],
            c["protocol"],
            env["device"],
            env["torch"],
            env["platform"],
            env["threads"],
            c["split"]["dev"]["sha256"],
        )
        sections[group].append((c, d))
    if not sections:
        print("暂无训练，先运行 python dl05.py run")
        return
    esc = html.escape
    htmls = [
        '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SpeechLab · 验证榜</title><style>'
        + STYLE
        + "</style><main><header><div><b>SPEECHLAB &nbsp; / &nbsp; CMUdict</b><h1>英文发音预测 · 验证榜</h1><p>先比较音素错误率，再检查长词、延迟与资源成本。</p></div><div>PER ↓　整词正确率 ↑　P95 ↓<p>测试集成绩独立封存</p></div></header>"
    ]
    exports = []
    for key, items in sorted(sections.items()):
        tier, version, device, torchver, platform, threads, sha = key
        c0 = items[0][0]
        htmls.append(
            f'<section><h2>{esc(tier.upper())} ・{esc(device)}</h2><p>{esc(platform)} · PyTorch {esc(torchver)} · CPU 线程 {threads} · {c0["train_n"]:,} 训练 / {c0["dev_n"]:,} 验证 · {c0["epochs"]} 轮 · FP32 · {esc(version)}</p>'
        )
        if tier == "smoke":
            htmls.append("<p>仅用于排错，计时样本很少，不参与正式选型。</p>")
        by = defaultdict(dict)
        for c, d in items:
            keys = ("models.py", "corpus.py", "engine.py", "reference.py") + (
                ("student.py",) if c["active"] else ()
            )
            recipe = (
                c["model"],
                c["width"],
                c["lr"],
                ",".join(c["active"]) or "ref",
                tuple(c["code"][k] for k in keys),
            )
            by[recipe][c["seed"]] = (c, d)
        aggregate = []
        for recipe, seeds in by.items():
            if all(t in seeds for t in (7, 17, 27)):
                v = [seeds[t][1] for t in (7, 17, 27)]
                p = [d["per"] for d in v]
                aggregate.append(
                    (
                        statistics.mean(p),
                        recipe,
                        statistics.stdev(p),
                        statistics.mean(d["exact"] for d in v),
                        statistics.median(d["p95_ms"] for d in v),
                        statistics.mean(d["train_s"] for d in v),
                    )
                )
        if aggregate:
            htmls.append(
                "<h3>复赛 · 固定种子 7 / 17 / 27</h3><div class=wrap><table><tr><th>模型与设置</th><th>平均 PER ± 样本标准差（%）</th><th>平均整词正确率</th><th>P95 中位数 ms</th><th>平均训练秒</th></tr>"
            )
            for i, (avg, r, std, acc, p95, train_s) in enumerate(sorted(aggregate)):
                htmls.append(
                    f'<tr><td>{esc(r[0])} <small> {r[1]} / {r[2]} / {esc(r[3])}</small></td><td class="{"best" if i==0 else ""}">{avg:.2f} ± {std:.2f}</td><td>{acc:.2f}%</td><td>{p95:.3f}</td><td>{train_s:.1f}</td></tr>'
                )
            htmls.append(
                "</table></div><p>同一配置与种子保留最近一次。同一模型若有多行，检查宽度、学习率、启用模块和代码版本。三次波动仅用于描述稳定性。</p>"
            )
        htmls.append(
            "<h3>单次提交 · 按验证 PER 从低到高</h3><div class=wrap><table><tr><th>模型 / 种子</th><th>PER %</th><th>整词 %</th><th>长词 PER %</th><th>训练 s</th><th>P50 ms</th><th>P95 ms</th><th>词/秒</th><th>显存 MiB</th><th>参数量</th><th>最佳轮</th></tr>"
        )
        links = []
        for i, (c, d) in enumerate(sorted(items, key=lambda pair: pair[1]["per"]), 1):
            link = quote(c["run"])
            label = " · " + esc(c["note"]) if c["note"].startswith(("A  ", "B  ")) else ""
            long = d["lengths"]["9-14"]["per"]
            peak = "—" if d["peak_mib"] is None else f"{d['peak_mib']:.1f}"
            pareto = not any(
                a["per"] <= d["per"]
                and a["p95_ms"] <= d["p95_ms"]
                and (a["per"] < d["per"] or a["p95_ms"] < d["p95_ms"])
                for _, a in items
            )
            tag = '<span class="tag">前沿</span>' if pareto else ""
            htmls.append(
                f"""<tr><td>{tag}<a href="#run-{link}">{i:02d}　{esc(c['model'])} / {c['seed']}{label}</a></td>
        <td class=best>{d['per']:.2f}</td><td>{d['exact']:.2f}</td><td>{'—' if long is None else f'{long:.2f}'}</td>
        <td>{d['train_s']:.2f}</td><td>{d['p50_ms']:.3f}</td><td>{d['p95_ms']:.3f}</td>
        <td>{d['words_s']:,.0f}</td><td>{peak}</td><td>{d['params']:,}</td><td>{d['best_epoch']}</td></tr>"""
            )
            links.append(
                f"""<div id="run-{link}"><p><b>{i:02d}　{esc(c['model'])} · {c['seed']}</b>　宽度 {c['width']}　学习率 {c['lr']}　{esc(', '.join(c['active']) or '参考实现')}　{esc(c['note'])}<br>
        <small>{esc(c['run'])}</small>　
        <a href="{link}/epochs.csv">训练曲线数据</a><a href="{link}/dev_errors.csv">逐词错例</a><a href="{link}/submission.csv">提交文件</a><a href="{link}/config.json">配置</a></p></div>"""
            )
            exports.append(
                dict(
                    profile=tier,
                    device=device,
                    torch=torchver,
                    model=c["model"],
                    seed=c["seed"],
                    width=c["width"],
                    lr=c["lr"],
                    run=c["run"],
                    implementation=",".join(c["active"]) or "reference",
                    pareto=pareto,
                    long_per=long,
                    **{k: v for k, v in d.items() if k not in ("lengths", "sha256")},
                )
            )
        htmls.append(
            "</table></div><p>前沿表示同组没有其他提交同时在 PER 和 P95 上不差且至少一项更好。长词为 9–14 个字母。CPU 显存记为空。单次提交仅作诊断。</p><h3>查看每次实验</h3>"
            + "".join(links)
            + "</section>"
        )
    htmls.append(
        "<p>训练秒数只统计各轮训练循环。单词延迟按批量 1 计，吞吐按批量 64 计，均排除文件读写、字符串编解码。正式选择优先看 cup 三种子均值。不同硬件和不同预算分开比较。</p></main></html>"
    )
    (root / "leaderboard.html").write_text("\n".join(htmls), encoding="utf-8")
    write_csv(root / "leaderboard.csv", exports)
    print(root / "leaderboard.html")
