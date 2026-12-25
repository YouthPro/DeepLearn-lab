"""单次配对报告。使用 DL05 样式，所有链接均指向本地文件。"""

from html import escape as esc
import math
from board import STYLE


def line(grad):
    data = [math.log10(max(v["grad_norm"], 1e-30)) for v in reversed(grad)]
    lo, hi = math.floor(min(data)), math.ceil(max(data))
    y = lambda v: 147 - 120 * (v - lo) / max(hi - lo, 1)
    x = lambda i: 68 + i * 576 / 49
    svg = [
        '<svg viewBox="0 0 680 187" style="width:100%;max-width:780px;color:#476072;font-size:12px;fill:#476072" role="img" aria-label="距末步越远，输入梯度如何变化">'
    ]
    for v in (hi, round((hi + lo) / 2), lo):
        svg.append(
            f'<path d="M68 {y(v)}H644" stroke="#ccd9de"/><text x="6" y="{y(v)+4}">1e{v}</text>'
        )
    pts = " ".join(f"{x(i):.2f},{y(z):.2f}" for i, z in enumerate(data))
    svg.append(f'<polyline points="{pts}" stroke="#087c70" fill="none" stroke-width="2.6"/>')
    for i in (0, 9, 24, 39, 49):
        svg.append(
            f'<text x="{x(i)}" y="172" text-anchor="middle">{i} 步</text><circle cx="{x(i)}" cy="{y(data[i])}" r="4" fill="#087c70"><title>{10**data[i]:.4g}</title></circle>'
        )
    return "".join(svg) + "</svg>"


def table(headers, rows):
    head = "".join("<th>" + esc(v) + "</th>" for v in headers)
    body = "".join(
        "<tr>" + "".join("<td>" + esc(str(v)) + "</td>" for v in row) + "</tr>" for row in rows
    )
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def report(folder, info, metrics, training, words, grad):
    a, b, c = metrics
    env = info["environment"]
    lo, hi = info["ci95"]
    ratio = c["p95_ms"] / b["p95_ms"]
    own = info["mode"]
    mode = "练习提交" if own == "手写" else "参考演示"
    out = [
        f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DL06 · 双向 RNN</title><style>{STYLE}
main{{max-width:1160px}}header div:last-child{{min-width:172px}}.label{{font-size:12px;color:#97e1cf;letter-spacing:.6px}}
td:first-child{{font-weight:650}}section h2{{margin-bottom:14px}}
ul{{line-height:1.9}}.actions a{{display:inline-block;margin:4px 14px 4px 0}}.link{{overflow-wrap:anywhere}}
@media print{{main{{padding:0}}section{{box-shadow:none;padding:12px 0;break-inside:avoid}}td,th{{padding:5px}}table{{font-size:11px}}}}
</style><main><header><div><b>SPEECHLAB　 /　 DL06　 ·　 {mode}</b>
<h1>从局部卷积到双向循环</h1>
<p>fast　/　种子 {info['seed']}　/　4,096 个训练词　/　512 个验证词　/　5 轮</p>
<p>{esc(env['device'])} · PyTorch {esc(env['torch'])} · {esc(env['dtype'])}</p></div>
<div><div class="label">RNN − CNN　/　PER</div><h1>{info['delta_pp']:+.2f} 个百分点</h1></div></header>
<section><h2>01　模型变化　·　A 对 B</h2>
<p>A 使用 DL05 残差 CNN（{esc(info['source'])}），B 使用框架双向 RNN。比较整体预测效果。两者宽度相同，参数量和计算方式不同。</p>"""
    ]
    out.append(
        table(
            ["验证结果", "PER ↓", "整词全对 ↑", "短词 PER", "中词 PER", "长词 PER", "参数量"],
            [
                [
                    r["name"],
                    *[
                        f"{r[k]:.2f}%"
                        for k in ("per", "exact", "short_per", "medium_per", "long_per")
                    ],
                    f"{r['params']:,}",
                ]
                for r in [a, b]
            ],
        )
    )
    out.append(
        f"""<p>短、中、长词分别为 3–5、6–8、9–14 个字母。长词 PER 变化为 <b>{b["long_per"]-a["long_per"]:+.2f} 个百分点</b>。总体差值的按词配对重采样 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。2,000 次重采样只覆盖验证词的波动。</p></section>
<section><h2>02　实现变化　·　B 对 C</h2>
<p>B 使用 PyTorch 的变长打包执行，C 用{own}单步逐位置展开。两者共用 B 的权重。有效帧分数最大绝对差 <b>{info['max_logit_diff']:.3g}</b>，预测不同的词 <b>{info['changed']}/512</b>。有差异时先检查数值与掩码。</p>"""
    )
    out.append(
        table(
            ["本机复测", "PER", "P50 毫秒", "P95 毫秒", "吞吐（词/秒）"],
            [
                [
                    r["variant"] + "　" + r["name"],
                    f"{r['per']:.2f}%",
                    f"{r['p50_ms']:.3f}",
                    f"{r['p95_ms']:.3f}",
                    f"{r['words_s']:,.0f}",
                ]
                for r in metrics
            ],
        )
    )
    out.append(
        f"""<p>C 的单词 P95 是 B 的 <b>{ratio:.2f} 倍</b>。每轮预热后测 100 次单词延迟、20 批吞吐量（批量 64）。报告取三轮中位数。包括前向和张量解码，排除磁盘、输入传输与字符串。B 的长度同步、C 的补齐位置计算均在计时内。</p></section>
<section><h2>03　同一批词，谁读得更好？</h2>
<p>从 A 到 B，音素错误减少 <b>{info["better"]}</b> 个词，持平 <b>{info["tied"]}</b> 个词，增加 <b>{info["worse"]}</b> 个词。负差值表示 RNN 改善。下表各取最多 4 个。</p>"""
    )
    for label, items in [
        ("改善", [w for w in words if w["delta"] < 0]),
        ("退步", [w for w in reversed(words) if w["delta"] > 0]),
    ]:
        out.append("<h3>" + label + "</h3>")
        out.append(
            table(
                ["单词", "参考音素", "A · CNN", "B · RNN", "编辑数变化"],
                [
                    [w[k] or "∅" for k in ("word", "truth", "cnn", "rnn", "delta")]
                    for w in items[:4]
                ],
            )
            if items
            else "<p>本组没有此类词。</p>"
        )
    out.append(
        """</section><section><h2>04　三次独立训练的成本</h2><p>这里的第三行重新训练了逐步展开版，可能与固定权重的 C 不同。测实现开销请看第 02 节。历史 CNN 的训练秒数沿用原始记录。CPU 无 CUDA 峰值。</p>"""
    )
    out.append(
        table(
            ["模型", "最佳轮次", "验证 PER", "训练秒数", "显存峰值 MiB"],
            [
                [
                    r["model"],
                    r["best_epoch"],
                    f"{r['per']:.2f}%",
                    f"{r['train_s']:.3f}",
                    "—" if r["peak_mib"] is None else f"{r['peak_mib']:.2f}",
                ]
                for r in training
            ],
        )
    )
    out.append(
        """</section><section><h2>05　距末步多远，梯度还有多大？</h2>
<p>独立探针使用随机初始化的单向 RNN、8 条长度 50 的随机序列、CPU 双精度。以末步状态平方的均值为损失，取每步输入梯度的二范数，再对批次求平均。纵轴为对数刻度。此图不衡量训练后模型的记忆能力。</p>"""
    )
    out.append(line(grad))
    out.append('</section><section><h2>06　文件与复现</h2><div class="actions">')
    for f, label in [
        ("metrics.csv", "复测指标"),
        ("training.csv", "训练成本"),
        ("timing.csv", "三轮计时"),
        ("words.csv", "全部词对"),
        ("same_weights.csv", "C 的预测"),
        ("gradient.csv", "梯度"),
        ("summary.json", "配对统计"),
        ("../../../DL05/runs/leaderboard.html", "共享排行榜"),
    ]:
        out.append(f'<a href="{f}">{label}</a>')
    out.append("</div>")
    for lab, base in [
        ("A · CNN", "../../../DL05/runs/" + info["cnn"]),
        ("B · 框架 RNN", "../../../DL05/runs/" + info["rnn"]),
        ("独立训练 · " + own, "manual/" + info["manual"]),
    ]:
        out.append(
            f'<p class="link">{lab}　{esc(base.split("/")[-1])}<br><a href="{base}/submission.csv">提交</a><a href="{base}/epochs.csv">训练曲线数据</a><a href="{base}/config.json">配置</a></p>'
        )
    out.append("</section></main></html>")
    (folder / "report.html").write_text("".join(out), encoding="utf-8")
