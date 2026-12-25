"""生成本地 SVG 训练曲线和 CSV，不需额外绘图库。"""

import statistics

from corpus import write_csv


def curves(path, key, history):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 354" width="960" height="354">',
        '<rect width="960" height="354" fill="#f7fafb"/>',
        '<g font-family="Arial,sans-serif" fill="#183545">',
        f'<text x="30" y="33" font-weight="bold" font-size="20">SpeechLab   /   {key}   /   Training history</text>',
    ]
    for left, metric, title, color in [
        (78, "loss", "Training CTC loss", "#08786e"),
        (550, "per", "Validation PER (%)", "#235bb7"),
    ]:
        values = [row[metric] for row in history]
        high = max(max(values) * 1.08, 0.01)
        out.append(f'<text x="{left}" y="75" font-size="16">{title}</text>')
        for t in range(5):
            y = 278 - 45 * t
            out.append(f'<path d="M{left} {y}h355" stroke="#d2dfe4"/>')
            out.append(
                f'<text x="{left - 8}" y="{y + 4}" font-size="12" text-anchor="end">{high * t / 4:.2f}</text>'
            )
        pts = [
            (left + i * 355 / max(1, len(values) - 1), 278 - v * 180 / high)
            for i, v in enumerate(values)
        ]
        pairs = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pairs}"/>')
        for i, (x, y) in enumerate(pts):
            out.append(
                f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>{values[i]:.5f}</title></circle>'
            )
            out.append(
                f'<text x="{x}" y="300" text-anchor="middle" font-size="12">{i + 1}</text>'
            )
        out.append(
            f'<text x="{left + 178}" y="327" text-anchor="middle" font-size="13">Epoch</text>'
        )
    path.write_text("".join(out) + "</g></svg>", encoding="utf-8")


def summarize(folder, rows, predictions):
    write_csv(folder / "metrics.csv", rows)
    summary = []
    for name in dict.fromkeys(r["model"] for r in rows):
        group = [r for r in rows if r["model"] == name]
        per = [r["per"] for r in group]
        summary.append(
            dict(
                model=name,
                seeds=len(group),
                mean_per=statistics.mean(per),
                sample_sd_per=statistics.stdev(per) if len(per) > 1 else "",
                mean_exact=statistics.mean(r["exact"] for r in group),
                mean_train_s=statistics.mean(r["train_s"] for r in group),
                params=group[0]["params"],
            )
        )
    write_csv(folder / "summary.csv", summary)
    for (seed, name), target in predictions.items():
        if name not in ("C", "D") or (seed, "B") not in predictions:
            continue
        diffs = []
        for a, b in zip(predictions[seed, "B"], target, strict=True):
            assert a["word"] == b["word"]
            diffs.append(
                dict(
                    word=a["word"],
                    truth=a["truth"],
                    baseline=a["prediction"],
                    attention=b["prediction"],
                    delta_edits=b["edits"] - a["edits"],
                )
            )
        write_csv(
            folder / f"{name}-vs-B_seed{seed}.csv", sorted(diffs, key=lambda r: r["delta_edits"])
        )
