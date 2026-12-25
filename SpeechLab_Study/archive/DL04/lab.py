"""先预测再运行。python lab.py 使用自己的三个函数，--ref 使用参考实现。"""

import argparse
import csv
from cases import EXPERIMENTS, ROOT, DT, network, stamp, torch

NAMES = [
    "普通三层",
    "第一层步幅 2",
    "中间层膨胀 2",
    "三层膨胀 2",
    "末层步幅 2",
    "只保留核中心",
]


def heatmap(tiles):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="1030" viewBox="0 0 1110 1030">',
        '<rect width="1110" height="1030" fill="#eef3f5"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def text(x, y, s, pt=16, color="#18384b", bold=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{pt}" font-weight="{bold}" fill="{color}">{s}</text>'
        )

    text(25, 42, "DL04   /   三层卷积的单点扰动", 26, bold=700)
    text(
        25,
        75,
        "每格是原图一个像素。橙框是理论跨度，灰格无结构路径，浅橙格有路径但这次响应为零。",
    )
    text(
        25,
        101,
        "绿色越深表示响应越强。颜色按各图峰值归一化，跨图比较请查看峰值和 CSV。",
        15,
        "#456475",
    )
    for number, (label, r, j, left, t, points, delta) in enumerate(tiles):
        x0 = 18 + (number % 3) * 365
        y0 = 121 + (number // 3) * 448
        svg.append(
            f'<rect x="{x0}" y="{y0}" width="347" height="434" rx="13" fill="white"/>'
        )
        text(x0 + 19, y0 + 34, f"{label}   {NAMES[number]}", 19, bold=700)
        peak = delta.abs().max().item()
        text(x0 + 19, y0 + 61, f"跨度 {r}    间隔 {j}    输出坐标 ({t}, {t})", 14)
        for i, row in enumerate(delta.tolist()):
            for k, value in enumerate(row):
                fill = "#e2eaf0"
                if i in points and k in points:
                    fill = "#ffdfb8"
                if abs(value) > 1e-10:
                    v = (abs(value) / max(peak, 1e-12)) ** 0.5
                    fill = f"rgb({int(176 - 173 * v)},{int(232 - 125 * v)},{int(221 - 122 * v)})"
                a, b = x0 + 22 + k * 16, y0 + 78 + i * 16
                svg.append(
                    f'<rect x="{a}" y="{b}" width="15" height="15" rx="1" fill="{fill}"><title>({i}, {k}) = {value:g}</title></rect>'
                )
        pos = left + j * t
        svg.append(
            f'<rect x="{x0 + 21 + 16 * pos}" y="{y0 + 77 + 16 * pos}" width="{r * 16 + 1}" height="{r * 16 + 1}" fill="none" stroke="#c56a15" stroke-width="2"/>'
        )
        hits = int((delta.abs() > 1e-10).sum())
        text(
            x0 + 19,
            y0 + 414,
            f"可达 {len(points) ** 2}    响应 {hits}    峰值 {peak:g}",
            16,
            bold=600,
        )
    return "\n".join(svg + ["</g></svg>"])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", action="store_true")
    args = ap.parse_args()
    if args.ref:
        from reference import solution as impl
    else:
        import student as impl
    tiles, rows, raw = [], [], []
    x = torch.zeros(1, 1, 19, 19, dtype=DT)
    print("实现", impl.__name__)
    for label, layers, mode in EXPERIMENTS:
        forward = network(layers, mode)
        width = forward(x).shape[-1]
        t = width // 2
        try:
            r, j, left = impl.geometry(layers)
            points = impl.trace(19, layers, t)
            delta = impl.probe(forward, x, (t, t))
        except NotImplementedError as exc:
            raise SystemExit(
                f"请先完成 student.py 中的 {exc}。独立作答后可运行 python lab.py --ref 看参考图。"
            )
        if tuple(delta.shape) != (19, 19):
            raise ValueError(
                "probe 应返回 19 × 19 张量，请先运行 python check.py probe"
            )
        tiles.append((label, r, j, left, t, points, delta))
        hits = int((delta.abs() > 1e-10).sum())
        row = [
            label,
            NAMES[len(tiles) - 1],
            width,
            t,
            r,
            j,
            left + t * j,
            len(points) ** 2,
            hits,
            float(delta.abs().max()),
            float(delta[9, 9]),
            float(delta.sum()),
        ]
        rows.append(row)
        print(label, "跨度", r, "结构可达", len(points) ** 2, "实测非零", hits)
        for u, line in enumerate(delta.tolist()):
            for v, z in enumerate(line):
                raw.append([label, u, v, int(u in points and v in points), z])
    out = ROOT / (("ref" if args.ref else "my") + "_lab_" + stamp())
    out.mkdir()
    for filename, cols, body in [
        (
            "summary.csv",
            [
                "组",
                "条件",
                "输出边长",
                "目标下标",
                "跨度",
                "跳距",
                "左端点",
                "结构可达数",
                "非零响应数",
                "绝对峰值",
                "中心响应",
                "响应和",
            ],
            rows,
        ),
        ("pixels.csv", ["组", "行", "列", "结构可达", "响应变化"], raw),
    ]:
        with (out / filename).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows(body)
    (out / "maps.svg").write_text(heatmap(tiles), encoding="utf-8")
    print(out.name, "已生成 maps.svg、summary.csv、pixels.csv")


if __name__ == "__main__":
    main()
