"""DL06–DL08，记录每个位置的嵌入梯度，先跨批次求均值，再跨种子求中位数。"""
import csv
from pathlib import Path
import math

import numpy as np

MODELS = ("RNN", "LSTM", "GRU")
COLORS = ("#aa4229", "#00776c", "#3054ae")


class Recorder:
    def __init__(self, directory="measurements"):
        self.root = Path(directory)

    def add(self, model, seed, grad):
        if model not in MODELS or not isinstance(seed, int) or seed < 0:
            raise ValueError("使用 RNN、LSTM 或 GRU 和非负整数种子")
        g = np.asarray(grad, dtype=np.float64)
        if g.ndim != 3 or g.shape[1] != 50 or not g.shape[0] or not g.shape[2]:
            raise ValueError("需要 [B,50,D] 的输入向量梯度")
        if not np.isfinite(g).all():
            raise ValueError("输入梯度出现非有限值，请先排查数值溢出")
        mean_norms = np.linalg.norm(g, axis=-1).mean(axis=0)[::-1]
        if not np.isfinite(mean_norms).all():
            raise ValueError("范数非有限，请先检查梯度")
        self.root.mkdir(parents=True, exist_ok=True)
        np.savez(self.root / f"{model}_{seed}.npz", y=mean_norms, shape=g.shape)

    def report(self):
        groups, shapes = {}, set()
        for m in MODELS:
            runs = {}
            for f in self.root.glob(f"{m}_*.npz"):
                seed = int(f.stem.split("_")[-1])
                with np.load(f, allow_pickle=False) as z:
                    runs[seed] = z['y']
                    shapes.add(tuple(z['shape']))
            groups[m] = runs
        seeds = sorted(groups["RNN"])
        if len(seeds) < 3 or any(sorted(g) != seeds for g in groups.values()):
            raise ValueError("请为三个模型记录相同的至少 3 个种子。当前记录为 " +
                             str({k: sorted(v) for k, v in groups.items()}))
        if len(shapes) != 1:
            raise ValueError("各次实验的输入形状不同，请按相同设置重新记录")
        y = np.array([np.median([runs[k] for k in seeds], axis=0) for runs in groups.values()])
        with open(self.root/'gradients.csv', 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(["distance_from_last", *MODELS])
            w.writerows([t, *y[:, t]] for t in range(50))
        pos = y[y > 0]
        lo = math.floor(math.log10(pos.min())) if pos.size else -1
        hi = max(lo+1, math.ceil(math.log10(pos.max()))) if pos.size else 0
        def px(t):
            return 88 + (790/49)*t
        def py(log_value):
            return 381 - (log_value-lo)*291/(hi-lo)
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="510" viewBox="0 0 940 510">',
               '<rect width="940" height="510" fill="white"/>',
               '<g font-family="Arial,sans-serif" font-size="14" fill="#173548">',
               '<text x="36" y="31" font-weight="bold" font-size="20">Input gradient L2 norm at each position</text>',
               f'<text x="36" y="57">Batch mean, median over {len(seeds)} seeds. Log scale. Zeros shown separately.</text>']
        for ytick in sorted(set(np.rint(np.linspace(lo, hi, min(7, hi-lo+1))).astype(int))):
            h = py(ytick)
            svg += [f'<path d="M88 {h} H878" stroke="#dbe3e6"/>',
                    f'<text x="78" y="{h+5}" text-anchor="end">1e{ytick}</text>']
        for t in (0, 10, 20, 30, 40, 49):
            svg.append(f'<text x="{px(t)}" y="450" text-anchor="middle">{t}</text>')
        svg += ['<text x="78" y="415" text-anchor="end">zero</text>',
                '<text x="483" y="485" text-anchor="middle">Distance from the last position (0 = last, 49 = first)</text>']
        for j,(m,c,row) in enumerate(zip(MODELS, COLORS, y)):
            svg.append(f'<text x="{640+86*j}" y="31" fill="{c}" font-weight="bold">{m}</text>')
            prev = None
            for t,v in enumerate(row):
                a, b = px(t), py(math.log10(v)) if v > 0 else 401 + j*8
                if v > 0 and prev is not None:
                    svg.append(f'<path d="M{prev[0]} {prev[1]} L{a} {b}" stroke="{c}" stroke-width="2" fill="none"/>')
                svg.append(f'<circle cx="{a}" cy="{b}" r="2.4" fill="{c}"><title>{m} {t} = {v:.6g}</title></circle>')
                prev = (a,b) if v > 0 else None
        svg.append('</g></svg>')
        (self.root/'gradients.svg').write_text('\n'.join(svg), encoding='utf-8')
        return y


if __name__ == "__main__":
    recorder = Recorder()
    try:
        recorder.report()
    except ValueError as exc:
        raise SystemExit(str(exc))
    print("已生成 measurements/gradients.csv 和 measurements/gradients.svg")
