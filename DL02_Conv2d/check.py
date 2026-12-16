"""python check.py env | shape | pixel | basic | group | sep | cost | all [--ref]"""
import argparse
from datetime import datetime
from pathlib import Path
import sys
import traceback

try:
    import torch
    from torch.nn.functional import conv2d
except ImportError:
    sys.exit("当前 Python 无法导入 PyTorch，请切换到已有 torch 的环境，或按讲义安装。")

from cases import grid, CASES, DTYPE, tensors

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
STAGES = ["shape", "pixel", "basic", "group", "sep", "cost"]
rows = []
current = ""


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def compare(name, got, target):
    if not isinstance(got, torch.Tensor):
        got = torch.as_tensor(got, dtype=DTYPE)
    require(got.shape == target.shape, f"{name} 输出形状 {tuple(got.shape)}，预期 {tuple(target.shape)}")
    torch.testing.assert_close(got, target, atol=1e-10, rtol=1e-10, equal_nan=False)
    err = float((got - target).abs().max())
    shape = "×".join(map(str, target.shape)) or "标量"
    rows.append((name, shape, err))
    print(f"  PASS {name:18}  {shape:14}  max_abs={err:.2e}")


def run(stage, impl):
    global current
    if stage == "pixel":
        x, w, b, opt = grid()
        expected = conv2d(x, w, b, **opt)
        for idx in [(0, 5, 1, 2), (0, 5, 0, 0), (0, 3, 2, 3)]:
            current = f"pixel {idx}"
            compare(current, impl.pixel(x, w, b, idx, **opt), expected[idx])
        return
    if stage == "sep":
        for m in [1, 2]:
            current = f"separable_m{m}"
            rng = torch.Generator().manual_seed(900 + m)
            def rand(*shape):
                return torch.randn(*shape, generator=rng, dtype=DTYPE)
            x, dw, pw = rand(2, 3, 5, 6), rand(3*m, 1, 3, 2), rand(5, 3*m, 1, 1)
            bd, bp = (None, None) if m == 1 else (rand(3*m), rand(5))
            kw = dict(stride=(2, 1), padding=(1, 0), dilation=(1, 2))
            expected = conv2d(conv2d(x, dw, bd, groups=3, **kw), pw, bp)
            compare(current, impl.separable(x, dw, pw, bd, bp, **kw), expected)
        return
    data = [("worksheet", "group", grid())]
    data.extend((c[0], c[1], tensors(c, 1729+i)) for i, c in enumerate(CASES))
    for name, category, (x, w, b, opt) in data:
        if stage not in (category, "shape", "cost"):
            continue
        current = name
        expected = conv2d(x, w, b, **opt)
        hw = tuple(expected.shape[-2:])
        if stage == "shape":
            got = impl.output_hw(tuple(x.shape[-2:]), tuple(w.shape[-2:]),
                                 opt["stride"], opt["padding"], opt["dilation"])
            require(isinstance(got, tuple) and all(type(v) is int for v in got) and got == hw,
                    f"返回 {got!r}，预期整数二元组 {hw}")
            print(f"  PASS {name:18}  H,W={hw}")
        elif stage == "cost":
            got = impl.cost(x.shape[1], w.shape[0], tuple(w.shape[-2:]), hw,
                            opt["groups"], b is not None, x.shape[0])
            want = (w.numel() + (0 if b is None else b.numel()), expected.numel() * w[0].numel())
            require(isinstance(got, tuple) and all(type(v) is int for v in got) and got == want,
                    f"返回 {got!r}，预期整数二元组 {want}")
            print(f"  PASS {name:18}  参数 / MACs = {want}")
        else:
            snapshots = [(v, v.clone()) for v in (x, w, b) if v is not None]
            got = impl.manual_conv2d(x, w, b, **opt)
            require(all(torch.equal(t, before) for t, before in snapshots), "输入或参数被原地修改")
            compare(name, got, expected)


def report(impl, reference):
    layers = [
        ("普通 3×3", 32, 64, 3, 1),
        ("普通 1×1", 32, 64, 1, 1),
        ("分组 3×3 · G=4", 32, 64, 3, 4),
        ("逐通道 3×3 · m=2", 32, 64, 3, 32),
        ("DW 阶段 · m=1", 32, 32, 3, 32),
        ("PW 阶段 · 1×1", 32, 64, 1, 1),
    ]
    stats = []
    for name, ci, co, k, g in layers:
        layer = torch.nn.Conv2d(ci, co, k, padding=k//2, groups=g, bias=False)
        y = layer(torch.zeros(1, ci, 56, 56))
        p, mac = impl.cost(ci, co, k, (56, 56), groups=g)
        require((p, mac) == (layer.weight.numel(), y.numel() * layer.weight[0].numel()),
                f"报告中的 {name} 与 PyTorch 形状计数不一致")
        stats.append((name, co, p, mac))
    stats.append(("深度可分离 · DW + PW", 64, stats[-2][2]+stats[-1][2], stats[-2][3]+stats[-1][3]))
    baseline = stats[0][3]
    mode = "参考实现" if reference else "我的实现"
    body = [
        f"# Conv2d 参数量与计算量对照报告 · {mode}", "",
        "## 01　相同输入下的理论成本", "",
        "单张输入 32×56×56，空间步幅与膨胀率均为 1，3×3 补一圈零，1×1 不填充。"
        "各层均关闭偏置。整层输出空间为 56×56。MAC 计一次乘累加，按 2 FLOPs 折算，含补零位置。"
        "只统计卷积前向。表中耗用比例相对普通 3×3。", "",
        "| 结构 | 输出通道 | 权重数 | MACs | FLOPs（约） | 耗用比例 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, co, params, mac in stats:
        body.append(f"| {label} | {co} | {params:,} | {mac:,} | {2*mac:,} | {mac/baseline:.3%} |")
    body += ["", "DW 和 PW 两行展示最后一行的分解。DW 阶段仅输出 32 个通道，不能单独替代 32→64 的完整映射。"
             "逐通道 m=2 虽有 64 个输出，各自仍只读取一个输入通道。", "",
             "## 02　结构解释", ""]
    if reference:
        body += [
            f"- 分组数从 1 变为 4 时，每个输出可见的输入通道从 32 减至 8。权重数和 MACs 同时降至普通 3×3 的 1/4。",
            "- 1×1 混合当前位置的全部通道，失去了单层 3×3 直接读取空间邻域的能力。",
            f"- DW + PW 的 MACs 降低 {1-stats[-1][3]/baseline:.2%}，其中 PW 占组合的 {stats[-2][3]/stats[-1][3]:.2%}。"
            "逐通道阶段分别提取空间特征，随后 1×1 对结果做通道混合。",
            "- 两段间没有激活时，m=1 要求固定输入通道到所有输出的等效空间核互为标量倍数，任意普通卷积未必满足。"
            "理论计算降幅不能直接换算为墙钟加速比，还要测量内存访问、并行度和算子实现。",
        ]
    else:
        body += ["- 分组减少了哪些连接？____", "- 对比逐通道 m=2 和 DW + PW，各自能混合哪些通道？____",
                 "- 为什么同样的输出形状不能证明表达能力相同？____", "- 哪个阶段占比更大？理论 MAC 和实测速度会一致吗？____"]
    body += ["", "## 03　小张量数值核对", "",
             f"Python {sys.version.split()[0]} · PyTorch {torch.__version__} · CPU · float64。"
             "固定种子，绝对与相对容差均为 1e−10。输入为讲义样本及独立小型案例，"
             "以 torch.nn.functional.conv2d 对同一份权重的输出为参照。"
             "上表大尺寸只做计数校验，不用 Python 循环跑大图。", "",
             f"形状检查及计数检查各通过 {len(CASES)+1} 项。下面共 {len(rows)} 项数值检查，"
             f"最大绝对误差为 {max(v for _,_,v in rows):.3e}。", "",
             "| 样例 | 输出形状 | 最大绝对误差 |", "|---|---|---:|"]
    for name, shape, err in rows:
        body.append(f"| {name} | {shape} | {err:.3e} |")
    name = "reference/run_report.md" if reference else "my_report_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".md"
    path = ROOT/name
    if reference and path.exists():
        path = ROOT/("ref_run_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".md")
    with path.open("x", encoding="utf-8") as out:
        out.write("\n".join(body)+"\n")
    print(f"已写入 {path}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["env", *STAGES, "all"])
    parser.add_argument("--ref", action="store_true", help="改测参考实现")
    args = parser.parse_args()
    if args.stage == "env":
        x, w, b, opt = grid()
        y = conv2d(x, w, b, **opt)
        require(torch.isfinite(y).all().item(), "PyTorch 冒烟测试失败")
        print(f"PASS | Python {sys.version.split()[0]} | torch {torch.__version__} | CPU float64 | 环境就绪")
        return
    if args.ref:
        from reference import solution as impl
    else:
        import student as impl
    print("本次使用", impl.__name__)
    for stage in STAGES if args.stage == "all" else [args.stage]:
        print(f"\n[{stage}]")
        try:
            run(stage, impl)
        except Exception as exc:
            print(f"未通过 {stage} / {current}  {exc}", file=sys.stderr)
            if not isinstance(exc, (NotImplementedError, AssertionError)):
                traceback.print_exc()
            sys.exit(1)
    if args.stage == "all":
        report(impl, args.ref)


if __name__ == "__main__":
    main()
