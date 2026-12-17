"""DL03 | 使用 python check.py env 检查环境。python check.py core 完成必修。"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    sys.exit("当前环境不能导入 torch，请先在已安装 PyTorch 的 Python 环境中运行。")

ROOT = Path(__file__).resolve().parent
DT = torch.float64
torch.set_num_threads(1)
# 名称，批量及输入形状，输出通道，核，步幅，填充，输出补偿，组数，膨胀，有偏置
CASES = [
    ("asymmetric", (1, 1, 2, 2), 1, (2, 2), 1, 0, 0, 1, 1, False),
    ("edge_a0", (1, 1, 1, 2), 1, (1, 3), (1, 2), (0, 1), 0, 1, 1, False),
    ("edge_a1", (1, 1, 1, 2), 1, (1, 3), (1, 2), (0, 1), (0, 1), 1, 1, False),
    ("channels", (2, 2, 3, 4), 3, (2, 3), (2, 1), (1, 0), (1, 0), 1, 1, True),
    ("pointwise", (1, 3, 2, 4), 2, (1, 1), 1, 0, 0, 1, 1, False),
    ("overlap", (1, 2, 4, 3), 2, (3, 3), 2, 1, 1, 1, 1, False),
    ("bias_once", (1, 2, 2, 2), 3, (2, 2), 3, 0, 1, 1, 1, True),
    ("groups", (2, 4, 3, 2), 6, (3, 2), (2, 1), (1, 0), (1, 0), 2, 1, True),
    ("dilation", (1, 2, 3, 2), 4, (3, 2), (1, 2), (1, 1), (0, 1), 1, (2, 1), False),
    ("depthwise", (1, 3, 4, 4), 6, (2, 3), 2, 1, (1, 0), 3, (1, 2), True),
]
REQUIRED = 7


def tensors(i):
    tag, shape, co, k, s, p, a, g, d, has_bias = CASES[i]
    rng = torch.Generator().manual_seed(1217 + i)

    def rnd(*dims):
        return torch.randn(*dims, generator=rng, dtype=DT)

    x, w = rnd(*shape), rnd(shape[1], co//g, *k)
    if i == 0:
        x = torch.tensor([[[[1., 2.], [3., 4.]]]], dtype=DT)
        w = torch.tensor([[[[1., 2.], [0., -1.]]]], dtype=DT)
    if i in (1, 2):
        x = torch.tensor([[[[2., 1.]]]], dtype=DT)
        w = torch.tensor([[[[1., 2., 3.]]]], dtype=DT)
    if tag == "bias_once":
        x.zero_()
    b = rnd(co) if has_bias else None
    return x, w, b, dict(stride=s, padding=p, output_padding=a, groups=g, dilation=d)


def validate(got, want):
    if not isinstance(got, torch.Tensor):
        raise TypeError("输出需要是 torch.Tensor，检查是否忘记 return")
    torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-10, equal_nan=False)
    return float((got - want).abs().max())


def shape(impl, i):
    x, w, b, kw = tensors(i)
    ref = F.conv_transpose2d(x, w, b, **kw)
    del kw['groups']
    got = impl.output_hw(tuple(x.shape[-2:]), tuple(w.shape[-2:]), **kw)
    want = tuple(ref.shape[-2:])
    if not isinstance(got, tuple) or not all(type(v) is int for v in got) or got != want:
        raise AssertionError(f"预期整数二元组 {want}，得到 {got}")
    return 'x'.join(map(str, want)), 0.0


def patch(impl, i):
    # 在非零底图上写一个脉冲的贡献，能发现错误覆盖和负索引绕回。
    st = (2, 2)
    p, ij = [((0, 0), (1, 1)), ((1, 1), (0, 0)), ((1, 1), (1, 1))][i]
    k = torch.tensor([[1, -2, 3], [4, 0, -1], [2, 5, -3]], dtype=DT)
    x = torch.zeros((1, 1, 2, 2), dtype=DT)
    x[0, 0, ij[0], ij[1]] = 2.
    want = F.conv_transpose2d(x, k[None, None], stride=st, padding=p)[0, 0] + 5
    dst = torch.full_like(want, 5)
    impl.write_patch(dst, x[0, 0, ij[0], ij[1]], k, ij, st, p, (1, 1))
    return str(tuple(want.shape)), validate(dst, want)


def forward(impl, i):
    x, w, b, kw = tensors(i)
    ref = F.conv_transpose2d(x, w, b, **kw)
    snapshots = [(v, v.clone()) for v in (x,w,b) if v is not None]
    got = impl.manual_conv_transpose2d(x, w, b, **kw)
    if not all(torch.equal(a, old) for a, old in snapshots):
        raise AssertionError("请不要原地修改输入或权重")
    return str(tuple(ref.shape)), validate(got, ref)


def identity(impl, i):
    # 用独立的普通卷积核验内积恒等式。偏置会破坏线性，这里固定关闭。
    z, w, _, kw = tensors(i)
    yt = impl.manual_conv_transpose2d(z, w, None, **kw)
    x = torch.randn(yt.shape, dtype=DT, generator=torch.Generator().manual_seed(998+i))
    del kw['output_padding']
    y = F.conv2d(x, w, None, **kw)
    if y.shape != z.shape:
        raise AssertionError("普通卷积与粗网格尺寸不匹配")
    return "scalar", validate((x*yt).sum(), (y*z).sum())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="core",
                        choices=["env", "shape", "patch", "forward", "identity", "core", "extra", "all"])
    parser.add_argument("--ref", action="store_true", help="仅测试参考实现")
    args = parser.parse_args()
    if args.stage == "env":
        x,w,b,kw = tensors(0)
        if F.conv_transpose2d(x,w,b,**kw)[0,0,1,1].item() != 9.:
            sys.exit("环境自检失败")
        print("PASS | Python", sys.version.split()[0], "| PyTorch",torch.__version__, "| CPU float64")
        return
    if args.ref:
        from reference import solution as impl
    else:
        import student as impl
    print("本次实现", impl.__name__)
    tests = []
    for i in range(len(CASES)):
        extra = i >= REQUIRED
        if args.stage == "extra" and not extra:
            continue
        if args.stage not in ("extra", "all") and extra:
            continue
        for fn in (shape, forward, identity):
            if args.stage in (fn.__name__, "all", "extra", "core"):
                tests.append((fn, i, CASES[i][0]))
    if args.stage in ("patch", "core", "all"):
        tests += [(patch, i, name) for i,name in enumerate(("interior","top_left","bottom_right"))]
    tests.sort(key=lambda t: [shape, patch, forward, identity].index(t[0]))
    rows = []
    for fn, i, name in tests:
        try:
            dims, err = fn(impl, i)
        except Exception as e:
            print(f"FAIL | {fn.__name__} / {name} | {type(e).__name__} | {e}",file=sys.stderr)
            if isinstance(e,(NotImplementedError,AssertionError)):
                sys.exit(1)
            raise
        print(f"PASS | {fn.__name__:<8} {name:<15} {dims:<16} {err:.3e}")
        rows.append([impl.__name__,fn.__name__,name,dims,err])
    print("PASS",len(rows),"/",len(tests))
    if args.stage in ("core", "all", "extra"):
        tag="ref" if args.ref else "my"
        target=ROOT/f"{tag}_{args.stage}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        with target.open('x',encoding='utf-8-sig',newline='') as file:
            out=csv.writer(file)
            out.writerow(["实现","测试","样例","尺寸","最大绝对误差"])
            out.writerows(rows)
        print("结果已保存",target.name)


if __name__ == "__main__":
    main()
