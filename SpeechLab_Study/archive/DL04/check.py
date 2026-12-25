"""DL04 | python check.py env / span / trace / probe / core / extra / all [--ref]"""
import argparse
import csv
import sys

from cases import torch, network, DT, ROOT, stamp, EXPERIMENTS, BASE, DIL, PAD

# 各案例的 span 用偏移集合独立计数，trace 和 probe 用批量 PyTorch 前向作数值参照。
M = {label: layers for label, layers, _ in EXPERIMENTS}
SPAN = [
    ("unit",((1,1,0,1),)), ("plain",M["A"]), ("early",M["B"]),
    ("middle",M["C"]), ("holes",M["D"]), ("late",M["E"]),
    ("padding",(PAD,(3,2,1,1),PAD)), ("mixed",((2,2,0,1),(3,1,2,2)))
]
TRACE = [
    ("plain",19,M["A"],6), ("early",19,M["B"],2), ("mixed",19,M["C"],5),
    ("holes",19,M["D"],3), ("edge",9,(PAD,)*3,0),
    ("right_edge",7,((3,2,1,1),PAD),3), ("off_center",19,M["A"],2),
    ("even",12,((2,2,0,1),(2,1,0,2)),2)
]
PROBE = [
    ("plain",9,10,(BASE,)*2,"ones",(2,3)), ("early",12,11,M["B"],"ones",(0,0)),
    ("holes",13,15,M["D"],"ones",(0,2)), ("edge",7,8,(PAD,)*2,"ones",(0,0)),
    ("sign",7,9,(BASE,),"signed",(2,4)), ("sparse",10,10,M["F"],"center",(1,2))
]
EXTRA_SPAN = [
    ("jump_only",((1,3,0,1),(1,2,0,1))),
    ("wide",((4,2,2,1),(2,3,1,3),(3,1,2,2))),
    ("empty",())
]
EXTRA_TRACE = [
    ("inner_pad",9,((3,1,0,1),(3,1,2,2)),0),
    ("only_padding",5,((1,1,2,1),),0),
    ("pad_gap",9,((3,2,1,1),(2,1,1,3)),1),
    ("empty",5,(),4)
]
EXTRA_PROBE = [
    ("cancel",9,11,(PAD,DIL),"signed",(2,1)),
    ("identity",4,7,(),"ones",(1,5)),
    ("nonlinear",8,7,(PAD,),"relu",(4,3))
]


def ref_offsets(layers, target):
    # 结构参照：忽略边界，直接枚举线性路径。
    points = {target}
    for k,s,p,d in reversed(layers):
        points = {i*s - p + t*d for i in points for t in range(k)}
    return points


def validate(imp, family, case):
    name, *spec = case
    if family == 'span':
        layers, = spec
        a, b = ref_offsets(layers,0), ref_offsets(layers,1)
        want = (max(a)-min(a)+1,min(b)-min(a),min(a))
        got = imp.geometry(layers)
        if not isinstance(got,tuple) or not all(type(v) is int for v in got) or got!=want:
            raise AssertionError(f"预期 (r,j,left)={want}，得到 {got!r}")
    elif family == 'trace':
        length,layers,index = spec
        # 每张图亮起一整列，检查目标输出是否响应。只做一维卷积，避免另一轴的边界干扰。
        z = torch.eye(length,dtype=DT).unsqueeze(1)
        for k,s,p,d in layers:
            z = torch.nn.functional.conv1d(z,torch.ones(1,1,k,dtype=DT),stride=s,padding=p,dilation=d)
        want = set(torch.where(z[:,0,index] > 0)[0].tolist())
        got = imp.trace(length,layers,index)
        if not isinstance(got,set) or any(type(t) is not int for t in got):
            raise TypeError("trace 需要返回由 Python 整数组成的 set")
        if got!=want:
            raise AssertionError(f"漏掉 {sorted(want-got)}，多算 {sorted(got-want)}")
    else:
        h,w,layers,mode,(r,c)=spec
        model=network(layers,mode)
        f=(lambda v: torch.relu(model(v)-1.5)) if mode=='relu' else model
        x=(torch.arange(h*w,dtype=DT).reshape(1,1,h,w)%7-3)/4
        orig=x.clone()
        delta=torch.eye(h*w,dtype=DT).reshape(h*w,1,h,w)
        expected=(f(x+delta)[:,0,r,c]-f(x)[0,0,r,c]).reshape(h,w)
        got=imp.probe(f,x,(r,c))
        if not torch.equal(x,orig):
            raise AssertionError("调用 probe 后原输入已变化，请检查原地修改")
        if not isinstance(got,torch.Tensor):
            raise TypeError("probe 需要返回二维张量")
        torch.testing.assert_close(got,expected,atol=1e-10,rtol=1e-10)
        return float((expected-got).abs().max())
    return None


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='core',
                        choices=['env','span','trace','probe','core','extra','all'])
    parser.add_argument('--ref',action='store_true')
    args=parser.parse_args()
    if args.stage=='env':
        z=network((BASE,))(torch.ones(1,1,3,3,dtype=DT))
        if z.item()!=9:
            sys.exit("PyTorch 环境异常")
        print("PASS | Python",sys.version.split()[0],"| torch",torch.__version__,"| CPU float64")
        return
    if args.ref:
        from reference import solution as imp
    else:
        import student as imp
    print("当前实现",imp.__name__)
    results=[]
    for family,required,extra in [('span',SPAN,EXTRA_SPAN),('trace',TRACE,EXTRA_TRACE),('probe',PROBE,EXTRA_PROBE)]:
        selected=[]
        if args.stage in ['core','all',family]:
            selected+=required
        if args.stage in ['extra','all']:
            selected+=extra
        for case in selected:
            try:
                err=validate(imp,family,case)
            except Exception as exc:
                print(f"FAIL | {family} / {case[0]} | {type(exc).__name__} | {exc}",file=sys.stderr)
                if isinstance(exc,(AssertionError,NotImplementedError)):
                    sys.exit(1)
                raise
            print(f"PASS | {family:<6} {case[0]}")
            results.append([family,case[0],'PASS','' if err is None else err])
    print(f"PASS {len(results)} / {len(results)}")
    if args.stage in ['core','all','extra']:
        path=ROOT/f"{'ref' if args.ref else 'my'}_{args.stage}_{stamp()}.csv"
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            out=csv.writer(f)
            out.writerow(['测试组','样例','结果','最大绝对误差（仅扰动）'])
            out.writerows(results)
        print(path.name)


if __name__=='__main__':
    main()
