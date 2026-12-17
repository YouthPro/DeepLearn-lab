"""独立的重叠计数实验。用全 1 输入与核隔离结构影响，无需先写完 student.py。"""
import torch
import torch.nn.functional as F


def show(label, weight):
    x = torch.ones(1,1,4,4,dtype=torch.float64)
    y = F.conv_transpose2d(x,weight[None,None].double(),stride=2)[0,0]
    inside=y[2:-2,2:-2]
    print(label, "H,W =",tuple(y.shape))
    for row in y.int().tolist():
        print(" ".join(f"{v:2}" for v in row))
    print("中心区域取值 =", sorted(inside.unique().tolist()),"\n")


if __name__ == "__main__":
    for k in (3,4):
        show(f"K={k}  S=2",torch.ones(k,k))
    w=torch.ones(4,4)
    w[0,0]=3
    show("K=4  S=2  仅改变左上权重",w)
