import torch
from torch import nn

z = torch.randn(16, 12, 128)

# TODO 1：创建预测头

classify = nn.Linear(128, 150)


# TODO 2：执行线性变换
scores = classify(z)

# TODO 3：转换成 [B, Frames, Classes]
logits = scores.reshape(16, 36, 50)

# TODO 4：自动统计预测头参数量
params = classify.parameters()

# TODO 5：输出每个预测帧中得分最高的类别编号
ids = logits.argmax()
