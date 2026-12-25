import torch
from torch import nn


class MyRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()

        self.hidden_size = hidden_size

        # TODO 1：定义两个 Linear 层
        L_input = nn.Linear(input_size, hidden_size, bias=True)
        L_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        # x: [B, T, D]

        # TODO 2：获取输入形状
        B, T, D = x.shape()
        # TODO 3：初始化隐藏状态
        hidden_init = x[:, 1, :]
        # TODO 4：提前完成所有时间步的输入变换
        hiddens = torch.zeros_like()
        # TODO 5：逐时间步更新隐藏状态，并保存每一步结果

        # TODO 6：将所有隐藏状态组合为序列输出

        return output, h


torch.manual_seed(42)

x = torch.randn(3, 14, 64)

model = MyRNN(64, 32)

output, h = model(x)

print(output.shape)
print(h.shape)
