import torch
from torch import nn

torch.manual_seed(42)

x = torch.randn(2, 3)

model = nn.Linear(3, 2)

logits = model(x)

probs = logits.softmax(dim=-1)

loss = -torch.log(probs[0, 1])

logits.retain_grad()
probs.retain_grad()

loss.backward()

print("Input:")
print(x)

print("Probabilities:")
print(probs)

print("Probabilities gradient:")
print(probs.grad)

print("Logits gradient:")
print(logits.grad)

print("Weight gradient:")
print(model.weight.grad)

print("Bias gradient:")
print(model.bias.grad)


with torch.no_grad():
    # TODO 1：手动构造 probs 的梯度
    manual_probs_grad = torch.zeros_like(probs)
    manual_probs_grad[0, 1] = -1.0 / probs[0, 1]

    # TODO 2：手动构造 logits 的梯度
    manual_logits_grad = probs * (
        manual_probs_grad - (manual_probs_grad * probs).sum(dim=-1, keepdim=True)
    )

    # TODO 3：手动计算 weight 的梯度
    manual_weight_grad = manual_logits_grad.T @ x

    # TODO 4：手动计算 bias 的梯度
    manual_bias_grad = manual_logits_grad.sum(dim=0)

    # 数值验证
    torch.testing.assert_close(manual_probs_grad, probs.grad)

    torch.testing.assert_close(manual_logits_grad, logits.grad)

    torch.testing.assert_close(manual_weight_grad, model.weight.grad)

    torch.testing.assert_close(manual_bias_grad, model.bias.grad)

    print("PASS")
