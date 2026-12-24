import torch
import torch.nn.functional as F

x = torch.tensor([[3, 1, 20, 0], [2, 15, 24, 19]])
ids = torch.tensor([[7, 7, 0, 7, 2, 2, 8, 9], [1, 1, 2, 0, 2, 3, 3, 4]])
# TODO 1：判断原始输入中哪些位置是有效字母

valid = x.ne(0)

# TODO 2：每一个字母对应两个预测帧
frame_valid = valid.repeat_interleave(2, dim=1)

# TODO 3：清除无效位置的预测
ids = ids.masked_fill(~frame_valid, 0)

# TODO 4：构造向右移动一位的预测张量
prev = F.pad(ids[:, :-1], (1, 0))

# TODO 5：判断哪些位置出现了连续重复
duplicate = ids == prev

# TODO 6：将重复的位置清零
result = ids.masked_fill(duplicate, 0)
