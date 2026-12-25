"""只比较前向数值、类型、设备和输入是否被改写。"""

import sys

import torch
from practice import to_frames, valid_frames


def run():
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        for b, t in [(1, 3), (2, 14), (4, 5)]:
            x = (
                torch.arange(t * b * 80, device=device, dtype=torch.float64)
                .view(t, b, 80)
                .transpose(0, 1)
            )
            saved = x.clone()
            want = torch.stack([x[:, j, k : k + 40] for j in range(t) for k in (0, 40)], 1)
            try:
                result = to_frames(x)
                torch.testing.assert_close(result, want, atol=0, rtol=0)
                torch.testing.assert_close(x, saved)
            except NotImplementedError:
                sys.exit("待完成  请编辑 lesson/practice.py 的 to_frames，保存后重新 check。")
            except Exception as exc:
                sys.exit(f"TODO 1  输入 {list(x.shape)}，检查帧的拆分顺序。\n{exc}")
        print("PASS  1/2  形状、位置顺序和非连续输入")
        for rows, counts in [
            ([[3, 1, 20, 0], [3, 1, 20, 19]], [6, 8]),
            ([[7, 0, 0]], [2]),
            ([[1, 1, 1, 1, 1], [2, 3, 0, 0, 0], [5, 5, 5, 0, 0]], [10, 4, 6]),
        ]:
            x = torch.tensor(rows, device=device)
            saved = x.clone()
            try:
                got = valid_frames(x)
                assert got.dtype in (torch.int32, torch.int64), "请返回整型长度"
                torch.testing.assert_close(
                    got, torch.tensor(counts, dtype=got.dtype, device=device)
                )
                torch.testing.assert_close(x, saved)
            except NotImplementedError:
                sys.exit("待完成  请编辑 lesson/practice.py 的 valid_frames。")
            except Exception as exc:
                sys.exit(f"TODO 2  每个词应有一个有效帧数，PAD 不计入。\n{exc}")
        print("PASS  2/2  每个词的有效长度与设备", device)


if __name__ == "__main__":
    run()
