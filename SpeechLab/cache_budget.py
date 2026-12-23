"""第 2 周。按张量形状算字节数，没有运行模型，也没有测量显卡。"""
import csv
import sys


def state_bytes(t, batch=1, layers=4, kv_heads=4, head_dim=32, inner=256,
                state=16, kernel=4, item_bytes=2):
    """普通全历史 KV 与 Mamba-1 推理缓存。这里假定两种状态和 KV 均采用相同精度。"""
    kv = 2 * batch * layers * t * kv_heads * head_dim * item_bytes
    recurrent = batch * layers * inner * (state + kernel) * item_bytes
    return kv, recurrent


def table(file):
    out = csv.writer(file, lineterminator="\n")
    out.writerow(["tokens", "full_KV_KiB", "Mamba1_state_KiB"])
    for t in (16, 64, 128, 256, 512, 1024, 2048, 4096):
        a, b = state_bytes(t)
        out.writerow([t, a/1024, b/1024])


if __name__ == "__main__":
    table(sys.stdout)
