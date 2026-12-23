"""交互式选择课程并运行训练，命令不经过 shell。"""

import subprocess
import sys
from pathlib import Path

models = {
    5: ["cnn"],
    6: ["rnn"],
    7: ["lstm"],
    8: ["gru"],
    9: ["seq"],
    10: ["bahdanau"],
    11: ["mha"],
    12: ["encoder", "mlm"],
    13: ["gpt"],
    14: ["moe"],
    15: ["ssm"],
}
if __name__ == "__main__":
    for n, names in models.items():
        print(f"DL{n:02d}", *names)
    day = input("Lesson [5-15] > ").strip()
    if day.isdigit() and int(day) in models:
        tier = input("Budget [fast/cup/smoke, default fast] > ").strip() or "fast"
        if tier not in ("fast", "cup", "smoke"):
            raise SystemExit("Unknown budget")
        subprocess.run(
            [sys.executable, "lab.py", "train", *models[int(day)], "--profile", tier],
            cwd=Path(__file__).resolve().parent,
            check=True,
        )
