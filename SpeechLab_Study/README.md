# SpeechLab · 神经网络课程设计

**今天打开 NN01_Forward.pdf，只改 lesson/practice.py。** 用三个词看懂 CNN 的输出层和 CTC。训练交给 PyTorch 自动求导。无需先补旧课，也无需切换 ACTIVE。

## 第一次运行

将整个新目录解压到 WSL2 Ubuntu，例如 `~/projects/SpeechLab_Study`，与原版分开放。激活装有 PyTorch 和 NumPy 的 Python 3.10+ 环境，进入本文件所在目录。

```bash
bash start.sh
# 写完 lesson/practice.py 的两处 TODO 后
bash start.sh check
# 选做，观察同一小批的训练
bash start.sh step
```

`check` 在未填写时会提示待完成。即使练习没填，演示和课设也能独立运行。把思路记入 `lesson/notes.txt`。在 WSL 里可以用 `explorer.exe .` 打开当前文件夹。指定解释器时可用 `PYTHON=/完整路径/bin/python bash start.sh`。

## 去哪里找

| 目录 | 内容 |
|---|---|
| lesson | 当前练习、检查和记录。做完再看 walk.py 里的 TinyCNN.forward |
| project | 后续课设。先读 model.py，等理解双向网络再看本目录 README.md |
| data | 唯一一份 CMUdict 与原始划分，保留许可证和来源。旧课也用它 |
| results | 仅运行课设训练后自动创建。每次新建实验目录 |
| archive | 原 DL04、DL05、DL06、两周挑战与手算梯度练习。路径见其 README.md |

本包使用原始 `cmu39-v1` 划分，按词预测音素，不读取麦克风或播放声音。已带数据，无需下载数据集。旧 PDF 和日历保留原日期与路径，以新入口为准。

## 环境排查

```bash
python3 -c "import sys,torch,numpy; print(sys.executable,torch.__version__,torch.cuda.is_available())"
bash start.sh doctor --device cpu
```

若环境缺依赖，先在 WSL 的虚拟环境内按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 选择适用于自己机器的版本，再用 `python3 -m pip install -r requirements.txt` 补齐。已有可用环境可直接复用。只在 Windows 安装的 Python 包与 WSL 的环境分开。

第一课固定 CPU。课设默认自动选择设备，可用 `bash start.sh doctor --device cuda` 明确测试显卡。实测环境为 Linux CPU、Python 3.12、PyTorch 2.8、NumPy 2.3，未在 Windows 11、WSL2 或 RTX 5080 实机验证。
