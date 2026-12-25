# 旧版两周发音预测挑战

这是归档说明。只在 archive/benchmark 下运行本页命令。旧日期与课程顺序已暂停，数据目录统一为 ../../data，DL04 在 ../DL04。

主任务为英文拼写到音素的转换（G2P）。你负责当日一个函数、一组对照、一次错误分析。项目提供全流程代码，使用真实 CMUdict 数据。解压后可离线训练，程序不会上传数据或联系外部服务。先读 DL_Benchmark_14D.pdf 的第 1–4 页。

## 1　WSL2 (Ubuntu) 运行

建议解压到 WSL2 原生 Linux 文件系统（如 `~/projects/SpeechLab`），不要放在 `/mnt/c/...` 下，读写速度会快很多。用 Python 3.10+、NumPy 和 PyTorch。激活你的虚拟环境（venv / conda）后，可直接用纯命令行、`make` 快捷命令，或运行交互式菜单 `./start.sh`（菜单支持用 `explorer.exe` / `wslview` 自动在 Windows 侧打开 PDF、HTML 榜单和 SVG 图）。

```bash
chmod +x start.sh ../DL04/start.sh
python3 lab.py doctor
python3 lab.py check
python3 lab.py train rnn --profile fast --ref
python3 lab.py board
```

也可用 `make` 快捷命令：`make menu`（交互菜单）、`make dl04`（DL04 菜单）、`make doctor`、`make check`、`make rnn`、`make board`、`make probes`、`make daily`。

缺依赖时先在 Ubuntu 终端运行 `nvidia-smi` 确认 WSL2 已直通宿主机 NVIDIA 驱动，再根据 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 安装 Linux CUDA 版 PyTorch 并执行 `python3 -m pip install -r requirements.txt`。若 doctor 显示 CPU，先确认当前激活的 Python 解释器正确；可明确传 `--device cuda` 防止无意回退到 CPU。主程序默认有 CUDA 用 CUDA，否则用 CPU。计时请勿并行启动其他训练。可用 `python3 lab.py check --device cpu` 排查设备差异。

根目录的代码独立于 DL04。原感受野实验只改 ../DL04/student.py。12 月 19 日起改根目录 student.py，先保留参考函数不动。默认 ACTIVE 为空时，全项目可以直接跑。

## 2　每天的提交方式

以 DL06 为例，先跑一次参考版，记下预期。只填根目录 student.py 的 rnn_step，再将该文件第一处 ACTIVE 改为 `ACTIVE = {"rnn_step"}`。保存后执行以下命令。

```bash
python3 lab.py check
python3 lab.py train rnn --profile smoke
python3 lab.py train rnn --profile fast --note "manual cell"
python3 lab.py train rnn --profile fast --ref --note "native reference"
```

检查输出中该函数应标记 student。运行检查前，未启用函数的占位代码不会执行。同一天只打开本次对照所需函数。手写单步路径按时刻展开，框架路径打包变长序列。对齐前向后，速度差可反映实现差异，不能只归因于架构。若自己调试到一半，随时加 --ref 获得可跑的整套参考模型。--ref 仍需 student.py 语法有效。

- DL05 residual，DL06 rnn_step，DL07 lstm_step，DL08 gru_step。
- DL09 shift，DL10 bahdanau，DL11 multihead，DL12 block，DL13 greedy，DL14 top2，DL15 scan。
- DL16 负责选择提交、复查错误、做一次留出评测、写结论。完整模型见 models.py，函数参考见 reference.py，检查见 checks.py。
- DL15 的 scan 使用离散递推。每步对上次状态逐元素乘 exp(dt × A)，加 dt × u × B，然后沿状态轴用 C 加权求和。初态为零。A 为 [D,H]，B、C 每个时刻为 [N,H]，状态为 [N,D,H]。其余结构由系统提供。SSM 是选择性状态空间教学实现，逐步 Python 循环无法反映优化后的 Mamba 内核速度。

## 3　同一个任务，三档预算

| 预算 | 训练词 | 验证词 | 轮数 | 用途 |
|---|---:|---:|---:|---|
| smoke | 256 | 64 | 1 | 排错，不做选型 |
| fast | 4096 | 512 | 5 | 每日单变量试验 |
| cup | 32768 | 2048 | 10 | 正式比较，三个种子 |

三档共用划分前缀，分榜比较。先 fast，再将有价值的候选带到 cup。为防止只挑一次好运结果，正式比较统一用 7、17、27。每天 2–3 小时含阅读、开发、观察训练及分析。完整多种子实验可在后台顺序执行，不能保证本机一定在课内结束。建议每次改变一个因素，在 experiments.csv 填下假设和实际运行 ID。

```bash
python3 lab.py train cnn rnn lstm gru --profile cup --seeds 7 17 27 --ref
python3 lab.py train seq bahdanau --profile fast --ref
python3 lab.py train mha encoder mlm --profile fast --ref
python3 lab.py train gpt moe ssm --profile fast --ref
python3 lab.py train gru --profile fast --width 96 --lr 0.003 --ref --note "wider"
python3 probes.py
```

可选宽度 32、64、96、128。默认 64，单向循环隐藏宽度为一半，双向拼接。所有基准固定 batch 128、FP32、AdamW、学习率 0.003、梯度裁剪 1、相同种子下相同样本次序。最佳轮按验证 PER 选，平局取较早轮。控制的是训练数据和轮数，计算量、参数量、所需秒数可能不同。固定种子不保证不同设备逐比特一致。

## 4　哪些变化可解释

| 命令名 | 结构与任务 | 对照建议 |
|---|---|---|
| cnn | 字母嵌入、两层 1D 卷积和局部残差、CTC | 检验只看局部能到什么水平 |
| rnn / lstm / gru | 双向循环编码器、同一 CTC 输出 | 固定宽度换循环单元 |
| seq / bahdanau | 双向 GRU 编码，GRUCell 逐步解码，固定向量或动态读取 | 比较是否回读源端，对长词分组 |
| mha | 单层多头注意力和残差，CTC | 验证多头计算与形状 |
| encoder / mlm | 两层 Pre-LN 编码器，后者附加 15% 遮字重建，权重 0.2 | 检查遮字辅助目标，借用 BERT 思路 |
| gpt / moe | 两层因果解码器，将拼写作为前缀，稠密前馈或四选二稀疏层 | 比较每步专家调用、延迟、参数与错误率 |
| ssm | 因果深度卷积、输入相关步长、选择性扫描与门控，CTC | 比较质量与代价，不据此推断长文本能力 |

CTC 给每个字母两帧。训练对多种合法对齐求和，贪心解码先合并连续相同帧，再删空白。数字 0 表示空白或填充。自回归模型学习 39 个音素与结束符，监督目标在模型内部右移，评估只输入拼写。为统一代价上限，最多解码 16 步，已结束样本后续补零，预测在首次结束符截断。若未发出结束符则按生成的音素串计分。gpt 和 moe 的主榜使用全前缀重算，另做的 KV 等价检查不计入主榜。不同模型族可能同时改变编码方式和读出头，跨族只比较整个系统表现。

## 5　数据与评分

来源及授权见 data/ORIGIN.md 与 data/LICENSE_CMUdict.txt。去掉编号、重音和注释，按词拼写聚合。只保留 3–14 个 ASCII 字母、去重音后只有一种读音、最多 15 个音素且能用 2 帧/字母表示的词。重复相邻音素需要额外空白帧。用 SHA-256 对协议名和拼写排序，前 32,768 词训练，之后 2,048 词验证，再后 4,096 词留出，其余不用。内置原始词典和划分，校验见 manifest.json。用 `python3 lab.py prepare` 可重建三个 TSV，重建会覆盖这三个派生文件。这个划分由本项目定义，不能直接对比论文榜单。近似拼写、词根和专名仍可能跨集合。

主指标 PER = 全部词的音素编辑距离之和 / 全部参考音素数 × 100%。插入错误多时可超过 100%。辅指标为整词音素全对比例。按 3–5、6–8、9–14 个字母报告。多音词、重音和自然句子中的读音消歧没有覆盖，预测不能直接当作英语学习词典答案。

训练输出在 runs/运行编号。config.json 记录随机种子、代码哈希、数据和环境。src 保存核心快照。best.pt 为权重，epochs.csv 为各轮数据，dev_errors.csv 含逐词错误，submission.csv 是可重算的验证提交，dev.json 含分桶及资源数据。直接打开 runs/leaderboard.html，或用 CSV 分析。预跑结果单独在 examples，不混入本机榜。

- PER 优先。单次表中“前沿”表示没有另一项提交在 PER 和 P95 上同时不差且至少一项更好。三种子表按 PER 均值排名，同时显示样本标准差。相同配置多次提交时复赛取各种子最近一次。
- P50、P95 的单位为毫秒。正式时预热 10 组，批量 1 测 100 次，批量 64 测 20 次取吞吐。计时范围为前向与张量贪心解码，排除字符串处理、磁盘、输入传输和编辑距离，CUDA 在边界同步。当前实现的循环层打包包含取长度带来的同步。训练秒数排除验证，wall_s 另计全流程中训练开始到测速完成的时长。
- 显存为 CUDA 训练循环中 PyTorch 已分配张量的峰值，含常驻训练数据，不等于系统显示的整卡占用。CPU 项留空。训练和延迟请在同一设备、同等负载下比较。不可拿 CPU 示例速度作为 RTX 5080 门槛。
- `python3 probes.py` 在 diagnostics 输出 50 步初始化梯度和理论缓存表，并核对单层 KV 缓存等价与专家计数。该梯度实验用单向模型，避免双向泄漏首位。数字任务不参与发音榜。

## 6　查看样例、配对比较和最终提交

以下前三条可以直接使用包里的参考权重。compare.py 对同一验证集、预算和种子的两个提交逐词比较，输出有改善和退化的词。用 2,000 次按词配对重采样给出差值区间，只描述验证词的抽样波动，不包含种子和调参选择的不确定性。

```bash
python3 lab.py predict examples/cup-gru-7-20261218-163735-228a9d phone night through
python3 lab.py score examples/cup-gru-7-20261218-163735-228a9d/submission.csv --profile cup
python3 compare.py examples/cup-lstm-7-20261218-163713-ed613b examples/cup-gru-7-20261218-163735-228a9d
```

最后先锁定一种配置。用你自己的三条 cup 运行目录名替换下面的 RUN7、RUN17、RUN27，再执行。为便于区分，CLI 将短目录名解析到 runs。若使用自己的代码，先备份文件并将训练快照还原到项目根目录。参考实现不依赖 student.py 的改动，但要保持该模块可导入。

```bash
python3 lab.py final RUN7 RUN17 RUN27
```

程序在读取本地留出标签之前写入 final/locked.json，随后按三个模型分别预测，保存 test_7.csv 等预测文件和 report.json 汇总。不会自动打开第二次提交。若中断，用 `python3 lab.py recover` 恢复已锁定的本地运行。该机制用于实验自律，字典和留出标签实际在本地，不具备远程比赛防作弊能力。选定方案前不要查看留出标签或用它调参。
