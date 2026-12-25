# DL05 · CNN 发音基线

旧课已归档。请在 archive/DL05 下运行本页命令，保留 ../../data 和同级 DL06。讲义为 DL05_CNN.pdf。

## 第一次做

先在 notes.txt 写下假设。WSL 中运行 bash start.bash，按 1 读讲义、9 打开记录、2 做上下文探针。也可用 WSL 进入本目录执行以下命令。

```powershell
python dl05.py intro
```

打开 student.py，完成第一处 TODO。保留对照 A 的 plain 分支，ACTIVE 无需手动设置。按菜单 3 做数值和梯度检查，4 训练两组，5 重开报告。下面是等价命令。

```powershell
python dl05.py check
python dl05.py run
python dl05.py trace phone night through
```

已保留你填过的 residual 和 collapse。若清空 TODO 1，check 和 run 会提示未通过。若想先确认整个工程能运行，用下方的 demo 跑两组参考实现。它不会替你完成 TODO。菜单 7 直接打开 example 中已训练好的报告，建议先独立记录猜想。

```powershell
python dl05.py demo
```

- 提交版必须用 run。核对 report.html 顶部写着“手写残差”。根目录的最新报告和 latest.json 会随新实验更新，旧报告保存在 pair_*.html。
- 自己的表格在 comparisons 子目录，最新目录可从报告底部“本次指标 CSV”进入。words.csv 的 delta 是 B 的音素错误数减 A 的，负数表示改善。
- 在 runs 下保留完整的 B 运行目录，含 best.pt、dev.json、epochs.csv、submission.csv、dev_errors.csv、配置与代码快照。runs/leaderboard.html 按硬件及预算分榜。example 中的成绩不参与个人榜。
- 完成后交 notes.txt、本次 metrics.csv 和 B 的 submission.csv。写明一个能被下一次实验推翻的结论。
- 运行 python dl05.py intro cuts 可在原有两对之外再比较 cat 与 cuts。

## 选做

```powershell
python dl05.py ctc
python dl05.py repeat
python dl05.py cup
```

第一条在写完 collapse 后检查 6 个例子，仅用于练习。第二条在 fast 预算下用 7、17、27 各跑一对，输出 repeat.csv，每对都保留单独报告。第三条只对 B 执行原计划的 cup 验证，32,768 个训练词、2,048 个验证词、10 轮、3 个种子。后两项可另找空闲时间做。各组顺序训练，测速时不要同时跑别的模型。

参考记录在 example/report.html 与 example/three_seeds.csv。前者用参考残差，后者在隔离副本中补全 student.py 验证手写路径。以下范围适用于分数解读。

- 控制的是数据、种子、宽度、参数量、训练轮数与读出头。实际耗时和运算量可不同。A 和 B 分别选择各自验证 PER 最低的轮次。单次 seed 7 的结果只描述这一组训练。
- P95 为预热后单词推理 100 次的第 95 百分位。吞吐用每批 64 词测 20 批。只含前向与贪心张量解码，排除磁盘、字符串、输入传输及打分。计时先后顺序、负载和硬件会影响结果。训练秒数仅统计训练循环。显存记录 CUDA 训练的峰值已分配张量内存。
- 课程只用训练和验证划分。程序不会自动做最终留出评测。请留到 DL16 再进行。这个本地基准取自去重音、单一读音的 CMUdict 子集，不等同于官方比赛。
- 原始数据和许可见 ../../data/ORIGIN.md 与 ../../data/LICENSE_CMUdict.txt。数据版本为 cmu39-v1。各组使用同一划分的前 N 个词。

## 接到 DL06

本包保留原版训练引擎、模型、数据与打分脚本。下一课可直接在此目录复用验证榜，先建立参考 RNN。用实际的两个运行目录替换下文占位名，选择相同种子、相同预算的实验。

```powershell
python lab.py train rnn --profile fast --seeds 7 --ref
python compare.py runs/CNN_RUN runs/RNN_RUN
```

若已有两周版，只需将想比较的完整运行子目录复制到原版 runs 下，保留原目录名，再用 python lab.py board 生成榜单。仅比较 CSV 无需修改 student.py。重新加载手写权重要求源文件和快照一致，建议在本课目录保留该版本。修改 student.py 后若 trace 提示哈希不符，请保留修改，重新跑 run，或在另建的副本恢复相应 src 下的 student.py。

## 环境

- 需要 Python 3.10+、NumPy、PyTorch。已配置 PyTorch 时无需额外安装。缺依赖可先按 https://pytorch.org/get-started/locally/ 安装与你的系统和显卡匹配的版本，再执行 python -m pip install -r requirements.txt。
- 推荐从已激活的 Python 环境中运行。默认优先 CUDA，可指定 python dl05.py run --device cuda 或 --device cpu。在 Windows 上若菜单找不到依赖，改用已激活环境的 PowerShell 执行相同命令。
- 已在 Linux、Python 3.12、PyTorch 2.8 CPU 上跑通。未在 Windows 或 RTX 5080 上实测。示例延迟无需作为本机目标。
