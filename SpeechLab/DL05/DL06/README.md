# DL06 增量实验 · 双向 RNN

适用于已解压的 DL05_Lab，Windows 11 + WSL2 Ubuntu。项目内复用 PyTorch、NumPy 和原始数据。无需用 Windows 的 Start.bat。若以前只在 Windows 装过 PyTorch，请先在 Ubuntu 激活有 PyTorch 的 Linux 环境。原项目要求 Python 3.10+。在 Ubuntu 中用 python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())" 确认环境。

## 第一次运行

在 WSL 终端进入有 dl05.py、student.py 和 data 的目录。将补丁 ZIP 放在这里，执行以下命令。

```bash
python3 -m zipfile -e DL06_Patch.zip .
bash DL06/start.sh intro
```

也可以先用 Windows 解压，将其中的 DL06 文件夹直接放在 dl05.py 旁边。若目录多套了一层，请纠正为 DL05/DL06/dl06.py。请保持 DL06 目录名的大小写。脚本按自身位置找数据。

intro 检查环境和数据，初始化 DL06/student06.py 和 DL06/notes06.txt。两个文件存在时原样保留。请填 student06.py 的 rnn_step。不要改模板 exercise.py，也不用碰 DL05 原来的 student.py 或 ACTIVE。按 PDF 第 2 页写单步，保持输入和返回值在同一设备。

```bash
bash DL06/start.sh check
bash DL06/start.sh run
explorer.exe DL06
```

打开 DL06/report06.html。若浏览器阻止本地跳转，打开终端打印的 results 子目录中的 report.html。写好 notes06.txt 后执行下方命令，自动生成可发回点评的本地小包，包含记录、手写训练时的代码快照、指标、预测和错词。不会上传文件。

```bash
bash DL06/start.sh pack
```

## 额外命令

| 命令 | 用途 |
|---|---|
| bash DL06/start.sh demo | 无需填写 TODO，体验参考训练。报告标注参考演示，不能作为手写作业打包。 |
| bash DL06/start.sh mask | 测试选做的 masked_step。主训练沿用 DL05 原掩码实现。 |
| bash DL06/start.sh run --device cuda | 强制 GPU，CUDA 不可用时直接报错。默认自动选择，也可用 --device cpu。 |
| bash DL06/start.sh run --fresh-cnn | 重训参考残差 CNN。换机器、换设置或关心训练耗时，建议加此选项。 |
| bash DL06/start.sh run --seed 17 | 单次换种子，可选 7、17、27。 |
| bash DL06/start.sh repeat | 三个种子分别训练并生成 repeat06.csv。报告保留三份，pack 只取最后一次。 |

也可用 python3 DL06/dl06.py 替换 bash DL06/start.sh。若需指定虚拟环境，使用 PYTHON=/绝对路径/python bash DL06/start.sh intro。若编辑器把脚本保存成 CRLF 换行，使用 Python 命令或将脚本改回 LF。若项目放在 Windows 的下载目录，Ubuntu 里通常可从 /mnt/c/Users/你的用户名/Downloads/ 进入，路径有空格时用双引号。

## 怎么判断一次实验有效

- A 是 DL05 的 B，即带残差的 CNN。程序在原 runs 中按新到旧查同种子、同环境记录和相同训练预算，核对协议、权重、核心脚本和逐词预测。避免选择旧实验中关闭捷径的 A。未匹配或显式要求时重新训练标准残差版。CPU 型号记录可能只有架构名，跨机器请用 --fresh-cnn。
- B 是原项目的框架双向 RNN，保留共享榜。C 调用你写的单步，使用同一份 B 权重重新验证并测速。A、B、C 的延迟在本机统一复测。RNN 正反方向各 32 维，CNN 和 RNN 都传给 64 维输入的 CTC 输出头。
- 另有一次真实的手写版训练，每轮都通过你的函数反向传播。它的预测由单独训练得到，不能拿它代替同权重的 C。看 training.csv 判断训练成本，看 metrics.csv 判断模型质量与同权重实现开销。训练计时不含验证和预测，显存为训练期间框架分配张量的峰值。
- CNN 和框架 RNN 追加到 DL05/runs 并刷新原 leaderboard.html 和 CSV，旧运行文件夹、DL05 的报告和笔记保持原样。独立手写训练在 DL06/results/本轮编号/manual 下。每轮报告含完整相对链接，移动时保留目录关系。验证榜使用前 4,096 个训练词、512 个验证词、5 轮。不会调用留出评测。
- 提交时只打包最近一次手写实验。若先 run 后 demo，最新报告会指向演示，旧报告仍可访问。重新 run 可生成新的手写提交。
- 代码检查会拒绝未完成的练习、错误维度或断开的梯度。双精度检查请勿硬编码 float32。GPU 上两条执行路径有微小数值差异时，先看固定权重的最大分数偏差和预测不同的词数。
- 本包在 Linux CPU、Python 3.12、PyTorch 2.8 下验证。没有在 Windows 11、实际 WSL2 或 RTX 5080 上实测。使用同一台机器、同一环境比较性能。
