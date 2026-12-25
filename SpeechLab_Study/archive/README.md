# 旧实验索引

这里保留历史源码、个人练习、讲义、样例权重和已生成的记录。按需回看。当前入口是上一级的 `bash start.sh`，旧日历不再安排作业。

| 原路径 | 现在的位置 | 保留的内容 |
|---|---|---|
| DL04 | DL04 | 感受野、已完成的 student.py、my_core 和 my_lab 结果 |
| DL05 | DL05 | CNN、本人 residual 与 collapse、notes.txt、原 example 参考报告 |
| DL05/DL06 | DL06 | RNN 补丁已拆平。student06.py、notes06.txt 原样保留，函数仍待填 |
| DL05/practice | grad_practice | practice1.py 原有手算练习，当前课程不调用 |
| 原根目录的 lab.py 等 | benchmark | 旧两周挑战、多模型、日历和 examples 示例榜单 |
| 原 data 与 DL05/data | ../data | 对照 7 份文件后去重，两个旧入口均指向同一份数据 |

在本页所在的 archive 目录内使用下列命令。

```bash
(cd DL04 && python3 check.py all)
(cd DL05 && python3 dl05.py check && python3 dl05.py ctc)
bash DL06/start.sh intro
bash DL06/start.sh demo --device cpu
(cd benchmark && python3 lab.py doctor)
```

DL06 调用同级 DL05 的引擎，参考训练仍会写入 DL05/runs 和 DL06/results，独立于新课设。旧说明中的 DL05/DL06 请改读为 archive/DL06。两周挑战与 DL05 的同名代码有不同版本及权重校验要求，因此各自保留。旧版 `prepare` 会重建共享的派生数据，本包已包含完整划分，日常无须运行。

`migration/files.csv` 逐项记录原始路径、新路径、处理方式和文件摘要。11 份旧文件更新了路径、兼容检查或说明，差异见 `migration/changes.diff`。移除了 51 个 Zone.Identifier、14 个字节码缓存、2 个无效重定向文件。没有清除旧成绩、词典授权、源码快照或课后记录。新包与原 ZIP 分开。
