# TraceWeave · 迹织
从原文追踪信息增量 Token，检验模型能否识别论证中的依据、复用与综合。

[研究证据索引](证据/索引.md) · [理论详稿](研究主线/开放式研究的证据与可辨识性详稿.md) · [实验设计](研究主线/独立验证规范详稿.md) · [平台方案](研究主线/研究平台取舍与状态留存.md)

TraceWeave 是供研究 Agent 调用的**非交互式 CLI**。每次执行输出一行 UTF-8 JSON。研究快照源自 OpenO1，原始记录截至 2026 年 12 月 26 日。默认离线，支持研究登记、证据查询、磁盘预算、跨盘索引、词片观测、状态复用和旧池排名回放。

**公开范围**包括代码、研究快照、选定的已评分结果和实验包索引。下列四条命令可直接在仓库根目录离线运行。原始模型状态保存在受限的加密附件中，发布草稿未公开。

历史目录中的 `test` 代表当次实验的划分。例如，[长文诊断](研究主线/复核/同段分工复验/预织局部网/raw/scale/long/test/late_diag.json)含 82 篇文章的逐项评分记录，后续研究已[复用这批文章](研究主线/复核/同段分工复验/预织局部网/raw/scale/follow/revisit/README.md)。读过记录再调整的方法，需要另选未见材料验证。

[命令与错误码](CLI.md) · [加密实验包清单](data/manifest.json) · [恢复与核验](data/README.md) · [登记示例](examples/replay-study.json)

```sh
python -B tw.py verify
python -B tw.py evidence --id 277 --lines
python -B tw.py budget --each 100000
python -B tw.py data list --sha 01152c527507
```

上述命令只需 Python 3.12 标准库。运行 `python -B tw.py --help` 或任一子命令的 `--help` 可读取 JSON 帮助。数据与 Git 历史分开保存，源代码检出不会下载模型状态。

## 先看一条会接错的边

[一篇社会科学论文](https://doi.org/10.1371/journal.pone.0262001)在正文中写出 *p* = .013。表 3 也有一个 0.013，却在标准误一栏。该行的间接效应估计值为 −0.047。即使数字在各自位置只出现一次，按字面相等连接正文与表格，仍会把两种统计量混为一谈。

这给抽图程序提出了一个可检验的要求。它必须指出数值属于哪个事件、承担什么角色，以及后文究竟用了哪个判断。参考网留在研究端。模型只读连续原文，先封存内部观测和原生输出，再封存提议，最后对照评分。作者的表达允许倒装、跳跃和省略。读者自己补出的推导单独记录。

在另一个旧池主检中，11 篇文章的 12 段共有 78 个可核数字。其中 39 个是区间端点，只有 12 个是表格明示的间接效应点估计。要求一段内每个数字都能在原文中定位到相应中介名时，文字句法法全中 4 段，加入内部读数的四个模型分别全中 2、2、3、2 段。这批开发结果尚未证明内部表征普遍优于文字对照。

[核对评分记录](研究主线/复核/同段分工复验/预织局部网/raw/scale/follow/revisit/mediation/old/scored.json) · [核对统计口径与分母](证据/开发复核摘要.json) · [阅读实验方案](研究主线/复核/同段分工复验/预织局部网/raw/scale/follow/revisit/mediation/protocol.md)

## 阅读路线

|研究问题|入口|
|---|---|
|什么是信息增量，如何从词片走到逻辑网|[从增量 Token 到逻辑网](研究主线/从增量Token到逻辑网.md) · [理论与可辨识性](研究主线/开放式研究的证据与可辨识性详稿.md)|
|如何识别连续推导和独立方向|[广度与深度](研究主线/广度与深度.md) · [真实文本检验](研究主线/真实文本怎样检验逻辑网.md)|
|四个小模型读到了什么，哪些结论被反例修正|[预织局部网和对照实验](研究主线/先织局部网再筛内部读法.md) · [读完编号后的文字对照](研究主线/复核/同段分工复验/预织局部网/raw/scale/follow/revisit/README.md)|
|如何复用模型观测、控制磁盘占用|[状态留存与回放](研究主线/研究平台取舍与状态留存.md) · [回放程序](研究主线/复核/状态留存回放.py)|
|已有方法与创新边界在哪里|[相关工作详录](研究主线/相关工作与创新边界详录.md) · [辅助实验](backward_evidence/README.md)|
|研究路线如何演变|[阶段报告及订正](研究主线/信息增量Token阶段进展报告-2026-12-21.md) · [12 月 21 日原版 PDF](output/pdf/信息增量Token阶段进展报告-2026-12-21.pdf) · [研究日志](研究日志.md)|

[279 条索引](证据/索引.md)指到 150 份文档的具体行。早期假设、失败与订正均保留。判断当前证据范围时请优先查看后续复核。完整逻辑网的自动恢复，以及广度、深度对未见追问表现的预测力，仍待独立检验。

## 有草稿权限时复现一窗

持有发布草稿访问权限和独立 age 身份文件时，按[数据说明](data/README.md)配置 GitHub CLI、age、NumPy 和 zstandard。下面只取约 20.1 MB 的开发样包，复算四个模型在同一窗上的排名。

```sh
python -B tw.py data sync --package mediation-demo --dest .traceweave/demo --max-download-bytes 21000000
python -B tw.py replay --source .traceweave/demo/source --cache .traceweave/demo/cache --sha 01152c527507
python -B tw.py scan --db .traceweave/demo/index.sqlite3 --source .traceweave/demo/source --cache .traceweave/demo/cache --full
python -B tw.py probe --db .traceweave/demo/index.sqlite3 --sha 01152c527507 --model qwen --span 0:13 --array h12
```

预期 `rank_lists=864`，`forward_calls=0`。九种读法中只有四种属于[精简状态留存实验](研究主线/研究平台取舍与状态留存.md)，该项分母为 384。前者检验重放是否一致，后者检验保留部分读数的效果。二者都无法单独判定逻辑关系是否正确。

## 有草稿权限时只取目录

```sh
python -B tw.py data sync --group provenance --dest .traceweave/refs --max-download-bytes 700000
python -B tw.py origin --root .traceweave/refs --sha 01152c527507
python -B tw.py legacy --root .traceweave/refs --kind calibration
python -B tw.py data plan --package mediation-demo --dest .traceweave/demo
```

三个目录包合计约 660 KB。给出输入摘要可查到论文 DOI、XML 版本、原文位置和观测包名。反查 DOI 可区分同文多版本及跨批复用。历史数组按文件摘要或路径定位。核验细节见[数据说明](data/README.md)。

## 本地查证

使用 Python 3.12，在仓库根目录运行。以下命令只依赖标准库，无需联网、模型、GPU 或原始数据盘。

```sh
python -B -X utf8 核验.py
python -B -X utf8 读.py 273-279
python -B -X utf8 读.py 277 原
python -B -X utf8 读.py find 逻辑网
```

第一条检查[收录文件摘要](证据/收录文件.sha256)、索引指向的原段、主要导航与统计分母，并运行两项表格自测。若要加跑 25 项合成评分测试，可在独立环境中安装 NumPy。

```sh
python -m pip install -r requirements-test.txt
python -B -X utf8 核验.py --tests
```

合成测试覆盖评分、并列、缺失、重采样、表头和数值角色。历史实验中的模型前向与语料获取需要各自的运行环境。

## 收录范围

- 收录研究稿、历史日志、实验设计、研究代码、阶段报告、图表及选定的已评分结果。[开发复核摘要](证据/开发复核摘要.json)给出旧池的计数和原文件 SHA-256，[提取程序](证据/提取旧池统计.py)可在持有对应原件的本机复算。
- 私有参考图、未评外刊材料、模型权重、第三方全文库、密钥与本机运行目录不随仓库分发。已完成的原生状态、已评分旧池提议和选定历史数组保存在加密草稿附件中，范围以当前提交的清单为准。历史文稿部分链接指向原工作区，独立检出请使用 `tw.py verify`。
- 已封存的文件按原始字节保留。每个实验的开发集、验证集和观察时点分别解释。同一批文章在不同方法下反复使用，样本量不能相加。
