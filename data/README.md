# 加密实验包

[返回首页](../README.md) · [CLI](../CLI.md) · [附件索引](manifest.json) · [采集任务摘要](anchors.json)

Git 仓库公开研究材料、代码和索引。加密包保存在未发布的 `v0.1.0` 草稿中，仅能由有草稿访问权限的账号取回。公开检出可离线使用 `data list`、`data plan` 和 `data audit`。当前提交的 `manifest.json` 列出已上传的包，`data list` 在分页前汇总件数、密文字节、展开字节及标准观测数。

## 先取一窗

Python 3.12，安装 [GitHub CLI](https://cli.github.com/) 并预先配置有草稿访问权限的账号。解密使用 [age 1.4+](https://github.com/FiloSottile/age/releases) 和 zstandard。只有 `data remote`、`data fetch` 和无 `--from-dir` 的 `data sync` 可能联网。程序先核对仓库名称与编号、发布编号、标签及草稿状态。无草稿访问权限或草稿已发布时停止。

```sh
python -m pip install -r requirements-data.txt -r requirements-test.txt
python -B tw.py data list --sha 01152c527507
python -B tw.py data plan --package mediation-demo --dest .traceweave/demo
python -B tw.py data sync --package mediation-demo --dest .traceweave/demo --max-download-bytes 21000000
python -B tw.py replay --source .traceweave/demo/source --cache .traceweave/demo/cache --sha 01152c527507
```

默认在 Windows 的 `%LOCALAPPDATA%/TraceWeave` 或其他系统的 `~/.local/share/TraceWeave` 下寻找 `identity/traceweave.agekey`。可用 `--identity FILE` 指向独立身份文件，`--age FILE` 指向 age 可执行程序。仅传文件路径，不传密钥内容。**另行离线备份身份文件**。仓库权限只能取回密文，身份文件遗失后 GitHub 不能恢复明文。请把密钥和解密后的受限材料留在仓库外或本机专用的忽略目录。

## 批量、按需与中断接续

```sh
python -B tw.py data audit --require-complete
python -B tw.py data remote
python -B tw.py data list --group mediation/old --limit 50
python -B tw.py data plan --group mediation/old --dest .traceweave/dev --reserve-bytes 10737418240
python -B tw.py data sync --sha 01152c527507 --dest .traceweave/dev --max-download-bytes 21000000
python -B tw.py data plan --all --dest .traceweave/full
```

- `data audit` 离线比对清单与[独立分包计划](layout.sha256)。计划依据采集收据索引、旧池分组、各批分包记录、历史数组及来源目录建立。每包对 `name group models windows observations inputs files unpacked` 八个字段按键排序、无多余空白的 UTF-8 JSON 计算 SHA-256。预期 302 包，其中标准观测 279 包、历史数组 20 包、目录 3 包。`--require-complete` 在缺包时返回 4。更换模型、输入、分组或展开大小会使校验失败。该检查只覆盖清单布局。远端附件用 `data remote` 检查，恢复到本地后再由 `data sync` 核验各文件。
- `plan` 只读，`sync` 才执行。必须显式选择 `--package`、`--group`、`--sha` 或 `--all`。包名和分组可同类重复。前缀至少八位，匹配多个输入时要求消歧。相同输入可出现在多个模型或批次，下载单位是整个包。
- `download_bytes` 计本次缺少的密文字节。`peak_extra_bytes` 按未完成包的展开量、每包收据上界、串行暂存和 16 MiB 余量保守估算。公共收据可能跨包重复，文件系统分配量另计。建议指定 `--reserve-bytes` 和 `--max-download-bytes`。先指定恢复目录所在卷，再看估算。空间不足返回 5。
- 下载后检查密文 SHA-256 和长度，流式解密、解压，逐文件核验清单。仅安装到目标目录，冲突文件不覆盖。该目录的文件系统须支持硬链接。独立目录下 `source/` 和 `cache/` 保留原来两卷的相对路径，`provenance/` 为来源与早期数组清单。
- `sync` 在每包安装后向 `.traceweave/receipts/` 写入该包内层清单。重跑时重验收据及每个已有成员，只补未完成包。中断时当前包从头重取，先前完整包保留。多个写入进程请使用不同恢复目录。单包 `fetch` 与 `restore` 不写批量收据。
- `data remote` 逐页比较包名、附件编号、状态、密文长度和 GitHub 提供的 SHA-256。`private` 表示仓库是否私有，`draft` 表示发布是否仍为草稿，`extra` 表示远端存在但当前版本清单未收录的名称。此命令不下载完整数据。

## 只留密文或离线恢复

```sh
python -B tw.py data sync --package mediation-demo --dest .traceweave/encrypted --encrypted-only
python -B tw.py data verify mediation-demo --file .traceweave/encrypted/mediation-demo.tar.zst.age
python -B tw.py data verify mediation-demo --file .traceweave/encrypted/mediation-demo.tar.zst.age --contents
python -B tw.py data sync --package mediation-demo --from-dir .traceweave/encrypted --dest .traceweave/offline
```

单包命令为 `data fetch PACKAGE --dest DIR [--encrypted-only]` 和 `data restore PACKAGE --file FILE --dest DIR`。仅核验密文和下载密文无需解密工具或身份。加 `--contents` 要求本机解密工具与身份文件，按顺序解密并核对包内清单、成员路径、大小和 SHA-256。结果中的 `installed=false` 表示未将明文成员写入磁盘。

## 研究范围和隔离

|分组|内容|使用范围|
|---|---|---|
|`mediation/old`|已评分旧池 242 窗、四模型状态、代码、回放收据及已封提议|开发回放，不作新盲测|
|其余标准批次|原文窗口、输出、状态数组、采集收据|只用于已有协议允许的研究端核验|
|`legacy/observation`、`legacy/reading`|早期观测与派生读数|历史复算，格式不同，不计入标准观测|
|`legacy/prediction`、`legacy/calibration`、`legacy/result`|已封预测、校准及结果|独立存放，不得用作无标签观测|
|`provenance`|来源、许可、输入匹配位置及历史数组的路径和摘要目录|查证材料，不能替代逐项授权|

### 从输入还原出处

`sources` 收录 1,586 份 XML 版本的元数据，含 1,584 个 DOI，其中 1,560 份标为 CC BY 4.0，26 份标为 CC0 1.0。编制 `window-sources` 时对全部 271,698,010 字节重新核对大小、文件 SHA-256 和 DOI。1 份没有正文，未参与任何窗口。两种独立匹配实现给出的版本与位置逐条相同。21 批的 1,481 对批次与输入均在指定语料和对应渲染下恰有一处匹配，涉及 810 个 DOI、810 份 XML，其中 804 份标为 CC BY 4.0，6 份标为 CC0 1.0。1,468 个不同输入中有 13 个跨批复用。

使用 [`origin`](../CLI.md) 查来源。首窗 `01152c527507` 对应 [10.1371/journal.pone.0269256](https://doi.org/10.1371/journal.pone.0269256) 的第 50 个段落元素，返回 `paragraph=49`、`span=[0,590]`。位置用 Unicode 码点，从零起，左闭右开。保存所有候选，匹配表示原文字节相同，不能推断每项论断的归属、读者的推理或现实因果。

|渲染|批次|坐标基准|
|---|---|---|
|`direct`|`base`、`extra`|段落、标题、公式、标签与直接表节点，按历史顺序用换行或制表符连接|
|`expanded`|其余表文与长窗批次|在前述规则上纳入 `table-wrap/alternatives/table`|
|`paragraphs`|`pilot`、`long-trial`|正文下全部 `p` 元素的文字按顺序用换行连接|
|`paragraph`|`mediation`|按 `body.iter('p')` 编号，裁去首尾空白后整段匹配，位置相对未裁剪段落|

标准观测的来源映射不覆盖所有早期数组。词号、向量或原文片段可能泄露内容，按受限材料保管。保留来源和署名，任何对外再分发都需另行复核许可。

### 早期数组

`legacy-index` 可在解密后定位 5,785 份历史文件的同卷相对路径、大小、文件摘要、类别及历史摘要出处。它没有包含上游收据的全部内容。已排除模型参数、可复算的冗余余弦副本、12 份缺少独立历史摘要的 NPY、私图、未评外刊和原始全文库。本仓库保存经选择的复现材料，原工作区仍应保留。
