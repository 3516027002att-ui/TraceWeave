# TraceWeave CLI

[首页](README.md) · [数据与恢复](data/README.md) · [实验登记](examples/replay-study.json)

在仓库内执行 `python -B -m traceweave` 或从任意工作目录执行 `python -B /path/to/TraceWeave/tw.py`。推荐 Python 3.12。相对路径以调用目录为准。默认索引和研究登记在 TraceWeave 仓库下的 `.traceweave/`，不进入 Git。无后台服务、模型调用或自动上传。

公开检出可离线运行 `verify`、`evidence`、`data list`、`data audit` 和 `data plan`。远程核对和下载需要 GitHub 发布草稿访问权限，恢复明文还需要独立身份文件。下文的跨盘索引、探测和回放示例依赖相应的本地材料，详见[数据说明](data/README.md)。

## 调用约定

每次在标准输出写一行 UTF-8 JSON。读取 `schema`、`version`、`command`、`ok`。成功读取 `result`，失败读取 `error.code`、`error.message` 和可选详情 `error.detail`。帮助同样输出 JSON。禁止参数缩写。只在显式指定 `--file -` 或 `--plan -` 时从管道读取单个 JSON 对象。报错后由调用方决定是否重试。

|退出码|含义|处理方式|
|---:|---|---|
|0|成功|查看具体分母、覆盖范围与 `complete`|
|1|未分类错误|保留参数与错误类型，排查实现|
|2|参数或输入格式错误|检查帮助、范围、重复键与单位|
|3|找不到登记、输入、索引、依赖或身份等|检查路径、批次覆盖与安装|
|4|摘要、观测、兼容性、I/O 或快照核验失败|保留原件，按详情处理|
|5|磁盘或传输预算不足|查看缺口、调整目标卷或选包|
|6|同名冲突、前缀不唯一、同输入多状态或索引占用|精确指定标识，换独立目录或等待写锁释放|
|7|GitHub 请求失败或超时|核对权限和网络，重跑同步可接续|
|130|中断|复核最近收据再继续|

## 从研究证据到复用

```sh
python -B tw.py evidence --query 逻辑网 --limit 5
python -B tw.py evidence --id 273-279 --lines
python -B tw.py verify --tests
python -B tw.py study add --file examples/replay-study.json
python -B tw.py study list
python -B tw.py study show old-window-ranking-v1
python -B tw.py study impact old-window-ranking-v1
```

- `evidence` 搜索主题、路径、摘要。编号是闭区间，结果有原段行号和 SHA-256。`--lines` 才返回原段。历史后续订正优先。旧池关联实例只用于演示回放。
- `verify` 核验历史档案、原段和表格自测。`--tests` 增加 25 项合成评分测试，需要 `requirements-test.txt`。CLI 自测另用 `python -B -X utf8 -W error -m unittest discover -s tests`，缺可选依赖时跳过对应测试。
- `study [--dir DIR] [--source ROOT] add --file FILE` 只新建一次。记录假设、证伪条件、对照、可见前缀、计分单位、分母、开发或验证划分、私图摘要和文件依赖。默认依赖相对仓库。私图只登记调用方给的摘要，程序不读图。更改研究问题请换 ID。查看或核对时沿用同一目录及依赖根。
- `study impact` 按文件 SHA 检测依赖变化，返回最早受影响的阶段和下游阶段。只改 `score` 可重评分，改 `readout` 先核缓存，改 `capture` 要重核采集条件。登记只覆盖声明的依赖，不能反推未登记的语义影响。

## 跨盘索引

```sh
python -B tw.py scan --full --require-complete
python -B tw.py lookup --sha 01152c52 --model qwen --details
python -B tw.py reuse --sha 01152c52 --model qwen --array q12 --position 181
python -B tw.py probe --sha 01152c52 --model qwen --position 0 --position 181 --array h12 --array kend
python -B tw.py replay --sha 01152c527507
```

- 默认原文根为同级目录 `OpenO1`，缓存根为 `D:/OpenO1-research`。从附件恢复后，给 `scan` 和 `replay` 明确指定 `--source DIR/source --cache DIR/cache`。给 `scan/lookup/reuse/probe` 同传 `--db DIR/index.sqlite3`。不同根目录用不同索引。
- `scan` 仅遍历[21 批、78 份固定任务收据](data/anchors.json)。增量模式复用大小、修改时间、设备、文件编号及任务摘要均未变化的行。首次快速扫描只检查 NPZ 头和依赖。`--full` 重算在场状态的 SHA-256。`--require-complete` 用于全量复核，小样包允许缺其他窗口。原始数据只读。已知缓存卷掉线时保留原索引，单件损坏时剔除该行并报告。索引可从原件重建。
- `lookup` 是索引快照。用 `--batch`、`--model`、`--sha` 筛选。`--limit` 与 `--offset` 分页。`verified_now=false` 表示仍须复核。
- `reuse` 在使用前重核原文、收据链、原生输出、八组 FP32 数组的形状和文件摘要。输入摘要前缀至少 8 位。同输入存在不同采集结果或配方时，补 `--batch` 或完整 `--state` 消歧。可用完整 `--weight --tokenizer --worker --config --recipe` 摘要逐项约束，或指定 `--chunk 0` 表示整窗。成功返回路径、模型标识和形状。缺数组或越界位置时返回重采数组的字节估算。权重和分词器使用采集时收据，不读取本机模型文件。
- `probe` 沿用复用校验。指定一个或多个零基 `--position` 或 Unicode 码点半开区间 `--span 3:15`，最多 64 个词片。按跨度相交选取，允许多个词片覆盖同一字符。默认只输出位置、概率和指定数组的统计，`--text` 才包含覆盖文字。第 i 个词片的 `observed` 来自位置 i−1，首词片为 null。`logp` 用自然对数，`surprisal_bits` 用比特，`rank` 从 1 开始。`next_best_logp` 是读完当前位置后对下一词片的最大对数概率。
- `--array` 可重复指定 `h0 q12 k12 h12 qend kend hend norm`。每行给出展平后的均值、L2 范数和原始字节 SHA-256，保留行形状。完整性校验读全文件，向量统计仅定位所需行。单点惊奇度、向量大小及相关性均不能直接当作语义增量或因果边。
- `replay` 复算已评分旧中介池。默认首窗及四模型，可用 `--model` 限定。选择 `--sha` 指定单窗或 `--all` 核对全池。重用原生词号和偏移，检查完整排名与并列。不会重新分词、打开私图或计算正确率。

## 复现全池

```sh
python -B tw.py data audit
python -B tw.py data plan --group mediation/old --dest .traceweave/old
python -B tw.py data sync --group mediation/old --dest .traceweave/old --max-download-bytes 7000000000
python -B tw.py replay --source .traceweave/old/source --cache .traceweave/old/cache --all
```

完整旧池 11 包共 6,965,365,474 字节密文。逐窗检查封存的原文、原生输出、内部状态和提议。任一文件缺失或名次有异即失败，`error.detail` 标出出错窗口及之前通过的窗口数。成功时四模型共 242 窗、968 份状态、261,144 份完整排名。每份排名对应一处数字、一种读法、一个角色、一份模型输入。计数不合并成研究样本量。

四模型全池 `counts_sha256` 应为 `a960a956aa01101c901a4b5573602b5fbbae842b368959903be65fb214407fe9`。它绑定逐窗计数及输入摘要，排名本身逐项与历史提议比较。仅指定单个模型时 `counts_pinned=false`，仍比较该模型全部提议。

## 从输入追溯原文和历史数组

```sh
python -B tw.py data sync --group provenance --dest .traceweave/refs --max-download-bytes 700000
python -B tw.py origin --root .traceweave/refs --sha 01152c527507
python -B tw.py origin --root .traceweave/refs --doi 10.1371/journal.pone.0269256 --attribution
python -B tw.py origin --root .traceweave/refs --all --limit 1 --xml-root ../OpenO1/研究主线/复核
python -B tw.py legacy --root .traceweave/refs --path observations.npz --limit 1
python -B tw.py data plan --package legacy-calibration-001 --dest .traceweave/refs
python -B tw.py data sync --package legacy-calibration-001 --dest .traceweave/refs --max-download-bytes 9000000
python -B tw.py legacy --root .traceweave/refs --kind calibration --check-dir .traceweave/refs
```

仅上述两条 `data sync` 会联网。两种查询使用标准库，先按包内清单摘要核验来源文件。`--limit` 范围 1–500，`--offset` 从零开始。计数与显式校验覆盖筛选后的全部条目，分页只影响输出项。

- `origin` 需要 `sources` 和 `window-sources`。按完整 DOI、输入 SHA-256 唯一前缀或 `--all` 检索，可再加 `--batch`。每行对应一对批次和输入，`package` 给出含该输入的观测包。相同输入可能跨批复用。`unique`、`multiple`、`unmatched` 分别计有一处、多处和无来源匹配的行数。`sources` 按 XML 摘要列出书目信息，`--attribution` 附完整原始署名。查询已登记却未入窗的 DOI 可得到空的 `items`。
- `--xml-root` 需要保留原目录的本地 XML。先查版本、长度和 DOI，再按对应的历史渲染规则重建指定区间，比较 UTF-8 字节的 SHA-256。未指定时 `verification=null`。坐标和例子见[数据说明](data/README.md)。
- `legacy` 需要 `legacy-index`。可按 `--kind`、`--volume`、`--path` 子串或 `--sha` 历史文件摘要前缀筛选，后者允许多条命中。按目录次序和每包 950 MiB 上限复算各类别的包内清单摘要。`packages` 可交给 `data plan`，`package_bytes` 为整包密文去重后的字节数。传 `--check-dir` 才逐项验证已恢复文件。
- 两种查询的 `missing_packages` 表示命中记录中尚无对应包的条数。源目录和映射文件可以独立取回，命中目录不代表观测已下载。

## 开跑前估算

```sh
python -B tw.py budget --each 100000 --cached qwen=20000 --temp-bytes 1000000 --parallel 2
python -B tw.py budget --plan examples/budget.json
```

按各模型**原生词片数**计，四模型相同字数的词片数可能不同。Qwen 和 decider 每词片各 36,864 字节，BLOOM 32,768，SmolLM2 25,600。缓存只扣除已复核的词片。持久数组、容器、输出和提议加到各自物理卷，每个临时副本乘并发数。共享卷合并计算，`reserve_bytes` 控制剩余空间，`budget_bytes` 限制本批额外峰值。未填的额外开销和保留量按 0 计算。估算不预留磁盘、不代表 RAM 或显存可用量。

## 实验隔离

本工具只供研究端查询。采集端只读连续原文，在隔离目录先封存原生状态和输出。盲提议独立封存后，研究端才能对照预织参考网。不要把查询结果、研究目录、解密目录、参考关系、问题提示或答案提供给被测模型。验证材料被用于调参后按开发材料记录。允许倒装、跳跃和省略，单列作者明示、读者补推、未能抽取、证据强度及真实世界真伪。
