# 外刊复验运行与复核

在 `follow/external` 目录用 `python -B -X utf8 run_ext.py` 后接下列参数。先由研究端完成两份计划、四模型旧材料拟合与各自封存。运行器不取刊文、不构图、不拟合正文排序器。以下命令中的 `r1` 是本轮示例标签。

| 顺序 | 参数 | 产物与核验 |
| --- | --- | --- |
| 1 | `lock` | 先用原拟合核验器完整校验训练输入，再封存方法、旧程序、权重及来源收据、两份计划和两个前向锁。 |
| 2 | `verify-lock` | 核对方法锁和前向锁。追加 `full` 时再次检查旧训练缓存内容。 |
| 3 | `gpu numeric r1` | 两模型逐个进行表窗原生前向。 |
| 4 | `cpu r1` | 用已封表窗状态生成隔离读数，封存 `numeric/complete.json`。 |
| 5 | `gpu joint r1` | 四模型逐个进行正文原生前向，封存 `joint/states.json`。 |
| 6 | `observed numeric full`、`observed joint full` | 复核两批原生收据。省略 `full` 时跳过对原始大文件的重复摘要检查。 |
| 7 | `run a r1`、`run t r1`、`run b r1` | 分别生成两份表窗提议、两份触发扫描、四份正文提议。工人仅接收程序、相应输入、分词器或已封权重。 |
| 8 | `blind a`、`blind t`、`blind b` | 针对单个阶段重验输入、输出及收据。 |
| 9 | `seal` | 核齐全部八份收据，完整复核前向，形成 `blind_lock.json`。已有评分文件时禁止事后补封。 |
| 10 | `verify-blind` | 核验统一盲态锁及八份单独封印，可加 `full`。 |
| 11 | `score` | 先重验全部盲态回执，才打开私图评分。分别写 `numeric/summary_a.json`、`joint/summary_b.json`、`numeric/triggers.json`、`numeric/common_a.json` 和 `score_lock.json`。既有文件原样复核。 |
| 12 | `check` | 只重算核对，不写入评分文件。 |

`all r1` 会顺序完成方法锁、前向、读数、三组盲提议、完整封存和评分。每一步的独立命令可分别启动。单次 `all` 调用在同一进程内按阶段切换并恢复旧程序的路径。缓存固定为 `D:/OpenO1-research/20261224/follow/external/tables` 和 `D:/OpenO1-research/20261224/follow/external/sentences`。旧程序的运行时限、内存、温度和磁盘检查继续生效。

某个阶段失败时保留已有目录和日志。检查失败收据和资源后，使用新标签重试该阶段，如 `run b r2`。已封工作只复核。前向只补已有合格收据以外的窗口，未封隔离任务创建新的尝试目录。已有封印但内容不一致时停止，不能换标签掩盖差异。

空计划仍需核对完整的方法和拟合权重链。该任务不启动模型或隔离工人，保留明确的空回执，`empty` 为真，`outputs` 为空，资源项为空值。表窗空时也不会生成 `train.json`。按原评分器给出零分母及未通过结果。A 和 B 的通过判据相互独立。

合成自测命令为 `python -B -X utf8 run_ext_test.py -v`。测试在临时目录生成材料并替代训练和模型调用，不读外刊原件或真实结果。
