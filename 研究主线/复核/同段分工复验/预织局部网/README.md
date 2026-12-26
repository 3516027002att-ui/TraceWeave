# 原文先读，参考网留在研究端

[问题、推导与结果](../../../先织局部网再筛内部读法.md)。从本目录进 `raw/scale`。预织局部网用于评测已发表文章中的可核字段，不代表完整论证。模型只见原文。状态和原生预测先封，后处理程序逐窗提议，研究端最后对照。原生预测为各位置下一词分布的读数，没有生成式答题。各版 share DOI，不累加样本。统一用 Python 3.12、`-B -X utf8`，核验用 check 或 verify，避免重复 write。

|目录|复查入口|先查什么|
|---|---|---|
|[scale](raw/scale/operations.md)|[两轮收据](raw/scale/checks/v2.jsonl)、[原文反例](raw/scale/witnesses.json)|GPU 校准、内存下限、原 XML、已知漏读|
|[long](raw/scale/long/design.md)|`long/late_diag.py test check`|编号未出现、逐号、句末三时点。同一末端和来源池的 394 处仅 142 次共同选择|
|[hold](raw/scale/hold/numeric.md)|[判据](raw/scale/hold/features.md)、[汇总](raw/scale/hold/numeric/summary.json)|先正文与先表格分开。文字排序器只从旧文完整复现训练|
|[decisions](raw/scale/decisions/design.md)|[同号多址](raw/scale/decisions/projection.json)、[迁移](raw/scale/decisions/numeric/transfer.json)|判断符号和地址分开，第三批表先末块增益|
|[follow](raw/scale/follow/design.md) 及 [extra](raw/scale/follow/extension.md)|`follow/reachable.py check`、`follow/denominator.py check`、`follow/throughput.py check`、`follow/compare_source.py check audit1`|两批独立分报。A 可续小数的表格地址，B 正文数→假设号→判断。覆盖与主检分母不同|
|[external](raw/scale/follow/external/design.md)|[取窗](raw/scale/follow/external/weave.md)、[软排序](raw/scale/follow/external/soft.md)、[运行](raw/scale/follow/external/run_ext.md)、`follow/external/limits.py check`|旧批上限复核与跨刊新检验分开。训练不读表格标签|

每个实验目录内的 private.json 只在研究端用于核验。字面一致、编号、判断、机制、适用范围和后用都要各自核实。对于“表里和正文写法互相冲突”，记录两处原文与哪一项受影响，不把表当作事实裁判。
