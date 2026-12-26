# A 的整数点触发复核

独立目录放原版 ranker.py、trigger_a.py、已核验的 tokenizer.json、test 和空的 out。无 train。每窗四件输入沿用 job_a。运行 `python -I -B -X utf8 -u trigger_a.py`。只新建 out/摘要.json，顶层有 hash、prefix_sha、counts、rows。自测在 scale 目录执行 `python -I -B -X utf8 follow/trigger_a_test.py old`，省略 old 只测合成样例。

**第一遍只看前缀。** 沿用原小数左界、可选正负号和整数，读到点就触发，即使位于窗末。先独立重切至该点的前缀，检查与原生词号及偏移完全一致。每条记录 a 为整数起点含符号，cut 为点后字符位置，q 为最后已读词片下标。未对齐时 q 为空。所有坐标从零起、右端不含。只在已读前缀内检索更早完成、符号与整数印字相同、点后可读出纯数字词片的小数。pool 元素为来源起、止、首词号。native 是切口的全词表首选。第一遍记录计算 prefix_sha 后才读取稀疏投影和后缀，去掉 post 可重验摘要。

- prefixes 等于 unaligned 加 aligned。aligned 分为 no_prior、no_match、no_piece、pool，分别表示没有读完的先前合法小数、有小数但整数前缀不同、匹配但来源无可用词片、有可续来源。最后一项按全词表首选是否在池内再分 native_in_pool 与 native_out。
- 第二遍用完整印字分类。invalid 含点后无数字、仅一位、尾接单词字符或点加数字。pool_invalid 除以 pool，表示所有可续来源触发中被旧印字筛选挡掉的非合格小数比例。native_invalid 除以 native_in_pool，是全词表首选也可续接时的对应比例。窗末未成数只说明本窗内不可见。pool_legal_no_repeat 另计虽合法但无相同完整印字者，不能据此判断作者关联真伪。
- legacy 为重建旧 pre 提议数。其余合法小数按 legacy_no_piece、legacy_no_prior、legacy_no_match、legacy_no_source_piece 依序区分。legacy_compatible 要求早期原生切口及来源池完全一致。legacy_top 是旧 spans 的地址编号。projection_missing 是有池却缺稀疏投影的次数，不算弃权。旧投影覆盖本身依赖完整印字，不能作为触发条件。复核能确定可续来源及原生首选，不能恢复未存储的池内最优词或树模型决定。
