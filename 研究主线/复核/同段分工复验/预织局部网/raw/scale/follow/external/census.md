# B 全文分母与地址复核

全部盲提议封存后，在 external 下运行 `python -B -X utf8 census.py write`，再用 `python -B -X utf8 census.py check`。首次执行独占写入 census.json，后续重算严格比较。两次输出一致仅说明复算可重复，仍应单独查看 issues 和 discrepancy_counts。材料锁或文件哈希不符时停止。自测命令为 `python -B -X utf8 census_test.py -v`，用合成材料、内存清单及旧批原件。

## 范围

复核器对 sources.json 内每篇文章遍历 XML body，按原始段序识别嵌套和结构排除，另行渲染连续文本，计算四套本地分词器长度。它从区段末尾向前试读各个合格终点，按 XML 序重建每篇至多四窗。模型权重、前向状态、提议与计分均不参与。原件目录之外或下载失败的文章不在本次分母内。

表格遍历覆盖所有 table-wrap 里的 tr 直接子单元，保留单元原始前导空白。XHTML 标准表标签在内存映射，alternatives 下直接 table 提升，保留原段号对照。复用上层 audit1/cue.py 的正则、判断符号和 process_document 做二次交叉核验，对其去空白后的位置加回偏移。正文印字按去首尾空白的单段计，表中印字按全篇所有表单元计。严格小数统一两种负号。逐行核对唯一编号和判断，不用被测算法的结果校正原件。同一单元首尾空白会影响原始区间，例如单元前有两个空格时，0.11 的地址为 [2,6)。

## 查看结果

- counts 下的 raw_paragraphs 为原 XML 段数，all_body_paragraphs 为可读正文段数。candidates_paragraphs、included_paragraphs、too_long_paragraphs、window_cap_paragraphs 分别给出全文候选、入窗、单段超长及窗限数量。带 _papers 后缀的字段计涉及篇数。零项字段可能省略。
- candidates_primary 计所有正文候选中至少两个不同可见号各有一个合格表文对应的段。included_primary 只计其中入窗的段。in_windows 还包含中间正文段。linked 统计地址唯一且判断可确定的数字，包含对应编号未在本段出现者。number_status 细分数值所属各状态，按阶段统计时集合之间有交叉。
- docs 下逐篇保留 rows、windows、locations、table、row_hints 和 layout。xml_p 从原 XML body 第 0 段计，p 是提升表格后的段号。bounds 是全文字符区间，evidence 中的 pos 与 codes 相对于去首尾空白的段。locations 的每条为表序号、行序号、列序号、原单元字符起止。序号从 0 开始，区间右端不含。
- broader 记录宽式小数中严格规则未按同一跨度命中的写法，仅供审查。blocked_apparent_candidates 罗列在结构排除范围仍有两个编号和严格小数的段，父子段可能计到相同文字，不回填正文分母。未识别表命名空间见 layout.unknown。未按语义猜测其他未匹配编号或判断。
- issues 中 doc、at 和 field 定位文章、窗口或段以及差异类型，expected 为独立重建值，saved 为封存值。核对覆盖表与参考项的并集，缺行、多行、重复地址、跨界、冲突及编号偏差均保留。若窗口键不一致，先看 missing_window、extra_window 及 window_specs，再查对应段落。
- shared 按 DOI 对照 A 和 B 实际入窗集合。common 为共享论文数，union 为并集论文数，overlap_doi 与 overlap_windows 另查两任务在同篇全文字符地址上的交集。只核对 A 的文献、来源和共享窗口信息，不复算 A 的数字配对。
