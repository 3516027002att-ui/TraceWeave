# 外刊预织与分母

在 external 目录用 `python -B -X utf8 weave.py pin` 固定程序、抽样设计、目录锁、旧版抽取器、分词器标识及上限。目录锁 lock.json 需已存在。pin 无需读取新刊材料。catalog 完成后，依次用 `python -B -X utf8 weave.py write a`、`python -B -X utf8 weave.py check a` 构建和重算 A，B 将末尾字母换为 b。写入独占，已存在的输出不会覆盖。执行时复核 source_lock.json、sources.json、XML、DOI 及先前批次 DOI 排重。程序不下载文件，不加载模型权重。

A 使用原 graphs.choose_a，按 DOI 小写后 SHA256 升序保留最先 150 篇有窗文章。无窗及因篇数上限排除的文章均在 numeric/private.json。numeric/input.json 与 joint/plan.json 各自绑定 pre.json、来源锁、私图和 coverage.json。模型只接收 text 下的连续正文，私图和覆盖表留在研究端。

B 按 XML 顺序枚举完整正文段。至少两个不同的显式 H 号和一个符合旧版正则的严格小数才列为候选。图、表、表注、脚注、注释、嵌套段及含上述结构的宿主段都不作为候选，并分隔相邻区段。沿用旧版独立展示公式断窗，段内行文保留。以首个未覆盖且单段不超长的候选起步，在同一区段选能容纳的最末候选为终点。保留两端之间的所有原文，不加标记。四种分词器分别核对上限 2048，任一种单段超限时记录 too_long 并阻止跨过该段合窗。每篇最多四窗，余下未超长的合格段记 window_cap。正文分窗完成后才附表格判断与 graphs.alignment，未见表格判断也保留正文窗口。

B 的 joint/private.json 以 w004_02 这样的窗口键组织，后两位从 01 起。uses 列出被选为候选的段内各 H 号。alignment 还包括窗口中间有小数的完整段，保留无号、重印、冲突或其他不合格项。相同窗原文只保存和前向一次，不合并各自段号或文章。plan.order、included、tokens 和 total 按唯一原文计算。counts.selected 是窗口记录数，selected_papers 是入选篇数。无窗文章只出现在 joint/coverage.json。

coverage.json 的 papers 键对应源文章。B 的 ledger 每段一行，xml_p 为原始 XML 段号，p 为按旧版提升 alternatives/table 之后的段号。均从零开始。bounds 是旧版渲染全文上的字符区间，右端不含。window 指合格段所属窗口，covered 还标明中间段落。举例来说，只有 H1 及小数的过渡段保留 one_code 状态，落在两个合格段之间时也记录 covered。status 汇总段落分类，counts.unresolved_paragraphs 单列无法按旧结构展开的文章所含段数。

只在内存将 table-wrap 中 XHTML 命名空间的标准 HTML 表标签按本地名处理，原标签和位置在 format.xhtml 逐一保存。alternatives/table 走原规则。缺失表标识、未识别命名空间、缺少直接 tbody 等列为 format.layout 警告，element 是 body 深度优先遍历的零起序号。警告本身不强制删篇。旧解析器无法展开时，error 记录异常类型、程序位置、触发表达式与相应结构警告。未知表结构不补造判断。哈希不符、评分前的地址或覆盖断言失败均停止。原文中的数值、编号和出版者判断不作校订。

本地测试使用 `python -B -X utf8 weave_test.py -v`，仅用合成 XML 与旧批 e00、h30、e130。
