# 多个分支同时读一篇文章，哪些计算可以省掉

假设四个分支共读了一万字，随后各自收到一个新字。若生成器直接返回一个原生 ID，四个分支各自登记这个 ID 即可。若收到的是四个字串，重新编码后连前文最后几个 ID 都可能变。再假设四个分支都追问了同一条结论，一支的新增内容恰好撤回了原来的证据。此时，即使四份答案碰巧相同，也不能直接把同一条证据链交给所有分支。

这个例子给出了三种不同的工作量。第一种来自接收原始输入，第二种来自恢复规定的分词结果，第三种来自回答问题并保留出处。**后文能帮助我们决定前文哪些位置值得细算，前提是先说清楚此刻要交给下游什么。**

## 先固定每次追加后可观察的结果

可以把一次请求看成在分支 $b$ 上追加一段输入，再询问 $q$。实验至少要区分以下几种输出。

* 当输入是生成器已经发出的 ID，原始序列就是依据。[native_stream.py](native_stream.py) 查表还原字节，在 UTF-8 字符完整后登记原文位置。重新编码同一串字节可能得到另一条合法序列。特殊标记需要单独约定，接收、解码和建立映射仍有成本。
* 当输入是文本，若每次都承诺完整前缀的规范 ID 和原文区间，可以让调用方维护旧结果，接收一段尾部撤销和一段新增记录。[seam_core.py](seam_core.py) 实现的是这种可撤回输出。要求每次复制一份独立完整数组会改变问题。
* 若只需回答某个后文查询，[demand_native.py](demand_native.py) 只返回有序前八名和正贡献单元的原文区间、ID 及分值变化。它仍需扫过历史文本。它没有承诺给出这些单元在全文中的第几个 token，也没有承诺恢复全部逻辑关系。

令 $T_i$ 为第 $i$ 次追加后的规范记录序列，比较时同时检查 ID 和原文区间。令 $p(i)$ 指向追加前的版本，$h_i=|\operatorname{LCP}(T_{p(i)},T_i)|$ 为两版的最长公共前缀长度。若只允许返回一个撤销数和逐项列出的新尾部，则任意正确算法至少要列出 $|T_i|-h_i$ 条新记录。保留超过 $h_i$ 条就会留下首处不一致，保留恰好 $h_i$ 条即可达到这个计数。总输出量因而至少为

$$
\sum_i \bigl(|T_i|-h_i\bigr).
$$

若每次都要交付独立完整数组，计数变成 $\sum_i |T_i|$。若允许返回持久化结构的引用，或允许只报告已稳定的前缀，这两个计数都不直接适用。上述推导仅约束输出项数。它没有给出寻找拼接位置、抽取证据、搬运内存或神经模型推理的时间下界。[seam_audit.py](seam_audit.py) 用原生分词器逐前缀重放，检查撤销数、补丁应用结果和分支隔离。

## 一个旧 token 在什么条件下还能用

**拼接处有共同 token 已有直接的数学依据。** Berglund 与 van der Merwe 在 [Formalizing BPE Tokenization](https://arxiv.org/pdf/2309.08715#page=7) 的 Corollary 2 中说明，给定两条合法核心 BPE 序列 $\tau_1|u|\tau_2$ 和 $\phi_1|u|\phi_2$，在相同的完整 token $u$ 处可以得到合法的 $\tau_1|u|\phi_2$。文中讨论的 HuggingFace 语义也满足这个性质。紧接着的 Algorithm 1 和 Theorem 1 已经给出连接后局部修复的算法及证明。第 8 至 10 页另在 proper dictionary 等前提下讨论回看范围。[NCMA 2023 正式记录](https://doi.org/10.4204/EPTCS.388.4)。

这可以解释为什么本地程序尝试从尾部的一个完整 token 重新开始。若切点仍位于同一预分词单元内，重算得到的第一个完整 token 与旧值相同，且对应同一段原始字节，就可以在这个位置拼接核心 BPE 序列。还需要单独核实归一化、跨块特殊标记、正则预分词和字符偏移。两个不相干位置恰好出现同一 ID 无法满足这些前提。[stream_workload.py](stream_workload.py) 中整条记录拼接成功的样本，也不能替代任意切块下的证明。

**维护当前结果和永久承诺某个输出有不同的算法。** Jiang 与 Gong 的 [Incremental BPE Tokenization](https://arxiv.org/pdf/2605.30813#page=7) 第 5.4、6 节和附录 G 给出核心 BPE 的增量更新与稳定输出方法。固定合并规则、历史查询为常数时间时，最长 token 为 $t$ 个字节，每个新增字节维护末 token 的最坏成本为 $O(\log^2 t)$。各前缀的末 token 隐式组成一棵树，回溯才能列出完整结果。作者还追踪可能成为未来祖先的节点，利用共同祖先确定哪些前缀可以发布。[ICML 2026 会议页](https://icml.cc/virtual/2026/poster/63148)和 [Rust 实现](https://github.com/ModelTC/mtc-inc-bpe)均可查。

Verma 与 Ying 的 [Component-Weighted Centroid Search for Exact Incremental BPE](https://arxiv.org/pdf/2609.40016#page=3) 在 Theorem 1 中按候选子问题大小分配搜索权重，将同一核心更新界降到 $O(\log t)$。论文报告普通文本上两种方法的实测速率相近，在连续空格、连字符上差异更大。[公开实现](https://github.com/harshit5674/component-weighted-bpe)按字节提供末 token 和起点。该稿标注为 NeurIPS 2026 的 AXIOM 工作坊。两种复杂度都没有包含每步重新列出一万字历史的成本。

**如果下游永远不能撤回，评测就要计入延迟。** Dalirrooyfard 与 Ye 的预印本 [Online Tokenization with Optimal Delay in Linear Time](https://arxiv.org/pdf/2610.19139#page=3) 在 Definition 4.9 中使用所有未来续写共同保留的最长分词前缀。设其为 $S(x)$，允许延迟 $k$ 时，发布的序列 $z$ 满足 $S(x_{1:n-k})\preceq z\preceq S(x_{1:n})$。Theorem 1.1 的零延迟困难性针对允许分词规则作为输入的一般问题。Theorem 1.7 在给定特殊标记、覆盖全部输入的正则与合并表时，给出延迟 $O(mt)$、总时间 $O(n(\log^2 t+\log m+\log\min(n,b)))$ 的算法，$m$ 为合并规则数，$b$ 为正则回看参数。[公开实现 hiriluk](https://github.com/morganstanley/MSML/tree/main/papers/Online_Tokenization_with_Optimal_Delay_in_Near_Linear_Time)。对每个当前前缀都能正确撤销和补写，仍不足以保证零延迟稳定发布。

**离 Agent 会话追加最近的直接对照是 TokTier。** Zhang 与 Cao 的预印本 [TokTier](https://arxiv.org/pdf/2607.29678#page=5) 第 2.5、3.2 和 3.3 节分开管理分词状态与模型 KV 状态。它在重算窗口内匹配位置和 ID，要求匹配段至少有两个 token、覆盖范围超过最大 token 长度，且包含该分词器家族可确认的预分词边界。检查失败就扩窗，必要时回到全文。论文第 6 页图 5 给出了具体例子。[仓库说明](https://github.com/asu-idi/toktier)还区分了 Rust 的 Session::append 返回 TokenPatch 与 Python 接口重新交付全量历史 ID 的代价。

因此，比较本地方案时，全文重算应作为正确性参照。主要性能对照应同时包含按稳定预分词边界重算、带边界检查的窗口修复，以及在同一预分词单元内维护末 token 的算法。依次报告进入预分词的字节数、进入核心 BPE 的字节数、扩窗次数、回退次数、撤销项、新输出项和缓存规模。若没有运行外部实现，就只写成本地对照，不能用论文报告的吞吐量计算相对加速。

## 四个分支同时读到同一句话，能否只算一次

先区分相同的句子和相同的因果前缀。[本地分支实验](branch_report.md)中，4,864 条受控输入只有 1,136 种后一句。每种后一句对应的正反结论数恰好相等。即使把每句都记下来，只看后一句的决策器至多答对一半。倘若相同的后一句指向了不同的前文证据，我们仍然可以复用独立的字符处理，却不能让四个分支共用同一份上下文判断。

Zheng 等人在 [SGLang](https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf#page=6) 第 3 节已经用 RadixAttention 组织共享前缀 KV，并对叶子做 LRU 淘汰。Theorem 3.1 和附录 A.3 的最优性有清楚的适用范围。面对离线的一批请求，且缓存容量至少容纳最长请求时，深度优先顺序能实现最优缓存命中率。动态生成长度、并发到达和有限容量会改变实际工作量。[NeurIPS 2024 会议页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)及[公开项目](https://github.com/sgl-project/sglang)。

Feil 与 Lipp 的预印本 [RadixMLP](https://arxiv.org/pdf/2601.15013#page=2) 第 3 节、图 1 和 Algorithm 1 进一步讨论同批序列的计算去重。逐位置操作可在压缩的前缀树上执行，在注意力前展开，之后再收回。第 5.2 节讨论低冗余批次的附加代价。[项目地址](https://github.com/michaelfeil/radix-mlp)可查，本文仅依据论文描述其算法。

对本地实验而言，每个前缀只计算一次的固定层数模型应当进入主对照。[四分支探索性回放](cascade_notes.md)中，普通改写下按关系从 4 层升到 16 层，比同样共享前缀的固定 16 层少用 50.69% 乘加。换成同样共享的固定 8 层，降幅只剩 1.38%，正确证据链为 1,024 对 1,022。换成否定作用域文本，固定 12 层既比这一升级规则省，又能找对更多证据链。若深层状态不能续算，升级规则甚至比固定 16 层多用 9.82%。这些是对已存特征的工作量核算，不能用来预言并发延迟。

## 后文提出问题时，值得回查哪些原文

Ding 与 Suel 的 [Faster Top-k Document Retrieval Using Block-Max Indexes](https://research.engineering.nyu.edu/~suel/papers/bmw.pdf#page=5) 第 5 节提出 Block-Max WAND。它用倒排块的局部分数上界和当前入围阈值，跳过不可能入围的候选。[SIGIR 2011 正式记录](https://doi.org/10.1145/2009916.2010048)。Apache Lucene 的 [Impacts](https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/index/Impacts.java)、[MaxScoreCache](https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/MaxScoreCache.java) 与 [WANDScorer](https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/WANDScorer.java) 展示了按词频和长度归一化信息维护上界、结合评分器和竞争阈值剪枝的实现。

这里有一个容易忽略的变化。四个分支共享同一段文档历史，随后却可以有不同的语料总量、文档频率和平均长度。只读的词频记录可以共享，但某个分支算出的 BM25 上界未必对另一分支安全。实验可以逐版本重算上界，或证明使用的保守界覆盖全部允许版本。在分数相等时还要执行相同的并列排序规则。即使严格保留前八名，也只能说明没有改变这个检索器的结果，不能据此推断前八名已经覆盖了所有语义证据。

[本地上界实验](bounds_notes.md)提供了一个反例。句末查询共遇到 43,752 条正分候选，其中 3,225 条需要精确打分，减少 92.63%。[计时记录](bounds_lazy_results.json)中，243 次首次查询连同索引维护合计 57.57 ms，同批严格倒排为 45.16 ms。紧接每次查询重复七次，逐题取中位数再求和，两种算法对应为 26.81 和 38.41 ms。假设每个问题都在原来的历史版本上连续查询 $r$ 次，重复查询代价取上述中位数，且没有结果缓存，两种算法的累计耗时估算差额为

$$
(57.57-45.16)+(r-1)(26.81-38.41)\ \mathrm{ms}.
$$

在这组假设下，每个问题平均摊到三次同版本查询时才开始占优。这是由两组观测值推算的交点。真实分支会追加文档，完全相同的重复请求还可能直接命中结果缓存。首次使用、共享后按版本更新、重复查询命中三个情形都应单列。当前本地实现逐候选算上界并排序，与 Block-Max WAND 按倒排块跳过的工作量有区别。

## 证据一旦被撤回，哪些证明需要重算

Hammer 等人在 [Adapton](https://matthewhammer.org/adapton/adapton-pldi2014.pdf#page=2) 的图 1 和第 7 页讨论按需计算图、共享、标记失效与惰性变更传播。记录真正读过的输入，在结果被请求时才处理失效的中间值，已经有直接先例。[PLDI 2014 正式记录](https://doi.org/10.1145/2594291.2594324)及[项目主页](https://matthewhammer.org/adapton/)。

在逻辑推理中，结论还可能另有一条独立依据。Hu、Motik 与 Horrocks 的 [Optimised Maintenance of Datalog Materialisations](https://www.cs.ox.ac.uk/people/boris.motik/pubs/hmh18optimised-maintenance.pdf#page=5) 第 5 至 6 页给出 DRedᶜ 的 Algorithm 2 与 Theorem 1，分别维护递归和非递归支持的计数，第 5 节再把前向、回查与计数结合起来。撤销一条来源后依然可证的结论不应被永久删除。[AAAI 2018 正式记录](https://doi.org/10.1609/aaai.v32i1.11554)。

即使两个程序求出完全相同的结论集合，它们也可能给出不同的证明。Bourgaux 等人的 [Revisiting Semiring Provenance for Datalog](https://proceedings.kr.org/2022/10/kr2022-0010-bourgaux-et-al.pdf#page=6) 第 3 页及第 6 页 Proposition 11 讨论了全部推导树、最小深度树与非递归树等不同来源语义。[KR 2022 会议页](https://proceedings.kr.org/2022/10/)及[正式记录](https://doi.org/10.24963/kr.2022/10)。本地实验还会把推导树投影成来源句集合，再按包含关系取极小。投影会丢掉中间推理结构，不能把这些集合称为所有推导树。

在 [ProofWriter 的前缀回放](proofext_notes.md)中，11,376 道可证题里有 600 道的某处证据在首次证成时不可替代，读完整篇后却可以被其他证据替代。若只维护当前答案，添加替代证明可能完全不触发输出。若要报告哪些早期 token 仍然不可替代，这次更新就不能省略。线上取一条最浅证明、事后核对极小支持集、回到原文做联合干预，分别回答不同的问题。

[分支实验](branch_report.md)中 $|S_A|+|S_D|+|S_F|$ 的下界，也只计算约定必须显式构造的不同版本证明对象。若只交付一个真值、允许压缩证明，或者旧版本可能因回滚重新激活，构造数和缓存代价都需要重新分析。

## 一项可以被实验推翻的研究主张

现有文献已经覆盖精确增量 BPE、共同 token 拼接、稳定发布、共享前缀、批内去重、上界剪枝、按需失效传播和逻辑闭包维护。单独组合这些技术尚不足以支撑首创声明。更值得检验的是一个有条件的命题。

给定相同的原文流、分支更新、缓存容量和后文查询顺序，在逐次交付相同证据结果的约束下，能否利用后文的查询及来源依赖，缩小前文必须重新分词、检索和推导的范围，且节省的工作超过建立和维护这些依赖的成本？

首先让全量程序在每个版本独立重放。要求逐项一致的部分应包含规范分词补丁、前八名与并列顺序、证据原文区间、来源版本和规则输出。若允许模型近似判断，则单列固定预算下的完整证据链正确率、拒答率和最差模板组，不能把这部分写进精确性定理。然后分别关闭跨分支共享、按需分词、检索剪枝和证明复用，对照同一批请求。输入中既要有前缀高度相同的分支，也要有前缀几乎无关、只改一个否定词、答案不变但出处改变、撤回后仍有备份证明的分支。

最后分开记录读取字节、重编码字节、输出项、访问过的倒排记录、构造及重构的证明对象、神经乘加和峰值状态大小。它们的量纲不同，不宜直接相加。若某一阶段省去了大量精确评分，却把更多工作转移到了建索引、生成错误候选或反复回读上，就应让端到端结果保留这个负例。这样才有依据决定哪些计算应当留在多个线程共同使用的前缀里。

### 查证范围

本研究笔记由 AI 辅助查证，页码按所链接的 PDF 首页起算。算法论断以原论文及正式会议页面为依据。经典论文的部分书目信息另经 Crossref 和 OpenAlex 互核，Semantic Scholar 查询遇到限流，未完成三库交叉验证。工作坊稿和预印本按所查版本标注。公开仓库只用于确认实现入口或文档所述接口，未在本次查证中运行外部项目。文中的本地数字引自对应实验记录，计数下界、重复批次交点和未来比较安排属于本文推演。本次定向查证不能证明上述研究命题在全部文献中尚未出现。
