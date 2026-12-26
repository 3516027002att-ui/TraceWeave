"""五段材料的开发样例。定位和指定的外部约束可复算，语义解释不充当盲测。
python -B -X utf8 check_records.py [下载材料目录] [tokenizer.json] [--emit]
默认只读，--emit 向标准输出写 JSON。生成器先定位，不手填字符或 token 下标。
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from unicodedata import normalize

from bs4 import BeautifulSoup
import fitz
from tokenizers import Tokenizer

import check_changes as law
from check_hu import checked, contrasts

HERE = Path(__file__).parent
FILE = HERE / "原文使用样例.json"
TOK = Path("D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json")
REV = "00a654313c35a10e314fb75cb07a1d3af4f94567"
BASE = "https://github.com/hcp4715/SalientGoodSelf/blob/"+REV+"/Notebook_Pos_Self_Salience_APA."


def digest(s):
    return sha256(s.encode("utf-8")).hexdigest()


def source(folder, tag, ext="txt"):
    return folder/f"openo1_{tag}_20261219.{ext}"


def page(path, i):
    with fitz.open(path) as doc:
        return " ".join(normalize("NFKC", doc[i-1].get_text()).split())


def chinese(path, count):
    node = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser").select_one(".mw-parser-output")
    for drop in node.select("sup,.reference,.mw-editsection"):
        drop.decompose()
    return "\n".join([p.get_text().strip() for p in node.select("p") if p.get_text().strip()][:count])


def locators(folder):
    hu = checked(source(folder, "huself", "pdf"), 1)
    s = {"hu"+str(i): (page(hu, i), BASE+"pdf#page="+str(i)) for i in (16, 22, 26, 27)}
    fine = source(folder, "properfine", "pdf")
    assert sha256(fine.read_bytes()).hexdigest() == "55b0b122a4a2b702b8214482e9f8fabf492c4ed50d6747a5de0c091eaa4d9f89"
    s["fine14"] = (page(fine,14), "https://rady.ucsd.edu/_files/faculty-research/uri-gneezy/fine.pdf#page=14")
    for ident, name, num, rev in [("lu","zal",10,7903848),("su","zss",6,12969965)]:
        s[ident] = (chinese(source(folder, name), num),f"https://zh.wikisource.org/w/index.php?oldid={rev}")
    body = source(folder, "cnedit18")
    assert sha256(body.read_bytes()).hexdigest() == law.HASH
    raw = body.read_text(encoding="utf-8")
    s["amend52"] = (raw[raw.index("　　第五十二条"):].strip(),
        "https://github.com/whthomas/china-laws/blob/2b6c33a75773795d9f6201bb90894bdbce1d872e/markdown/宪法/中华人民共和国宪法修正案（2018年）.md")
    for ident, name, url in [("cn04","cong04a","https://www.gov.cn/gongbao/content/2004/content_62714.htm"),
                             ("cn18","congov18","https://www.gov.cn/guoqing/2018-03/22/content_5276318.htm")]:
        s[ident] = ("\n".join(law.body(law.paragraphs(source(folder, name)))), url)
    assert digest(s["su"][0]) == "73733a976692425af5f2df23eb44f23887d62a48ca126d696b58450b56c8d712"
    assert digest(s["lu"][0]) == "01b0d46ff0db479c874807672104fe08b5e6ace8f0478eb5c5006e59e18f6efb"
    return s


def assemble(folder, tokenizer):
    docs, spans, nodes, edges = {}, {}, {}, {}
    tok = Tokenizer.from_file(str(checked(tokenizer, 2)))
    sources = locators(folder)
    offsets = {}
    for key, (s,url) in sources.items():
        offsets[key] = tok.encode(s, add_special_tokens=False).offsets
        docs[key] = {"url": url, "sha256": digest(s), "chars":len(s), "tokens":len(offsets[key])}

    def mark(name, doc, quote, occurrence=None):
        text = sources[doc][0]
        where = [m.start() for m in re.finditer(re.escape(quote), text)]
        if occurrence is None:
            if len(where) != 1:
                raise ValueError((name, quote, where))
            occurrence = 0
        start = where[occurrence]
        end = start+len(quote)
        hits = [i for i,(l,h) in enumerate(offsets[doc]) if h>start and l<end]
        assert hits and name not in spans
        spans[name] = {"doc":doc, "char":[start,end], "token":[min(hits),max(hits)+1],
                       "quote":text[start:end]}
        return name

    def node(key, text, actor, scope, force, *at):
        assert key not in nodes and at
        nodes[key] = dict(claim=text, holder=actor, scope=scope, force=force, anchors=list(at))

    def edge(key, result, operation, arguments, joins, tag, limit, *,origin="原文",check=None):
        assert key not in edges
        edges[key] = dict(output=result, operation=operation, inputs=arguments, use=joins, origin=origin,
                          status=tag, independent_check=check, unresolved=limit)

    mark("plan","hu16","goodself−neutralselfand 321 goodother−neutralother")
    mark("plannedDiff","hu16","the difference between these differences")
    mark("rt","hu22","RTs in matched trials")
    mark("self","hu22","For the “self” 428 condition")
    mark("goodS","hu22","the RTs (median = 633")
    mark("neutralS","hu22","neutral character (median = 647")
    mark("a","hu22","the effect (median = -8")
    mark("other","hu22","shapes referred to other")
    mark("goodO","hu22","good character inside (median = 733")
    mark("neutralO","hu22","neutral character inside (median = 713")
    mark("b","hu22","the effect (median = 12")
    mark("ref","hu22","The difference between these 436 effects")
    mark("diff","hu22","median = -19")
    mark("maybe","hu26","A possible explanation")
    mark("potential","hu26","the positive moral self-view is central to our")
    mark("who","hu27","identity",0)
    mark("restraint","hu27","we did not claim")
    mark("boundary","hu27","the motivation of a moral self-view penetrates 525 perception")
    mark("beyond","hu27","processes more than just 526 encoding the sensory inputs")
    owner, setting = "论文作者", "实验4a，匹配试次反应时，逐次后验抽样"
    node("S","自己的良好与中性条件之差，报告中位数 −8",owner,setting,"报告","plan","rt","self","goodS","neutralS","a")
    node("O","他人的良好与中性条件之差，报告中位数 12",owner,setting,"报告","plan","rt","other","goodO","neutralO","b")
    node("D","两项效应之差，报告中位数 −19",owner,setting,"报告","plannedDiff","ref","diff")
    edge("diff","D","逐次作差",{"被减项":"S","减项":"O"},["ref","plannedDiff"],"源码核对操作数",
         "未证正文常量由此次调用生成，未从中位数反算。",check=BASE+"rmd#L1528")
    node("possible","把积极的道德自我观与身份的联系作为可能解释的一部分",owner,"自发的自我关联","可能","maybe","potential","who")
    node("sensory","知觉决策涉及超出感觉输入编码的过程",owner,"研究解释的边界","陈述","beyond")
    node("disclaim","作者未主张维持道德自我观的动机会渗入知觉",owner,"该项研究","未主张","restraint","boundary")
    edge("limit","disclaim","给出限制理由",{"理由":"sensory"},["restraint","beyond"],"语境候选",
         "限制可定位，理由与限制的连接依语境解释。未主张不等于否定，也未撤销前页全部解释。")

    snippets = {"help":"When help is offered for no compensation", "buy":"When a service is offered for a price",
                "firstRule":"buy as much as you find convenient", "twonorm":"A fine is a price.",
                "issue":"The behavior in the third period, however, is still difficult to explain.",
                "predict":"Now the first social norm would predict a low level of delay.",
                "previous":"With the two social norms stated so far, the behavior in the first and sec- ond period is explained.",
                "delay":"We may think that a period of 4 weeks is not sufficient",
                "quick":"2 or 3 weeks had been enough to double the level of delays",
                "but":"But considering that", "reject":"too fast to justify so much in- ertia",
                "third":"Perhaps a third social norm is needed", "persist":"Once a commodity, always a commodity.",
                "both":"This norm and second clause of the first norm", "use":"explain the behavior in the final period",
                "result":"a commodity at zero price is bought in large quantities",
                "verify":"independent verification of the fact that these norms are indeed active"}
    for k,vv in snippets.items():
        mark(k,"fine14",vv)
    setting = "社会规范解释"
    node("help","无偿帮忙应有节制",owner,setting,"提出规范","help")
    node("buy","服务标价时按需要购买",owner,setting,"提出规范","buy","firstRule")
    node("price","罚款可以被当作价格",owner,setting,"另提规范","twonorm")
    node("earlier","据已述两项规范解释前两期",owner,"前两期","解释","previous")
    edge("firstTwo","earlier","说明前两期",{"无偿时节制":"help","标价时按需购买":"buy","把罚款当作价格":"price"},
         ["previous"],"原文可定位","前两项规范中第一项有两款。没有断定三项内容各自独立充分。")
    node("low","按第一项规范本来预期较少迟到",owner,"撤销罚款后","预期","predict")
    edge("predict","low","提出原有预期",{"所指的规范之一":"help","同一规范的另一款":"buy"},
         ["predict"],"原文可定位","直接点名的是整项规范。两款用来定位规范，未说两款一起触发或哪一款单独触发。")
    node("thirdperiod","第三期行为仍难解释",owner,"撤销罚款后","疑问","issue")
    edge("gap","thirdperiod","标出解释缺口",{"先前解释的范围":"earlier","第三期的预期":"low"},
         ["previous","issue","predict"],"语境候选","未把预期当成第三期实际观测，也未量化二者差距。")
    node("slow","四周可能不够恢复原有行为",owner,"撤销罚款后","猜想","delay")
    node("fast","收罚款后约两三周迟到翻倍",owner,"开始罚款后","概述","quick")
    node("objection","学习如此快，难以据惯性解释",owner,"质疑此前猜想","质疑","reject")
    edge("doubt","objection","质疑",{"受质疑的解释":"slow","所用观察":"fast"},["but","reject"],"原文可定位",
         "没有指定唯一翻倍基准，也没有证明引入与撤销具有相同调整速度。")
    node("persist","一旦按商品理解，就继续按商品理解",owner,setting,"试提规范","third","persist")
    node("expl","按零价格商品解释末期的大量购买",owner,"第三期","条件解释","use","result","verify")
    edge("joint","expl","共同解释",{"保持商品身份":"persist","按需购买":"buy"},["both","use"],"原文可定位",
         "这里记录点名的两项。未证社会规范确实起作用，前两期背景未展开。")
    node("symmetry","引入与撤销阶段的调整速度完全相同","核查者","为了把质疑加强为演绎反驳","读者附加","quick","delay")
    edge("extra","symmetry","另加假定",{"可比较的线索":"fast","所问阶段":"slow"},["quick","delay"],"未证",
         "这些位置只指明假定所针对的问题，原文没有明示完全相同。",origin="读者补充")

    for k,vv in {"pipe":"只有煙槍和煙燈","museum":"除了送一點進博物館之外","remaining":"其餘",
                 "dispose":"大可以毀掉","others":"一群姨太太","leave":"大可以請她們各自走散"}.items():
        mark(k,"lu",vv)
    node("Sset","正在讨论的烟枪和烟灯","鲁迅","宅子类比","举例","pipe")
    node("Mset","送少量给博物馆的例外","鲁迅","烟具","例外","museum")
    node("destroy","其余烟具可以毁掉","鲁迅","烟具扣除入馆部分","许可","remaining","dispose")
    edge("scope","destroy","适用范围排除例外",{"原范围":"Sset","扣除":"Mset"},["museum","remaining","dispose"],
         "原文可定位","不推出已毁、必须毁或永久禁止处置入馆部分。")
    node("leave","另说可以让她们各自走散","鲁迅","另一群人","许可","others","leave")

    for k,vv in {"loss":"賂秦而力虧","risk":"破滅之道也","ask":"率賂秦耶","route":"不賂者以賂者喪","bridge":"失強援",
                 "speaker":"或曰","because":"蓋失強援","therefore":"故曰弊在賂秦也",
                 "alone":"不能獨完","condition":"向使三國各愛其地，齊人勿附於秦，刺客不行，良將猶在",
                 "unclear":"或未易量"}.items():
        mark(k,"su",vv)
    mark("first","su","弊在賂秦",0)
    mark("again","su","弊在賂秦",1)
    node("overall1","赂秦之弊","苏洵","首段开头","主张","first")
    node("loss","赂秦导致自身力量亏损","苏洵","赂者","解释","loss")
    node("risk","自身力量亏损是走向破灭的一条途径","苏洵","赂者","解释","risk")
    edge("direct","risk","说明一条途径",{"自身受损":"loss"},["loss","risk"],"原文可定位",
         "不推出只要赂秦便一定破灭。")
    node("overall2","赂秦之弊","苏洵","回答疑问后","重申","again")
    node("challenge","难道各国都赂秦","设问者","首段","设问","speaker","ask")
    node("lost","失去强有力的援助","苏洵","不赂者","解释","bridge")
    node("alone","难以独存","苏洵","不赂者","解释","alone")
    node("route","不赂者也会因赂者受损","苏洵","不赂者","回应","route")
    edge("why","alone","解释",{"困境":"lost"},["bridge","alone"],"原文可定位",
         "未指定每一对施受国，不能补成完整历史因果图。")
    edge("answer","route","回应疑问",{"所问":"challenge","理由":"alone"},["route","because","alone"],"语境候选",
         "理由在回答之后出现。设问属于论证对象，不充当事实前提。")
    edge("repeat","overall2","重申",{"先前的判断":"overall1"},["again"],"原文可定位","只重申不再计步。")
    edge("return","overall2","用对不赂者的回答重申总归因",{"新增回应":"route"},["route","therefore"],"原文可定位",
         "有新的支持关系。未声称仅凭此条即可说明所有国家，是否连同赂者一侧整体再作归纳仍待定。")
    node("jointIf","四项共同列出的设想","苏洵","第四段","假设","condition")
    node("open","胜负存亡也许难以预料","苏洵","第四段的设想下","保留余地","unclear")
    edge("counter","open","条件设想",{"条件组":"jointIf"},["condition","unclear"],"原文可定位",
         "不宣称任一项独自充分或每项都必要。")

    for k,vv in {"newSlot":"作为第七节","newTitle":"第七节　监察委员会","move":"第七节相应改为第八节"}.items():
        mark(k,"amend52",vv)
    mark("old","cn04","第七节人民法院和人民检察院",1)
    mark("after","cn18","第八节人民法院和人民检察院",1)
    mark("newAfter","cn18","第七节监察委员会",1)
    node("old","第七节为人民法院和人民检察院","2004年文本","变更前","原有标题","old")
    node("new","新增监察委员会为第七节","修正案转录本","变更后","新增","newSlot","newTitle")
    node("moved","旧第七节改为第八节","修正案转录本","变更前到变更后","改号","move")
    edge("move","moved","迁移旧标题",{"原对象":"old"},["move","newSlot","newTitle"],
         "异版正文核对后果","不验证编辑历史。结果相同仍可能由保序推算得到。",check=["old","after","newAfter"])
    # 输入的论证角色与计量中的是否计步分开，先不提供默认分数。
    # 每个事件显式逐项登记，防止把设问、引文和质疑对象一起作为赞成该结论的前提。
    roles = {
        "diff":{"被减项":"操作数","减项":"操作数"},
        "limit":{"理由":"依据"},
        "firstTwo":{"无偿时节制":"规范条款","标价时按需购买":"规范条款","把罚款当作价格":"规范"},
        "predict":{"所指的规范之一":"定位组成","同一规范的另一款":"定位组成"},
        "gap":{"先前解释的范围":"比较背景","第三期的预期":"比较项"},
        "doubt":{"受质疑的解释":"质疑对象","所用观察":"依据"},
        "joint":{"保持商品身份":"共同依据","按需购买":"共同依据"},
        "extra":{"可比较的线索":"读者所据线索","所问阶段":"读者所据线索"},
        "scope":{"原范围":"范围","扣除":"例外"},
        "direct":{"自身受损":"依据"},
        "why":{"困境":"依据"},
        "answer":{"所问":"回应对象","理由":"依据"},
        "repeat":{"先前的判断":"复指"},
        "return":{"新增回应":"依据"},
        "counter":{"条件组":"假设"},
        "move":{"原对象":"变更对象"},
    }
    assert roles.keys() == edges.keys()
    for eid, types in roles.items():
        edges[eid]["input_roles"] = types
    return {"format":"0.2","tokenizer_sha256":sha256(tokenizer.read_bytes()).hexdigest(),"docs":docs,
            "spans":spans,"nodes":nodes,"events":edges}


def validate(data):
    assert data["format"] == "0.2"
    docs, spans, nodes, edges = [data[k] for k in ("docs","spans","nodes","events")]
    for s in spans.values():
        doc = docs[s["doc"]]
        for name, limit in [("char", "chars"),("token","tokens")]:
            l,h = s[name]
            assert 0 <= l < h <= doc[limit]
        assert len(s["quote"]) == s["char"][1]-s["char"][0]
    for node in nodes.values():
        assert node["anchors"] and set(node["anchors"]) <= spans.keys()
        assert all(node[key] for key in ("claim", "scope", "holder", "force"))
    for edge in edges.values():
        assert edge["output"] in nodes and set(edge["inputs"].values()) <= nodes.keys()
        assert edge["input_roles"].keys() == edge["inputs"].keys() and all(edge["input_roles"].values())
        assert edge["use"] and set(edge["use"]) <= spans.keys() and edge["unresolved"]
        assert edge["origin"] in {"原文","读者补充"}
        if edge["independent_check"] is not None:
            assert edge["status"] in {"源码核对操作数","异版正文核对后果"}
    assert edges["diff"]["inputs"] == {"被减项":"S","减项":"O"}
    assert edges["joint"]["inputs"] == {"保持商品身份":"persist","按需购买":"buy"}
    assert edges["extra"]["origin"] == "读者补充" and nodes["disclaim"]["force"] == "未主张"
    assert spans["ref"]["token"] == [754,763] and spans["remaining"]["token"] == [841,842]
    assert spans["route"]["token"][0] < spans["bridge"]["token"][0]
    assert edges["repeat"]["output"] == edges["return"]["output"]
    assert edges["answer"]["input_roles"]["所问"] == "回应对象"
    assert edges["doubt"]["input_roles"]["受质疑的解释"] == "质疑对象"
    assert edges["predict"]["output"] == edges["gap"]["inputs"]["第三期的预期"]
    used = {s for node in nodes.values() for s in node["anchors"]}
    for edge in edges.values():
        used.update(edge["use"])
        if isinstance(edge["independent_check"], list):
            used.update(edge["independent_check"])
    assert used == spans.keys()
    assert edges["move"]["inputs"] == {"原对象":"old"}
    assert set(edges["move"]["independent_check"]) == {"old","after","newAfter"}


def external(data, folder):
    src = [""]+checked(source(folder,"huself","rmd"),0).read_text(encoding="utf8").splitlines()
    ops, selected = contrasts(src,1519,1530,1613)
    assert ops[selected[-1]] == tuple(selected[:2])
    refs = [ops[z] for z in ops[selected[-1]]]
    assert refs == [("M_Self_Good","M_Self_Neutral"),("M_Other_Good","M_Other_Neutral")]
    actors = {"Self":"S","Other":"O"}
    assert [actors[a.split("_")[1]] for a,b in refs] == list(data["events"]["diff"]["inputs"].values())
    s = data["spans"]
    assert s["old"]["quote"][3:] == s["after"]["quote"][3:]
    assert law.compact(s["newTitle"]["quote"]) == s["newAfter"]["quote"]
    assert s["old"]["quote"][3:] != s["newAfter"]["quote"][3:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", type=Path, default=Path(tempfile.gettempdir()))
    ap.add_argument("tokenizer", nargs="?", type=Path, default=TOK)
    ap.add_argument("--emit",action="store_true")
    ap.add_argument("--offline",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        ap.error("请启用断言")
    if args.offline:
        data=json.loads(FILE.read_text(encoding="utf8"))
        validate(data)
        print("离线结构检查，未读取外部原件")
    else:
        data=assemble(args.folder,args.tokenizer)
        validate(data)
        external(data,args.folder)
        if args.emit:
            print(json.dumps(data,ensure_ascii=False,indent=2))
            raise SystemExit
        assert data == json.loads(FILE.read_text(encoding="utf8"))
        print("固定版本、字符与 token 区间、两项指定来源检查一致")
    print({k:len(data[k]) for k in ("docs","spans","nodes","events")})
