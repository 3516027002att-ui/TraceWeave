"""一处换词，四个指定栏目，不执行整网。只看第 0 头和门上界最宽的第 8 头。
python -B -X utf8 check_source_retrieval.py [模型文件夹]
"""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from check_first_head import MODEL, inputs, weights, prepare, windows, delta, norm, direct, run_local

LOCS = (45, 51, 59, 65)
READ = (75, 78, 83, 84, 106)


def block(steps, begin, end, s):
    for alpha, beta, q, k, v in steps[begin:end]:
        s = alpha*s+beta*np.outer(k, v-alpha*(k@s))
    return s


def adjoint(steps, end, h):
    r = steps[h][2]
    for j in range(h, end-1, -1):
        alpha, beta, _, k, _ = steps[j]
        r = alpha*(r-beta*(k@r)*k)
    return r


def check(folder):
    ids = inputs(folder)
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    for i in LOCS:
        assert tok.decode(ids[0, i:i+2].tolist()) in ("原报告", "复核稿")
        assert tok.decode(ids[2, i:i+2].tolist()) in ("原报告", "复核稿")
    for head in (0, 8):
        W = weights(folder, ids, head)
        local = prepare(W)
        cache = {t: local(t) for row in ids for t in windows(row)}
        contrast = []
        for r in (0, 1):
            matrix = []
            raw = []
            baseline = ids[r]
            steps = [cache[x] for x in windows(baseline)]
            if head == 8:
                np.testing.assert_allclose(direct(baseline, W),run_local(steps),atol=1e-14,rtol=1e-10)
            for i in LOCS:
                alt = baseline.copy()
                alt[i:i+2] = ids[r+2,i:i+2]
                text = tok.decode(alt.tolist())
                assert tok.encode(text, add_special_tokens=False).ids == alt.tolist()
                other = [cache[x] for x in windows(alt)]
                end = i+5
                assert [j for j in range(len(steps)) if steps[j] is not other[j]] == list(range(i,end))
                base = block(steps,0,i,np.zeros((128,128)))
                diff = block(other,i,end,base) - block(steps,i,end,base)
                full_delta = delta(other,steps)[0]
                raw.append(full_delta[list(READ)])
                row = []
                for h in READ:
                    at = adjoint(steps, end, h)@diff
                    assert norm(at-full_delta[h]) < 1e-8 * norm(full_delta[h])
                    row.append(norm(at))
                matrix.append(row)
            print("头",head,"用表",r+1,"第",LOCS[2*r],"号应最强。行",LOCS,"列",READ)
            ar = np.array(matrix)
            contrast.append(np.array(raw))
            print(np.array2string(ar,formatter={"float_kind": lambda x: f"{x:.5e}"}))
            print("实际最大所在", [LOCS[i] for i in np.argmax(ar, axis=0)])
            assert np.all(np.argmax(ar,axis=0)==3)
            print("正确格在四格平方和中所占",ar[2*r]**2/(ar**2).sum(axis=0))
        # 一均和二均的原始来源相反，换源和选表的两个符号在这两格抵消。
        diff = contrast[0]-contrast[1]
        print("换表对各个单格效应的改变，模长", np.linalg.norm(diff,axis=-1))
        print("两平均栏的交互向量余弦", np.sum(diff[0]*diff[2],axis=-1)/
              (np.linalg.norm(diff[0],axis=-1)*np.linalg.norm(diff[2],axis=-1)))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用断言")
    check(Path(sys.argv[1]) if len(sys.argv)>1 else MODEL)
