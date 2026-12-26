"""复核给定前缀中提议与独立操作的地址。静态核源，不冒充 R 运行。"""

import argparse
import json
import gzip
import tarfile
from pathlib import Path
from hashlib import sha256
from prepare import PKGS

ROOT = Path(__file__).resolve().parent


def load(f):
    data = f.read_bytes()
    return json.loads(gzip.decompress(data) if f.suffix == ".gz" else data)


def inspect(i):
    r = ROOT / i
    article = load(r / "text.json")["text"]
    text = "\n".join(article)
    verify = load(r / "verify.json.gz")
    rows = [x[1] for x in verify["rows"]]
    entry = load(r / "local.json.gz")
    actions = entry["actions"]

    def extract(v):
        z = actions[v]
        return [z["p"], text[slice(*z["predicate"]["c"])], z["predicate"]["t"]]

    pairs = [
        (extract(g["source"]), extract(g["use"]))
        for g in entry["groups"]
        if g["source"] is not None
    ]

    def edge(k):
        g = entry["groups"][k]
        return [extract(g[name])[:2] for name in ["source", "use"]]

    top = load(ROOT / "核对.json")[i]
    inds = sorted(set(sum(top["options"], [])).union(*top["methods"].values()))
    print(i, len(article), len(entry["groups"]), [(k, edge(k)) for k in inds])
    if i == "a":
        assert edge(0) == [[5, "collecting"], [5, "computing"]]
        assert edge(1) == [[6, "fitting"], [6, "computing"]]
        assert 1 not in top["white"] and 1 in top["methods"]["all"]
        assert "derived quantities from these draws" in article[5]
        assert "from each model" in article[6] and r"\tau(\hat{\beta})" in article[7]
        assert [sum(w) / len(w) for w in [[0, 2], [-1, 3]]] == [1, 1]
        assert [sum(x * x for x in w) / len(w) for w in [[0, 2], [-1, 3]]] == [2, 5]
    if i == "b":
        assert edge(2) == [[28, "fit"], [28, "compute"]]
        assert all(2 in m for m in [top["white"], *top["methods"].values()])
        for k, val in [
            (12, "fit <- zelig("),
            (14, "fit <- setx(fit, treat = 0)\nfit <- setx1(fit, treat = 1)"),
            (16, "fit <- Zelig::sim(fit)"),
            (24, "fit <- lm("),
            (27, "s <- clarify::sim(fit)"),
            (29, "est <- sim_setx(s,"),
            (57, "m.out <- MatchIt::matchit("),
            (61, "data = m.out, model ="),
            (63, 'fit <- ATT(fit, "treat")'),
        ]:
            assert val in rows[k]
        assert "setx and setx1" in article[10]
    if i == "c":
        assert edge(2) == [[17, "fit"], [18, "specified"]]
        assert article[18].startswith("Equivalently, the same model")
        assert article[19] == "Both models yield the following results:"
        for j, s in [(23, "lm("), (28, "ivreg("), (30, "ivreg(")]:
            assert (
                s in rows[j]
                and "log(wage)" in rows[j]
                and "poly(experience, 2)" in rows[j]
            )
        assert [rows[k].count("|") for k in (28, 30)] == [1, 2]
        assert rows[32] == "summary(m_iv)" and "ivreg(formula" in rows[33]
        assert "list(OLS = m_ols, IV = m_iv)" in rows[35]
        assert "0.074" in rows[36] and "0.133" in rows[36]
        assert all(
            p in article[20]
            for p in ("larger for 2SLS", "partly as a consequence", "is now weak")
        )
        assert [v["p"] for v in load(r / "submission.json")[0]["conditions"]] == [19]
        toks = load(r / "tokens.json.gz")
        for index, token in [
            (936, "all"),
            (945, "all"),
            (992, "same"),
            (1038, "Both"),
            (1089, "larger"),
            (1104, "partly"),
            (1107, "consequence"),
            (1114, "ethnicity"),
            (1117, "quadratic"),
            (1120, "experience"),
            (1123, "weak"),
        ]:
            assert text[slice(*toks["offsets"][index])].strip() == token
    if i == "d":
        assert all(not (x[0] == 8 and y[0] == 10) for x, y in [edge(k) for k in inds])
        print(
            "方向为第8段到第10段的动作对",
            [(x, y) for x, y in pairs if x[0] == 8 and y[0] == 10],
        )
        assert r"\widehat{X} = Z B" in article[8]
        assert r"OLS regression of \(y\) on \(\widehat{X}\)" in article[10]
        assert "approach taken by ivreg" in article[11]


def package(folder):
    checks = {
        "clarify_0.2.4": {
            "R/sim.R": {89: "sampler(n, coefs, vcov)", 90: "coefs = coefs"},
            "R/sim_apply.R": {
                187: "coefs = sim$coefs",
                199: "coefs = sim$sim.coefs[i, ]",
                205: 'do.call("rbind", ests.list)',
                209: 'attr(ests, "original") <- test',
            },
            "R/summary.clarify_est.R": {
                93: "original_est <- coef(object)",
                107: "Estimate = original_est[parm]",
                108: "confint(object",
                211: "drop_sim_class(object)",
                250: ".quantile_ci",
                298: '.attr(object, "original")',
            },
        },
        "ivreg_0.6-8": {
            "R/ivregMethods.R": {68: "object$sigma^2 * object$cov.unscaled"},
            "R/ivreg.fit.R": {
                203: "chol2inv",
                206: "sum(res^2)",
                207: "sqrt(rss/fit$df.residual)",
            },
            "inst/doc/ivreg.Rmd": {
                120: "coef(m_ols)",
                156: "coef(m_iv)",
                158: "partly as a consequence",
            },
        },
    }
    for pkg, files in checks.items():
        arc = folder / (pkg + ".tar.gz")
        assert sha256(arc.read_bytes()).hexdigest() == PKGS[pkg][0]
        with tarfile.open(arc) as t:
            for file, rows in files.items():
                lines = (
                    t.extractfile(pkg.split("_")[0] + "/" + file)
                    .read()
                    .decode()
                    .splitlines()
                )
                for j, fragment in rows.items():
                    assert fragment in lines[j - 1], (file, j, fragment, lines[j - 1])
    print("两个包的赋值、普通方差、点估计、模拟值检查通过")


if __name__ == "__main__":
    assert __debug__
    cli = argparse.ArgumentParser()
    cli.add_argument("--packages", type=Path)
    args = cli.parse_args()
    for i in "abcd":
        inspect(i)
    if args.packages:
        package(args.packages)
