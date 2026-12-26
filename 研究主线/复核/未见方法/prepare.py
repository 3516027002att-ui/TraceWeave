from pathlib import Path
import argparse
import tarfile
import json
import sys
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from prepare_pair_article import prepare

PKGS = {
    "clarify_0.2.4": (
        "5f8932fd1f40d21f49abc1a51dc54ed33763edc192c0ab059f3ff7e5f933f680",
        {
            "clarify": "ac94d52bde313910bf79c271b95df39863a93c06e4bbdf52112f3112c8277160",
            "Zelig": "3e4e601b4c9a0bc1fd123bc4b6f9039a8fbb81daf6a8280a2a41ade29e7cf608",
        },
    ),
    "ivreg_0.6-8": (
        "cc750dc4596a41ceabc7aaccd8c831db9a56025a4b7f7b3b6bae79efd57455b5",
        {
            "ivreg": "ee64194483a06dfd6bf2ff471edc28f5240d936789882908f68f14d66179a15d",
            "Diagnostics-for-2SLS-Regression": "cb26e09fba6ecdb4120a4ee6ad02fbc03dead3abd51c8d17a9be4940e30b0d9a",
        },
    ),
}


def generate(packages, tokenizer, out):
    out.mkdir(exist_ok=False, parents=True)
    seq = iter("abcd")
    for pkg, (digest, members) in PKGS.items():
        src = packages / (pkg + ".tar.gz")
        assert sha256(src.read_bytes()).hexdigest() == digest
        prefix = pkg.split("_")[0] + "/inst/doc/"
        with tarfile.open(src) as obj:
            assert set(
                m.name
                for m in obj
                if m.name.startswith(prefix) and m.name.endswith(".html")
            ) == {prefix + m + ".html" for m in members}
            for stem, d in members.items():
                b = obj.extractfile(prefix + stem + ".html").read()
                assert sha256(b).hexdigest() == d
                name = next(seq)
                f = out / (name + ".html")
                f.write_bytes(b)
                prepare(f, tokenizer, out / name)
                item = json.loads((out / name / "verify.json").read_bytes())
                print(
                    name, len([k for k, s in item["rows"] if k not in ["p", "heading"]])
                )


if __name__ == "__main__":
    assert __debug__
    ap = argparse.ArgumentParser()
    for opt in ["packages", "tokenizer", "out"]:
        ap.add_argument(opt, type=Path)
    args = ap.parse_args()
    generate(args.packages, args.tokenizer, args.out)
