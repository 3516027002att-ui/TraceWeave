# TraceWeave CLI
[Rules](README.md) [Data](data/README.md). `python -B -X utf8 tw.py` + args. Paths from cwd. DB/studies in repo .traceweave/. Offline default. No inference/upload.
One UTF-8 JSON line incl. --help. schema/version/command/ok → result or error.code/message/detail. Full flags. stdin one object via --file - or --plan - only.
Exit 0 check complete & denominators. 1 internal. 2 input. 3 missing. 4 integrity/IO. 5 budget. 6 conflict/ambiguity/lock. 7 GitHub. 130 interrupt. Check receipts before retry.
`evidence --id 273-279 --lines` inclusive + SHA256. Or --query 逻辑网. `verify` [snapshot](证据/收录文件.sha256), anchors, links, counts, 2 selftests. Historical paths may need original workspace.
`python -m pip install -r requirements-test.txt` for replay & `verify --tests` (+25 scoring). CLI separate `python -B -X utf8 -W error -m unittest discover -s tests`. Check skips.
`study list` first. New question→new ID. Fix [spec](examples/replay-study.json) incl. split/unit/falsifier. Private graph digest only. `study add --file FILE` once. Keep --dir & --source (deps default repo).
`study impact old-window-ranking-v1` declared hashes only. Earliest change wins. capture→recheck acquisition. readout→check cache. score only→rescore.
`budget --plan examples/budget.json`. B/native token qwen/dec 36864, bloom 32768, smol 25600. Deduct verified cache only. Per volume add overhead + temp × parallel. reserve_bytes free floor, budget_bytes extra peak cap. No allocation/RAM/VRAM check.
scan/replay default ../OpenO1 + D:/OpenO1-research. Restored→`--source DIR/source --cache DIR/cache`. scan/lookup/reuse/probe share `--db DIR/index.sqlite3` per root pair.
`scan --full` rehash present NPZ [21 batches/78 receipts](data/anchors.json). --require-complete for full set only. Fast path trusts unchanged stat + task digest. Known volume offline→keep index. Corrupt file→drop row & report.
`lookup --sha 01152c52 --model qwen --details` snapshot. `reuse --sha 01152c52 --model qwen --array q12 --position 181` rechecks source/receipts/output/8 FP32 shapes/hashes. SHA ≥8 hex. Resolve via --batch or full --state. Weight/tokenizer from receipts. --chunk 0 whole window.
`probe --sha 01152c52 --model qwen --span 0:13 --array h12` same checks. Intersect code points [0,13) or repeat --position (0-based). ≤64 tokens. --text opt-in. observed[i] from i−1, first null. logp nats, rank ≥1. next_best_logp predicts i+1.
One --array per name (h0 q12 k12 h12 qend kend hend norm). Row shape/mean/L2/SHA256. Surprise/norm ≠ increment. Sensitivity ≠ logical edge.
`replay --sha 01152c527507` dev. Sealed IDs/offsets, compare ranks incl. ties. 0 forwards. 4 models × 8 numbers × 3 roles × 9 methods = 864 lists. [4 methods](研究主线/研究平台取舍与状态留存.md) = 384. No accuracy check.
`replay --all` mediation/old. 242 windows, 968 states, 261144 lists. counts_sha256 a960a956… pins inputs/counts. --model unpins counts, still checks ranks. Fail→error.detail.
`origin --root DIR --sha 01152c527507` or --doi DOI or --all. --batch filter. --attribution credits. --xml-root rerender + hash. unique/multiple/unmatched count batch-input rows by location hits.
`legacy --root DIR --kind calibration`. Filter --volume/--path substring/--sha file prefix (multiple OK). --check-dir DIR rehashes restored files. packages→data plan. package_bytes dedup packs.
Both need provenance. --offset from 0, --limit 1–500. Count/check before paging. missing_packages counts unmapped rows. Catalog hit ≠ local data.
