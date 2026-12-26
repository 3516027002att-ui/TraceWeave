from pathlib import Path
import json,hashlib
import sys

def load(base, path):
    name = base / path
    data = name.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def extract(base):
    original = {}
    def get(file):
        item, original[file] = load(base, file)
        return item

    grid = get('grid_check.json')['counts']
    choices = get('chain/resolved.json')['views']
    paths = get('mediation/volume.json')['totals']
    columns = get('mediation/column_old.json')['summary']
    scored = get('mediation/old/scored.json')
    projected = {}
    for model, digest in scored['files'].items():
        filename = f'mediation/old/{model}_scores.json'
        obj = get(filename)
        if original[filename] != digest:
            raise ValueError(filename)
        score = obj['summary']['primary']
        if score['free']['hits'] != scored['primary'][model]['hits']:
            raise ValueError('free ranking mismatch')
        projected[model] = score['project']['hits']['hidden']
    return {
        'scope': '旧材料事后复核，仅作开发诊断。论文、段落和数字分别计数。未含私图、全文、逐条候选或模型状态。',
        'base': '研究主线/复核/同段分工复验/预织局部网/raw/scale/follow/revisit',
        'source_sha256': original,
        '274_grid': grid,
        '275_group_assignments': {k: r['n'] for k, r in choices.items()},
        '276_path_census': paths,
        '276_name_projection_hits': projected,
        '277_column_audit': {key: {k:v for k,v in row.items() if k != 'paper_ids'} for key,row in columns.items()}
    }


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('请指定已开分的旧池 revisit 目录。仅输出统计，不写入原件。')
    print(json.dumps(extract(Path(sys.argv[1])), ensure_ascii=False, indent=2))
