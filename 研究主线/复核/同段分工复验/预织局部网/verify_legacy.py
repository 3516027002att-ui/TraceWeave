"""Read-only replay of transfer through collision on Windows.

python -B -X utf8 verify_legacy.py           # labels, scores, TSVs, controls
python -B -X utf8 verify_legacy.py --states  # also recompute from both sets of NPZ files
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

B = Path(__file__).resolve().parent
D = B.parent / '指代四模型'
MODELS = ('qwen', 'dec', 'bloom', 'smol')
QUICK = ('transfer_score.py', 'probe_score.py', 'algebra', 'collision.py')
STATES = ('transfer.py', 'probe.py', 'separate.py', 'joint.py', 'twins.py')
MIB = 2**20
MAX_PEAK = 400 * MIB
MIN_FREE = 2300 * MIB


def read(path):
    return json.loads(path.read_bytes())


def check(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'sha256 mismatch: {path}')


def pins(folder, files):
    for name, expected in files.items():
        check(folder / name, expected)


def verify_inputs():
    # Three terminal file hashes anchor the old plans transitively. Check them
    # before importing project code or following any names in a manifest.
    pins(B, {
        'transfer.results.json': '6aa8a967ceb4654bec07517eceaa00b3d91668dfaeea320e962f84c481204e9e',
        'probe.results.json': 'dd8e33122b8665a34ae329953ebe77b6028d1b8e7a891c4544b91f9e28e7acae',
        'collision.json': '6f07feef0dd0340d078fc5333e15f0fcf2955d64a53b12be42eb456e4cf1f5a7',
    })
    for name, output, field in [('transfer', 'pairs', 'pairs'), ('probe', 'scores', 'output')]:
        pins(B, read(B / f'{name}.results.json')['pins'])
        plan = B / f'{name}.plan.json'
        lock = read(B / f'{name}.lock.json')
        check(plan, lock['plan'])
        check(B / f'{name}.{output}.json', lock[field])
        spec = read(plan)
        assert spec['utc'] <= lock['utc']
        pins(B, spec.get('code', spec)['files'])
        if name == 'transfer':
            check(B / 'transfer_score.py', spec['score'])
    judge = read(B / 'judge.lock.json')['files']
    for name in ('judge.py', 'graph.json', 'passages.json'):
        check(B / name, judge[name])
    check(B / 'predictions.json', read(B / 'predictions.lock.json')['output'])
    check(B / 'results.json', read(B / 'results.lock.json')['results'])

    pins(B, read(B / 'collision.json')['files'])
    for name in ('twins', 'joint'):
        plan = B / f'{name}.plan.json'
        check(plan, read(B / f'{name}.json')['plan'])
        pins(B, read(plan)['pins'])
    fix = read(B / 'separate.fix.json')
    check(B / 'separate.fix.json', read(B / 'separate.json')['plan'])
    check(B / 'separate.plan.json', fix['prior'])
    old = read(B / 'separate.plan.json')
    assert old['utc'] <= fix['utc']
    script = B.name + '/separate.py'
    check(B / 'separate.before.txt', old['pins'][script])
    assert old['pins'] == {**fix['pins'], script: old['pins'][script]}
    pins(B.parent, fix['pins'])
    for folder in (B, D):
        for model in MODELS:
            guard = read(folder / f'{model}.guard.json')
            assert (guard['key'], guard['status'], guard['exit']) == (model, 'ok', 0)
            check(folder / 'seal.json', guard['seal'])
            name = model + '.input.json'
            check(folder / name, guard['files'][name])
    print('PASS pinned inputs, plans, separate revision and terminal outputs', flush=True)


def algebra():
    import probe, separate, joint, twins

    probe.selftest()
    saved = read(B / 'separate.json')
    assert separate.index() == saved['obs']
    data = read(B / 'probe.scores.json')
    joint_result = read(B / 'joint.json')
    twin_result = read(B / 'twins.json')
    assert joint.controls() == joint_result['controls']
    assert twins.controls() == twin_result['controls']
    for model in MODELS:
        assert separate.part_a(model, data) == saved['results'][model]['A']
        bound = twin_result['models'][model]['bound']
        norm = joint_result['models'][model]['old']['norm_sq']['xyz']
        assert abs(bound**2 / 16 - norm) < 1e-10


def readonly(event, args):
    if event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        raise PermissionError('write attempted during verification')
    if event.startswith(('socket.', 'subprocess.')) or event in (
        'os.system', 'os.remove', 'os.rename', 'os.mkdir', 'os.rmdir', 'os.truncate'
    ):
        raise PermissionError(event)


def worker(name):
    import contextlib, io, runpy

    if not __debug__ or name not in QUICK + STATES:
        raise ValueError('unknown check')
    sys.addaudithook(readonly)
    with contextlib.redirect_stdout(io.StringIO()):
        if name == 'algebra':
            algebra()
        else:
            sys.argv = [str(B / name), 'check']
            runpy.run_path(sys.argv[0], run_name='__main__')


def available():
    value = psutil.virtual_memory().available
    if value < MIN_FREE:
        raise MemoryError(f'only {value / MIB:.1f} MiB available')
    return value


def run(name):
    import win32api, win32con, win32event, win32job, win32process

    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'RAYON_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    command = subprocess.list2cmdline([
        sys.executable, '-I', '-B', '-X', 'utf8', '-c',
        'import sys,os;sys.path.insert(0,os.getcwd());from verify_legacy import worker;worker(sys.argv[1])',
        name,
    ])
    # Install the commit limit before the first instruction of the child.
    job = win32job.CreateJobObject(None, '')
    kind = win32job.JobObjectExtendedLimitInformation
    info = win32job.QueryInformationJobObject(job, kind)
    info['BasicLimitInformation']['LimitFlags'] |= (
        win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
    info['ProcessMemoryLimit'] = MAX_PEAK
    win32job.SetInformationJobObject(job, kind, info)
    low = available()
    proc, thread, _, _ = win32process.CreateProcess(
        sys.executable, command, None, None, True, win32con.CREATE_SUSPENDED,
        env, str(B), win32process.STARTUPINFO())
    try:
        win32job.AssignProcessToJobObject(job, proc)
        win32process.ResumeThread(thread)
        while True:
            status = win32event.WaitForSingleObject(proc, 40)
            low = min(low, available())
            peak = win32process.GetProcessMemoryInfo(proc)['PeakWorkingSetSize']
            if peak > MAX_PEAK:
                raise MemoryError(f'{name} peak {peak / MIB:.1f} MiB')
            if status == win32event.WAIT_OBJECT_0:
                break
        code = win32process.GetExitCodeProcess(proc)
        if code:
            raise RuntimeError(f'{name} failed with exit code {code}')
        label = 'probe, separate A, joint, twins controls' if name == 'algebra' else name + ' check'
        print(f'PASS {label} | peak {peak / MIB:.1f} MiB | sampled min free {low / MIB:.1f} MiB', flush=True)
    finally:
        if win32event.WaitForSingleObject(proc, 0) == win32event.WAIT_TIMEOUT:
            win32api.TerminateProcess(proc, 1)
            win32event.WaitForSingleObject(proc, win32event.INFINITE)
        thread.Close()
        proc.Close()
        job.Close()


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--states']):
        raise SystemExit('usage: python -B -X utf8 verify_legacy.py [--states] (assertions required)')
    available()
    verify_inputs()
    for task in QUICK + (STATES if sys.argv[1:] else ()):
        run(task)
