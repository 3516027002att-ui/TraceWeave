import os, sys, time, json, gzip, io, struct
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
          'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[k] = '1'
import psutil
for i in range(9):
    if psutil.virtual_memory().available >= 450 * 1024 * 1024:
        break
    if i == 8:
        sys.exit(1)
    time.sleep(15)
import numpy as np
import pyreadr

# Expand fameducation's deferred_string ALTREP levels to ordinary CHARSXPs for pyreadr.
b = gzip.decompress(open('SchoolingReturns.RData', 'rb').read())
def cs(s):
    return b'\x00\x04\x00\x09' + struct.pack('>i', len(s)) + s
L = [str(i).encode() for i in range(1, 10)]
rep = b'\x00\x00\x00\x10' + struct.pack('>i', len(L)) + b''.join(cs(x) for x in L)
assert b[301981:301985] == b'\x00\x00\x00\xee' and b[302116:302120] == b'\x00\x00\x00\xfe'
df = pyreadr.read_r(io.BytesIO(b[:301981] + rep + b[302120:]))['SchoolingReturns']
n = len(df)

def num(c):
    return np.asarray(df[c], dtype=np.float64)

def eq(c, x):
    return np.array([1.0 if (v.decode() if isinstance(v, bytes) else str(v)) == x else 0.0 for v in df[c]], dtype=np.float64)

def poly(x):
    o = np.ones_like(x)
    p1 = (x - x.mean()) / np.linalg.norm(x - x.mean())
    A = np.column_stack((o, p1))
    r = x * x - A @ np.linalg.lstsq(A, x * x, rcond=None)[0]
    return p1, r / np.linalg.norm(r)

y = np.log(num('wage'))
one = np.ones(n, dtype=np.float64)
afam, smsa, south = eq('ethnicity', 'afam'), eq('smsa', 'yes'), eq('south', 'yes')
near = eq('nearcollege', 'yes')
e1, e2 = poly(num('experience'))
a1, a2 = poly(num('age'))
X = np.column_stack((one, num('education'), e1, e2, afam, smsa, south))
Z = np.column_stack((one, near, a1, a2, afam, smsa, south))
H = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
XH = np.column_stack((X, H))
g = XH @ np.linalg.lstsq(XH, y, rcond=None)[0]
T = float(np.sum((y - g) ** 2))
rank = [int(np.linalg.matrix_rank(M)) for M in (X, Z, H, XH)]

def fit(D, yy):
    return np.linalg.lstsq(D, yy, rcond=None)[0]

def method(D):
    b = fit(D, y)
    v = np.diag(np.linalg.inv(D.T @ D))
    rss = float(np.sum((y - X @ b) ** 2))
    base = float(np.sum((g - X @ b) ** 2))
    grid = []
    for r in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0):
        yp = g + r * (y - g)
        br = fit(D, yp)
        rr = float(np.sum((yp - X @ br) ** 2))
        grid.append([r, br.tolist(), rr, np.sqrt(v * rr / 3003.0).tolist()])
    return {'b': b.tolist(), 'v': v.tolist(), 'rss': rss, 'base': base,
            'se': np.sqrt(v * rss / 3003.0).tolist(), 'grid': grid}

ols, iv = method(X), method(H)
mi = psutil.Process().memory_info()
peak = int(getattr(mi, 'peak_wset', getattr(mi, 'rss', 0)))
out = {'ols': ols, 'iv': iv, 'n': int(n), 'T': T,
       'rank': rank, 'peak_bytes': peak}
with open('agg.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, allow_nan=False)
