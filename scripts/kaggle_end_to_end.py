# Networks that learn from the sound itself: a small spectrogram CNN trained from scratch and HuBERT with fine-tuning.
# Same recordings, preparation, outer and inner folds and age-sex weights as every other model of the paper.
# All settings below were fixed before any result was seen. One process per GPU (without / with age-sex weights).
import subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","-q","sbvoicedb"],check=False)
import io,re,time,math,struct,zlib,zipfile,threading,importlib.util,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests,librosa,torch
from scipy import signal
INPUT=Path("/kaggle/input"); WORK=Path("/kaggle/working"); TMP=Path("/tmp/svd"); SR=8000; WIN_S=1.0
SVD_URL = "https://zenodo.org/api/records/16874898/files/data.zip/content"

class HttpRange(io.RawIOBase):
    """Seekable read-only view of a remote file, so only the needed bytes are fetched."""
    def __init__(self, url):
        self.url, self.pos, self.s = url, 0, requests.Session()
        self.size = int(self._get(0, 0).headers["Content-Range"].split("/")[1])
    def _get(self, a, b):
        for k in range(12):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code == 206: return r
                wait = int(r.headers.get("Retry-After", 20)) if r.status_code == 429 else 5 * (k + 1)
            except requests.RequestException:
                wait = 5 * (k + 1)
            time.sleep(min(wait, 70))
        raise RuntimeError("Zenodo is not answering; run the cell again, it resumes.")
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0: return 0
        d = self._get(self.pos, self.pos + n - 1).content
        buf[:len(d)] = d; self.pos += len(d); return len(d)

def fetch_svd(sessions, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in sessions if not (out / f"{s}.nsp").exists()]
    if not todo: return
    f = HttpRange(SVD_URL); z = zipfile.ZipFile(io.BufferedReader(f, 1 << 22))
    idx = {i.filename.split("/")[-1]: i for i in z.infolist()}
    lock, last = threading.Lock(), [0.0]
    def one(s):
        i = idx.get(f"{s}-a_n.nsp")
        if i is None: return 0
        with lock:                                   # stay under Zenodo's ~133 requests/min
            time.sleep(max(0, last[0] + 0.5 - time.time())); last[0] = time.time()
        raw = f._get(i.header_offset, i.header_offset + 30 + 600 + i.compress_size).content
        n, m = struct.unpack("<HH", raw[26:30]); d = raw[30+n+m:30+n+m+i.compress_size]
        if i.compress_type == 8: d = zlib.decompress(d, -15)
        assert zlib.crc32(d) == i.CRC, s
        (out / f"{s}.tmp").write_bytes(d); os.replace(out / f"{s}.tmp", out / f"{s}.nsp"); return 1
    with ThreadPoolExecutor(6) as ex:
        for k, _ in enumerate(ex.map(one, todo), 1):
            if k % 200 == 0: print(f"  SVD {k}/{len(todo)}", flush=True)

def parse_nsp(b):
    """KayPENTAX NSP: chunked file with a HEDR (rate) and SDA_ (int16 samples) chunk."""
    assert b[:8] == b"FORMDS16"
    p, sr, x = 12, None, None
    while p + 8 <= len(b):
        cid, n = b[p:p+4], struct.unpack("<I", b[p+4:p+8])[0]; d = b[p+8:p+8+n]
        if cid in (b"HEDR", b"HDR8"): sr = struct.unpack("<I", d[20:24])[0]
        elif cid in (b"SDA_", b"SD_A"): x = np.frombuffer(d[:len(d)//2*2], "<i2").astype(float)
        p += 8 + n + (n % 2)
    return x, sr

def load_svd():
    root = Path(importlib.util.find_spec("sbvoicedb").origin).parent
    m = pd.read_csv(root / "summary.csv")
    m["age"] = (pd.to_datetime(m.AufnahmeDatum) - pd.to_datetime(m.Geburtsdatum)).dt.days / 365.25
    mixed = m.groupby("SprecherID").AufnahmeTyp.nunique(); mixed = set(mixed[mixed > 1].index)
    m = m[(m.age >= 18) & ~m.SprecherID.isin(mixed)]                     # adults, unambiguous label
    fetch_svd(m.AufnahmeID.tolist(), TMP)
    m = m[[(TMP / f"{i}.nsp").exists() for i in m.AufnahmeID]]             # some listed sessions have no audio in the archive
    m = m.sort_values(["AufnahmeDatum", "AufnahmeID"]).drop_duplicates("SprecherID")   # first available recording per speaker
    rows = []
    for r in m.itertuples():
        p = TMP / f"{r.AufnahmeID}.nsp"
        rows.append(dict(id=f"svd_{r.SprecherID}", path=str(p), y=int(r.AufnahmeTyp == "p"), age=r.age,
                         sex={"m": "M", "w": "F"}[r.Geschlecht], dx="healthy" if r.AufnahmeTyp == "n" else str(r.Pathologien)))
    return pd.DataFrame(rows)



def load_voiced():
    rows = [dict(id=p.name[:8], path=str(p).replace("-info.txt", ".txt")) for p in sorted(INPUT.rglob("voice*-info.txt"))]
    return pd.DataFrame(rows).drop_duplicates("id").reset_index(drop=True)
def read_audio(path):
    if path.endswith(".nsp"): return parse_nsp(Path(path).read_bytes())
    return np.array(Path(path).read_text().split(), float), 8000
SOS = signal.butter(4, [60, 3700], btype="band", fs=SR, output="sos")
def harmonise(x, sr):
    x = np.asarray(x, float); x = x - x.mean()
    if sr != SR:
        g = math.gcd(int(sr), SR); x = signal.resample_poly(x, SR // g, int(sr) // g)
    x = signal.sosfiltfilt(SOS, x)
    e = librosa.feature.rms(y=x, frame_length=256, hop_length=80)[0]
    act = np.where(e > e.max() * 10 ** (-25 / 20))[0]
    x = x[act[0] * 80: act[-1] * 80 + 80]
    n = int(WIN_S * SR)
    if len(x) > n: s = (len(x) - n) // 2; x = x[s:s + n]
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 0.05
def prepare(meta):
    M, W, L = [], [], []
    for p in meta.path:
        x = harmonise(*read_audio(p))
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=256, win_length=200, hop_length=80, n_mels=64, fmin=60, fmax=3700), ref=1.0)
        k = m.shape[1]; Z = np.full((64, 101), np.nan, np.float32); Z[:, :k] = m[:, :101]; M.append(Z)
        w = signal.resample_poly(x, 2, 1); w = (w - w.mean()) / np.sqrt(w.var() + 1e-7); z = np.zeros(16000, np.float32); z[:len(w)] = w[:16000]; W.append(z); L.append(min(len(w), 16000))
    return dict(mel=np.stack(M), wav=np.stack(W), n=np.array(L), id=np.array(meta.id).astype(str))

WORKER = r"""
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModel
bal = int(sys.argv[1]); D = np.load('/tmp/svd.npz'); E = np.load('/tmp/voiced.npz'); y, age, sex = D['y'], D['age'], D['sex']; dv = 'cuda'
def weights(y, age, sex):
    w = np.ones(len(y))
    if bal:
        a = (age - age.mean()) / age.std(); Z = np.c_[a, a ** 2, sex, a * sex]; e = LogisticRegression(max_iter=1000).fit(Z, y).predict_proba(Z)[:, 1]; w = np.clip(np.where(y == 1, 1 - e, e), .02, 1)
    for c in (0, 1): w[y == c] *= len(y) / 2 / w[y == c].sum()
    return w
class CNN(nn.Module):
    def __init__(s):
        super().__init__(); L, c = [], 1
        for d in (16, 32, 64, 128): L += [nn.Conv2d(c, d, 3, padding=1), nn.BatchNorm2d(d), nn.ReLU(), nn.MaxPool2d(2)]; c = d
        s.f = nn.Sequential(*L); s.o = nn.Sequential(nn.Dropout(.3), nn.Linear(128, 1))
    def forward(s, x, n=None): return s.o(s.f(x[:, None]).mean((2, 3))).squeeze(-1)
class HB(nn.Module):
    def __init__(s):
        super().__init__(); s.m = AutoModel.from_pretrained('facebook/hubert-base-ls960'); s.m.config.mask_time_prob = 0; s.m.config.mask_feature_prob = 0
        s.m.feature_extractor.requires_grad_(False); s.o = nn.Sequential(nn.Dropout(.1), nn.Linear(768, 1))
    def forward(s, x, n):
        h = s.m(x).last_hidden_state; k = (n // 320 - 1).clamp(1, h.shape[1]); q = (torch.arange(h.shape[1], device=h.device)[None] < k[:, None]).float()[..., None]
        return s.o((h * q).sum(1) / q.sum(1)).squeeze(-1)
CFG = dict(cnn=dict(ep=40, bs=32, lr=1e-3, wd=1e-2), hubert=dict(ep=8, bs=32, lr=3e-5, wd=1e-2))
T = {k: torch.tensor(np.concatenate([D[k], E[k]])).to(dv) for k in ('mel', 'wav', 'n')}; N = len(y)
def fit_score(kind, tr, te, seed):
    torch.manual_seed(seed); c = CFG[kind]; w = torch.tensor(weights(y[tr], age[tr], sex[tr]), dtype=torch.float32, device=dv); t = torch.tensor(y[tr], dtype=torch.float32, device=dv); tr = torch.tensor(tr, device=dv)
    if kind == 'cnn':
        m = CNN().to(dv); q = T['mel'][tr]; mu = torch.nanmean(q, (0, 2), keepdim=True); sd = torch.sqrt(torch.nanmean((q - mu) ** 2, (0, 2), keepdim=True)); X = torch.nan_to_num((T['mel'] - mu) / sd); par = [dict(params=m.parameters(), lr=c['lr'])]
    else: m = HB().to(dv); X = T['wav']; par = [dict(params=[p for p in m.m.parameters() if p.requires_grad], lr=c['lr']), dict(params=m.o.parameters(), lr=1e-3)]
    S = math_ceil(len(tr) / c['bs']) * c['ep']; o = torch.optim.AdamW(par, weight_decay=c['wd']); sch = torch.optim.lr_scheduler.OneCycleLR(o, [g['lr'] for g in par], total_steps=S, pct_start=.1); sc = torch.cuda.amp.GradScaler(); m.train()
    for _ in range(c['ep']):
        for b in torch.randperm(len(tr), device=dv).split(c['bs']):
            with torch.autocast('cuda', dtype=torch.float16): z = m(X[tr[b]], T['n'][tr[b]])
            l = (F.binary_cross_entropy_with_logits(z.float(), t[b], reduction='none') * w[b]).mean()
            o.zero_grad(); sc.scale(l).backward(); sc.unscale_(o); nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(o); sc.update(); sch.step()
    m.eval(); r = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for b in torch.tensor(te, device=dv).split(64): r.append(m(X[b], T['n'][b]).float().cpu().numpy())
    return np.concatenate(r)
math_ceil = lambda v: int(-(-v // 1)); t0 = time.time()
def ens(kind, tr, te, seed): return np.mean([fit_score(kind, tr[a], te, seed * 10 + k) for k, (a, _) in enumerate(StratifiedKFold(4, shuffle=True, random_state=seed).split(tr, y[tr]))], 0)
for kind, R in (('cnn', 5), ('hubert', 3)):
    P = np.zeros((R, N)); Q = np.zeros((R, 208))
    for r in range(R):
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(N), y)): P[r, te] = ens(kind, tr, te, 1000 * r + f)
        Q[r] = ens(kind, np.arange(N), np.arange(N, N + 208), 7000 + r)
        np.savez('/kaggle/working/net_%s_%d.npz' % (kind, bal), P=P[:r + 1], Q=Q[:r + 1], id=D['id'], ide=E['id'])
        print(kind, 'balanced' if bal else 'unbalanced', 'repeat', r, 'SVD', round(roc_auc_score(y, P[r]), 4), round(time.time() - t0), 's', flush=True)
"""
if __name__ == "__main__":
    np.savez("/tmp/voiced.npz", **prepare(load_voiced())); s = load_svd(); print("svd", len(s), s.y.value_counts().to_dict(), flush=True)
    np.savez("/tmp/svd.npz", **prepare(s), y=s.y.values, age=s.age.values.astype(float), sex=(s.sex == "M").values.astype(float)); s[["id", "y", "age", "sex"]].to_csv(WORK / "speakers.csv", index=False)
    from transformers import AutoModel; AutoModel.from_pretrained("facebook/hubert-base-ls960")
    Path("/tmp/worker.py").write_text(WORKER); g = torch.cuda.device_count(); print("GPUs", g, torch.cuda.get_device_name(0), torch.__version__, flush=True)
    ps = [subprocess.Popen([sys.executable, "/tmp/worker.py", str(b)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(b % g))) for b in (0, 1)]
    print("exit", [p.wait() for p in ps]); print("DONE")
