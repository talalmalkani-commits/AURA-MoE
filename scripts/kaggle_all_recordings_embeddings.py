# All vowels (/a/, /i/, /u/ at normal, high, low and rising-falling pitch) and the spoken sentence of SVD: HuBERT and wav2vec 2.0 outputs
# Same speakers, sessions and preparation as in the main analysis. The recordings are read from Zenodo and are not stored.
import subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","-q","sbvoicedb","praat-parselmouth"],check=False)
import io,re,time,math,struct,zlib,zipfile,threading,importlib.util,os,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests,librosa,parselmouth
from joblib import Parallel,delayed
from scipy import signal
def call(*a): return parselmouth.praat.call(*a)
WORK=Path("/kaggle/working"); SR=8000
SVD_URL = "https://zenodo.org/api/records/16874898/files/data.zip/content"
TYPES=[f"{v}_{p}" for v in "aiu" for p in ("n","h","l","lhl")]+["phrase"]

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

def SOSF(sr,top): return signal.butter(4, [60, top], btype="band", fs=sr, output="sos")

def harmonise(x, sr, WIN_S=1.0, SR=8000, TOP=3700):
    hop = SR // 100
    x = np.asarray(x, float); x = x - x.mean()
    if sr != SR:
        g = math.gcd(int(sr), SR); x = signal.resample_poly(x, SR // g, int(sr) // g)
    x = signal.sosfiltfilt(SOSF(SR,TOP), x)
    e = librosa.feature.rms(y=x, frame_length=int(.032*SR), hop_length=hop)[0]
    act = np.where(e > e.max() * 10 ** (-25 / 20))[0]
    x = x[act[0] * hop: act[-1] * hop + hop]
    n = int(WIN_S * SR)
    if len(x) > n: s = (len(x) - n) // 2; x = x[s:s + n]                 # central steady part
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 0.05


def features(path, W=1.0, SR=8000, TOP=3700):
    f = {}; hop = SR // 100; k8 = SR // 8000
    try:
        raw, sr = parse_nsp(path)
        f.update(q_dur=len(raw) / sr, q_sr=sr, q_rms=np.log10(raw.std() + 1e-12), q_crest=np.abs(raw).max() / (raw.std() + 1e-12))
        x = harmonise(raw, sr, W, SR, TOP); f["win_s"] = len(x) / SR
        if len(x) < 0.3 * SR: raise ValueError("too short")
        s = parselmouth.Sound(x, SR); lo, hi = 65, 500
        f0 = s.to_pitch_ac(pitch_floor=lo, pitch_ceiling=hi).selected_array["frequency"]; v = f0[f0 > 0]
        f["voiced_frac"] = len(v) / max(len(f0), 1)
        if len(v) > 5:
            f["f0_mean"] = v.mean(); f["f0_sd_st"] = np.std(12 * np.log2(v / np.median(v)))
        pp = call(s, "To PointProcess (periodic, cc)", lo, hi)
        for k, c in [("jitter_local","local"),("jitter_rap","rap"),("jitter_ppq5","ppq5")]:
            f[k] = call(pp, f"Get jitter ({c})", 0, 0, 1e-4, 0.02, 1.3)
        for k, c in [("shimmer_local","local"),("shimmer_apq3","apq3"),("shimmer_apq5","apq5")]:
            f[k] = call([s, pp], f"Get shimmer ({c})", 0, 0, 1e-4, 0.02, 1.3, 1.6)
        h = s.to_harmonicity_cc(minimum_pitch=lo).values.ravel(); h = h[h > -150]
        if len(h): f["hnr_mean"], f["hnr_sd"] = h.mean(), h.std()
        cp = call(s, "To PowerCepstrogram", 60, 0.002, min(TOP + 100, 5000), 50)
        f["cpps"] = call(cp, "Get CPPS", "no", 0.02, 0.0005, 60, 330, 0.05, "Parabolic", 0.001, 0.05, "Straight", "Robust")
        r = librosa.feature.rms(y=x, frame_length=int(.05*SR), hop_length=hop)[0]; f["amp_cv"] = r.std() / r.mean()
        fr, P = signal.welch(x, SR, nperseg=512*k8); b = (fr >= 60) & (fr <= TOP); fr, P = fr[b], P[b] + 1e-14
        f["spec_flatness"] = np.log(np.exp(np.log(P).mean()) / P.mean())
        f["hf_ratio"] = np.log10(P[fr > 2000].sum() / P[fr <= 2000].sum())
        if TOP > 4000: f["hf4_ratio"] = np.log10(P[fr > 4000].sum() / P[fr <= 4000].sum())
        f["tilt"] = np.polyfit(np.log2(fr), 10 * np.log10(P), 1)[0]
        f["centroid"] = (fr * P).sum() / P.sum(); f["rolloff"] = fr[np.searchsorted(np.cumsum(P) / P.sum(), 0.85)]
        M = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=13, n_fft=256*k8, hop_length=hop, n_mels=26 if SR == 8000 else 40, fmin=60, fmax=TOP)
        for i in range(1, 13): f[f"mfcc{i}"] = M[i].mean()
        for i in range(1, 7): f[f"mfcc{i}_sd"] = M[i].std()
    except Exception as ex:
        f["error"] = str(ex)[:80]
    return f




def load_svd(have):
    root = Path(importlib.util.find_spec("sbvoicedb").origin).parent
    m = pd.read_csv(root / "summary.csv")
    m["age"] = (pd.to_datetime(m.AufnahmeDatum) - pd.to_datetime(m.Geburtsdatum)).dt.days / 365.25
    mixed = m.groupby("SprecherID").AufnahmeTyp.nunique(); mixed = set(mixed[mixed > 1].index)
    m = m[(m.age >= 18) & ~m.SprecherID.isin(mixed)]                     # adults, unambiguous label
    m = m[[f"{i}-a_n.nsp" in have for i in m.AufnahmeID]]                  # sessions with the normal /a/ in the archive, as in the main analysis
    return m.sort_values(["AufnahmeDatum", "AufnahmeID"]).drop_duplicates("SprecherID").reset_index(drop=True)
f = HttpRange(SVD_URL); z = zipfile.ZipFile(io.BufferedReader(f, 1 << 22)); info = z.infolist()
idx = {i.filename.split("/")[-1]: i for i in info}; print("archive", len(info), "files", f.size, "bytes", flush=True)
meta = load_svd(idx); print("speakers", len(meta), meta.AufnahmeTyp.value_counts().to_dict(), flush=True)
print("recordings of these speakers", {t: sum(f"{s}-{t}.nsp" in idx for s in meta.AufnahmeID) for t in TYPES}, flush=True)
print("example session", [i.filename for i in info if i.filename.split("/")[-1].startswith(f"{meta.AufnahmeID[0]}-")], flush=True)
starts = sorted(i.header_offset for i in info) + [f.size]; NEXT = dict(zip(starts[:-1], starts[1:]))
lock, last, stat = threading.Lock(), [0.0], collections.Counter()
def pull(a, b):
    with lock: time.sleep(max(0, last[0] + 0.5 - time.time())); last[0] = time.time()      # stay under the request limit of Zenodo
    stat["requests"] += 1; stat["MB"] += (b - a) / 1e6; return f._get(a, b - 1).content
def session(s):
    """all recordings of one session, read in as few pieces as possible; every file is checked against its CRC"""
    I = sorted((idx[f"{s}-{t}.nsp"].header_offset, t) for t in TYPES if f"{s}-{t}.nsp" in idx); G = []
    for o, t in I:
        if G and o - G[-1][1] < 3e6: G[-1][1] = NEXT[o]; G[-1][2].append((o, t))
        else: G.append([o, NEXT[o], [(o, t)]])
    out = {}
    for a, b, T in G:
        raw = pull(a, b)
        for o, t in T:
            i = idx[f"{s}-{t}.nsp"]; q = o - a; n, m_ = struct.unpack("<HH", raw[q+26:q+30]); d = raw[q+30+n+m_:q+30+n+m_+i.compress_size]
            if i.compress_type == 8: d = zlib.decompress(d, -15)
            assert zlib.crc32(d) == i.CRC, (s, t)
            out[t] = d
    return out

import torch
from transformers import AutoModel
MODELS={"hubert":"facebook/hubert-base-ls960","wav2vec2":"facebook/wav2vec2-base"}
DEV='cuda' if torch.cuda.is_available() else 'cpu'; nets={k:AutoModel.from_pretrained(v).eval().to(DEV) for k,v in MODELS.items()}; print("models loaded",DEV,flush=True)
def prep(b, t):
    raw, sr = parse_nsp(b); x = signal.resample_poly(harmonise(raw, sr, 60. if t == "phrase" else 1.), 2, 1); return (x - x.mean()) / np.sqrt(x.var() + 1e-7)
E={k:np.full((len(meta),len(TYPES),768),np.nan,np.float32) for k in nets}; bad=0; T0=time.time(); S=list(meta.AufnahmeID)
with ThreadPoolExecutor(6) as ex:
    for c in range(0,len(S),40):
        for j,D in zip(range(c,c+40),ex.map(session,S[c:c+40])):
            for t,b in D.items():
                try: X=torch.tensor(prep(b,t)[None],dtype=torch.float32).to(DEV)
                except Exception as err: bad+=1; print(S[j],t,err); continue
                if X.shape[1]<4800: bad+=1; continue
                with torch.no_grad():
                    for k,n in nets.items(): E[k][j,TYPES.index(t)]=torch.stack(n(X,output_hidden_states=True).hidden_states)[:,0].mean(1).mean(0).cpu().numpy()     # mean over time, then over the 13 layers
        print(c+40,dict(stat),bad,round(time.time()-T0),"s",flush=True)
        if c%400==0 or c+40>=len(S): np.savez_compressed(WORK/"emb_all_recordings.npz",id=np.array([f"svd_{i}" for i in meta.SprecherID]),types=np.array(TYPES),**{k:v.astype(np.float16) for k,v in E.items()})
print("DONE")
