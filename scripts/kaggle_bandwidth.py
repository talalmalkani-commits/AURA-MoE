# Higher bandwidth and whole-recording check in SVD (the original recordings are sampled at 50 kHz)
import subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","-q","sbvoicedb","praat-parselmouth"],check=False)
import io,re,time,math,struct,zlib,zipfile,threading,importlib.util,os,resource,platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests,librosa,parselmouth
from joblib import Parallel,delayed
from scipy import signal
def call(*a): return parselmouth.praat.call(*a)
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


def read_audio(path):
    if path.endswith(".nsp"): return parse_nsp(Path(path).read_bytes())
    return np.array(Path(path).read_text().split(), float), 8000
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
        raw, sr = read_audio(path)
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



s_=load_svd(); print(len(s_), flush=True)
for name,kw in dict(base8k=dict(), wide16k=dict(SR=16000,TOP=7800), whole8k=dict(W=60.)).items():
    d=pd.DataFrame(Parallel(4)(delayed(features)(p,**kw) for p in s_.path)); d.insert(0,"id",s_.id.values); d.to_csv(WORK/f"svd_{name}.csv",index=False); print(name,d.win_s.describe().round(3).to_dict(),d.get("error",pd.Series(dtype=str)).notna().sum(),d.q_sr.value_counts().to_dict(),flush=True)
print("DONE")
