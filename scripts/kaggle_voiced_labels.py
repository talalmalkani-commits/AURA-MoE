"""VOICED: the label of every recording from both files that carry it (needs the audio database, for example the Kaggle dataset abhranta/voiced).
Each recording has an information file (voiceXXX-info.txt) and a signal header (voiceXXX.hea). The script writes diagnosis, sex and age from both files and the
SHA-256 of both files, so that a reader can compare the copy used here with any other copy. Result: work/res/voiced_labels.csv
Usage: python scripts/kaggle_voiced_labels.py [input folder] [output file]"""
import sys, re, csv, hashlib
from pathlib import Path
D = Path(sys.argv[1] if len(sys.argv) > 1 else '/kaggle/input'); OUT = sys.argv[2] if len(sys.argv) > 2 else 'voiced_labels.csv'
def field(text, name):
    m = re.search(rf'<?{name}>?\s*:?\s*(.*?)(?=\s*<\w+>|\n|\t|$)', text, re.I); return m[1].strip() if m else ''
rows = []
for p in sorted({q.name: q for q in D.rglob('voice*-info.txt')}.values(), key=lambda q: q.name):
    h = p.with_name(p.name.replace('-info.txt', '.hea')); a, b = p.read_bytes(), h.read_bytes(); t, u = a.decode('utf8', 'replace'), b.decode('utf8', 'replace').replace('#', ' ')
    rows.append(dict(id=p.name[:8], info_diagnosis=field(t, 'Diagnosis').lower(), header_diagnosis=field(u, 'diagnoses?').lower(), info_age=field(t, 'Age'), header_age=field(u, 'age'), info_sex=field(t, 'Gender')[:1].upper(), header_sex=field(u, 'sex')[:1].upper(), info_sha256=hashlib.sha256(a).hexdigest(), header_sha256=hashlib.sha256(b).hexdigest()))
with open(OUT, 'w', newline='') as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
healthy = lambda k: sum(r[k] == 'healthy' for r in rows); print(len(rows), 'recordings; healthy in information files', healthy('info_diagnosis'), 'and in headers', healthy('header_diagnosis'))
