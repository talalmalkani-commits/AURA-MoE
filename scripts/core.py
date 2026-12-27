import json,math,warnings,numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as F
from scipy import stats
from joblib import Parallel,delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,roc_curve,matthews_corrcoef,brier_score_loss,average_precision_score
warnings.filterwarnings('ignore')
n=json.load(open('work/up/notebook.ipynb'))
src=''.join(n['cells'][1]['source'])
N_QUBITS,N_LAYERS,Q_BUDGET,REPEATS,OUTER,INNER,EPOCHS,ALPHA,SEED,N_BOOT=4,2,.4,5,5,4,120,.1,42,2000
def cut(a,b): i=src.index(a); return src[i:src.index(b,i)]
exec(cut('GROUPS = {','SOS ='))
exec(cut('class QuantumExpert','def check_pennylane'))
exec(cut('EXPERTS = list','# %% [markdown]\n# ## 6.'))
exec(cut('def weights(','Xd, yd, aged'))
exec(cut('def ece(','def table('))
exec(cut('def matched(','rows = []\nfor name'))
R='work/res/'
dev=pd.read_csv(R+'svd_features.csv'); ext=pd.read_csv(R+'voiced_features.csv')
Xd,yd,aged,sexd=dev[FEATS].values.astype(float),dev.y.values,dev.age.values.astype(float),(dev.sex=='M').values.astype(float)
Xe,ye=ext[FEATS].values.astype(float),ext.y.values
folds=[(r,k,a,b) for r in range(REPEATS) for k,(a,b) in enumerate(StratifiedKFold(OUTER,shuffle=True,random_state=SEED+r).split(Xd,yd))]
PI=pd.read_csv(R+'predictions_internal.csv'); PE=pd.read_csv(R+'predictions_external.csv')
