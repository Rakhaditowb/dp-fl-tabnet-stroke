#!/usr/bin/env python
"""Non-private GroupNorm reference and LDP (36 runs).

Generated from notebooks/02_ldp.ipynb: the code below is the notebook code, followed by a run queue
that lets several workers share the same grid. Keep this file in sync with the notebook.

Usage (from the repository root):
    python -u scripts/run_ldp.py --worker-id 0 --device cpu --threads 1
or start several workers with scripts/run_parallel.sh.
"""
import os, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--worker-id', type=int, default=0)
ap.add_argument('--device', default='cpu', help="'cpu', 'cuda', or 'cuda:N'")
ap.add_argument('--threads', type=int, default=1, help='CPU threads per worker')
ap.add_argument('--out', default=None, help='output folder (default: <repo>/outputs)')
ARGS = ap.parse_args()
os.environ['STROKE_BASE'] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ['STROKE_THREADS'] = str(ARGS.threads)
if ARGS.out: os.environ['STROKE_OUT'] = os.path.abspath(ARGS.out)
if ARGS.device.startswith('cuda'):
    os.environ['STROKE_DEVICE'] = 'cuda'
    if ':' in ARGS.device: os.environ['CUDA_VISIBLE_DEVICES'] = ARGS.device.split(':')[1]
else:
    os.environ['STROKE_DEVICE'] = 'cpu'

# ========== Shared setup (identical in all four notebooks) ==========
import os

# Runtime settings. The reported results were produced on CPU with one thread per run;
# CPU and GPU use different random-number streams, so runs on GPU will not reproduce them exactly.
DEVICE    = os.environ.get('STROKE_DEVICE', 'cpu')          # 'cpu' or 'cuda'
N_THREADS = int(os.environ.get('STROKE_THREADS', '1'))
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, str(N_THREADS))
if DEVICE == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import json, math, copy, time, glob, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn
from datetime import datetime
warnings.filterwarnings('ignore')
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, accuracy_score, f1_score, average_precision_score,
                             roc_auc_score, precision_recall_curve, log_loss, matthews_corrcoef,
                             balanced_accuracy_score, brier_score_loss)
from imblearn.over_sampling import SMOTE, SMOTENC, SMOTEN
from imblearn.under_sampling import TomekLinks
torch.set_num_threads(N_THREADS)

# Paths. BASE_DIR is the repository root (the notebooks live in notebooks/).
BASE_DIR  = os.path.abspath(os.environ.get('STROKE_BASE', '..'))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'healthcare-dataset-stroke-data.csv')
OUT_DIR   = os.path.abspath(os.environ.get('STROKE_OUT', os.path.join(BASE_DIR, 'outputs')))
os.makedirs(OUT_DIR, exist_ok=True)

SPLIT_SEED   = 42     # fixed train/validation/test split, so every run is evaluated on the same test set
USE_SMOTENC  = True   # SMOTE-NC for mixed numeric/categorical data (False = plain SMOTE)
GA_FEATURES  = ['age', 'hypertension', 'heart_disease', 'ever_married', 'Residence_type', 'bmi']
CAT_FEATURES = {'gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status'}

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found. Download it from Kaggle and place it at {DATA_PATH} (see README).")
print("DATA_PATH:", DATA_PATH); print("OUT_DIR  :", OUT_DIR)
print("DEVICE   :", DEVICE, "| threads:", N_THREADS,
      "| CUDA available:", torch.cuda.is_available())

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def load_data():
    """Encode, split (70/10/20, stratified), impute BMI with the training median, and standardize."""
    df = pd.read_csv(DATA_PATH).drop('id', axis=1)
    for c in ['gender','ever_married','work_type','Residence_type','smoking_status']:
        df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    y = df['stroke'].astype(int); X = df.drop('stroke', axis=1); names = X.columns.tolist()
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.125, random_state=SPLIT_SEED, stratify=y_temp)
    X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()
    med = X_train['bmi'].median()
    for d in (X_train, X_val, X_test): d['bmi'] = d['bmi'].fillna(med)
    raw_train = X_train.copy()
    sc = StandardScaler().fit(X_train.values)
    f = lambda d: sc.transform(d.values).astype('float32')
    return (f(X_train), f(X_val), f(X_test), y_train.values.astype('int64'),
            y_val.values.astype('int64'), y_test.values.astype('int64'), names, raw_train)

def safe_resample(X, y, feat_names, seed, log=None, cid=None):
    """SMOTE-NC (or SMOTE) followed by Tomek-link removal, with a per-client log entry."""
    y = np.asarray(y); nmin = int((y==1).sum()); nmaj = int((y==0).sum())
    rec = dict(client=cid, n=len(y), n_pos=nmin, n_neg=nmaj, k=None, status='skip (<2 per class)')
    if nmin < 2 or nmaj < 2:
        if log is not None: log.append(rec)
        return np.asarray(X, dtype='float32'), y, False
    n_small = min(nmin, nmaj)              # size of the smaller class (the no-stroke class on some clients)
    k = min(5, n_small-1); rec['k'] = k; rec['n_minority'] = n_small
    cat_idx = [i for i,f in enumerate(feat_names) if f in CAT_FEATURES]
    if (not USE_SMOTENC) or len(cat_idx) == 0: sm = SMOTE(k_neighbors=k, random_state=seed)
    elif len(cat_idx) == len(feat_names):      sm = SMOTEN(k_neighbors=k, random_state=seed)
    else:                                      sm = SMOTENC(categorical_features=cat_idx, k_neighbors=k, random_state=seed)
    try:
        Xs, ys = sm.fit_resample(X, y)
        Xr, yr = TomekLinks(sampling_strategy='all').fit_resample(Xs, ys)
        rec.update(status='ok', n_after=len(yr), n_pos_after=int((yr==1).sum()))
        if log is not None: log.append(rec)
        return Xr.astype('float32'), yr.astype('int64'), True
    except Exception as e:
        print(f"[WARN] resampling failed for client={cid} (pos={nmin}, neg={nmaj}): {e}")
        rec.update(status=f'fail: {e}')
        if log is not None: log.append(rec)
        return np.asarray(X, dtype='float32'), y, False

def tune_threshold(y_true, probs):
    """Threshold that maximizes the stroke-class F1 on the given (validation) data."""
    prec, rec, thr = precision_recall_curve(y_true, probs)
    f1c = 2*prec*rec/(prec+rec+1e-12)
    return float(thr[np.nanargmax(f1c[:-1])]) if len(thr) > 0 else 0.5

def partition_dirichlet(X, y, num_clients, alpha, seed):
    """Label-skewed partition: class proportions per client drawn from Dirichlet(alpha)."""
    rng = np.random.default_rng(seed); idxc = {i: [] for i in range(num_clients)}
    for c in np.unique(y):
        ic = np.where(y == c)[0]; rng.shuffle(ic)
        props = rng.dirichlet(np.repeat(alpha, num_clients))
        sp = (props*len(ic)).astype(int); sp[-1] = len(ic)-sp[:-1].sum(); ptr = 0
        for i in range(num_clients): idxc[i].extend(ic[ptr:ptr+sp[i]]); ptr += sp[i]
    out = []
    for i in range(num_clients):
        ix = np.array(idxc[i], dtype=int); rng.shuffle(ix)
        out.append((X[ix], y[ix]) if len(ix) > 0 else None)
    return out

def partition_table(parts, alpha, seed):
    rows = []
    for i, cl in enumerate(parts):
        yy = np.array([], dtype=int) if cl is None else cl[1]
        rows.append(dict(seed=seed, alpha=alpha, client=i, n=len(yy), n_pos=int((yy==1).sum()), n_neg=int((yy==0).sum())))
    df = pd.DataFrame(rows); N = df.n.sum(); df['share_pct'] = (100*df.n/N).round(1)
    s = df.n.values; big = df.n.idxmax()
    summ = dict(seed=seed, alpha=alpha, active_clients=int((s>0).sum()), CV_size=round(s.std()/s.mean(), 3),
                largest_share_pct=round(100*s.max()/N, 1), pos_in_largest=int(df.loc[big,'n_pos']),
                clients_without_pos=int(((df.n>0)&(df.n_pos==0)).sum()))
    return df, summ

def compute_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    pc = np.clip(p.astype('float64'), 1e-7, 1-1e-7)
    return dict(thr=thr, TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn),
                Recall=tp/(tp+fn) if tp+fn else 0.0, Specificity=tn/(tn+fp) if tn+fp else 0.0,
                Precision=tp/(tp+fp) if tp+fp else 0.0,
                F1_stroke=f1_score(y, pred, zero_division=0), Macro_F1=f1_score(y, pred, average='macro', zero_division=0),
                Accuracy=accuracy_score(y, pred), Balanced_Acc=balanced_accuracy_score(y, pred), MCC=matthews_corrcoef(y, pred),
                AUC_ROC=roc_auc_score(y, p), AUC_PR=average_precision_score(y, p),
                Brier=brier_score_loss(y, pc), LogLoss=log_loss(y, pc),
                n_unique_scores=int(len(np.unique(p))), score_min=float(p.min()), score_max=float(p.max()))

def make_run_id(m):
    a = 'NA' if m.get('alpha') is None else m['alpha']; e = 'NA' if m.get('eps') is None else m['eps']
    return f"{m['mechanism']}_{m['feat']}_{m['setting']}_a{a}_e{e}_s{m['seed']}".replace('+','plus').replace(' ','')

def finish_run(meta, val_probs, test_probs):
    """Save validation/test probabilities and metadata; return a summary row."""
    meta = dict(meta); meta['run_id'] = make_run_id(meta)
    np.save(f"{OUT_DIR}/probs_{meta['run_id']}_val.npy",  np.asarray(val_probs, dtype='float32'))
    np.save(f"{OUT_DIR}/probs_{meta['run_id']}_test.npy", np.asarray(test_probs, dtype='float32'))
    with open(f"{OUT_DIR}/meta_{meta['run_id']}.json", 'w') as f: json.dump(meta, f, default=str)
    met = compute_metrics(y_test, test_probs, tune_threshold(y_val, val_probs))
    print(f"  -> {meta['run_id']}: AUC-ROC={met['AUC_ROC']:.3f} AUC-PR={met['AUC_PR']:.3f} "
          f"MacroF1={met['Macro_F1']:.3f} Recall={met['Recall']:.2f} (TP={met['TP']}, FP={met['FP']})")
    return {**meta, **met}

def run_done(run_id):
    """True if this run has already been saved (lets an interrupted notebook resume)."""
    return os.path.exists(f"{OUT_DIR}/meta_{run_id}.json")

SUM_COLS = ['AUC_ROC','AUC_PR','Macro_F1','Recall','Specificity','Accuracy','MCC','Brier']
def summarize(rows, by):
    df = pd.DataFrame(rows)
    return df.groupby(by, dropna=False)[SUM_COLS].agg(['mean','std']).round(4)

from pytorch_tabnet.tab_model import TabNetClassifier
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

SEEDS = [42, 43, 44]
NUM_CLIENTS = 10; ALPHAS = [0.1, 0.5, 1.0]; EPSILONS = [1, 5, 10]
NUM_ROUNDS = 50; LOCAL_EPOCHS = 5; MU = 0.01; EPOCH_TRAINING = 5
LR = 1e-3; WEIGHT_DECAY = 1e-5; BATCH_SIZE = 32
LDP_CLIP_C = 0.5; DELTA = 1e-5
RUN_BASELINE = True; RUN_LDP = True

X_train, X_val, X_test, y_train, y_val, y_test, feature_names, raw_train = load_data()
GA_idx = np.array([feature_names.index(f) for f in GA_FEATURES])
Xtr, Xva, Xte = X_train[:, GA_idx], X_val[:, GA_idx], X_test[:, GA_idx]

def degbn(m):
    """Replace every BatchNorm1d (including TabNet's ghost batch norm) with GroupNorm(1, C)."""
    for name, ch in m.named_children():
        if isinstance(ch, nn.BatchNorm1d): setattr(m, name, nn.GroupNorm(1, ch.num_features))
        elif type(ch).__name__ == 'GBN':
            if hasattr(ch,'bn') and isinstance(ch.bn, nn.BatchNorm1d): ch.bn = nn.GroupNorm(1, ch.bn.num_features)
            ch.virtual_batch_size = 10**9; degbn(ch)
        else: degbn(ch)
    return m

_tmpl = TabNetClassifier(seed=SPLIT_SEED, verbose=0, device_name=DEVICE); _tmpl.fit(Xtr, y_train, max_epochs=EPOCH_TRAINING, batch_size=1024)
device = _tmpl.device; lam = _tmpl.lambda_sparse

def fresh_dp(seed):
    torch.manual_seed(seed); net = degbn(copy.deepcopy(_tmpl.network))
    for mm in net.modules():
        if hasattr(mm, 'reset_parameters'): mm.reset_parameters()
    return net.to(device)

def train_local(net, X, y, epochs, mu, gp):
    """Local AdamW training with the FedProx proximal term."""
    net.train(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY); crit = nn.CrossEntropyLoss()
    Xt = torch.tensor(X, device=device); yt = torch.tensor(y, device=device); n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, BATCH_SIZE):
            idx = perm[s:s+BATCH_SIZE]
            if idx.numel() < 2: continue
            opt.zero_grad(); out, M = net(Xt[idx]); loss = crit(out, yt[idx]) - lam*M
            if mu > 0: loss = loss + (mu/2)*sum(((w-w0)**2).sum() for w, w0 in zip(net.parameters(), gp))
            loss.backward(); opt.step()

def ldp_perturb(net, gp, C, sigma):
    """Clip the whole client update to norm C and add N(0, (sigma*C)^2) noise once per round.
    Returns the update norm before clipping. The accountant assumes sensitivity C (add/remove
    adjacency of one client); under replacement adjacency the sensitivity is 2C."""
    with torch.no_grad():
        total = torch.sqrt(sum(((p-w0)**2).sum() for p, w0 in zip(net.parameters(), gp))).item()
        scale = min(1.0, C/(total+1e-12))
        for p, w0 in zip(net.parameters(), gp):
            dw = (p-w0)*scale
            p.copy_(w0 + dw + torch.normal(0.0, sigma*C, size=dw.shape, device=device))
    return total

def aggregate(g, states, sizes):
    """Sample-weighted averaging of client states (weights = original client sizes)."""
    tot = float(sum(sizes)); ns = copy.deepcopy(g.state_dict())
    for k, ref in ns.items():
        if ref.dtype.is_floating_point:
            agg = torch.zeros_like(ref, dtype=torch.float32)
            for st, sz in zip(states, sizes): agg += st[k].float()*(sz/tot)
            ns[k] = agg.to(ref.dtype)
        else: ns[k] = states[0][k]
    g.load_state_dict(ns); return g

@torch.no_grad()
def probs_of(net, X):
    net.eval(); out, _ = net(torch.tensor(X, device=device)); return torch.softmax(out, 1)[:, 1].cpu().numpy()

def sigma_ldp(eps):
    return get_noise_multiplier(target_epsilon=eps, target_delta=DELTA, sample_rate=1.0, steps=NUM_ROUNDS, accountant='rdp')

# Noise-to-signal ratio: norm of the noise vector versus the clipped update norm C
D_PARAMS = sum(p.numel() for p in fresh_dp(SPLIT_SEED).parameters())
NOISE_TABLE = []
for e in EPSILONS:
    s = sigma_ldp(e); nn_norm = s*LDP_CLIP_C*np.sqrt(D_PARAMS)
    NOISE_TABLE.append(dict(eps=e, sigma=round(s,3), d_params=D_PARAMS, noise_norm=round(nn_norm,2),
                            max_signal_norm=LDP_CLIP_C, ratio=round(nn_norm/LDP_CLIP_C,1)))
print(pd.DataFrame(NOISE_TABLE)); pd.DataFrame(NOISE_TABLE).to_csv(f'{OUT_DIR}/ldp_noise_signal.csv', index=False)

def run_fl(mechanism, alpha, seed, eps=None):     # mechanism: 'NoDP' or 'LDP'
    set_seed(seed)
    parts = partition_dirichlet(Xtr, y_train, NUM_CLIENTS, alpha, seed=seed)
    clients = []; rlog = []
    for i, cl in enumerate(parts):
        if cl is None: continue
        Xr, yr, _ = safe_resample(cl[0], cl[1], GA_FEATURES, seed, rlog, i); clients.append((Xr, yr, len(cl[1])))
    sigma = sigma_ldp(eps) if mechanism == 'LDP' else None
    tag = f"{mechanism}{'' if eps is None else f' ε={eps}'} α={alpha} seed={seed}"
    print(f"[{tag}] START {datetime.now().strftime('%H:%M:%S')} | {len(clients)} clients")
    g = fresh_dp(seed); t0 = time.time(); norms = []
    for rnd in range(1, NUM_ROUNDS+1):
        states, sizes = [], []
        for Xc, yc, n0 in clients:
            net = copy.deepcopy(g).to(device); gp = [p.detach().clone() for p in net.parameters()]
            train_local(net, Xc, yc, LOCAL_EPOCHS, MU, gp)
            if mechanism == 'LDP': norms.append(ldp_perturb(net, gp, LDP_CLIP_C, sigma))
            states.append(net.state_dict()); sizes.append(n0)
        g = aggregate(g, states, sizes)
        if rnd == 1 or rnd % 5 == 0:
            vp = probs_of(g, Xva)
            print(f"  [{tag}] r{rnd:2d} | val AUC-ROC={roc_auc_score(y_val, vp):.4f} AUC-PR={average_precision_score(y_val, vp):.4f}")
    eps_act = None
    if mechanism == 'LDP':
        acc = RDPAccountant(); acc.history.append((sigma, 1.0, NUM_ROUNDS)); eps_act = acc.get_epsilon(delta=DELTA)
    meta = dict(notebook='ldp', mechanism='LDP' if mechanism == 'LDP' else 'NoDP_GN', feat='GA', setting='FL',
                alpha=alpha, eps=eps, seed=seed, time_s=time.time()-t0, sigma=sigma, eps_actual=eps_act,
                delta=DELTA if mechanism == 'LDP' else None, clip=LDP_CLIP_C if mechanism == 'LDP' else None,
                mean_update_norm=float(np.mean(norms)) if norms else None, n_clients=len(clients),
                privacy_unit='client (all local data)' if mechanism == 'LDP' else None,
                adjacency='add/remove one client (sensitivity C)' if mechanism == 'LDP' else None, smotenc=USE_SMOTENC,
                device=DEVICE)
    pd.DataFrame(rlog).to_csv(f"{OUT_DIR}/resample_ldp_{meta['mechanism']}_a{alpha}_s{seed}.csv", index=False)
    return finish_run(meta, probs_of(g, Xva), probs_of(g, Xte))

RUN_LIST = []                    # (mechanism, alpha, seed, eps), ordered by seed
for s in SEEDS:
    for a in ALPHAS:
        if RUN_BASELINE: RUN_LIST.append(('NoDP', a, s, None))
        if RUN_LDP: RUN_LIST += [('LDP', a, s, e) for e in EPSILONS]
print(len(RUN_LIST), "runs")

# ========== Run queue shared by all workers ==========
# A run (or task) is skipped if its results are already saved, or if another live worker has claimed it
# (outputs/claims/<id>.lock). A claim left by a worker that has died is taken over.
CLAIM_DIR = os.path.join(OUT_DIR, 'claims'); os.makedirs(CLAIM_DIR, exist_ok=True)
WORKER_TAG = os.path.basename(__file__).encode()

def _alive_worker(pid):
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f: return WORKER_TAG in f.read()
    except Exception: return False

def claim(key):
    path = os.path.join(CLAIM_DIR, key + '.lock')
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return True
        except FileExistsError:
            try: pid = int(open(path).read().strip() or 0)
            except Exception: pid = 0
            if _alive_worker(pid): return False
            try: os.remove(path)
            except FileNotFoundError: pass
    return False

def release(key):
    try: os.remove(os.path.join(CLAIM_DIR, key + '.lock'))
    except FileNotFoundError: pass

def log(msg): print(f"[worker {ARGS.worker_id}] {msg} {datetime.now():%Y-%m-%d %H:%M:%S}", flush=True)

for mech, a, s, e in RUN_LIST:
    rid = make_run_id(dict(mechanism='LDP' if mech == 'LDP' else 'NoDP_GN', feat='GA', setting='FL', alpha=a, eps=e, seed=s))
    if run_done(rid) or not claim(rid): continue
    try:
        log(f"START {rid}"); run_fl(mech, a, s, e); log(f"DONE {rid}")
    finally: release(rid)
log("no runs left")
