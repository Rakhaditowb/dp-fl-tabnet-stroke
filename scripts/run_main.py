#!/usr/bin/env python
"""Centralized and federated TabNet without DP (27 runs in 9 tasks).

Generated from notebooks/01_centralized_and_fl.ipynb: the code below is the notebook code, followed by a run queue
that lets several workers share the same grid. Keep this file in sync with the notebook.

Usage (from the repository root):
    python -u scripts/run_main.py --worker-id 0 --device cpu --threads 1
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

SEEDS = [42, 43, 44]          # fixed before the experiments; SPLIT_SEED is separate and fixed
RUN_GA = False                # False: use the published GA subset. True: rerun the GA search (needs mealpy)
RUN_FL = True
RUN_GLUCOSE_ADDBACK = True    # centralized model with GA features + avg_glucose_level
NUM_CLIENTS = 10; ALPHAS = [0.1, 0.5, 1.0]; NUM_ROUNDS = 50; LOCAL_EPOCHS = 5; MU = 0.01
LR = 1e-3; WEIGHT_DECAY = 1e-5; BATCH_SIZE = 32

X_train, X_val, X_test, y_train, y_val, y_test, feature_names, raw_train = load_data()
N_FEAT = X_train.shape[1]
print(f"train={len(y_train)} val={len(y_val)} test={len(y_test)} | stroke cases in test={int(y_test.sum())}")

if RUN_GA:
    from mealpy import GA, BinaryVar
    _fit_cache, _f1_cache = {}, {}
    def fs_fitness(solution):
        mask = np.array(solution) > 0.5
        if mask.sum() == 0: return 1.0
        key = tuple(mask.astype(int))
        if key in _fit_cache: return _fit_cache[key]
        torch.manual_seed(SPLIT_SEED)
        names_sub = [feature_names[i] for i in np.where(mask)[0]]
        Xb, yb, _ = safe_resample(X_train[:, mask], y_train, names_sub, SPLIT_SEED)
        m = TabNetClassifier(seed=SPLIT_SEED, device_name=DEVICE, optimizer_fn=torch.optim.AdamW,
                             optimizer_params=dict(lr=1e-3, weight_decay=1e-5), verbose=0)
        m.fit(Xb, yb, eval_set=[(X_val[:, mask], y_val)], eval_name=['val'], eval_metric=['auc'],
              max_epochs=150, patience=15, batch_size=1024)
        vp = m.predict_proba(X_val[:, mask])[:, 1]; thr = tune_threshold(y_val, vp)
        f1m = f1_score(y_val, (vp >= thr).astype(int), average='macro', zero_division=0)
        _fit_cache[key] = 1 - f1m; _f1_cache[key] = f1m
        return 1 - f1m
    problem = {"obj_func": fs_fitness, "bounds": BinaryVar(n_vars=N_FEAT, name="feat"), "minmax": "min", "log_to": None}
    t0 = time.time()
    best = GA.BaseGA(epoch=10, pop_size=16, pc=0.9, pm=0.1).solve(problem, seed=SPLIT_SEED)
    SELECTED = [feature_names[i] for i in np.where(np.array(best.solution) > 0.5)[0]] or feature_names
    print(f"GA finished in {time.time()-t0:.0f}s | {len(_fit_cache)} subsets | validation Macro-F1 = {1-best.target.fitness:.4f}")
else:
    SELECTED = GA_FEATURES
print("GA features:", SELECTED)

def make_fresh(template_clf, device):
    """Return a function that builds a freshly initialized copy of the template network."""
    def fresh(seed):
        torch.manual_seed(seed)
        net = copy.deepcopy(template_clf.network)
        for m in net.modules():
            if hasattr(m, 'reset_parameters'): m.reset_parameters()
        return net.to(device)
    return fresh

def train_local(net, X, y, epochs, mu, gp, device, lam):
    """Local AdamW training with the FedProx proximal term (mu) around the global weights gp."""
    net.train(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY); crit = nn.CrossEntropyLoss()
    Xt = torch.tensor(X, dtype=torch.float32, device=device); yt = torch.tensor(y, dtype=torch.long, device=device); n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, BATCH_SIZE):
            idx = perm[s:s+BATCH_SIZE]
            if idx.numel() < 2: continue
            opt.zero_grad(); out, M = net(Xt[idx]); loss = crit(out, yt[idx]) - lam*M
            if mu > 0: loss = loss + (mu/2.0)*sum(((w-w0)**2).sum() for w, w0 in zip(net.parameters(), gp))
            loss.backward(); opt.step()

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
def probs_of(net, X, device):
    net.eval(); out, _ = net(torch.tensor(X, dtype=torch.float32, device=device))
    return torch.softmax(out, 1)[:, 1].cpu().numpy()

def count_flops_params(template_net, n_features):
    from thop import profile
    net = copy.deepcopy(template_net).eval(); dev = next(net.parameters()).device
    macs, _ = profile(net, inputs=(torch.randn(1, n_features, device=dev),), verbose=False)
    return int(2*macs), int(sum(p.numel() for p in template_net.parameters()))

def run_experiment(feat_list, feat_tag, seed, run_fl=True):
    names_sub = [f for f in feature_names if f in set(feat_list)]
    fidx = np.array([feature_names.index(f) for f in names_sub])
    Xtr, Xva, Xte = X_train[:, fidx], X_val[:, fidx], X_test[:, fidx]
    print(f"\n##### {feat_tag} | seed {seed} | {len(fidx)} features #####")
    set_seed(seed); rlog = []
    Xb, yb, _ = safe_resample(Xtr, y_train, names_sub, seed, rlog, 'central')
    clf = TabNetClassifier(seed=seed, device_name=DEVICE, optimizer_fn=torch.optim.AdamW,
                           optimizer_params=dict(lr=LR, weight_decay=WEIGHT_DECAY), verbose=0)
    t0 = time.time()
    clf.fit(Xb, yb, eval_set=[(Xva, y_val)], eval_name=['val'], eval_metric=['auc'],
            max_epochs=150, patience=15, batch_size=1024)
    t_cen = time.time() - t0
    device, lam = clf.device, clf.lambda_sparse; fresh = make_fresh(clf, device)
    flops, params = count_flops_params(clf.network, len(fidx))
    base = dict(notebook='main', mechanism='None', feat=feat_tag, seed=seed, flops=flops, params=params,
                n_features=len(fidx), features=names_sub, smotenc=USE_SMOTENC, device=DEVICE)
    rows = [finish_run({**base, 'setting':'Centralized', 'alpha':None, 'eps':None, 'time_s':t_cen},
                       clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1])]
    if not run_fl: return rows
    for a in ALPHAS:
        set_seed(seed)
        parts = partition_dirichlet(Xtr, y_train, NUM_CLIENTS, a, seed=seed)
        if feat_tag == 'Full':   # the partition depends only on the labels and the seed, so it is saved once
            ptab, psum = partition_table(parts, a, seed)
            ptab.to_csv(f'{OUT_DIR}/partition_a{a}_s{seed}.csv', index=False)
            pd.DataFrame([psum]).to_csv(f'{OUT_DIR}/partition_summary_a{a}_s{seed}.csv', index=False)
            print("  partition:", psum)
        rlog = []; client_sets = []
        for i, cl in enumerate(parts):
            if cl is None: continue
            Xr, yr, _ = safe_resample(cl[0], cl[1], names_sub, seed, rlog, i); client_sets.append((Xr, yr, len(cl[1])))
        pd.DataFrame(rlog).to_csv(f"{OUT_DIR}/resample_{feat_tag.replace('+','plus')}_a{a}_s{seed}.csv", index=False)
        t0 = time.time(); g = fresh(seed)
        for rnd in range(1, NUM_ROUNDS+1):
            states, sizes = [], []
            for Xr, yr, n0 in client_sets:
                net = copy.deepcopy(g).to(device); gp = [p.detach().clone() for p in net.parameters()]
                train_local(net, Xr, yr, LOCAL_EPOCHS, MU, gp, device, lam)
                states.append(net.state_dict()); sizes.append(n0)
            g = aggregate(g, states, sizes)
            if rnd == 1 or rnd % 10 == 0:
                print(f"  FL α={a} r{rnd:2d} | val AUC-PR={average_precision_score(y_val, probs_of(g, Xva, device)):.4f}")
        rows.append(finish_run({**base, 'setting':'FL', 'alpha':a, 'eps':None, 'time_s':time.time()-t0,
                                'n_clients':len(client_sets)}, probs_of(g, Xva, device), probs_of(g, Xte, device)))
    return rows

def experiment_run_ids(feat_tag, seed, run_fl):
    ids = [make_run_id(dict(mechanism='None', feat=feat_tag, setting='Centralized', alpha=None, eps=None, seed=seed))]
    if run_fl: ids += [make_run_id(dict(mechanism='None', feat=feat_tag, setting='FL', alpha=a, eps=None, seed=seed)) for a in ALPHAS]
    return ids

TASKS = []                       # one task = one (feature set, seed)
for s in SEEDS:
    TASKS.append((feature_names, 'Full', s, RUN_FL))
    TASKS.append((SELECTED, 'GA', s, RUN_FL))
    if RUN_GLUCOSE_ADDBACK and 'avg_glucose_level' not in SELECTED:
        TASKS.append((SELECTED + ['avg_glucose_level'], 'GA+glucose', s, False))
print(len(TASKS), "tasks")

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

for feats, tag, s, fl in TASKS:
    if all(run_done(r) for r in experiment_run_ids(tag, s, fl)): continue
    key = f"main_{tag.replace('+','plus')}_s{s}"
    if not claim(key): continue
    try:
        log(f"START {key}"); run_experiment(feats, tag, s, run_fl=fl); log(f"DONE {key}")
    finally: release(key)
log("no tasks left")
