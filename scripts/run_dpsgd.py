#!/usr/bin/env python
"""DP-SGD, SGD_REF, and CLIP_ONLY (54 runs).

Generated from notebooks/03_dpsgd.ipynb: the code below is the notebook code, followed by a run queue
that lets several workers share the same grid. Keep this file in sync with the notebook.

Usage (from the repository root):
    python -u scripts/run_dpsgd.py --worker-id 0 --device cpu --threads 1
or start several workers with scripts/run_parallel.sh.
"""
import os, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--worker-id', type=int, default=0)
ap.add_argument('--device', default='cpu', help="'cpu', 'cuda', or 'cuda:N'")
ap.add_argument('--threads', type=int, default=1, help='CPU threads per worker')
ap.add_argument('--out', default=None, help='output folder (default: <repo>/outputs)')
ap.add_argument('--quick', action='store_true', help='run only the single SGD_REF check run')
ap.add_argument('--bench', action='store_true', help='time per-sample gradients and exit')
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
from torch.func import functional_call, vmap, grad

SEEDS    = [42, 43, 44]
ALPHAS   = [0.1, 0.5, 1.0]
EPSILONS = [1, 5, 9, 10]         # ε = 9 matches the comparison with Tertulino (2025)
QUICK_TEST = ARGS.quick               # True: a single SGD_REF run to check the setup
if QUICK_TEST:
    RUN_LIST = [(1.0, None, 42, 'SGD_REF')]
else:                            # (alpha, eps, seed, mode), ordered by seed: 3 x 3 x (2 + 4) = 54 runs
    RUN_LIST = []
    for s in SEEDS:
        for a in ALPHAS:
            RUN_LIST += [(a, None, s, 'SGD_REF'), (a, None, s, 'CLIP_ONLY')] + [(a, e, s, 'DP') for e in EPSILONS]
print(len(RUN_LIST), "runs")

POISSON  = True     # Poisson sampling, as assumed by the RDP accountant
USE_VMAP = True     # checked below; falls back to a per-sample loop if vmap does not match it
NUM_CLIENTS = 10; NUM_ROUNDS = 50; LOCAL_EPOCHS = 5; MU = 0.01
LR = 1e-3; BATCH_SIZE = 32; EPOCH_TRAINING = 5
CLIP_C = 1.0; DELTA = 1e-5

X_train, X_val, X_test, y_train, y_val, y_test, feature_names, raw_train = load_data()
GA_idx = np.array([feature_names.index(f) for f in GA_FEATURES])
Xtr, Xva, Xte = X_train[:, GA_idx], X_val[:, GA_idx], X_test[:, GA_idx]
if not POISSON: print("[WARNING] POISSON=False: the RDP subsampling amplification does not formally apply.")

def degbn(m):
    """Replace every BatchNorm1d (including TabNet's ghost batch norm) with GroupNorm(1, C)."""
    for name, ch in m.named_children():
        if isinstance(ch, nn.BatchNorm1d): setattr(m, name, nn.GroupNorm(1, ch.num_features))
        elif type(ch).__name__ == 'GBN':
            if hasattr(ch,'bn') and isinstance(ch.bn, nn.BatchNorm1d): ch.bn = nn.GroupNorm(1, ch.bn.num_features)
            ch.virtual_batch_size = 10**9; degbn(ch)
        else: degbn(ch)
    return m

class TorchSparsemax(nn.Module):
    """Pure-PyTorch sparsemax (same output as pytorch-tabnet's), compatible with torch.func.vmap."""
    def __init__(self, dim=-1): super().__init__(); self.dim = dim
    def forward(self, z):
        d = self.dim; n = z.shape[d]
        zs, _ = torch.sort(z, dim=d, descending=True)
        shape = [1]*z.dim(); shape[d] = n
        k = torch.arange(1, n+1, device=z.device, dtype=z.dtype).view(shape)
        cs = zs.cumsum(d)
        kz = ((1 + k*zs) > cs).sum(dim=d, keepdim=True)
        tau = (cs.gather(d, kz-1) - 1) / kz.to(z.dtype)
        return torch.clamp(z - tau, min=0)

def patch_sparsemax(m):
    for name, ch in m.named_children():
        if type(ch).__name__ == 'Sparsemax': setattr(m, name, TorchSparsemax(getattr(ch, 'dim', -1)))
        else: patch_sparsemax(ch)
    return m

_tmpl = TabNetClassifier(seed=SPLIT_SEED, verbose=0, device_name=DEVICE); _tmpl.fit(Xtr, y_train, max_epochs=EPOCH_TRAINING, batch_size=1024)
device = _tmpl.device; lam = _tmpl.lambda_sparse; CRIT = nn.CrossEntropyLoss()

def fresh_dp(seed):
    torch.manual_seed(seed); net = patch_sparsemax(degbn(copy.deepcopy(_tmpl.network)))
    for mm in net.modules():
        if hasattr(mm, 'reset_parameters'): mm.reset_parameters()
    return net.to(device)

def per_sample_grads_vmap(net, Xb, yb):
    params = {k: v.detach() for k, v in net.named_parameters()}
    buffers = {k: v.detach() for k, v in net.named_buffers()}
    def loss_one(p, x, t):
        out, M = functional_call(net, (p, buffers), (x.unsqueeze(0),))
        return CRIT(out, t.unsqueeze(0)) - lam*M
    G = vmap(grad(loss_one), in_dims=(None, 0, 0))(params, Xb, yb)
    return [G[k] for k, _ in net.named_parameters()]

def per_sample_grads_loop(net, Xb, yb):
    """Reference implementation: one backward pass per sample."""
    out = [torch.zeros((len(Xb),)+tuple(p.shape), device=device) for p in net.parameters()]
    for j in range(len(Xb)):
        net.zero_grad(); o, M = net(Xb[j:j+1]); (CRIT(o, yb[j:j+1]) - lam*M).backward()
        for t, p in zip(out, net.parameters()):
            if p.grad is not None: t[j] = p.grad.detach()
    net.zero_grad(); return out

def dpsgd_local(net, X, y, epochs, mu, gp, C, sigma):
    """Local DP-SGD: Poisson batches, per-sample clipping to C, Gaussian noise (sigma*C), FedProx term.
    With C = inf and sigma = 0 this is SGD_REF; with sigma = 0 it is CLIP_ONLY."""
    net.train()
    Xt = torch.tensor(X, device=device); yt = torch.tensor(y, device=device); n = len(Xt)
    q = min(1.0, BATCH_SIZE/n); spe = max(1, math.ceil(n/BATCH_SIZE))
    psg = per_sample_grads_vmap if USE_VMAP else per_sample_grads_loop
    for _ in range(epochs):
        if POISSON:
            batches = [torch.nonzero(torch.rand(n, device=device) < q).squeeze(1) for _ in range(spe)]
        else:
            perm = torch.randperm(n, device=device); batches = [perm[s:s+BATCH_SIZE] for s in range(0, n, BATCH_SIZE)]
        for idx in batches:
            B = idx.numel()
            if (not POISSON) and B < 2: continue
            if B > 0:
                G = psg(net, Xt[idx], yt[idx])
                norms = torch.sqrt(sum(g.reshape(B, -1).pow(2).sum(1) for g in G)) + 1e-12
                sc = (C / norms).clamp(max=1.0)                      # per-sample clipping
                summed = [(g * sc.view(-1, *[1]*(g.dim()-1))).sum(0) for g in G]
            else:
                summed = [torch.zeros_like(p) for p in net.parameters()]
            denom = q*n if POISSON else B                            # expected batch size under Poisson sampling
            with torch.no_grad():
                for p, s, w0 in zip(net.parameters(), summed, gp):
                    noise = torch.normal(0.0, sigma*C, size=p.shape, device=device) if sigma > 0 else 0.0
                    p -= LR * ((s + noise)/denom + mu*(p - w0))     # SGD step with the FedProx proximal term

def calibrate_sigma(eps, n):
    """Noise multiplier for target ε on a client with n resampled records; returns (σ, q, steps, achieved ε)."""
    q = min(1.0, BATCH_SIZE/n); steps = NUM_ROUNDS*LOCAL_EPOCHS*max(1, math.ceil(n/BATCH_SIZE))
    s = get_noise_multiplier(target_epsilon=eps, target_delta=DELTA, sample_rate=q, steps=steps, accountant='rdp')
    acc = RDPAccountant(); acc.history.append((s, q, steps))
    return s, q, steps, acc.get_epsilon(delta=DELTA)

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

_net = fresh_dp(SPLIT_SEED); _net.train()
_Xb = torch.tensor(Xtr[:16], device=device); _yb = torch.tensor(y_train[:16], device=device)
try:
    t0 = time.time(); Gv = per_sample_grads_vmap(_net, _Xb, _yb); tv = time.time() - t0
    t0 = time.time(); Gl = per_sample_grads_loop(_net, _Xb, _yb); tl = time.time() - t0
    maxdiff = max((a - b).abs().max().item() for a, b in zip(Gv, Gl))
    print(f"max difference vmap vs loop = {maxdiff:.2e} | time vmap {tv:.3f}s vs loop {tl:.3f}s")
    if maxdiff > 1e-4:
        USE_VMAP = False; print("[INFO] difference too large -> using the per-sample loop")
except Exception as e:
    USE_VMAP = False; print(f"[INFO] vmap failed ({e}) -> using the per-sample loop")
print("USE_VMAP =", USE_VMAP)

def run_dpsgd(alpha, eps, seed, mode):
    set_seed(seed)
    parts = partition_dirichlet(Xtr, y_train, NUM_CLIENTS, alpha, seed=seed)
    clients = []; rlog = []
    for i, cl in enumerate(parts):
        if cl is None: continue
        Xr, yr, _ = safe_resample(cl[0], cl[1], GA_FEATURES, seed, rlog, i); clients.append((Xr, yr, len(cl[1]), i))
    priv = []
    if mode == 'DP':
        C = CLIP_C; sigmas = []
        for Xr, yr, n0, i in clients:
            s, q, steps, ea = calibrate_sigma(eps, len(yr)); sigmas.append(s)
            priv.append(dict(client=i, n_orig=n0, n_balanced=len(yr), sigma=s, sample_rate=q, steps=steps,
                             delta=DELTA, eps_target=eps, eps_actual=ea))
        print(pd.DataFrame(priv).round(4).to_string(index=False))
    else:
        C = CLIP_C if mode == 'CLIP_ONLY' else float('inf'); sigmas = [0.0]*len(clients); eps = None
    mech = {'DP':'DP-SGD', 'SGD_REF':'SGD_REF', 'CLIP_ONLY':'CLIP_ONLY'}[mode]
    tag = f"{mech} α={alpha} ε={eps} seed={seed}"
    print(f"[{tag}] START {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {len(clients)} clients | vmap={USE_VMAP} poisson={POISSON}")
    g = fresh_dp(seed); t0 = time.time()
    for rnd in range(1, NUM_ROUNDS+1):
        states, sizes = [], []
        for (Xc, yc, n0, i), sig in zip(clients, sigmas):
            net = copy.deepcopy(g); gp = [p.detach().clone() for p in net.parameters()]
            dpsgd_local(net, Xc, yc, LOCAL_EPOCHS, MU, gp, C, sig)
            states.append(net.state_dict()); sizes.append(n0)
        g = aggregate(g, states, sizes)
        if rnd == 1 or rnd % 5 == 0:
            vp = probs_of(g, Xva)
            print(f"  [{tag}] r{rnd:2d}/{NUM_ROUNDS} | val AUC-ROC={roc_auc_score(y_val, vp):.4f} "
                  f"AUC-PR={average_precision_score(y_val, vp):.4f} | {(time.time()-t0)/60:.1f} min")
    meta = dict(notebook='dpsgd', mechanism=mech, feat='GA', setting='FL', alpha=alpha, eps=eps, seed=seed,
                time_s=time.time()-t0, clip=None if math.isinf(C) else C, delta=DELTA if mode == 'DP' else None,
                poisson=POISSON, use_vmap=USE_VMAP, device=DEVICE, optimizer='SGD+prox', lr=LR, n_clients=len(clients),
                sigma_min=min(sigmas), sigma_max=max(sigmas),
                eps_actual_min=min(p['eps_actual'] for p in priv) if priv else None,
                eps_actual_max=max(p['eps_actual'] for p in priv) if priv else None,
                privacy_unit='record (resampled local data)' if mode == 'DP' else None,
                adjacency='add/remove one record (Opacus RDP)' if mode == 'DP' else None, smotenc=USE_SMOTENC)
    row = finish_run(meta, probs_of(g, Xva), probs_of(g, Xte))
    if priv: pd.DataFrame(priv).to_csv(f"{OUT_DIR}/privacy_{row['run_id']}.csv", index=False)
    pd.DataFrame(rlog).to_csv(f"{OUT_DIR}/resample_{row['run_id']}.csv", index=False)
    return row

def dpsgd_run_id(a, e, s, mode):
    mech = {'DP':'DP-SGD', 'SGD_REF':'SGD_REF', 'CLIP_ONLY':'CLIP_ONLY'}[mode]
    return make_run_id(dict(mechanism=mech, feat='GA', setting='FL', alpha=a, eps=e if mode == 'DP' else None, seed=s))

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

if ARGS.bench:
    _f = per_sample_grads_vmap if USE_VMAP else per_sample_grads_loop
    _X64 = torch.tensor(Xtr[:64], device=device); _y64 = torch.tensor(y_train[:64], device=device)
    _f(_net, _X64[:8], _y64[:8])
    if device.type == 'cuda': torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3): _f(_net, _X64, _y64)
    if device.type == 'cuda': torch.cuda.synchronize()
    print(f"[BENCH] device={ARGS.device} threads={ARGS.threads} vmap={USE_VMAP}: {(time.time()-t0)/(3*64)*1000:.2f} ms per sample", flush=True)
    sys.exit(0)

for (a, e, s, mode) in RUN_LIST:
    rid = dpsgd_run_id(a, e, s, mode)
    if run_done(rid) or not claim(rid): continue
    try:
        log(f"START {rid}"); run_dpsgd(a, e, s, mode); log(f"DONE {rid}")
    finally: release(rid)
log("no runs left")
