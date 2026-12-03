# Differentially private federated learning with TabNet and GA feature selection for stroke classification

Code for the manuscript *"Differentially Private Federated Learning with TabNet and Genetic Algorithm Feature Selection for Stroke Prediction on Heterogeneous Data"* (Indonesian Journal of Health Research and Development, manuscript IJHRD_1089).

The experiments simulate federated learning on one public dataset split across 10 clients with Dirichlet label skew (α = 0.1, 0.5, 1.0). They compare:

- centralized and federated TabNet with all 10 features and with 6 features selected by a genetic algorithm (GA);
- a non-private federated reference and two optimizer-matched baselines (SGD without clipping or noise, and SGD with clipping only);
- DP-SGD (record-level guarantee; ε = 1, 5, 9, 10; δ = 10⁻⁵; Poisson sampling);
- local differential privacy on client updates (client-level guarantee; ε = 1, 5, 10).

Every configuration is run with three seeds (42, 43, 44): 39 configurations, 117 runs.

## Repository structure

```
notebooks/
  01_centralized_and_fl.ipynb   centralized and federated TabNet without DP (27 runs)
  02_ldp.ipynb                  non-private GroupNorm reference and LDP (36 runs)
  03_dpsgd.ipynb                DP-SGD, SGD_REF, and CLIP_ONLY (54 runs)
  04_analysis.ipynb             metrics, paired DeLong tests, ANOVA, calibration, run times
scripts/
  run_main.py, run_ldp.py, run_dpsgd.py   the code of notebooks 01–03 as scripts that can run in parallel
  run_parallel.sh                         starts several workers on one stage
  status.sh                               shows progress
data/                                     place the dataset here (see data/README.md)
outputs/                                  results are written here (not tracked)
```

## Setup

Python 3.11 is recommended. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch                # or the build for your CUDA version, see pytorch.org
uv pip install -r requirements.txt
python -m ipykernel install --user --name strokefl --display-name "Python (strokefl)"
```

A plain `python -m venv .venv` followed by `pip install` works as well.

Download the dataset as described in [`data/README.md`](data/README.md).

## Running the experiments

**With the notebooks.** Open the notebooks from the `notebooks/` folder and run them in order 01, 02, 03, then 04. Notebooks 01–03 skip runs whose results already exist in `outputs/`, so they can be resumed after an interruption.

**With the scripts (recommended for the full grid).** Each run uses one CPU thread, so several runs can be executed at the same time. From the repository root:

```bash
bash scripts/run_parallel.sh main 9       # 9 tasks in total
bash scripts/run_parallel.sh ldp 12
bash scripts/run_parallel.sh dpsgd 12     # the slowest stage
bash scripts/status.sh                    # progress
```

Choose the number of workers so that it does not exceed the number of CPU cores. Workers run in the background, write logs to `logs/`, and share a queue, so no run is executed twice; calling `run_parallel.sh` again adds workers or resumes after an interruption. Run `04_analysis.ipynb` when all 117 runs are saved.

Approximate run times per run on one CPU thread: 4 min (federated, no DP), 7 min (reference and LDP), and 90–100 min (DP-SGD, SGD_REF, CLIP_ONLY).

## Reproducibility notes

- **Device.** The reported results were produced on CPU with one thread per run (`STROKE_DEVICE=cpu`, `STROKE_THREADS=1`, the defaults). PyTorch draws different random numbers on CPU and GPU, so runs on a GPU give different individual results, although our checks gave similar averages.
- **Fixed split.** The train/validation/test split (70/10/20) is fixed with seed 42 for all runs, so every model is evaluated on the same 1,022 test records (50 stroke cases) and models can be compared with paired tests. The seed of each run sets the Dirichlet partition, initialization, resampling, and batch order.
- **Per-sample gradients.** Notebook 03 checks whether `torch.func.vmap` gives the same per-sample gradients as a per-sample loop. In our environment it did not, so all reported DP-SGD runs used the exact but slower loop. The check runs automatically.
- **GA subset.** The six GA features were selected once, with plain SMOTE in the fitness function, before SMOTE-NC was adopted. All runs use this fixed subset; set `RUN_GA = True` in notebook 01 to repeat the search (requires `mealpy`).
- **Privacy accounting.** DP-SGD: Opacus RDP accountant per client, record-level add/remove adjacency on the resampled local data; ε is checked for every client. LDP: client-level add/remove adjacency with sensitivity C; under replacement of a client's data the sensitivity is 2C. Preprocessing, GA selection, and threshold selection use pooled data and are outside both guarantees.
- **Package versions.** `requirements.txt` lists the packages without versions. For exact versions, see `requirements-lock.txt` if provided, or create one with `pip freeze`.

## Outputs

Each run writes `meta_<run_id>.json` (configuration and run time) and `probs_<run_id>_{val,test}.npy` (predicted probabilities), plus partition, resampling, and privacy logs. `04_analysis.ipynb` writes the summary tables (`A_*.csv`) used in the manuscript.

## Citation

[Citation of the published article]

## License

[License]
