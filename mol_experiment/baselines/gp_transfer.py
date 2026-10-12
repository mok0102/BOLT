"""Offline GP-transfer baselines for mol, ported from peptide_experiment/mtbo.py and
gp_expert_transfer.py (read-only references, never imported):

- MTBO: one shared GPModelDKL surrogate (paper's DKT/FSBO-style baseline) trained on
  the top-N feasible molecules pooled across training tasks [0, milestone); reused at
  held-out time as the initial surrogate (LOLBOState pretrained_surrogate_path).
- POGPE: one independent GP expert per each of the first n_experts training tasks,
  equally weighted, combined by product-of-experts at inference (PoEGPModel).
- SGPE: POGPE's experts plus one extra expert fit at eval time on the held-out
  task's own init pool, weighted equal to the sum of the others.

All members live in the SAME frozen latent space: the official LOL-BO SELFIES VAE,
which mol's BO never fine-tunes (mol_run_bo has no end-to-end VAE update), so a
pretrained surrogate's latent coordinates mean the same thing at held-out time.
Encoding goes through MoleculeObjective's own VAE/dataobj exactly like
MoleculeObjective.vae_forward (input here is SELFIES, since the pooled data comes
from make_train_data_csv.collect_top_sequences, which returns SELFIES).

Scientific caveat (worth recording once): mol's tasks are different protein targets,
so the same molecule has different scores across tasks. MTBO/POGPE pool or ensemble
GPs over (z, score) with no target conditioning -- a weaker shared prior than in
peptide. The port is faithful to the baselines' definition; read results with that
in mind.

Device handling: GP fitting is parameterized by device (cuda if available, else cpu)
instead of the hardcoded .cuda() in mol_lolbo.utils.utils.update_surr_model, whose
loop `_fit_gp` reproduces, so the code is testable on CPU. Saved state dicts are
CPU tensors (load_state_dict copies them onto whatever device the model is on).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gpytorch
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..config import BOLT_ROOT, MolExperimentConfig

_FT_MOL = str(BOLT_ROOT / "fine-tuning" / "mol")
if _FT_MOL not in sys.path:
    sys.path.insert(0, _FT_MOL)

from make_train_data_csv import collect_top_sequences  # noqa: E402
from mol_lolbo.utils.bo_utils.ppgpr import GPModelDKL  # noqa: E402
from mol_tasks import get_task  # noqa: E402

VAE_ENCODE_CHUNK_SIZE = 1024
GP_TRAIN_BATCH_SIZE = 128  # same as mol_lolbo.utils.utils.update_surr_model


# -- paths -------------------------------------------------------------------

def mtbo_checkpoint_dir(cfg: MolExperimentConfig, milestone: int) -> Path:
    return cfg.checkpoints_dir / f"MTBO-{milestone}"


def gp_expert_pool_dir(cfg: MolExperimentConfig, n_experts: int) -> Path:
    return cfg.checkpoints_dir / f"GPExperts-{n_experts}"


def gp_expert_checkpoint(cfg: MolExperimentConfig, n_experts: int, expert_idx: int) -> Path:
    return gp_expert_pool_dir(cfg, n_experts) / f"expert_{expert_idx:04d}" / "surrogate_state_dict.pt"


def gp_expert_manifest(cfg: MolExperimentConfig, n_experts: int) -> Path:
    return gp_expert_pool_dir(cfg, n_experts) / "poe_manifest.json"


# -- encoding / fitting --------------------------------------------------------

def load_frozen_encoder():
    """MoleculeObjective used only for its frozen SELFIES VAE (oracle/seed unused)."""
    from mol_objective import MoleculeObjective

    return MoleculeObjective(oracle=None, seed_smiles="", task_id="baseline-encoder")


def encode_selfies(objective, selfies_list: list[str], chunk_size: int = VAE_ENCODE_CHUNK_SIZE) -> torch.Tensor:
    """Latent z for each SELFIES, same encoding path as MoleculeObjective.vae_forward
    (tokenize -> dataobj.encode -> collate -> vae), chunked: vae_forward has no
    internal batching and peptide hit a CUDA launch limit on large single calls."""
    from mol_lolbo.utils.mol_utils.selfies_vae.data import collate_fn

    zs = []
    on_cuda = next(objective.vae.parameters()).is_cuda
    with torch.no_grad():
        for start in range(0, len(selfies_list), chunk_size):
            encoded = []
            for selfies_str in selfies_list[start : start + chunk_size]:
                tokenized = objective.dataobj.tokenize_selfies([selfies_str])[0]
                encoded.append(objective.dataobj.encode(tokenized).unsqueeze(0))
            X = collate_fn(encoded)
            if on_cuda:
                X = X.cuda()
            out = objective.vae(X)
            zs.append(out["z"].reshape(-1, objective.dim).detach().cpu())
    return torch.cat(zs, dim=0)


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _fit_gp(train_z: torch.Tensor, train_y: torch.Tensor, num_inducing: int, lr: float, epochs: int):
    """One GPModelDKL fit, same recipe as MTBO/POGPE in peptide (and the same
    loop as mol_lolbo.utils.utils.update_surr_model), on _device()."""
    device = _device()
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    model = GPModelDKL(train_z[:num_inducing].to(device), likelihood=likelihood).to(device)
    mll = gpytorch.mlls.PredictiveLogLikelihood(model.likelihood, model, num_data=train_z.size(-2))
    model = model.train()
    optimizer = torch.optim.Adam([{"params": model.parameters(), "lr": lr}], lr=lr)
    loader = DataLoader(
        TensorDataset(train_z.to(device), train_y.to(device)),
        batch_size=min(len(train_y), GP_TRAIN_BATCH_SIZE),
        shuffle=True,
    )
    for _ in range(epochs):
        for inputs, scores in loader:
            optimizer.zero_grad()
            loss = -mll(model(inputs), scores)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    return model.eval()


def _save(model, meta: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "surrogate_state_dict.pt"
    (out_dir / "surrogate_meta.json").write_text(json.dumps(meta, indent=2))
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_path)
    return ckpt_path


def _pool_top_selfies(cfg: MolExperimentConfig, task_indices, top_n: int) -> tuple[list[float], list[str]]:
    scores: list[float] = []
    selfies: list[str] = []
    for task_idx in task_indices:
        traj_csv = cfg.trajectories_csv_dir / f"task_{task_idx:04d}.csv"
        top, _skipped, _infeasible, _vocab_rejects = collect_top_sequences(
            traj_csv, top_n, get_task(task_idx).seed_smiles, cfg.tau_mol
        )
        for score, selfies_str in top:
            scores.append(score)
            selfies.append(selfies_str)
    return scores, selfies


# -- MTBO -----------------------------------------------------------------------

def train_mtbo_surrogate(cfg: MolExperimentConfig, milestone: int) -> Path:
    """Pools cfg.mtbo_top_n_per_task feasible top molecules from each of tasks
    [0, milestone)'s trajectories, encodes them with the frozen VAE, fits one
    GPModelDKL. Saves state dict + sidecar with the exact inducing-point count
    (baked into the state dict's shapes; LOLBOState needs it to reload)."""
    ckpt_dir = mtbo_checkpoint_dir(cfg, milestone)
    ckpt_path = ckpt_dir / "surrogate_state_dict.pt"
    if ckpt_path.exists():
        print(f"[mtbo milestone {milestone}] checkpoint already exists at {ckpt_path}, skipping")
        return ckpt_path

    scores, selfies = _pool_top_selfies(cfg, range(milestone), cfg.mtbo_top_n_per_task)
    if len(selfies) < 2:
        raise RuntimeError(f"[mtbo milestone {milestone}] only {len(selfies)} pooled feasible molecules, need >= 2")
    torch.manual_seed(0)  # vae(X) samples the posterior; make the pooled encoding reproducible
    train_z = encode_selfies(load_frozen_encoder(), selfies)
    train_y = torch.tensor(scores, dtype=torch.float32)
    num_inducing = min(cfg.mtbo_num_inducing_points, train_z.shape[0])
    model = _fit_gp(train_z, train_y, num_inducing, cfg.mtbo_lr, cfg.mtbo_epochs)
    _save(model, {"num_inducing_points": num_inducing, "n_train_points": len(selfies)}, ckpt_dir)
    print(f"[mtbo milestone {milestone}] trained on {len(selfies)} pooled molecules, "
          f"num_inducing_points={num_inducing}, saved to {ckpt_path}")
    return ckpt_path


# -- POGPE / SGPE ------------------------------------------------------------------

def _fit_one_expert(selfies: list[str], scores: list[float], num_inducing_points: int, lr: float, epochs: int):
    if len(selfies) < 2:
        raise RuntimeError(f"need at least 2 molecules to fit an expert, got {len(selfies)}")
    torch.manual_seed(0)
    train_z = encode_selfies(load_frozen_encoder(), selfies)
    train_y = torch.tensor(scores, dtype=torch.float32)
    num_inducing = min(num_inducing_points, train_z.shape[0])
    model = _fit_gp(train_z, train_y, num_inducing, lr, epochs)
    return model, {"num_inducing_points": num_inducing, "n_train_points": len(selfies)}


def train_gp_expert_pool(cfg: MolExperimentConfig, n_experts: int) -> Path:
    """POGPE/SGPE's pretrained pool: one independent expert per each of the first
    n_experts training tasks (NOT pooled). Idempotent per expert. Always rewrites
    poe_manifest.json listing every expert on disk, each weighted 1/n_experts."""
    for task_idx in range(n_experts):
        ckpt_path = gp_expert_checkpoint(cfg, n_experts, task_idx)
        if ckpt_path.exists():
            print(f"[gp_expert N={n_experts}] expert {task_idx} already exists, skipping")
            continue
        scores, selfies = _pool_top_selfies(cfg, [task_idx], cfg.gp_expert_top_n_per_task)
        if len(selfies) < 2:
            raise RuntimeError(f"[gp_expert N={n_experts}] task {task_idx} has only {len(selfies)} feasible molecules")
        model, meta = _fit_one_expert(
            selfies, scores, cfg.gp_expert_num_inducing_points, cfg.gp_expert_lr, cfg.gp_expert_epochs
        )
        _save(model, meta, ckpt_path.parent)
        print(f"[gp_expert N={n_experts}] expert {task_idx} trained on {len(selfies)} molecules, "
              f"num_inducing_points={meta['num_inducing_points']}")

    experts = [
        {"path": str(gp_expert_checkpoint(cfg, n_experts, i)), "weight": 1.0 / n_experts}
        for i in range(n_experts)
        if gp_expert_checkpoint(cfg, n_experts, i).exists()
    ]
    manifest_path = gp_expert_manifest(cfg, n_experts)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"experts": experts}, indent=2))
    print(f"[gp_expert N={n_experts}] wrote manifest with {len(experts)} experts to {manifest_path}")
    return manifest_path


def fit_sgpe_target_expert(cfg: MolExperimentConfig, task_idx: int, out_dir: Path, init_path: Path, scores_path: Path) -> Path:
    """SGPE's extra expert, fit at eval time on exactly this held-out task's init
    pool (the shared mutation-init output). Applies the same defensive vocab gate
    mol_run_bo applies, so the molecules/scores used here match the BO's own init."""
    import selfies as sf

    from mol_init_candidates import filter_vocab_safe

    smiles = [line for line in init_path.read_text().splitlines() if line.strip()]
    scores = [float(line) for line in scores_path.read_text().splitlines() if line.strip()]
    mask = filter_vocab_safe(smiles)
    selfies = [sf.encoder(s) for s, keep in zip(smiles, mask) if keep]
    scores = [y for y, keep in zip(scores, mask) if keep]
    model, meta = _fit_one_expert(
        selfies, scores, cfg.gp_expert_num_inducing_points, cfg.gp_expert_lr, cfg.gp_expert_epochs
    )
    ckpt_path = _save(model, meta, out_dir)
    print(f"[sgpe task {task_idx}] target expert trained on {len(selfies)} molecules, "
          f"num_inducing_points={meta['num_inducing_points']}")
    return ckpt_path


def build_sgpe_manifest(base_manifest_path: Path, target_expert_state_dict: Path, out_path: Path) -> Path:
    """Base manifest's N experts (weight 1/N each) + the target expert at weight =
    sum of those N weights (Schilling et al. 2016's weighting)."""
    base_experts = json.loads(base_manifest_path.read_text())["experts"]
    target_weight = sum(e["weight"] for e in base_experts)
    experts = base_experts + [{"path": str(target_expert_state_dict), "weight": target_weight}]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"experts": experts}, indent=2))
    return out_path
