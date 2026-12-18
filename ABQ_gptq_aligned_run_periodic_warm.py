"""ABQ10_24 methods under the exact GPTQ calibration / evaluation protocol.

Reuses ABQ10_24.ipynb (solvers, config) and ABQ.ipynb (engine) unchanged; only three things are replaced:

1. Calibration data: the GPTQ-style sampler of Quant_ADMM/checkouts/full-abq-notebook-v2-20260722/src/datautils.py
   (the file behind the September diagH runs and the July GPTQ runs), reproduced line by line:
     c4 (default): Python `random.seed(seed)`; draw a random document of en/c4-train.00000-of-01024.json.gz,
                   redraw until it has >= seqlen tokens, take a random seqlen window randint(0, L - seqlen).
                   --c4-window upstream switches to IST-DASLab's randint(0, L - seqlen - 1).
     wikitext2   : Python `random.seed(seed)`; random seqlen windows of the "\\n\\n"-joined train split.
2. Evaluation (GPTQ protocol, seqlen 2048, non-overlapping chunks, ppl = exp(mean NLL)):
     wikitext2   : the FULL "\\n\\n"-joined test split (all chunks).
     c4          : `random.seed(0)`; 256 windows of seqlen tokens from en/c4-validation.00000-of-00008.json.gz,
                   same redraw rule and window bound, concatenated.
3. Activation statistics: instead of storing every layer input (impossible at 128 x 2048 tokens), the runner
   accumulates A = X~^T X~, B = X~^T X, C = X^T X in float64. The ABQ objective
   ||X~ W_hat - Y||^2 + nu^2 ||W_hat - W||^2 with Y = (1-mu) X W + mu X~ W is evaluated exactly from them:
     X~^T Y = ((1-mu) B + mu A) W,   ||Y_j||^2 = w_j^T [(1-mu)^2 C + mu(1-mu)(B + B^T) + mu^2 A] w_j.
   Everything else (ADMM solvers, storage finalization, sequential X / X~ propagation) is the engine's own code.
5. GPTQ baseline (--methods gptq / gptq_sym): IST-DASLab gptq.py `fasterquant` + quant.py `Quantizer`, ported
   line for line (bit-identical to the official code on the same Hessian). It runs inside the same runner, so it
   sees exactly the same calibration tokens, layer order and WikiText-2/C4 evaluation as ABQ.
   Options: --percdamp (0.01), --act-order on|off (on), --static-groups.
4. Defaults reproduce the September streaming runs (ABQ_wholemodel_ppl_streaming-*-run.py): 80 ADMM iterations,
   eps_rel = 1e-7, and true-sequential order inside each block ([k,v,q] -> [o] -> [up,gate] -> [down]; each group's
   statistics are collected after the earlier groups are quantized). --sequential layer gives the ABQ10_24 order.
   The diagH_norm ADMM itself (D = diag(H)/mean, Step 1, D-weighted exact Step 2, dual rescaling, best iterate,
   per-column storage selection) is the same algorithm as the September `_stream_admm_from_stats`.

Examples
  python ABQ_gptq_aligned_run.py --gram-selftest                       # math check, no model needed
  python ABQ_gptq_aligned_run.py --model Qwen3-4B --model-path ~/scratch/summer2026/models/Qwen3-4B \\
      --wt2-dir ~/scratch/summer2026/data/wikitext2 --c4-dir ~/scratch/summer2026/data/c4 --data-only
  python ABQ_gptq_aligned_run.py --model Qwen3-4B --model-path ~/scratch/summer2026/models/Qwen3-4B \\
      --wt2-dir ~/scratch/summer2026/data/wikitext2 --c4-dir ~/scratch/summer2026/data/c4 --bits 3 --methods diagH

To prove that the GPTQ run saw the same tokens, print the same digests on the GPTQ side, e.g. after
`dataloader, testloader = get_loaders(...)`:
    import hashlib, torch
    d = lambda t: hashlib.sha256(t.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()[:16]
    print("calibration", d(torch.cat([b[0] for b in dataloader], 0)))
    print("eval", d(testloader.input_ids if hasattr(testloader, "input_ids") else testloader))
Needs ABQ.ipynb next to ABQ10_24.ipynb (or in its parent directory), exactly like ABQ10_24_run.py.
"""
import argparse
import json
import os
import sys
import types
from pathlib import Path

METHOD_FLAGS = {"diagH": "RUN_DIAGH", "zp": "RUN_DIAGH_ZP", "hybrid": "RUN_DIAGH_ZP_HYBRID",
                "gptq": "RUN_GPTQ", "gptq_sym": "RUN_GPTQ_SYM"}

PATCH_SRC = r'''
# ======================= GPTQ-aligned data + Gram-matrix runner (executed inside the ABQ10_24 namespace) ==========
import gzip as _gzip
import hashlib as _hashlib
import random as _random


# ---------------------------------------------------------------- data: GPTQ reference samplers
def _ids_digest(ids):
    ids = torch.as_tensor(ids).to(torch.int64).contiguous().cpu()
    return _hashlib.sha256(ids.numpy().tobytes()).hexdigest()[:16]


def load_aligned_tokenizer(model_path, use_fast):
    """GPTQ loads AutoTokenizer.from_pretrained(model, use_fast=False)."""
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(str(model_path), use_fast=use_fast, local_files_only=True)
    except Exception as exc:                      # some checkpoints (e.g. Llama 3) ship only a fast tokenizer
        print(f"  [tokenizer] use_fast={use_fast} failed ({type(exc).__name__}: {exc}); using the default")
        tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    print(f"  tokenizer: {type(tok).__name__} (requested use_fast={use_fast})")
    return tok


def _c4_file(c4_dir, name):
    c4_dir = Path(c4_dir).expanduser()
    for candidate in (c4_dir / "en" / name, c4_dir / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found under {c4_dir} (expected {c4_dir}/en/{name})")


def _read_c4_texts(path):
    """Same documents, same order as datasets.load_dataset('json', data_files=path)."""
    with _gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line)["text"] for line in handle if line.strip()]


def _read_wikitext(data_dir, split):
    import pyarrow.parquet as pq
    return pq.read_table(Path(data_dir).expanduser() / f"{split}-00000-of-00001.parquet").column("text").to_pylist()


# C4 window start: your Quant_ADMM datautils.py (used by the September diagH runs and the July GPTQ runs)
# draws randint(0, L - seqlen); upstream IST-DASLab draws randint(0, L - seqlen - 1). The bound changes the
# random stream, so the two give different (same-sized) C4 sets. Set by --c4-window (default "legacy").
C4_WINDOW_OFFSET = 0


def _c4_window_start(length, seqlen):
    try:
        return _random.randint(0, length - seqlen - C4_WINDOW_OFFSET)
    except ValueError as exc:
        raise ValueError(f"drew a document of exactly {length} tokens (= seqlen); the upstream GPTQ sampler "
                         f"fails identically on this draw, so this seed/seqlen cannot be reproduced") from exc


def gptq_c4_calibration(tokenizer, c4_dir, nsamples, seed, seqlen):
    """get_c4 training loader of Quant_ADMM datautils.py (window bound per C4_WINDOW_OFFSET)."""
    traindata = _read_c4_texts(_c4_file(c4_dir, "c4-train.00000-of-01024.json.gz"))
    _random.seed(seed)
    batches = []
    for _ in range(nsamples):
        while True:
            i = _random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i], return_tensors="pt")
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = _c4_window_start(trainenc.input_ids.shape[1], seqlen)
        batches.append(trainenc.input_ids[:, i:i + seqlen])
    return batches


def gptq_wikitext2_calibration(tokenizer, wt2_dir, nsamples, seed, seqlen):
    """get_wikitext2 training loader (identical in Quant_ADMM datautils.py and IST-DASLab)."""
    trainenc = tokenizer("\n\n".join(_read_wikitext(wt2_dir, "train")), return_tensors="pt")
    _random.seed(seed)
    batches = []
    for _ in range(nsamples):
        i = _random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        batches.append(trainenc.input_ids[:, i:i + seqlen])
    return batches


def gptq_wikitext2_test(tokenizer, wt2_dir):
    return tokenizer("\n\n".join(_read_wikitext(wt2_dir, "test")), return_tensors="pt").input_ids


def _c4_val_windows(tokenizer, valdata, seqlen, nchunks, seed, exclude=frozenset()):
    """GPTQ get_c4 validation sampler; documents in `exclude` are skipped (empty = the exact GPTQ stream)."""
    _random.seed(seed)
    valenc, used = [], set()
    for _ in range(nchunks):
        while True:
            i = _random.randint(0, len(valdata) - 1)
            if i in exclude:
                continue
            tmp = tokenizer(valdata[i], return_tensors="pt")
            if tmp.input_ids.shape[1] >= seqlen:
                break
        used.add(i)
        j = _c4_window_start(tmp.input_ids.shape[1], seqlen)
        valenc.append(tmp.input_ids[:, j:j + seqlen])
    return torch.hstack(valenc), used


_C4_VALDATA = None


def _c4_valdata(c4_dir):
    global _C4_VALDATA
    if _C4_VALDATA is None:
        _C4_VALDATA = _read_c4_texts(_c4_file(c4_dir, "c4-validation.00000-of-00008.json.gz"))
    return _C4_VALDATA


def gptq_c4_validation(tokenizer, c4_dir, seqlen, nchunks=256):
    """get_c4 validation set: random.seed(0), 256 windows of seqlen, hstack (window bound per C4_WINDOW_OFFSET)."""
    ids, _ = _c4_val_windows(tokenizer, _c4_valdata(c4_dir), seqlen, nchunks, 0)
    return ids


def c4_heldout_validation(tokenizer, c4_dir, seqlen, nchunks):
    """Tuning set: C4 validation-shard windows (seed 1) from documents NOT used by the 256-window C4 test set."""
    valdata = _c4_valdata(c4_dir)
    _, test_docs = _c4_val_windows(tokenizer, valdata, seqlen, 256, 0)
    ids, _ = _c4_val_windows(tokenizer, valdata, seqlen, nchunks, 1, exclude=frozenset(test_docs))
    return ids


def wikitext2_validation(tokenizer, wt2_dir):
    """Tuning set: WikiText-2 validation split (disjoint from the train calibration and the test set)."""
    return tokenizer("\n\n".join(_read_wikitext(wt2_dir, "validation")), return_tensors="pt").input_ids


def build_aligned_data(cal):
    """Tokenizer + GPTQ calibration batches + GPTQ eval streams, with digests to compare against the GPTQ run."""
    tokenizer = load_aligned_tokenizer(cal["model_path"], cal["use_fast"])
    print(f"  calibration: {cal['dataset']}  {cal['nsamples']} x {cal['seqlen']}  seed={cal['seed']}", flush=True)
    if cal["dataset"] == "c4":
        batches = gptq_c4_calibration(tokenizer, cal["c4_dir"], cal["nsamples"], cal["seed"], cal["seqlen"])
    else:
        batches = gptq_wikitext2_calibration(tokenizer, cal["wt2_dir"], cal["nsamples"], cal["seed"], cal["seqlen"])
    eval_sets = {}
    if "wikitext2" in cal["eval"]:
        eval_sets["wikitext2"] = gptq_wikitext2_test(tokenizer, cal["wt2_dir"])
    if "c4" in cal["eval"]:
        eval_sets["c4"] = gptq_c4_validation(tokenizer, cal["c4_dir"], cal["eval_seqlen"])
    if "wikitext2_val" in cal["eval"]:
        eval_sets["wikitext2_val"] = wikitext2_validation(tokenizer, cal["wt2_dir"])
    if "c4_val" in cal["eval"]:
        eval_sets["c4_val"] = c4_heldout_validation(tokenizer, cal["c4_dir"], cal["eval_seqlen"], VAL_CHUNKS)
    cal_ids = torch.cat(batches, 0)
    info = {"c4_window": "legacy randint(0, L-seqlen)" if C4_WINDOW_OFFSET == 0 else "upstream randint(0, L-seqlen-1)",
            "calibration": {"dataset": cal["dataset"], "nsamples": cal["nsamples"], "seqlen": cal["seqlen"],
                            "seed": cal["seed"], "tokens": int(cal_ids.numel()), "digest": _ids_digest(cal_ids),
                            "sum": int(cal_ids.sum())},
            "eval": {name: {"tokens": int(ids.numel()), "chunks": int(ids.numel() // cal["eval_seqlen"]),
                            "seqlen": cal["eval_seqlen"], "digest": _ids_digest(ids)}
                     for name, ids in eval_sets.items()},
            "tokenizer": type(tokenizer).__name__}
    print(f"  calibration digest={info['calibration']['digest']}  tokens={info['calibration']['tokens']}  "
          f"sum={info['calibration']['sum']}")
    for name, e in info["eval"].items():
        print(f"  eval {name:<9s} digest={e['digest']}  tokens={e['tokens']}  chunks={e['chunks']} x {e['seqlen']}")
    return tokenizer, batches, eval_sets, info


def prepare_gptq_aligned_context(cal, model_dtype):
    tokenizer, batches, eval_sets, info = build_aligned_data(cal)
    print("Loading the fp and quant copies of the model...", flush=True)
    fp_model = load_local_causal_lm(cal["model_path"], dtype=model_dtype)
    if OFFLOAD_FP:
        fp_model.to("cpu")              # the FP copy lives in RAM; its layers visit the GPU one at a time
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    quant_model = load_local_causal_lm(cal["model_path"], dtype=model_dtype)
    # both copies hold the original weights here, so the layer-0 inputs are the same from either one
    layer0_inputs, forward_kwargs = catch_layer0_inputs(quant_model if OFFLOAD_FP else fp_model, batches)
    return {"tokenizer": tokenizer, "calib_batches": batches, "eval_sets": eval_sets, "data_info": info,
            "fp_model": fp_model, "quant_model": quant_model,
            "layer0_inputs": layer0_inputs, "forward_kwargs": forward_kwargs}


# ---------------------------------------------------------------- Gram-matrix problem (exact ABQ objective)
class GramProblem:
    """ABQ layer problem from second moments: A = X~^T X~, B = X~^T X, C = X^T X (float64, summed over tokens).

    Same objective as ABQProblem: ||X~ W_hat - Y||^2 + nu^2 ||W_hat - W||^2, Y = (1-mu) X W + mu X~ W.
    Keeps A, X~^T Y and the per-column target energy ||Y_j||^2; B and C are not retained.
    """

    def __init__(self, W, A, B, C, mu, nu, ntokens):
        self.W = _as_compute_tensor(W)
        self.mu, self.nu, self.ntokens = float(mu), float(nu), int(ntokens)
        W64 = self.W.to(torch.float64)
        self.A = A
        self.XtY = ((1.0 - self.mu) * B + self.mu * A) @ W64
        M = ((1.0 - self.mu) ** 2) * C + (self.mu * (1.0 - self.mu)) * (B + B.T) + (self.mu ** 2) * A
        self.col_energy = (W64 * (M @ W64)).sum(0)
        del M


def _gram_fidelity_cols(problem, weight):
    w = _as_compute_tensor(weight).to(torch.float64)
    return (w * (problem.A @ w)).sum(0) - 2.0 * (w * problem.XtY).sum(0) + problem.col_energy


_ORIG_ENGINE = {name: globals()[name] for name in (
    "compute_target", "abq_objective", "compute_abq_quadratic", "relative_data_residual", "_abq_column_objectives")}


def compute_target(problem):
    if isinstance(problem, GramProblem):
        raise NotImplementedError("GramProblem has no token-level target; use its XtY / col_energy")
    return _ORIG_ENGINE["compute_target"](problem)


def abq_objective(problem, quantized_weight):
    if not isinstance(problem, GramProblem):
        return _ORIG_ENGINE["abq_objective"](problem, quantized_weight)
    q = _as_compute_tensor(quantized_weight)
    fidelity = _gram_fidelity_cols(problem, q).sum().clamp_min(0.0)
    regularizer = (problem.nu ** 2) * (q.to(torch.float64) - problem.W.to(torch.float64)).square().sum()
    return fidelity + regularizer, fidelity, regularizer


def compute_abq_quadratic(problem, damping: float = 0.0):
    """Gram version returns `target` as a (1, n) row whose squared sum is ||Y||_F^2 (the only use the solvers make)."""
    if not isinstance(problem, GramProblem):
        return _ORIG_ENGINE["compute_abq_quadratic"](problem, damping=damping)
    W = problem.W
    eye = torch.eye(W.shape[0], device=DEVICE, dtype=COMPUTE_DTYPE)
    hessian = problem.A.to(COMPUTE_DTYPE) + (problem.nu ** 2) * eye
    linear = problem.XtY.to(COMPUTE_DTYPE) + (problem.nu ** 2) * W
    if damping < 0:
        raise ValueError("damping must be non-negative")
    if damping > 0:
        delta = float(damping) * float(torch.diagonal(hessian).abs().mean().clamp_min(1.0).item())
        hessian = hessian + delta * eye
        linear = linear + delta * W
    hessian = symmetrize(hessian)
    target = problem.col_energy.clamp_min(0.0).sqrt().to(COMPUTE_DTYPE).unsqueeze(0)
    continuous = torch.linalg.solve(hessian, linear)
    return hessian, linear, target, continuous


def relative_data_residual(problem, quantized_weight):
    if not isinstance(problem, GramProblem):
        return _ORIG_ENGINE["relative_data_residual"](problem, quantized_weight)
    fidelity = _gram_fidelity_cols(problem, quantized_weight).sum().clamp_min(0.0)
    energy = problem.col_energy.sum().clamp_min(torch.finfo(torch.float64).tiny)
    return float(torch.sqrt(fidelity / energy).item())


def _abq_column_objectives(problem, weight):
    if not isinstance(problem, GramProblem):
        return _ORIG_ENGINE["_abq_column_objectives"](problem, weight)
    w = _as_compute_tensor(weight)
    return _gram_fidelity_cols(problem, w) + (problem.nu ** 2) * (
        w.to(torch.float64) - problem.W.to(torch.float64)).square().sum(0)


# ---------------------------------------------------------------- GPTQ baseline (official algorithm)
# Port of IST-DASLab/gptq (Apache-2.0): quant.py `quantize` + `Quantizer.find_params` (perchannel=True, mse=False)
# and gptq.py `GPTQ.fasterquant`, line for line. Only the plumbing differs: H comes from the same Gram statistics
# as ABQ (H = 2/N * X~^T X~, exactly what GPTQ.add_batch accumulates; fasterquant is invariant to H's scale).
GPTQ_MODE = None          # None (ABQ solvers) | "asym" | "sym"
GPTQ_SETTINGS = {"percdamp": 0.01, "actorder": True, "static_groups": False, "blocksize": 128}


def _gptq_quantize(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


class _GPTQQuantizer:
    """quant.py Quantizer with perchannel=True, mse=False, weight=True."""

    def __init__(self, bits, sym):
        self.maxq = torch.tensor(2 ** int(bits) - 1)
        self.sym = bool(sym)
        self.scale = self.zero = None

    def find_params(self, x):
        dev = x.device
        self.maxq = self.maxq.to(dev)
        x = x.flatten(1)
        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmin < 0
            if torch.any(tmp):
                xmin[tmp] = -xmax[tmp]
        tmp = (xmin == 0) & (xmax == 0)
        xmin[tmp] = -1
        xmax[tmp] = +1
        self.scale = (xmax - xmin) / self.maxq
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale)
        self.scale = self.scale.unsqueeze(1)          # shape (rows, 1), as Quantizer reshapes for weights
        self.zero = self.zero.unsqueeze(1)

    def ready(self):
        return self.scale is not None


@torch.no_grad()
def gptq_fasterquant(weight_out_in, H, bits, sym, groupsize=-1, percdamp=.01, actorder=False,
                     static_groups=False, blocksize=128):
    """gptq.py GPTQ.fasterquant on a (out, in) weight and its (in, in) Hessian; returns the fake-quantized weight."""
    import copy as _copy
    W = weight_out_in.clone().float()
    H = H.clone().float()
    columns = W.shape[1]
    dev = W.device
    quantizer = _GPTQQuantizer(bits, sym)
    if not quantizer.ready():
        quantizer.find_params(W)

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    if static_groups:
        groups = []
        for i in range(0, columns, groupsize):
            q_group = _copy.deepcopy(quantizer)
            q_group.find_params(W[:, i:(i + groupsize)])
            groups.append(q_group)

    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)

    Losses = torch.zeros_like(W)
    Q = torch.zeros_like(W)

    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(columns, device=dev)
    H[diag, diag] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    Hinv = H

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Losses1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if groupsize != -1:
                if not static_groups:
                    if (i1 + i) % groupsize == 0:
                        quantizer.find_params(W[:, (i1 + i):(i1 + i + groupsize)])
                else:
                    idx = i1 + i
                    if actorder:
                        idx = perm[idx]
                    quantizer = groups[idx // groupsize]
            q = _gptq_quantize(w.unsqueeze(1), quantizer.scale, quantizer.zero, quantizer.maxq).flatten()
            Q1[:, i] = q
            Losses1[:, i] = (w - q) ** 2 / d ** 2
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        Losses[:, i1:i2] = Losses1 / 2
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    if actorder:
        Q = Q[:, invperm]
    return Q, float(torch.sum(Losses).item())


# ---------------------------------------------------------------- sequential runner (Gram accumulation)
@torch.no_grad()
def capture_pair_grams(fp_layer, quant_layer, names, fp_hidden, quant_hidden, forward_kwargs):
    """Per calibration sample: run the fp block on X and the quantized block on X~, hook every target linear,
    and add X~^T X~, X~^T X, X^T X (float64). Same inputs the engine's capture_sublayer_inputs would store."""
    fp_map, q_map = block_linears(fp_layer), block_linears(quant_layer)
    current = {"fp": {}, "q": {}}

    def make_hook(side, name):
        def hook(_module, inputs, _output):
            x = inputs[0]
            current[side][name] = x.reshape(-1, x.shape[-1]).detach().to(DEVICE, torch.float64)
        return hook

    handles = [fp_map[n].register_forward_hook(make_hook("fp", n)) for n in names]
    handles += [q_map[n].register_forward_hook(make_hook("q", n)) for n in names]
    grams, ntokens = {}, 0
    try:
        for i in range(fp_hidden.shape[0]):
            current["fp"].clear(); current["q"].clear()
            fp_layer(fp_hidden[i:i + 1], **forward_kwargs)
            quant_layer(quant_hidden[i:i + 1], **forward_kwargs)
            for n in names:
                X, Xt = current["fp"][n], current["q"][n]
                if n not in grams:
                    m = X.shape[1]
                    grams[n] = [torch.zeros((m, m), device=DEVICE, dtype=torch.float64) for _ in range(3)]
                A, B, C = grams[n]
                A.addmm_(Xt.T, Xt); B.addmm_(Xt.T, X); C.addmm_(X.T, X)
            ntokens += next(iter(current["fp"].values())).shape[0]
    finally:
        for handle in handles:
            handle.remove()
        current["fp"].clear(); current["q"].clear()
    return grams, ntokens


# Order of the September streaming runner (= GPTQ --true-sequential): each group's statistics are collected
# after the earlier groups of the same block are already quantized.
TRUE_SEQUENTIAL = True
TOKEN_SCALE = None   # rescale Gram statistics to this many tokens (None = raw sums)
OFFLOAD_FP = False   # keep the full-precision model on the CPU, one layer on the GPU at a time
NU_REL = None        # if set: nu^2 = NU_REL * mean(diag(X~^T X~)) per linear (scale-free regularizer)
VAL_CHUNKS = 128     # windows in the held-out C4 tuning set
_SEQUENTIAL_GROUPS = (("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"), ("self_attn.o_proj",),
                      ("self_attn.out_proj",), ("mlp.up_proj", "mlp.gate_proj"), ("mlp.down_proj",), ("fc1",), ("fc2",))


def _linear_groups(layer):
    available = list(block_linears(layer))
    if not TRUE_SEQUENTIAL:
        return [available]
    groups, used = [], set()
    for candidate in _SEQUENTIAL_GROUPS:
        group = [name for name in candidate if name in available]
        if group:
            groups.append(group); used.update(group)
    groups += [[name] for name in available if name not in used]
    return groups


@torch.no_grad()
def run_opt125m_method(method, config, *, fp_model, quant_model, layer0_inputs, forward_kwargs,
                       testenc_ids=None, verbose=True):
    """Drop-in for the engine runner: identical sequence of steps, but layer inputs become Gram matrices."""
    if method != "full_abq":
        raise ValueError("the GPTQ-aligned runner supports method='full_abq' only")
    if config.get("scale_refit"):
        raise ValueError("scale_refit needs raw activations and is not supported by the Gram runner")
    fp_model.config.use_cache = quant_model.config.use_cache = False
    reset_model_weights(quant_model, fp_model)
    fp_layers, quant_layers = decoder_layers(fp_model), decoder_layers(quant_model)
    max_layers = len(quant_layers) if config["max_layers"] is None else min(int(config["max_layers"]), len(quant_layers))
    target_filter = None if config["target_linears"] is None else set(config["target_linears"])
    fp_hidden, quant_hidden = layer0_inputs, layer0_inputs.clone()
    box = config.get("box", "symmetric")
    integer_box(int(config["bit_width"]), box)
    projector = project_step2_symmetric if box == "symmetric" else project_step2_asymmetric
    scale_dtype = config.get("scale_dtype", torch.float32)
    keep_packs = bool(config.get("keep_packs", False))
    records = []
    for layer_index in range(max_layers):
        fp_layer, quant_layer = fp_layers[layer_index], quant_layers[layer_index]
        if OFFLOAD_FP:
            fp_layer.to(DEVICE)
        quant_modules = block_linears(quant_layer)
        layer_records, gram_time = [], 0.0
        for group in _linear_groups(quant_layer):
            _synchronize(); gram_start = time.perf_counter()
            grams, ntokens = capture_pair_grams(fp_layer, quant_layer, group, fp_hidden, quant_hidden, forward_kwargs)
            _synchronize(); gram_time += time.perf_counter() - gram_start
            for name in group:
                module = quant_modules[name]
                short_name = _short_linear_name(name)
                if target_filter is not None and short_name not in target_filter and name not in target_filter:
                    continue
                weight = module.weight.detach().to(DEVICE, COMPUTE_DTYPE).T.contiguous()
                A, B, C = grams.pop(name)
                if TOKEN_SCALE:
                    factor = float(TOKEN_SCALE) / float(ntokens)
                    A.mul_(factor); B.mul_(factor); C.mul_(factor)
                mean_diag = float(torch.diagonal(A).mean().item())
                nu = (float(NU_REL) * mean_diag) ** 0.5 if NU_REL is not None else float(config["nu"])
                problem = GramProblem(weight, A, B, C, config["mu"], nu, ntokens)
                del A, B, C
                group_sizes = uniform_group_sizes(weight.shape[0], config["group_size"])

                _synchronize(); start = time.perf_counter()
                if GPTQ_MODE is not None:
                    H = (problem.A * (2.0 / float(ntokens))).to(COMPUTE_DTYPE)     # = GPTQ.add_batch's H
                    Q, gptq_loss = gptq_fasterquant(
                        weight.T.contiguous(), H, config["bit_width"], sym=(GPTQ_MODE == "sym"),
                        groupsize=int(config["group_size"]) if config["group_size"] else -1,
                        percdamp=GPTQ_SETTINGS["percdamp"], actorder=GPTQ_SETTINGS["actorder"],
                        static_groups=GPTQ_SETTINGS["static_groups"], blocksize=GPTQ_SETTINGS["blocksize"])
                    del H
                    stored = Q.to(module.weight.dtype)                              # as gptq.py writes back
                    module.weight.copy_(stored.to(module.weight.device))
                    stored_t = stored.T.to(DEVICE, COMPUTE_DTYPE)
                    total, fidelity, regularizer = abq_objective(problem, stored_t)
                    _synchronize()
                    record = {"layer": int(layer_index), "linear": short_name,
                              "weight_shape": tuple(int(x) for x in weight.shape),
                              "method": f"gptq_{GPTQ_MODE}", "gptq_loss": gptq_loss,
                              "relative_data_residual": relative_data_residual(problem, stored_t),
                              "weight_frob_sq": float((stored_t - weight).square().sum().item()),
                              "objective": float(total), "fidelity": float(fidelity), "regularizer": float(regularizer),
                              "levels": 2 ** int(config["bit_width"]), "converged": 1, "subproblems": 1,
                              "calibration_tokens": int(ntokens), "gptq_settings": dict(GPTQ_SETTINGS),
                              "solver_time": float(time.perf_counter() - start)}
                    records.append(record); layer_records.append(record)
                    del problem, Q, stored, stored_t
                    continue
                result = admm_abq(
                    problem, group_sizes=group_sizes, bit_widths=config["bit_width"],
                    lambda_penalty=config["lambda_penalty"], max_iter=config["max_iter"],
                    lambda_growth=config["lambda_growth"], eps_abs=config["eps_abs"], eps_rel=config["eps_rel"],
                    residual_stopping=config["residual_stopping"], rescale_dual=config["rescale_dual"],
                    damping=config["damping"], projector=projector)
                _synchronize()
                record = _record_full_abq(result, time.perf_counter() - start, layer_index, short_name, weight.shape)
                record["scale_refit_accepted"] = record["scale_refit_total"] = 0
                stored_scales, stored_integer, stored_weight, stored_metrics = finalize_abq_storage(
                    problem, group_sizes, config["bit_width"], [("solver", result.scales, result.integer)],
                    storage_dtype=module.weight.dtype, scale_dtype=scale_dtype, box=box)
                module.weight.copy_(stored_weight.T.to(module.weight.device))
                if keep_packs:
                    module._abq_quantization = {
                        "scales": stored_scales.cpu(), "integer": stored_integer.cpu(),
                        "group_sizes": tuple(group_sizes), "box": box, "bit_width": int(config["bit_width"]),
                        "storage_dtype": str(module.weight.dtype), "format": "abq_logical_sq_v1"}
                elif hasattr(module, "_abq_quantization"):
                    delattr(module, "_abq_quantization")
                record.update(stored_metrics)
                record["keep_packs"] = keep_packs
                record["search_damping"] = float(config["damping"])
                record["rho_initial"] = float(config["lambda_penalty"]) ** 2
                record["rho_growth"] = float(config["lambda_growth"]) ** 2
                record["calibration_tokens"] = int(ntokens)
                record["nu_used"] = nu
                record["nu_rel_effective"] = nu * nu / mean_diag
                _synchronize()
                record["solver_time"] = float(time.perf_counter() - start)
                records.append(record); layer_records.append(record)
                del problem, result
            del grams

        new_fp, new_quant = torch.empty_like(fp_hidden), torch.empty_like(quant_hidden)
        for sample_index in range(fp_hidden.shape[0]):
            fp_out = fp_layer(fp_hidden[sample_index:sample_index + 1], **forward_kwargs)
            quant_out = quant_layer(quant_hidden[sample_index:sample_index + 1], **forward_kwargs)
            new_fp[sample_index:sample_index + 1] = fp_out[0] if isinstance(fp_out, tuple) else fp_out
            new_quant[sample_index:sample_index + 1] = quant_out[0] if isinstance(quant_out, tuple) else quant_out
        fp_hidden, quant_hidden = new_fp, new_quant
        if OFFLOAD_FP:
            fp_layer.to("cpu")
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        if verbose and layer_records:
            n = len(layer_records)
            print(f"  [{layer_index + 1:2d}/{max_layers}] gram_time={gram_time:6.2f}s  "
                  f"solver_time={sum(r['solver_time'] for r in layer_records):8.2f}s  "
                  f"mean_rel_data_residual={sum(r['relative_data_residual'] for r in layer_records) / n:.4e}  "
                  f"mean||W_hat-W||_F^2={sum(r['weight_frob_sq'] for r in layer_records) / n:.4e}  "
                  f"ADMM converged {sum(r['converged'] for r in layer_records)}/{n}"
                  + (f"  nu_rel={sum(r.get('nu_rel_effective', 0.0) for r in layer_records) / n:.2e}"
                     if "nu_rel_effective" in layer_records[0] else ""), flush=True)

    ppls = {}
    if config["eval_ppl"]:
        for label, ids in EVAL_SETS.items():
            _synchronize(); t0 = time.perf_counter()
            ppls[label] = eval_ppl(quant_model, ids, seqlen=config["eval_seqlen"], max_samples=config["max_eval"])
            if verbose:
                print(f"  PPL[{label}]={ppls[label]:.3f}  eval_time={time.perf_counter() - t0:.1f}s", flush=True)
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return {"records": records, "ppl": ppls.get("wikitext2"), "ppls": ppls}


# ---------------------------------------------------------------- driver (same structure as ABQ10_24 cell 5)
EVAL_SETS = {}
DATA_INFO = {}


def _wm_summary(res):
    rs = res["records"]
    return {"ppl": res["ppl"], "ppls": res.get("ppls", {}), "n_linears": len(rs),
            "mean_cal_rel": sum(r["relative_data_residual"] for r in rs) / max(len(rs), 1),
            "sum_weight_frob_sq": sum(r["weight_frob_sq"] for r in rs),
            "solver_time": sum(r["solver_time"] for r in rs), "levels": rs[0]["levels"] if rs else None}


def _run_with(solver, finalize=None, **kw):
    saved = {"admm_abq": globals()["admm_abq"], "finalize_abq_storage": globals()["finalize_abq_storage"]}
    globals()["admm_abq"] = solver
    if finalize is not None:
        globals()["finalize_abq_storage"] = finalize
    try:
        return run_opt125m_method("full_abq", WM_CONFIG, **kw)
    finally:
        globals().update(saved)


def _run_hybrid(int_linears, **kw):
    saved = globals()["_short_linear_name"]
    _ZP_CURRENT.update(linear=None, layer=None, seen={}, choices=[])
    globals()["_short_linear_name"] = _tracking_short_linear_name
    try:
        out = _run_with(make_zp_hybrid_solver(int_linears), finalize_abq_storage_zpc, **kw)
    finally:
        globals()["_short_linear_name"] = saved
    choice = {(layer, name): c for layer, name, c in _ZP_CURRENT["choices"]}
    for r in out["records"]:
        r["zp_solver"] = choice[(r["layer"], r["linear"])]
    return out


def _save_results(ppl_dense, results):
    payload = {"model": WM_MODEL, "model_path": str(WM_DATA_CONFIG["model_path"]), "bits": WM_BITS,
               "group_size": WM_GROUP_SIZE, "max_iter": WM_MAX_ITER, "zpa_starts": ZPA_STARTS, "zp_exact_every": ZP_EXACT_EVERY, "zp_exact_warm": ZP_EXACT_WARM, "zp_cheap_warm": ZP_CHEAP_WARM, "token_scale": TOKEN_SCALE, "nu_rel": NU_REL, "zp_sweep": ZP_SWEEP, "mu": WM_CONFIG["mu"], "nu": WM_CONFIG["nu"], "max_layers": MAX_LAYERS,
               "protocol": "GPTQ (IST-DASLab datautils) calibration + wikitext2/c4 eval", "data": DATA_INFO,
               "hybrid_int_linears": list(HYBRID_INT_LINEARS), "ppl_dense": ppl_dense,
               "methods": {label: {"summary": _wm_summary(res), "records": res["records"]}
                           for label, res in results.items()}}
    RESULTS_FILE.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")


def _run_gptq(mode, **kw):
    global GPTQ_MODE
    GPTQ_MODE = mode
    try:
        return run_opt125m_method("full_abq", WM_CONFIG, **kw)
    finally:
        GPTQ_MODE = None


def run_gptq_aligned(cal, model_dtype):
    global EVAL_SETS, DATA_INFO
    context = prepare_gptq_aligned_context(cal, model_dtype)
    EVAL_SETS, DATA_INFO = context["eval_sets"], context["data_info"]
    kw = dict(fp_model=context["fp_model"], quant_model=context["quant_model"],
              layer0_inputs=context["layer0_inputs"], forward_kwargs=context["forward_kwargs"],
              testenc_ids=None, verbose=True)
    ppl_dense = {}
    if RUN_FP16:
        print("\n=== dense (unquantized) PPL ===", flush=True)
        for label, ids in EVAL_SETS.items():
            # with --offload-fp the FP copy is on the CPU; the quant copy still has the original weights here
            ppl_dense[label] = eval_ppl(context["quant_model" if OFFLOAD_FP else "fp_model"], ids,
                                        seqlen=WM_CONFIG["eval_seqlen"],
                                        max_samples=WM_CONFIG["max_eval"])
            print(f"  PPL[{label}]={ppl_dense[label]:.3f}", flush=True)
    methods = [("ABQ-diagH_norm", RUN_DIAGH, lambda: _run_with(admm_abq_diagH_norm, None, **kw)),
               ("ABQ-diagH_norm+zp", RUN_DIAGH_ZP,
                lambda: _run_with(admm_abq_diagH_norm_zp, finalize_abq_storage_zp, **kw)),
               ("ABQ-diagH_norm+zp_hybrid", RUN_DIAGH_ZP_HYBRID, lambda: _run_hybrid(HYBRID_INT_LINEARS, **kw)),
               ("GPTQ (asym)", RUN_GPTQ, lambda: _run_gptq("asym", **kw)),
               ("GPTQ-sym", RUN_GPTQ_SYM, lambda: _run_gptq("sym", **kw))]
    results = {}
    _save_results(ppl_dense, results)
    for label, on, runner in methods:
        if not on:
            continue
        print(f"\n=== {label} ===", flush=True)
        results[label] = runner()
        _save_results(ppl_dense, results)
        print(f"  saved -> {RESULTS_FILE}", flush=True)

    sets = list(EVAL_SETS)
    print("\n" + "=" * 100)
    cinfo = DATA_INFO["calibration"]
    print(f"GPTQ-PROTOCOL PPL  ({WM_MODEL}, W{WM_BITS} g{WM_GROUP_SIZE}, calib {cinfo['dataset']} "
          f"{cinfo['nsamples']}x{cinfo['seqlen']} seed {cinfo['seed']}, max_iter={WM_MAX_ITER}, "
          f"layers={MAX_LAYERS or 'all'})")
    print("=" * 100)
    head = "".join(f"{('PPL ' + s):>18s}" for s in sets)
    print(f"  {'method':<26s} {'levels':>6s}{head} {'mean_cal_rel':>13s} {'solver_s':>9s}")
    if ppl_dense:
        print(f"  {'dense':<26s} {'-':>6s}" + "".join(f"{ppl_dense[s]:>18.3f}" for s in sets)
              + f" {'-':>13s} {'-':>9s}")
    for label, res in results.items():
        s = _wm_summary(res)
        print(f"  {label:<26s} {s['levels']:>6d}" + "".join(f"{s['ppls'][s_]:>18.3f}" for s_ in sets)
              + f" {s['mean_cal_rel']:>13.4e} {s['solver_time']:>9.1f}")
    print(f"\n  results saved -> {RESULTS_FILE.resolve()}")
    return results


# ---------------------------------------------------------------- integer-z Step 2: one shared sort for all z
ZP_SWEEP = "perz"   # "perz" = ABQ10_24 solve_wbbmils_zp_batch (one sort per z); "shared" = the version below


@torch.no_grad()
def solve_wbbmils_zp_batch_shared(V, weights, bit_width):
    """Same result as solve_wbbmils_zp_batch, with ONE descending sort of all breakpoints shared by every z.

    For zero point z, positive v_i may use levels k <= L - z and negative v_i levels k <= z. The breakpoints a
    given z uses are a subset of the full set |v_i| / (k - 0.5), k = 1..L, so we sort the full set once and,
    for each z, zero out the events it cannot use in the running sums. A skipped event only splits one of that
    z's segments into sub-segments with identical coefficients, and the clamped minimum of a convex quadratic
    over the pieces equals its minimum over the whole segment, so the solution is the same (the running sums
    can differ in the last float bits because cumsum's internal order depends on the array length).
    Returns (scale, p = q - z, reconstructed, objective, z) like the original.
    """
    V = _as_compute_tensor(V); weights = _as_compute_tensor(weights)
    L = 2 ** int(bit_width) - 1
    batch, gs = V.shape
    tiny = torch.finfo(COMPUTE_DTYPE).tiny
    ec = gs * L
    abs_v = V.abs()
    levels = torch.arange(1, L + 1, device=DEVICE, dtype=COMPUTE_DTYPE).view(1, 1, -1)
    shape3 = (batch, gs, L)
    nonzero = (V != 0).unsqueeze(-1).expand(shape3)
    breakpoints = torch.where(nonzero, abs_v.unsqueeze(-1) / (levels - 0.5),
                              torch.full(shape3, -torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE))
    high, order = torch.sort(breakpoints.reshape(batch, ec), dim=1, descending=True)
    del breakpoints
    w3 = weights.unsqueeze(-1)
    lin_s = torch.gather((w3 * abs_v.unsqueeze(-1)).expand(shape3).reshape(batch, ec), 1, order)
    quad_s = torch.gather((w3 * (2.0 * levels - 1.0)).expand(shape3).reshape(batch, ec), 1, order)
    # event k of v_i is usable for z in [zlo, zhi]: positive v -> [0, L - k], negative v -> [k, L], v = 0 -> never
    k_int = torch.arange(1, L + 1, device=DEVICE, dtype=torch.int16).view(1, 1, -1).expand(shape3)
    positive = (V > 0).unsqueeze(-1).expand(shape3)
    zlo = torch.where(positive, torch.zeros_like(k_int), k_int)
    zhi = torch.where(positive, L - k_int, torch.full_like(k_int, L))
    zlo = torch.where(nonzero, zlo, torch.full_like(k_int, L + 1))
    zlo_s = torch.gather(zlo.reshape(batch, ec), 1, order)
    zhi_s = torch.gather(zhi.reshape(batch, ec), 1, order)
    del order, zlo, zhi
    finite = torch.isfinite(high)
    low = torch.cat([high[:, 1:], torch.full((batch, 1), -torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)], 1)
    low = low.clamp_min(0.0)
    constant = (weights * V.square()).sum(1, keepdim=True)
    inf_f = torch.full((), torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)
    best = None
    for z in range(L + 1):
        use = ((zlo_s <= z) & (zhi_s >= z)).to(COMPUTE_DTYPE)
        linear = torch.cumsum(lin_s * use, 1)
        quadratic = torch.cumsum(quad_s * use, 1)
        ok = finite & (quadratic > 0)
        cand_s = torch.minimum(torch.maximum(linear / quadratic.clamp_min(tiny), low), high)
        cand_obj = constant - 2.0 * cand_s * linear + cand_s.square() * quadratic
        cand_obj = torch.where(ok, cand_obj, inf_f)
        idx = torch.argmin(cand_obj, 1)
        scale = torch.gather(cand_s, 1, idx[:, None]).squeeze(1)
        any_ok = ok.any(1)
        scale = torch.where(any_ok, scale, torch.ones_like(scale))
        code = torch.round(V / scale[:, None]).clamp(-z, L - z).to(torch.int64)
        code = torch.where(any_ok[:, None], code, torch.zeros_like(code))
        recon = scale[:, None] * code.to(COMPUTE_DTYPE)
        obj = (weights * (recon - V).square()).sum(1)
        if best is None:
            best = [scale, code, recon, obj, torch.zeros_like(scale, dtype=torch.int64)]
            continue
        better = obj < best[3]
        best[0] = torch.where(better, scale, best[0])
        best[1] = torch.where(better[:, None], code, best[1])
        best[2] = torch.where(better[:, None], recon, best[2])
        best[3] = torch.where(better, obj, best[3])
        best[4] = torch.where(better, torch.full_like(best[4], z), best[4])
    return tuple(best)


_solve_wbbmils_zp_batch_perz = solve_wbbmils_zp_batch


# ---------------------------------------------------------------- integer-z Step 2: certified pruning of z
# For window z (positive v may use levels <= L - z, negative v levels <= z) and ANY scale s, each element's
# error is bounded below by something that needs no rounding sweep:
#     |v_i| <  s/2 (or its side has 0 levels) : it is rounded to 0           -> error = w_i v_i^2   (exact)
#     |v_i| >  cap_i * s                      : it is clipped to the top level -> error >= w_i (|v_i| - cap_i s)^2
# Summing gives LB_z(s) <= J(s, z) for every s. LB_z(s) = F(s) + G(s) with F a non-decreasing step function
# (jumps at s = 2|v_i|) and G non-increasing, so   min_s LB_z(s) = min_i [ F(2|v_i|^-) + G(2|v_i|) ]
# (plus the all-zero value): 128 closed-form evaluations from prefix sums of the sorted |v|, no sweep.
# A z whose bound is above an objective value already achieved by another z cannot be the argmin, so its
# exact sweep is skipped. Every z that is not skipped is solved by the original solve_wbbmils_range, so the
# result is the same argmin as the full enumeration (smallest z among exact ties, as in the original loop).
_ZPP = {"solved": 0, "possible": 0}
_ZPP_MARGIN = 1e-6


@torch.no_grad()
def _zp_lower_bounds(V, weights, L):
    """(rows, L+1) float64 lower bounds on min_s J(s, z), and (rows,) the all-zero objective sum w v^2."""
    a = V.abs().double(); w = weights.double()
    rows, gs = a.shape
    a_s, order = torch.sort(a, dim=1)                                  # ascending |v|
    w_s = torch.gather(w, 1, order)
    sign_s = torch.gather(torch.sign(V), 1, order)
    zero_col = torch.zeros((rows, 1), device=a.device, dtype=torch.float64)

    def suffix(x):                                                     # suffix[k] = sum of x over sorted positions >= k
        return torch.cat([torch.flip(torch.cumsum(torch.flip(x, [1]), 1), [1]), zero_col], 1)

    strictly_below = torch.searchsorted(a_s, a_s, right=False)         # #elements with |v| < |v_i|
    groups = []
    for sgn in (1.0, -1.0):
        m = (sign_s == sgn).double()
        e0, e1, e2 = w_s * m, w_s * m * a_s, w_s * m * a_s.square()
        prefix2 = torch.cat([zero_col, torch.cumsum(e2, 1)], 1)        # prefix2[k] = sum over sorted positions < k
        groups.append({"s0": suffix(e0), "s1": suffix(e1), "s2": suffix(e2), "total": e2.sum(1),
                       "zeroed": torch.gather(prefix2, 1, strictly_below)})
    clip = {}                                                          # (group, cap) -> G_cap(2|v_i|), cap = 1..L
    for cap in range(1, L + 1):
        t = 2.0 * cap * a_s
        k = torch.searchsorted(a_s, t, right=True)                     # elements with |v| > t start at sorted position k
        for gi, g in enumerate(groups):
            s0, s1, s2 = (torch.gather(g[name], 1, k) for name in ("s0", "s1", "s2"))
            clip[(gi, cap)] = (s2 - 2.0 * t * s1 + t.square() * s0).clamp_min(0.0)
    all_zero = groups[0]["total"] + groups[1]["total"]
    bounds = []
    for z in range(L + 1):
        lb = torch.zeros((rows, gs), device=a.device, dtype=torch.float64)
        for gi, cap in ((0, L - z), (1, z)):
            g = groups[gi]
            lb = lb + (g["total"][:, None] if cap == 0 else g["zeroed"] + clip[(gi, cap)])
        bounds.append(torch.minimum(lb.min(1).values, all_zero))
    return torch.stack(bounds, 1), all_zero


@torch.no_grad()
def solve_wbbmils_zp_batch_pruned(V, weights, bit_width):
    """Same (scale, p, reconstructed, objective, z) as solve_wbbmils_zp_batch; skips z certified non-optimal."""
    V = _as_compute_tensor(V); weights = _as_compute_tensor(weights)
    L = 2 ** int(bit_width) - 1
    rows, gs = V.shape
    lower, all_zero = _zp_lower_bounds(V, weights, L)
    slack = _ZPP_MARGIN * all_zero + torch.finfo(torch.float64).tiny
    scale = torch.ones(rows, device=DEVICE, dtype=COMPUTE_DTYPE)
    code = torch.zeros((rows, gs), device=DEVICE, dtype=torch.int64)
    recon = torch.zeros((rows, gs), device=DEVICE, dtype=COMPUTE_DTYPE)
    best_obj = torch.full((rows,), torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)
    best_z = torch.zeros(rows, device=DEVICE, dtype=torch.int64)
    done = torch.zeros((rows, L + 1), device=DEVICE, dtype=torch.bool)

    def evaluate(z, idx):
        if idx.numel() == 0:
            return
        s_z, p_z, r_z, o_z = solve_wbbmils_range(V[idx], weights[idx], -z, L - z)
        better = (o_z < best_obj[idx]) | ((o_z == best_obj[idx]) & (z < best_z[idx]))
        sel = idx[better]
        scale[sel] = s_z[better]; code[sel] = p_z[better]; recon[sel] = r_z[better]
        best_obj[sel] = o_z[better]; best_z[sel] = z
        done[idx, z] = True
        _ZPP["solved"] += int(idx.numel())

    _ZPP["possible"] += rows * (L + 1)
    # incumbent: the window whose negative/positive split matches the block's range (any z gives a valid one)
    top = V.clamp_min(0).amax(1).double(); bottom = (-V).clamp_min(0).amax(1).double()
    z0 = torch.round(L * bottom / (top + bottom).clamp_min(torch.finfo(torch.float64).tiny)).long().clamp(0, L)
    for z in range(L + 1):
        evaluate(z, torch.nonzero(z0 == z, as_tuple=False).squeeze(1))
    for z in sorted(range(L + 1), key=lambda t: abs(2 * t - L)):       # middle windows first: they tighten the incumbent
        need = (~done[:, z]) & (lower[:, z] <= best_obj.double() + slack)
        evaluate(z, torch.nonzero(need, as_tuple=False).squeeze(1))
    return scale, code, recon, best_obj, best_z


# ---------------------------------------------------------------- integer-z Step 2: certified z AND scale windows
# Same lower bound as the "pruned" mode, but used pointwise in s. On the grid interval [2|v|_(i-1), 2|v|_(i)) the
# bound is L_i = F(2|v|_(i)^-) + G(2|v|_(i)) <= J(s, z) for every s in that interval. With an objective value b
# that some window already achieves, every interval with L_i > b is dead: the optimum cannot have its scale there.
# For each (block, z) this leaves a scale window [s_lo, s_hi] (or nothing: z is skipped). Only the breakpoints
# inside the window are swept; the running sums at s_hi are known in closed form (element i sits at level
# min(cap_i, ceil(|v_i|/s_hi + 1/2) - 1)), so no breakpoint outside the window is ever built or sorted.
_ZPW = {"solved": 0, "possible": 0, "events": 0, "valid_events": 0.0}
_ZPW_SLACK = 2e-5
_ZPW_STRIDE = 4      # bound grid = every STRIDE-th sorted |v| (coarser = cheaper bound, wider windows)


@torch.no_grad()
def _zp_grid_bounds(V, weights, L):
    """edge: ascending grid of |v| (rows, P); grid[z]: (rows, P) lower bound of J(s, z) for s in
    [2 edge_(j-1), 2 edge_j); all_zero: sum w v^2 (the bound for s >= 2 max|v|)."""
    a = V.abs(); rows, gs = a.shape
    a_s, order = torch.sort(a, dim=1)
    w_s = torch.gather(weights, 1, order)
    sign_s = torch.gather(torch.sign(V), 1, order)
    zero_col = torch.zeros((rows, 1), device=a.device, dtype=a.dtype)
    below = torch.searchsorted(a_s, a_s, right=False)
    e2_all = w_s * a_s.square()
    groups = []
    for sgn in (1.0, -1.0):
        m = sign_s == sgn
        e0 = torch.where(m, w_s, zero_col); e1 = e0 * a_s; e2 = e1 * a_s
        suf = torch.cat([torch.flip(torch.cumsum(torch.flip(torch.stack([e0, e1, e2], 2), [1]), 1), [1]),
                         torch.zeros((rows, 1, 3), device=a.device, dtype=a.dtype)], 1)       # (rows, gs+1, 3)
        prefix2 = torch.cat([zero_col, torch.cumsum(e2, 1)], 1)
        groups.append({"suf": suf, "total": e2.sum(1, keepdim=True), "zeroed": torch.gather(prefix2, 1, below)})
    # grid points: every _ZPW_STRIDE-th sorted |v| (always including the largest). On [edge_(j-1), edge_j) the
    # zeroed part is bounded by its value at the left edge and the clipped part by its value at the right edge.
    pick = torch.arange(gs - 1, -1, -int(_ZPW_STRIDE), device=a.device).flip(0)
    edge = a_s[:, pick]                                                # (rows, P) ascending
    P = pick.numel()
    suf6 = torch.cat([groups[0]["suf"], groups[1]["suf"]], 2)          # (rows, gs+1, 6)
    clip = {}
    for cap in range(1, L + 1):
        t = 2.0 * cap * edge
        k = torch.searchsorted(a_s, t, right=True)[:, :, None].expand(rows, P, 6)
        m = torch.gather(suf6, 1, k)
        for gi in (0, 1):
            clip[(gi, cap)] = (m[:, :, 3 * gi + 2] - 2.0 * t * m[:, :, 3 * gi + 1]
                               + t.square() * m[:, :, 3 * gi]).clamp_min(0.0)
    for g in groups:                                                   # zeroed energy at the LEFT edge of interval j
        g["zeroed"] = torch.cat([zero_col, g["zeroed"][:, pick[:-1]]], 1)
    grid = []
    for z in range(L + 1):
        parts = [(groups[gi]["total"] if cap == 0 else groups[gi]["zeroed"] + clip[(gi, cap)])
                 for gi, cap in ((0, L - z), (1, z))]
        grid.append(parts[0] + parts[1])
    return edge, grid, e2_all.sum(1)


@torch.no_grad()
def _sweep_window(V, weights, qmin, qmax, s_lo, s_hi):
    """Exact min over s in [s_lo, s_hi] and integer codes in [qmin, qmax] of sum w (s q - V)^2.
    qmin, qmax, s_lo, s_hi are per-row tensors, so rows with different zero points share one call."""
    rows, gs = V.shape
    tiny = torch.finfo(COMPUTE_DTYPE).tiny
    a = V.abs()
    qmin_f = qmin.to(COMPUTE_DTYPE)[:, None]; qmax_f = qmax.to(COMPUTE_DTYPE)[:, None]
    cap = torch.where(V > 0, qmax_f, -qmin_f) * (V != 0)                               # levels available per element
    s_hi = s_hi.clamp_min(tiny)
    n0 = torch.minimum((torch.ceil(a / s_hi[:, None] + 0.5) - 1.0).clamp_min(0.0), cap)        # levels active at s_hi
    n1 = torch.minimum(torch.floor(a / s_lo[:, None].clamp_min(tiny) + 0.5), cap)              # levels active at s_lo
    n1 = torch.where((s_lo > 0)[:, None], n1, cap)
    n1 = torch.maximum(n1, n0)
    per_row = (n1 - n0).sum(1)
    if _ZPW_SPLIT is None or rows < 4096 or float(per_row.max()) <= 1.5 * float(per_row.mean()) + 16:
        return _sweep_window_core(V, weights, qmin_f, qmax_f, s_lo, s_hi, a, n0, n1)
    # rows with unusually many breakpoints are swept separately so they do not set the padding for everyone
    order = torch.argsort(per_row)
    cut = int(_ZPW_SPLIT * rows)
    out = None
    for idx in (order[:cut], order[cut:]):
        part = _sweep_window_core(V[idx], weights[idx], qmin_f[idx], qmax_f[idx], s_lo[idx], s_hi[idx],
                                  a[idx], n0[idx], n1[idx])
        if out is None:
            out = [torch.empty((rows,) + t.shape[1:], device=DEVICE, dtype=t.dtype) for t in part]
        for o, t in zip(out, part):
            o[idx] = t
    return tuple(out)


_ZPW_SPLIT = 0.9


@torch.no_grad()
def _sweep_window_core(V, weights, qmin_f, qmax_f, s_lo, s_hi, a, n0, n1):
    rows, gs = V.shape
    tiny = torch.finfo(COMPUTE_DTYPE).tiny
    wa = weights * a
    lin0 = (wa * n0).sum(1, keepdim=True); quad0 = (weights * n0.square()).sum(1, keepdim=True)
    span = n1 - n0
    M = int(span.max().item()) if rows else 0
    constant = (weights * V.square()).sum(1, keepdim=True)
    neg_inf = torch.full((), -torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)
    inf = torch.full((), torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)
    hi0 = s_hi[:, None]; lo_all = s_lo[:, None]
    if M > 0:
        # Breakpoints are generated directly in a compact (rows, K) layout: slot p of a row belongs to the
        # element whose cumulative level count first exceeds p, at level n0 + 1 + (p - slots before it).
        cum = torch.cumsum(span.to(torch.int64), 1)
        counts = cum[:, -1]
        K = int(counts.max().item())
        _ZPW["events"] += rows * K; _ZPW["valid_events"] += float(counts.sum().item())
        slot = torch.arange(K, device=DEVICE, dtype=torch.int64).unsqueeze(0).expand(rows, K).contiguous()
        elem = torch.searchsorted(cum, slot, right=True).clamp_max(gs - 1)
        packed = torch.gather(torch.stack([a, weights, n0, (cum - span.to(torch.int64)).to(COMPUTE_DTYPE)], 2), 1,
                              elem[:, :, None].expand(rows, K, 4))
        a_e, w_e = packed[:, :, 0], packed[:, :, 1]
        level = packed[:, :, 2] + 1.0 + (slot.to(COMPUTE_DTYPE) - packed[:, :, 3])
        in_row = slot < counts[:, None]
        high, order = torch.sort(torch.where(in_row, a_e / (level - 0.5), neg_inf), dim=1, descending=True)
        lin_ev = torch.gather(w_e * a_e, 1, order)
        quad_ev = torch.gather(w_e * (2.0 * level - 1.0), 1, order)
        ok = torch.isfinite(high)
        linear = lin0 + torch.cumsum(lin_ev * ok, 1)
        quadratic = quad0 + torch.cumsum(quad_ev * ok, 1)
        low = torch.maximum(torch.cat([high[:, 1:], neg_inf.expand(rows, 1)], 1), lo_all)   # last segment ends at s_lo
        cand_s = torch.minimum(torch.maximum(linear / quadratic.clamp_min(tiny), low), high)
        cand_obj = torch.where(ok, constant - 2.0 * cand_s * linear + cand_s.square() * quadratic, inf)
        first_low = torch.maximum(high[:, :1], lo_all)                                     # s_lo if the row has no event
    else:
        cand_s = torch.empty((rows, 0), device=DEVICE, dtype=COMPUTE_DTYPE); cand_obj = cand_s
        first_low = lo_all
    # segment above the first breakpoint: codes are the levels active at s_hi
    s_init = torch.minimum(torch.maximum(lin0 / quad0.clamp_min(tiny), first_low), hi0)
    obj_init = torch.where((quad0 > 0) & torch.isfinite(s_init),
                           constant - 2.0 * s_init * lin0 + s_init.square() * quad0, inf)
    cand_s = torch.cat([s_init, cand_s], 1); cand_obj = torch.cat([obj_init, cand_obj], 1)
    idx = torch.argmin(cand_obj, 1, keepdim=True)
    found = torch.isfinite(torch.gather(cand_obj, 1, idx)).squeeze(1)
    scale = torch.where(found, torch.gather(cand_s, 1, idx).squeeze(1), torch.ones((), device=DEVICE, dtype=COMPUTE_DTYPE))
    code = torch.maximum(torch.minimum(torch.round(V / scale[:, None]), qmax_f), qmin_f)
    code = torch.where(found[:, None], code, torch.zeros_like(code))
    recon = scale[:, None] * code
    return scale, code.to(torch.int64), recon, (weights * (recon - V).square()).sum(1)


_ZPW_PAIR_CHUNK = 65536


@torch.no_grad()
def solve_wbbmils_zp_batch_windowed(V, weights, bit_width):
    """Same minimizer as solve_wbbmils_zp_batch; sweeps only the (z, scale) regions not certified non-optimal."""
    V = _as_compute_tensor(V); weights = _as_compute_tensor(weights)
    L = 2 ** int(bit_width) - 1
    rows, gs = V.shape
    tiny = torch.finfo(COMPUTE_DTYPE).tiny
    a_s, grid, all_zero = _zp_grid_bounds(V, weights, L)
    grid = torch.stack(grid, 1)                                      # (rows, L+1, gs)
    slack = _ZPW_SLACK * all_zero + tiny
    top_edge = 2.0 * a_s                                             # interval i = [low_edge[i], top_edge[i])
    low_edge = torch.cat([torch.zeros((rows, 1), device=DEVICE, dtype=COMPUTE_DTYPE), top_edge[:, :-1]], 1)
    scale = torch.ones(rows, device=DEVICE, dtype=COMPUTE_DTYPE)
    code = torch.zeros((rows, gs), device=DEVICE, dtype=torch.int64)
    recon = torch.zeros((rows, gs), device=DEVICE, dtype=COMPUTE_DTYPE)
    best_obj = all_zero.clone()                                      # the all-zero block is always feasible
    best_z = torch.zeros(rows, device=DEVICE, dtype=torch.int64)
    _ZPW["possible"] += rows * (L + 1)

    # a feasible point to start from: uniform grid over the block's range, scale refitted for its codes
    top = V.clamp_min(0).amax(1); bottom = (-V).clamp_min(0).amax(1); span = top + bottom
    z0 = torch.round(L * bottom / span.clamp_min(tiny)).long().clamp(0, L)
    s0 = (span / L).clamp_min(tiny)
    p0 = torch.maximum(torch.minimum(torch.round(V / s0[:, None]), (L - z0)[:, None].to(COMPUTE_DTYPE)),
                       (-z0)[:, None].to(COMPUTE_DTYPE))
    den = (weights * p0.square()).sum(1)
    s_fit = torch.where(den > 0, (weights * p0 * V).sum(1) / den.clamp_min(tiny), s0)
    r0 = s_fit[:, None] * p0
    o0 = (weights * (r0 - V).square()).sum(1)
    use = (den > 0) & (s_fit > 0) & (o0 < best_obj)
    scale = torch.where(use, s_fit, scale); code = torch.where(use[:, None], p0.to(torch.int64), code)
    recon = torch.where(use[:, None], r0, recon); best_obj = torch.where(use, o0, best_obj)
    best_z = torch.where(use, z0, best_z)

    def sweep_pairs(row_idx, z_idx):
        """Sweep the (block, z) pairs whose bound leaves a live scale window; keep the best per block."""
        nonlocal scale, code, recon, best_obj, best_z
        for start in range(0, int(row_idx.numel()), _ZPW_PAIR_CHUNK):
            r = row_idx[start:start + _ZPW_PAIR_CHUNK]; z = z_idx[start:start + _ZPW_PAIR_CHUNK]
            alive = grid[r, z] <= (best_obj[r] + slack[r])[:, None]
            keep = alive.any(1)
            if not bool(keep.all()):
                r, z, alive = r[keep], z[keep], alive[keep]
            if r.numel() == 0:
                continue
            first = torch.argmax(alive.to(torch.int8), 1, keepdim=True)
            last = alive.shape[1] - 1 - torch.argmax(torch.flip(alive, [1]).to(torch.int8), 1, keepdim=True)
            s_lo = torch.gather(low_edge[r], 1, first).squeeze(1)
            s_hi = torch.gather(top_edge[r], 1, last).squeeze(1)
            s_p, c_p, r_p, o_p = _sweep_window(V[r], weights[r], -z, L - z, s_lo, s_hi)
            _ZPW["solved"] += int(r.numel())
            # best pair per block (smallest z among exact ties), then keep it if it beats the incumbent
            row_min = torch.full((rows,), torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)
            row_min = row_min.scatter_reduce(0, r, o_p, "amin", include_self=True)
            winner = o_p == row_min[r]
            z_min = torch.full((rows,), L + 1, device=DEVICE, dtype=torch.int64)
            z_min = z_min.scatter_reduce(0, r[winner], z[winner], "amin", include_self=True)
            winner = winner & (z == z_min[r])
            winner = winner & ((o_p < best_obj[r]) | ((o_p == best_obj[r]) & (z < best_z[r])))
            sel = r[winner]
            scale[sel] = s_p[winner]; code[sel] = c_p[winner]; recon[sel] = r_p[winner]
            best_obj[sel] = o_p[winner]; best_z[sel] = z[winner]

    all_rows = torch.arange(rows, device=DEVICE)
    sweep_pairs(all_rows, z0)                                        # the heuristic window first: tight incumbent
    alive_z = (grid <= (best_obj + slack)[:, None, None]).any(2)     # (rows, L+1): windows not certified worse
    alive_z[all_rows, z0] = False
    pairs = torch.nonzero(alive_z, as_tuple=False)
    if pairs.numel():
        sweep_pairs(pairs[:, 0], pairs[:, 1])
    return scale, code, recon, best_obj, best_z


# ---------------------------------------------------------------- integer-z Step 2: ADM-seeded exact search
# The windowed mode above prunes (block, z, scale) regions whose lower bound exceeds an incumbent. Here the
# incumbent comes from the alternating direction method (ADM) of JointQuant Sec. 2.4 on the real-shift problem
#     min_{s, t real, q in [0, L]}  sum w (s q - t - v)^2 ,
# run from several clip ratios. Its shift -t/s points at the optimal integer window (in tests the optimum was
# always floor or ceil of it); the ADM point is projected to the integer format (q - t, t integer) WITHOUT any
# sweep, those one or two windows are swept first, and the remaining windows are pruned against the result.
# The search, bounds and sweep are those of the windowed mode, so the result is the same exact minimizer.
# Fixes to the ADM as written: centered weighted least squares; when q is constant (rank 1) the scale is kept and
# the exact least-squares shift is used instead of the minimum-norm point (which gives s = 0 for q = 0 and then
# never moves again); each row stops when its q no longer changes.
_ZPA = {"rows": 0, "adm_passes": 0, "seed_optimal": 0, "pass1_pairs": 0, "pass2_pairs": 0}
ZPA_STARTS = 11            # clip ratios gamma in [0.5, 1]
ZPA_MAXIT = 30             # ADM iterations per start
ZPA_REFIT = 4              # scale refits when projecting to the integer format
_ZPA_ELEM_BUDGET = 1 << 26 # max starts x rows x group_size elements held at once
_ZPA_SMIN = 1e-30


@torch.no_grad()
def _adm_affine_multistart(V, weights, L):
    """Best (s, shift) per row over ZPA_STARTS starts of the ADM for min sum w (s q + c - v)^2, q in [0, L]."""
    rows, gs = V.shape
    tiny = torch.finfo(COMPUTE_DTYPE).tiny
    W = weights.sum(1).clamp_min(tiny)
    vbar = (weights * V).sum(1) / W
    Vc = V - vbar[:, None]
    lo, hi = V.amin(1), V.amax(1)
    mid, span = 0.5 * (lo + hi), hi - lo
    starts = max(1, int(ZPA_STARTS))
    gam = (torch.linspace(0.5, 1.0, starts, device=DEVICE, dtype=COMPUTE_DTYPE) if starts > 1
           else torch.ones(1, device=DEVICE, dtype=COMPUTE_DTYPE))
    best_obj = torch.full((rows,), torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)
    best_s = torch.ones(rows, device=DEVICE, dtype=COMPUTE_DTYPE)
    best_c = vbar.clone()
    per = max(1, int(_ZPA_ELEM_BUDGET) // max(rows * gs, 1))
    w3 = weights.unsqueeze(0)
    for k0 in range(0, starts, per):
        g = gam[k0:k0 + per].unsqueeze(1)                                         # (K, 1)
        s = (g * span.unsqueeze(0) / L).clamp_min(_ZPA_SMIN)                      # (K, rows)
        c = mid.unsqueeze(0) - s * (0.5 * L)
        q = ((V.unsqueeze(0) - c.unsqueeze(-1)) / s.unsqueeze(-1)).round_().clamp_(0, L)
        active = torch.ones_like(s, dtype=torch.bool)
        for it in range(int(ZPA_MAXIT)):
            qbar = (w3 * q).sum(-1) / W
            qc = q - qbar.unsqueeze(-1)
            sqq = (w3 * qc * qc).sum(-1)
            sqa = (w3 * qc * Vc.unsqueeze(0)).sum(-1)
            s_new = torch.where(sqq > 0, sqa / sqq.clamp_min(tiny), s)            # rank 1: keep the scale
            s_new = torch.where(s_new > _ZPA_SMIN, s_new, s)
            c_new = vbar.unsqueeze(0) - s_new * qbar                              # exact LS shift for that scale
            s = torch.where(active, s_new, s)
            c = torch.where(active, c_new, c)
            q_new = ((V.unsqueeze(0) - c.unsqueeze(-1)) / s.unsqueeze(-1)).round_().clamp_(0, L)
            changed = (q_new != q).any(-1) & active
            q = torch.where(active.unsqueeze(-1), q_new, q)
            active = changed
            _ZPA["adm_passes"] += 1
            if it % 3 == 2 and not bool(active.any()):
                break
        obj = (w3 * (s.unsqueeze(-1) * q + c.unsqueeze(-1) - V.unsqueeze(0)).square()).sum(-1)
        k = obj.argmin(0, keepdim=True)
        ob = obj.gather(0, k).squeeze(0)
        better = ob < best_obj
        best_obj = torch.where(better, ob, best_obj)
        best_s = torch.where(better, s.gather(0, k).squeeze(0), best_s)
        best_c = torch.where(better, c.gather(0, k).squeeze(0), best_c)
    return best_s, best_c


@torch.no_grad()
def _fit_intzp_window(V, weights, L, s, t):
    """Feasible point of window t (code p in [-t, L-t]) near scale s: alternate rounding and the LS scale."""
    tiny = torch.finfo(COMPUTE_DTYPE).tiny
    tf = t.to(COMPUTE_DTYPE).unsqueeze(1)
    s = s.clone()
    for _ in range(int(ZPA_REFIT)):
        p = (V / s.unsqueeze(1) + tf).round_().clamp_(0, L) - tf
        pp = (weights * p * p).sum(1)
        s_new = torch.where(pp > 0, (weights * p * V).sum(1) / pp.clamp_min(tiny), s)
        s = torch.where(s_new > _ZPA_SMIN, s_new, s)
    p = (V / s.unsqueeze(1) + tf).round_().clamp_(0, L) - tf
    recon = s.unsqueeze(1) * p
    return s, p.to(torch.int64), recon, (weights * (recon - V).square()).sum(1)


def _zp_take(st, rows_idx, z, s_p, c_p, r_p, o_p):
    """Keep, per block, the best of the incumbent and the candidates (smallest z among exact ties)."""
    nrows = st["obj"].shape[0]
    L1 = int(st["L"]) + 1
    row_min = torch.full((nrows,), torch.inf, device=DEVICE, dtype=COMPUTE_DTYPE)
    row_min = row_min.scatter_reduce(0, rows_idx, o_p, "amin", include_self=True)
    winner = o_p == row_min[rows_idx]
    z_min = torch.full((nrows,), L1, device=DEVICE, dtype=torch.int64)
    z_min = z_min.scatter_reduce(0, rows_idx[winner], z[winner], "amin", include_self=True)
    winner = winner & (z == z_min[rows_idx])
    winner = winner & ((o_p < st["obj"][rows_idx]) | ((o_p == st["obj"][rows_idx]) & (z < st["z"][rows_idx])))
    sel = rows_idx[winner]
    st["scale"][sel] = s_p[winner]; st["code"][sel] = c_p[winner]; st["recon"][sel] = r_p[winner]
    st["obj"][sel] = o_p[winner]; st["z"][sel] = z[winner]


def _zp_sweep_alive(st, V, weights, grid, slack, low_edge, top_edge, row_idx, z_idx):
    """Sweep the alive scale span of each (block, z) pair, as in the windowed mode, and keep the best."""
    L = int(st["L"])
    for start in range(0, int(row_idx.numel()), _ZPW_PAIR_CHUNK):
        r = row_idx[start:start + _ZPW_PAIR_CHUNK]; z = z_idx[start:start + _ZPW_PAIR_CHUNK]
        alive = grid[r, z] <= (st["obj"][r] + slack[r])[:, None]
        keep = alive.any(1)
        if not bool(keep.all()):
            r, z, alive = r[keep], z[keep], alive[keep]
        if r.numel() == 0:
            continue
        first = torch.argmax(alive.to(torch.int8), 1, keepdim=True)
        last = alive.shape[1] - 1 - torch.argmax(torch.flip(alive, [1]).to(torch.int8), 1, keepdim=True)
        s_lo = torch.gather(low_edge[r], 1, first).squeeze(1)
        s_hi = torch.gather(top_edge[r], 1, last).squeeze(1)
        s_p, c_p, r_p, o_p = _sweep_window(V[r], weights[r], -z, L - z, s_lo, s_hi)
        _ZPW["solved"] += int(r.numel())
        _zp_take(st, r, z, s_p, c_p, r_p, o_p)


@torch.no_grad()
def solve_wbbmils_zp_batch_admseed(V, weights, bit_width):
    """Same minimizer as solve_wbbmils_zp_batch (exact integer zero point), seeded by the ADM."""
    V = _as_compute_tensor(V); weights = _as_compute_tensor(weights)
    L = 2 ** int(bit_width) - 1
    rows, gs = V.shape
    tiny = torch.finfo(COMPUTE_DTYPE).tiny
    a_s, grid, all_zero = _zp_grid_bounds(V, weights, L)
    grid = torch.stack(grid, 1)                                      # (rows, L+1, P)
    slack = _ZPW_SLACK * all_zero + tiny
    top_edge = 2.0 * a_s
    low_edge = torch.cat([torch.zeros((rows, 1), device=DEVICE, dtype=COMPUTE_DTYPE), top_edge[:, :-1]], 1)
    st = {"L": L,
          "scale": torch.ones(rows, device=DEVICE, dtype=COMPUTE_DTYPE),
          "code": torch.zeros((rows, gs), device=DEVICE, dtype=torch.int64),
          "recon": torch.zeros((rows, gs), device=DEVICE, dtype=COMPUTE_DTYPE),
          "obj": all_zero.clone(),                                   # the all-zero block is always feasible
          "z": torch.zeros(rows, device=DEVICE, dtype=torch.int64)}
    _ZPW["possible"] += rows * (L + 1)
    _ZPA["rows"] += rows
    all_rows = torch.arange(rows, device=DEVICE)

    # 1. incumbent from the ADM, projected to the one or two integer windows next to its shift
    s_adm, c_adm = _adm_affine_multistart(V, weights, L)
    tau = -c_adm / s_adm
    tau = torch.where(torch.isfinite(tau), tau, torch.zeros_like(tau))
    t_lo = torch.floor(tau).clamp(0, L).to(torch.int64)
    t_hi = torch.ceil(tau).clamp(0, L).to(torch.int64)
    for t in (t_lo, t_hi):
        s_p, c_p, r_p, o_p = _fit_intzp_window(V, weights, L, s_adm, t)
        _zp_take(st, all_rows, t, s_p, c_p, r_p, o_p)
    seed_obj = st["obj"].clone()

    # 2. sweep those windows on their alive scale spans
    two = t_hi != t_lo
    r1 = torch.cat([all_rows, all_rows[two]]); z1 = torch.cat([t_lo, t_hi[two]])
    _ZPA["pass1_pairs"] += int(r1.numel())
    _zp_sweep_alive(st, V, weights, grid, slack, low_edge, top_edge, r1, z1)

    # 3. every other window that the bound cannot exclude
    alive_z = (grid <= (st["obj"] + slack)[:, None, None]).any(2)
    alive_z[all_rows, t_lo] = False
    alive_z[all_rows, t_hi] = False
    pairs = torch.nonzero(alive_z, as_tuple=False)
    _ZPA["pass2_pairs"] += int(pairs.shape[0])
    if pairs.numel():
        _zp_sweep_alive(st, V, weights, grid, slack, low_edge, top_edge, pairs[:, 0], pairs[:, 1])
    _ZPA["seed_optimal"] += int((seed_obj <= st["obj"] * (1 + 1e-6) + tiny).sum())
    return st["scale"], st["code"], st["recon"], st["obj"], st["z"]


@torch.no_grad()
def solve_wbbmils_zp_batch_admonly(V, weights, bit_width):
    """Integer zero point from the ADM alone, no exact sweep: the ADM point projected to the windows floor and
    ceil of its shift, best of the two (and of the all-zero block). Approximate; costs only the ADM."""
    V = _as_compute_tensor(V); weights = _as_compute_tensor(weights)
    L = 2 ** int(bit_width) - 1
    rows, gs = V.shape
    st = {"L": L,
          "scale": torch.ones(rows, device=DEVICE, dtype=COMPUTE_DTYPE),
          "code": torch.zeros((rows, gs), device=DEVICE, dtype=torch.int64),
          "recon": torch.zeros((rows, gs), device=DEVICE, dtype=COMPUTE_DTYPE),
          "obj": (weights * V.square()).sum(1),
          "z": torch.zeros(rows, device=DEVICE, dtype=torch.int64)}
    _ZPA["rows"] += rows
    all_rows = torch.arange(rows, device=DEVICE)
    s_adm, c_adm = _adm_affine_multistart(V, weights, L)
    tau = -c_adm / s_adm
    tau = torch.where(torch.isfinite(tau), tau, torch.zeros_like(tau))
    for t in (torch.floor(tau).clamp(0, L).to(torch.int64), torch.ceil(tau).clamp(0, L).to(torch.int64)):
        s_p, c_p, r_p, o_p = _fit_intzp_window(V, weights, L, s_adm, t)
        _zp_take(st, all_rows, t, s_p, c_p, r_p, o_p)
    return st["scale"], st["code"], st["recon"], st["obj"], st["z"]


# ---------------------------------------------------------------- periodic exact Step 2 (--zp-exact-every)
ZP_EXACT_EVERY = 1         # 1 = exact Step 2 every ADMM iteration (unchanged)
ZP_EXACT_WARM = 8          # exact on iterations 0..ZP_EXACT_WARM-1
ZP_CHEAP_WARM = False      # cheap rounds start s from the previous round (True) or the last exact solve (False)
_ZPE = {"k": 0, "prev": None, "exact": 0, "cheap": 0}
_project_step2_weighted_zp_exact = project_step2_weighted_zp
_admm_abq_diagH_norm_base = admm_abq_diagH_norm


def admm_abq_diagH_norm(*args, **kwargs):
    """Same as the engine's admm_abq_diagH_norm; resets the periodic Step-2 state for each layer solve."""
    _ZPE["k"] = 0
    _ZPE["prev"] = None
    try:
        return _admm_abq_diagH_norm_base(*args, **kwargs)
    finally:
        _ZPE["prev"] = None


def _zp_cheap_block(Vg, w, s, t, L):
    """Vg (..., gs, n), w (..., gs, 1), s/t (..., 1, n): fixed zero point t, round q, refit s twice."""
    tiny = torch.finfo(Vg.dtype).tiny
    live = s != 0
    for _ in range(2):
        p = (Vg / torch.where(live, s, torch.ones_like(s)) + t).round().clamp(0, L) - t
        pp = (w * p * p).sum(-2, keepdim=True)
        s_new = (w * p * Vg).sum(-2, keepdim=True) / pp.clamp_min(tiny)
        s = torch.where(live & (pp > 0) & (s_new * s > 0), s_new, s)
    p = (Vg / torch.where(live, s, torch.ones_like(s)) + t).round().clamp(0, L) - t
    p = torch.where(live, p, torch.zeros_like(p))
    return s, p, s * p


@torch.no_grad()
def _zp_cheap_step(V, group_slices, bit_widths, D_diag, S_prev, T_prev):
    """Step 2 with (scale, zero point) taken from the last exact solve. Same outputs as project_step2_weighted_zp."""
    V = _as_compute_tensor(V); D_diag = _as_compute_tensor(D_diag)
    bit_widths = normalize_bit_widths(bit_widths, len(group_slices))
    m, n = V.shape
    sizes = tuple(rows.stop - rows.start for rows in group_slices)
    if len(set(sizes)) == 1 and len(set(bit_widths)) == 1:
        G, gs = len(sizes), sizes[0]
        L = 2 ** int(bit_widths[0]) - 1
        s, p, r = _zp_cheap_block(V.reshape(G, gs, n), D_diag.reshape(G, gs, 1),
                                  S_prev.reshape(G, 1, n), T_prev.to(V.dtype).reshape(G, 1, n), L)
        return s.reshape(G, n).contiguous(), p.reshape(m, n).to(torch.int64), r.reshape(m, n), T_prev
    scales = torch.empty_like(S_prev)
    integer = torch.empty((m, n), device=V.device, dtype=torch.int64)
    reconstructed = torch.empty_like(V)
    for gi, (rows, bits) in enumerate(zip(group_slices, bit_widths)):
        s, p, r = _zp_cheap_block(V[rows], D_diag[rows][:, None], S_prev[gi][None, :],
                                  T_prev[gi].to(V.dtype)[None, :], 2 ** int(bits) - 1)
        scales[gi] = s[0]; integer[rows] = p.to(torch.int64); reconstructed[rows] = r
    return scales, integer, reconstructed, T_prev


def project_step2_weighted_zp_periodic(V, group_slices, bit_widths, D_diag):
    """Exact Step 2 on iterations < ZP_EXACT_WARM and every ZP_EXACT_EVERY-th after; cheap fixed-(s, t) step otherwise."""
    k = _ZPE["k"]; _ZPE["k"] = k + 1
    every, warm = max(1, int(ZP_EXACT_EVERY)), int(ZP_EXACT_WARM)
    if every == 1 or _ZPE["prev"] is None or k < warm or (k - warm) % every == 0:
        out = _project_step2_weighted_zp_exact(V, group_slices, bit_widths, D_diag)
        _ZPE["prev"] = (out[0].clone(), out[3].clone())
        _ZPE["exact"] += 1
        return out
    _ZPE["cheap"] += 1
    out = _zp_cheap_step(V, group_slices, bit_widths, D_diag, *_ZPE["prev"])
    if ZP_CHEAP_WARM:
        _ZPE["prev"] = (out[0].clone(), _ZPE["prev"][1])        # next cheap round starts from this scale
    return out


# ---------------------------------------------------------------- self-test: Gram path == raw-activation path
def gram_selftest():
    torch.manual_seed(0)
    T, m, n, mu, nu, bits = 4096, 192, 40, 0.65, 1.05, 3
    X = torch.randn(T, m, device=DEVICE, dtype=COMPUTE_DTYPE) * (torch.rand(m, device=DEVICE) * 3 + 0.1)
    Xt = X + 0.1 * torch.randn_like(X)
    W = 0.05 * torch.randn(m, n, device=DEVICE, dtype=COMPUTE_DTYPE) + 0.01
    raw = ABQProblem(W=W, X=X, X_tilde=Xt, mu=mu, nu=nu)
    X64, Xt64 = X.double(), Xt.double()
    gram = GramProblem(W, Xt64.T @ Xt64, Xt64.T @ X64, X64.T @ X64, mu, nu, T)
    rel = lambda a, b: float((torch.as_tensor(a).double() - torch.as_tensor(b).double()).abs().max()
                             / torch.as_tensor(b).double().abs().max().clamp_min(1e-300))
    Q = W + 0.01 * torch.randn_like(W)
    errs = {"objective": rel(abq_objective(gram, Q)[0], abq_objective(raw, Q)[0]),
            "fidelity": rel(abq_objective(gram, Q)[1], abq_objective(raw, Q)[1]),
            "column_objectives": rel(_abq_column_objectives(gram, Q), _abq_column_objectives(raw, Q)),
            "relative_data_residual": rel(relative_data_residual(gram, Q), relative_data_residual(raw, Q))}
    hg, lg, tg, cg = compute_abq_quadratic(gram)
    hr, lr, tr, cr = compute_abq_quadratic(raw)
    errs.update(hessian=rel(hg, hr), linear=rel(lg, lr), target_energy=rel(tg.square().sum(), tr.square().sum()),
                continuous=rel(cg, cr))
    for key, value in errs.items():
        print(f"  {key:<24s} max rel diff = {value:.2e}")
        assert value < 1e-3, key
    groups = uniform_group_sizes(m, 64)
    for zp in (None, "int", "offset"):
        a = admm_abq_diagH_norm(raw, groups, bits, max_iter=30, zero_point=zp)
        b = admm_abq_diagH_norm(gram, groups, bits, max_iter=30, zero_point=zp)
        agree = float((a.integer == b.integer).float().mean())
        gap = abs(a.best_objective - b.best_objective) / abs(a.best_objective)
        print(f"  solver zero_point={str(zp):<6s} objective raw={a.best_objective:.6e} gram={b.best_objective:.6e} "
              f"rel gap={gap:.1e}  identical codes={agree:.2%}")
        assert gap < 1e-2
    print("  Gram self-test passed")
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen3-4B", help="label used in the output (any name)")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--wt2-dir", default=None, help="dir with train-/test-00000-of-00001.parquet (wikitext-2-raw-v1)")
    ap.add_argument("--c4-dir", default=None, help="dir with en/c4-train.00000-of-01024.json.gz and "
                                                   "en/c4-validation.00000-of-00008.json.gz")
    ap.add_argument("--cal-dataset", default="c4", choices=["c4", "wikitext2"])
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", default="wikitext2,c4",
                    help="comma list from {wikitext2, c4} (test) and {wikitext2_val, c4_val} (tuning)")
    ap.add_argument("--val-chunks", type=int, default=128, help="windows in the held-out C4 tuning set")
    ap.add_argument("--nu-rel", type=float, default=None,
                    help="scale-free regularizer: nu^2 = NU_REL * mean(diag H) per linear (overrides --nu)")
    ap.add_argument("--eval-seqlen", type=int, default=2048)
    ap.add_argument("--c4-window", default="legacy", choices=["legacy", "upstream"],
                    help="legacy = your Quant_ADMM datautils.py randint(0, L-seqlen); upstream = IST-DASLab L-seqlen-1")
    ap.add_argument("--fast-tokenizer", action="store_true", help="GPTQ uses use_fast=False; this switches to fast")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--methods", default="diagH,zp,hybrid",
                    help="comma list from {diagH, zp, hybrid, gptq, gptq_sym}; 'none' = dense only")
    ap.add_argument("--no-fp16", action="store_true", help="skip the dense (unquantized) PPL")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--max-iter", type=int, default=80, help="September runs: 80")
    ap.add_argument("--mu", type=float, default=0.65, help="target mix: Y=(1-mu)XW+mu*X~W; 1.0 = GPTQ target")
    ap.add_argument("--nu", type=float, default=1.05, help="regularizer nu^2||W_hat-W||^2")
    ap.add_argument("--eps-rel", type=float, default=1e-7,
                    help="ADMM relative stopping tolerance; September runs used 1e-7 (i.e. always max-iter)")
    ap.add_argument("--percdamp", type=float, default=0.01, help="GPTQ damping (official default 0.01)")
    ap.add_argument("--act-order", default="on", choices=["on", "off"], help="GPTQ activation ordering")
    ap.add_argument("--static-groups", action="store_true", help="GPTQ static groups (with act-order)")
    ap.add_argument("--offload-fp", action="store_true",
                    help="keep the FP model in RAM and move one layer at a time to the GPU (for 8B models on 40 GB)")
    ap.add_argument("--zp-profile", action="store_true", help="time the parts of the ADMM solve (adds GPU syncs)")
    ap.add_argument("--zp-sweep", choices=("perz", "shared", "pruned", "windowed", "admseed", "admonly"), default="perz",
                    help="integer-z Step 2: perz = original (all z), shared = one sort for all z, "
                         "pruned = skip the z whose closed-form lower bound certifies they are not optimal, "
                         "windowed = prune z and scale ranges, admseed = windowed with an ADM incumbent, "
                         "admonly = ADM projected to the integer format, no exact search (approximate)")
    ap.add_argument("--zpa-starts", type=int, default=11, help="admseed: ADM starts (clip ratios in [0.5, 1])")
    ap.add_argument("--zpa-maxit", type=int, default=30, help="admseed: ADM iterations per start")
    ap.add_argument("--zp-exact-every", type=int, default=1,
                    help="exact Step 2 every m-th ADMM iteration (after the warm-up); 1 = every iteration")
    ap.add_argument("--zp-exact-warm", type=int, default=8, help="exact Step 2 on the first w ADMM iterations")
    ap.add_argument("--zp-cheap-warm", action="store_true",
                    help="cheap rounds start the scale from the previous round instead of the last exact solve")
    ap.add_argument("--token-scale", type=float, default=32768.0,
                    help="rescale statistics to this many tokens (default 32768 = 32x1024); 0 = raw sums")
    ap.add_argument("--sequential", default="true", choices=["true", "layer"],
                    help="true = September/GPTQ true-sequential order [k,v,q],[o],[up,gate],[down]; "
                         "layer = ABQ10_24 notebook order (all inputs captured before the block is quantized)")
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--hybrid-int-linears", default=None)
    ap.add_argument("--step2-chunk-rows", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-only", action="store_true", help="build calibration/eval data, print digests, exit")
    ap.add_argument("--gram-selftest", action="store_true", help="check Gram path == raw-activation path, exit")
    ap.add_argument("--notebook", default=str(Path(__file__).resolve().with_name("ABQ10_24.ipynb")))
    args = ap.parse_args()

    methods = set() if args.methods.strip().lower() == "none" else {m.strip() for m in args.methods.split(",") if m.strip()}
    if methods - set(METHOD_FLAGS):
        ap.error(f"unknown method(s) {sorted(methods - set(METHOD_FLAGS))}; choose from {sorted(METHOD_FLAGS)}")
    evals = [e.strip() for e in args.eval.split(",") if e.strip()]
    if set(evals) - {"wikitext2", "c4", "wikitext2_val", "c4_val"}:
        ap.error("--eval accepts wikitext2, c4, wikitext2_val, c4_val")

    nb_path = Path(args.notebook).resolve()
    cells = {c.get("id"): "".join(c["source"]) for c in json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"}
    os.chdir(nb_path.parent)
    module = types.ModuleType("abq10_24")
    sys.modules["abq10_24"] = module
    g = module.__dict__

    def run(cell_id):
        exec(compile(cells[cell_id], f"ABQ10_24:{cell_id}", "exec"), g)

    run("abq1024-1")
    run("abq1024-2")
    exec(compile(PATCH_SRC, "ABQ_gptq_aligned_run:patch", "exec"), g)
    g["C4_WINDOW_OFFSET"] = 0 if args.c4_window == "legacy" else 1
    g["TRUE_SEQUENTIAL"] = args.sequential == "true"
    g["TOKEN_SCALE"] = args.token_scale
    g["NU_REL"] = args.nu_rel
    g["VAL_CHUNKS"] = int(args.val_chunks)
    g["OFFLOAD_FP"] = bool(args.offload_fp)
    g["ZP_SWEEP"] = args.zp_sweep
    g["solve_wbbmils_zp_batch"] = {"perz": g["_solve_wbbmils_zp_batch_perz"],
                                   "shared": g["solve_wbbmils_zp_batch_shared"],
                                   "pruned": g["solve_wbbmils_zp_batch_pruned"],
                                   "windowed": g["solve_wbbmils_zp_batch_windowed"],
                                   "admseed": g["solve_wbbmils_zp_batch_admseed"],
                                   "admonly": g["solve_wbbmils_zp_batch_admonly"]}[args.zp_sweep]
    g["ZPA_STARTS"] = int(args.zpa_starts)
    g["ZPA_MAXIT"] = int(args.zpa_maxit)
    g["ZP_EXACT_EVERY"] = int(args.zp_exact_every)
    g["ZP_EXACT_WARM"] = int(args.zp_exact_warm)
    g["ZP_CHEAP_WARM"] = bool(args.zp_cheap_warm)
    if args.zp_exact_every > 1:
        g["project_step2_weighted_zp"] = g["project_step2_weighted_zp_periodic"]
    g["GPTQ_SETTINGS"].update(percdamp=float(args.percdamp), actorder=args.act_order == "on",
                              static_groups=bool(args.static_groups))
    if args.gram_selftest:
        g["gram_selftest"]()
        return
    if args.step2_chunk_rows is not None:
        g["STEP2_CHUNK_ROWS"] = int(args.step2_chunk_rows)

    if not args.model_path or not args.wt2_dir:
        ap.error("--model-path and --wt2-dir are required")
    if (("c4" in evals or "c4_val" in evals) or args.cal_dataset == "c4") and not args.c4_dir:
        ap.error("--c4-dir is required for C4 calibration or C4 evaluation")
    torch = g["torch"]
    model_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    cal = {"model_path": Path(args.model_path).expanduser(), "wt2_dir": Path(args.wt2_dir).expanduser(),
           "c4_dir": Path(args.c4_dir).expanduser() if args.c4_dir else None, "dataset": args.cal_dataset,
           "nsamples": args.nsamples, "seqlen": args.seqlen, "seed": args.seed, "eval": evals,
           "eval_seqlen": args.eval_seqlen, "use_fast": bool(args.fast_tokenizer)}
    if args.data_only:
        g["build_aligned_data"](cal)
        return

    config_src = cells["abq1024-4"]                    # config defaults, without the trailing OPT-125M build call
    config_src = config_src[:config_src.rindex("build_wm_config()")]
    exec(compile(config_src, "ABQ10_24:abq1024-4", "exec"), g)
    g["WM_REGISTRY"][args.model] = {"model_path": str(cal["model_path"]), "data_dir": str(cal["wt2_dir"]),
                                    "model_dtype": model_dtype, "relative": False}
    overrides = {"WM_MODEL": args.model, "WM_MODEL_PATH": str(cal["model_path"]), "WM_DATA_DIR": str(cal["wt2_dir"]),
                 "RUN_FP16": not args.no_fp16, "MAX_LAYERS": args.max_layers, "WM_BITS": args.bits,
                 "WM_GROUP_SIZE": args.group_size, "WM_CAL_NSAMPLES": args.nsamples, "WM_CAL_SEQLEN": args.seqlen,
                 "WM_EVAL_SEQLEN": args.eval_seqlen, "WM_MAX_EVAL": None,
                 "RESULTS_PATH": args.out or f"ABQ_gptqprotocol_{args.model}_W{args.bits}g{args.group_size}.json"}
    overrides.update({flag: name in methods for name, flag in METHOD_FLAGS.items()})
    overrides["WM_MAX_ITER"] = args.max_iter
    if args.hybrid_int_linears:
        overrides["HYBRID_INT_LINEARS"] = tuple(x.strip() for x in args.hybrid_int_linears.split(",") if x.strip())
    g.update(overrides)
    print("\n--- GPTQ-protocol overrides applied ---")
    g["build_wm_config"]()
    g["WM_CONFIG"]["eps_rel"] = float(args.eps_rel)
    g["WM_CONFIG"]["mu"] = float(args.mu); g["WM_CONFIG"]["nu"] = float(args.nu)
    print(f"mu={args.mu:g}  nu={args.nu:g}  nu_rel={args.nu_rel}  zp_sweep={args.zp_sweep}{'(starts=%d)' % args.zpa_starts if args.zp_sweep in ('admseed', 'admonly') else ''}  zp_exact_every={args.zp_exact_every}(warm={args.zp_exact_warm}, cheap_s={'previous round' if args.zp_cheap_warm else 'last exact'})  eps_rel={args.eps_rel:g}  sequential={args.sequential}  c4_window={args.c4_window}  token_scale={args.token_scale}")
    prof = {}
    if args.zp_profile:
        import time as _time

        def _timed(name):
            inner = g[name]

            def wrapper(*a, **k):
                g["_synchronize"](); t0 = _time.perf_counter()
                out = inner(*a, **k)
                g["_synchronize"](); rec = prof.setdefault(name, [0.0, 0]); rec[0] += _time.perf_counter() - t0; rec[1] += 1
                return out
            g[name] = wrapper
        for _name in ("admm_abq_diagH_norm", "project_step2_weighted_zp", "solve_wbbmils_range", "_zp_lower_bounds",
                      "solve_wbbmils_zp_batch_shared", "abq_objective", "compute_abq_quadratic",
                      "_zp_grid_bounds", "_sweep_window", "_sweep_window_core", "solve_wbbmils_zp_batch_windowed",
                      "_adm_affine_multistart", "_fit_intzp_window", "solve_wbbmils_zp_batch_admseed",
                      "solve_wbbmils_zp_batch_admonly"):
            _timed(_name)
        _eigh = torch.linalg.eigh

        def _eigh_timed(*a, **k):
            g["_synchronize"](); t0 = _time.perf_counter(); out = _eigh(*a, **k)
            g["_synchronize"](); rec = prof.setdefault("eigh", [0.0, 0]); rec[0] += _time.perf_counter() - t0; rec[1] += 1
            return out
        torch.linalg.eigh = _eigh_timed
        if args.zp_sweep in ("shared", "windowed", "admseed", "admonly"):
            g["solve_wbbmils_zp_batch"] = g["solve_wbbmils_zp_batch_" + args.zp_sweep]
    g["run_gptq_aligned"](cal, model_dtype)
    zpe = g["_ZPE"]
    if zpe["exact"] + zpe["cheap"]:
        print(f"\nStep 2 calls: exact {zpe['exact']}, cheap fixed-(s, z) {zpe['cheap']}")
    if args.zp_profile:
        print("\n--- ADMM time breakdown (seconds, calls) ---")
        for name, (sec, calls) in sorted(prof.items(), key=lambda kv: -kv[1][0]):
            print(f"  {name:<32s}{sec:10.1f}{calls:10d}")
        zpp = g["_ZPP"]
        if zpp["possible"]:
            print(f"  pruned mode solved {zpp['solved'] / zpp['possible']:.3f} of all (block, z) pairs")
        zpw = g["_ZPW"]
        if zpw["possible"]:
            print(f"  windowed mode swept {zpw['solved'] / zpw['possible']:.3f} of all (block, z) pairs, "
                  f"{zpw['valid_events'] / max(zpw['solved'], 1):.0f} breakpoints per sweep "
                  f"({zpw['events'] / max(zpw['solved'], 1):.0f} with padding)")
        zpa = g["_ZPA"]
        if zpa["rows"]:
            print(f"  admseed: ADM seed already optimal in {zpa['seed_optimal'] / zpa['rows']:.3f} of blocks; "
                  f"pairs swept per block: seed windows {zpa['pass1_pairs'] / zpa['rows']:.2f}, "
                  f"others {zpa['pass2_pairs'] / zpa['rows']:.2f}; ADM passes {zpa['adm_passes']}")


if __name__ == "__main__":
    main()
