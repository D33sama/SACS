# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import aligned_raw, fingerprints, read_cache, text_neighbors
from .models import FingerprintNet, QualityNet


def cosine_labels(bits, left, right):
    a, b = bits[left], bits[right]
    dot = (a * b).sum(-1)
    return dot / (a.sum(-1) * b.sum(-1)).sqrt().clamp_min(1.0)


def sample_pairs(length, neighbors, batch_size, generator, device):
    i = torch.randint(length, (batch_size,), generator=generator, device=device)
    random_j = torch.randint(length, (batch_size,), generator=generator, device=device)
    offset = torch.randint(neighbors.shape[1], (batch_size,), generator=generator, device=device)
    near_j = neighbors[i, offset]
    branch = torch.rand(batch_size, generator=generator, device=device)
    j = torch.where(branch < 0.2, i, torch.where(branch < 0.65, near_j, random_j))
    return i, j


def sample_latent(mu_raw, lv_raw, mu_ln, lv_ln, index, generator):
    choose_raw = torch.rand(len(index), generator=generator, device=index.device) < 0.5
    mu = torch.where(choose_raw[:, None], mu_raw[index], mu_ln[index])
    logvar = torch.where(choose_raw[:, None], lv_raw[index], lv_ln[index])
    noise = torch.randn(mu.shape, generator=generator, device=index.device)
    return mu + (0.5 * logvar).exp() * noise


def fp_loss(logits, target):
    probabilities = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    intersection = (probabilities * target).sum(-1)
    dice = 1.0 - (2 * intersection + 1) / (
        probabilities.sum(-1) + target.sum(-1) + 1)
    return bce + 0.5 * dice.mean()


def rank_auc(truth, score):
    truth = np.asarray(truth, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1, dtype=np.float64)
    return float((ranks[truth].sum() - positives * (positives + 1) / 2) /
                 (positives * negatives))


def evaluate_proxy(quality, fingerprint, val, val_mac, val_morgan, neighbors, device):
    quality.eval(); fingerprint.eval()
    rng = torch.Generator(device=device).manual_seed(60219)
    text = torch.as_tensor(val["text"], device=device)
    mu = torch.as_tensor(val["mu"], device=device)
    mac = torch.as_tensor(val_mac, dtype=torch.float32, device=device)
    mor = torch.as_tensor(val_morgan, dtype=torch.float32, device=device)
    near = torch.as_tensor(neighbors, dtype=torch.long, device=device)
    score_parts, target_parts, self_parts = [], [], []
    pred_fp_parts, true_fp_parts = [], []
    with torch.no_grad():
        for _ in range(20):
            i, j = sample_pairs(len(text), near, 512, rng, device)
            target = cosine_labels(mac, i, j)
            score = quality(text[i], mu[j])
            score_parts.append(score.cpu().numpy())
            target_parts.append(target.cpu().numpy())
            self_parts.append((i == j).cpu().numpy())
            predicted = torch.sigmoid(fingerprint(mu[j]))
            pred_fp_parts.append(predicted.cpu().numpy())
            true_fp_parts.append(mor[j].cpu().numpy())
    scores = np.concatenate(score_parts)
    targets = np.concatenate(target_parts)
    self_pair = np.concatenate(self_parts)
    nonself = ~self_pair
    quality_auc = rank_auc(targets[nonself] >= 0.5, scores[nonself])
    quality_mae = float(np.mean(np.abs(scores[nonself] - targets[nonself])))
    predicted_fp = np.concatenate(pred_fp_parts)
    true_fp = np.concatenate(true_fp_parts)
    fp_brier = float(np.mean((predicted_fp - true_fp) ** 2))
    # Pairwise structural-distance validation uses non-identical molecules.
    p1, p2 = predicted_fp[0::2], predicted_fp[1::2]
    t1, t2 = true_fp[0::2], true_fp[1::2]
    pred_inter = (p1 * p2).sum(-1)
    true_inter = (t1 * t2).sum(-1)
    pred_sim = pred_inter / np.maximum(p1.sum(-1) + p2.sum(-1) - pred_inter, 1e-6)
    true_sim = true_inter / np.maximum(t1.sum(-1) + t2.sum(-1) - true_inter, 1e-6)
    rank_pred = np.argsort(np.argsort(pred_sim)).astype(np.float64)
    rank_true = np.argsort(np.argsort(true_sim)).astype(np.float64)
    structural_spearman = float(np.corrcoef(rank_pred, rank_true)[0, 1])
    return {"quality_auc_nonself": quality_auc, "quality_mae_nonself": quality_mae,
            "fingerprint_brier": fp_brier, "pair_tanimoto_spearman": structural_spearman,
            "quality_positive_fraction_nonself": float(np.mean(targets[nonself] >= 0.5))}


def train_surrogates(config, output_dir, steps=3000, batch_size=512):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(config["device"])
    paths = config["paths"]
    all_train = read_cache(paths["train_cache"])
    all_raw_mu, all_raw_logvar, alignment_error = aligned_raw(
        all_train, paths["dual_latents"], paths["dual_shift_csv"])
    all_mac, all_morgan = fingerprints(
        all_train["smiles"], output_dir / "train_fingerprints.npz")
    # The external 3301-condition validation cache has text and molecules but
    # intentionally no posterior. Hold out 10% of *training* molecules for
    # proxy diagnostics; external validation remains untouched for generation.
    order = np.random.default_rng(seed + 9001).permutation(len(all_train["ids"]))
    holdout_count = max(1000, int(round(0.1 * len(order))))
    val_index = np.sort(order[:holdout_count])
    train_index = np.sort(order[holdout_count:])
    train = {key: value[train_index] for key, value in all_train.items()}
    val = {key: value[val_index] for key, value in all_train.items()}
    raw_mu, raw_logvar = all_raw_mu[train_index], all_raw_logvar[train_index]
    train_mac, train_morgan = all_mac[train_index], all_morgan[train_index]
    val_mac, val_morgan = all_mac[val_index], all_morgan[val_index]
    (output_dir / "proxy_split.json").write_text(json.dumps({
        "seed": seed + 9001, "train_ids": train["ids"].tolist(),
        "holdout_ids": val["ids"].tolist()}, sort_keys=True) + "\n", encoding="utf-8")
    print("Training molecules", len(train["ids"]), "validation molecules", len(val["ids"]),
          "alignment max error", alignment_error, flush=True)
    train_near = text_neighbors(train["text"], device=str(device))
    val_near = text_neighbors(val["text"], device=str(device))
    z_all = np.concatenate((raw_mu, train["mu"]), axis=0)
    z_mean = z_all.mean(axis=0).astype(np.float32)
    z_std = z_all.std(axis=0).astype(np.float32).clip(0.1)
    quality = QualityNet(z_mean, z_std).to(device)
    fingerprint = FingerprintNet(z_mean, z_std).to(device)
    optimizer = torch.optim.AdamW(list(quality.parameters()) + list(fingerprint.parameters()),
                                  lr=2e-4, weight_decay=1e-4)
    text = torch.as_tensor(train["text"], device=device)
    mac = torch.as_tensor(train_mac, dtype=torch.float32, device=device)
    mor = torch.as_tensor(train_morgan, dtype=torch.float32, device=device)
    mu_raw = torch.as_tensor(raw_mu, device=device)
    lv_raw = torch.as_tensor(raw_logvar, device=device)
    mu_ln = torch.as_tensor(train["mu"], device=device)
    lv_ln = torch.as_tensor(train["logvar"], device=device)
    near = torch.as_tensor(train_near, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed + 17)
    best = float("inf")
    started = time.time()
    log_path = output_dir / "train_metrics.jsonl"
    with open(log_path, "w", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            quality.train(); fingerprint.train()
            i, j = sample_pairs(len(text), near, batch_size, generator, device)
            z = sample_latent(mu_raw, lv_raw, mu_ln, lv_ln, j, generator)
            target = cosine_labels(mac, i, j)
            predicted = quality(text[i], z)
            weight = 1.0 + 2.0 * ((target >= 0.35) & (target < 0.85)).float()
            quality_loss = (weight * (predicted - target).square()).mean()
            fingerprint_loss = fp_loss(fingerprint(z), mor[j])
            loss = quality_loss + 0.2 * fingerprint_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(quality.parameters()) +
                                           list(fingerprint.parameters()), 1.0)
            optimizer.step()
            if step % 100 == 0 or step == 1 or step == steps:
                record = {"step": step, "steps": steps, "loss": float(loss),
                          "quality_loss": float(quality_loss),
                          "fingerprint_loss": float(fingerprint_loss),
                          "elapsed_seconds": round(time.time() - started, 1)}
                if step % 500 == 0 or step == steps:
                    diagnostic = evaluate_proxy(quality, fingerprint, val, val_mac,
                                                val_morgan, val_near, device)
                    record.update(diagnostic)
                    criterion = diagnostic["quality_mae_nonself"] + \
                        0.1 * max(0.0, 0.3 - diagnostic["pair_tanimoto_spearman"])
                    if criterion < best:
                        best = criterion
                        torch.save({"step": step, "quality": quality.state_dict(),
                                    "fingerprint": fingerprint.state_dict(),
                                    "diagnostic": diagnostic, "config": config},
                                   output_dir / "surrogates_best.pt")
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(record, sort_keys=True), flush=True)
    return output_dir / "surrogates_best.pt"
