"""Train the SACS diffusion backbone or molecular-fingerprint surrogate."""
# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="component", required=True)
    d = sub.add_parser("diffusion", help="train the text-conditioned denoiser")
    f = sub.add_parser("surrogate", help="fit the fingerprint and auxiliary similarity heads")
    for s in (d, f):
        s.add_argument("--dataset", choices=("chebi", "pubchem"), required=True)
        s.add_argument("--assets", type=Path, required=True,
                       help="extracted Zenodo core directory containing data/ and weights/")
        s.add_argument("--output", type=Path, required=True, help="new run directory")
        s.add_argument("--seed", type=int, default=1)
        s.add_argument("--check", action="store_true", help="check input paths and exit before loading models")
    d.add_argument("--stage1", type=Path, required=True, help="MolCA stage-1 checkpoint")
    d.add_argument("--graphcl", type=Path, required=True, help="graphcl_80.pth from the publisher")
    d.add_argument("--scibert-dir", type=Path, help="local allenai/scibert_scivocab_uncased model directory")
    d.add_argument("--epochs", type=positive, default=1000)
    f.add_argument("--steps", type=positive, default=3000)
    f.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return p.parse_args()


def asset_paths(a):
    root = a.assets.expanduser().resolve()
    if a.component == "surrogate":
        c = root / "data" / "cache" / a.dataset
        return {"train_cache": c / "train.npz", "dual_latents": c / "dual_latents.npz",
                "dual_shift_csv": c / "per_molecule_shift.csv"}
    v = root / "data" / "vocab" / a.dataset
    p = root / "data" / "processed" / a.dataset
    return {"batches": p / "tensors-0.pkl", "vocab": v / "vocab.txt",
            "fragments": v / "fragment.txt", "vae": root / "weights" / (a.dataset + "_vae.50"),
            "stage1": a.stage1.expanduser().resolve(), "graphcl": a.graphcl.expanduser().resolve()}


def fit_diffusion(a, files, out):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Diffusion training needs a CUDA device. Surrogate training also supports CPU.")
    os.environ["SACS_GRAPHCL_WEIGHTS"] = str(files["graphcl"])
    if a.scibert_dir:
        os.environ["SACS_SCIBERT"] = str(a.scibert_dir.expanduser().resolve())
    # The pretrained modules and historical graph pickles use these module names.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "backbone"))
    from model.blip2_stage1 import Blip2Stage1
    from poly_hgraph.vocab import PairVocab, common_atom_vocab
    from poly_hgraph.mol_graph import MolGraph
    from poly_hgraph.dataset import DataFolder
    from poly_hgraph.hgnn_clip import HierVAE
    from backbone.denoiser import CausalDiffusionModel
    from backbone.diffusion import GaussianDiffusion
    from backbone.trainer import Trainer

    pretrained = Blip2Stage1.load_from_checkpoint(str(files["stage1"])).cuda()
    graph = pretrained.blip2qformer
    with files["vocab"].open(encoding="utf-8") as stream:
        entries = [line.strip().split() for line in stream]
    with files["fragments"].open(encoding="utf-8") as stream:
        MolGraph.load_fragments([line.strip() for line in stream])
    settings = SimpleNamespace(
        vocab=PairVocab(entries), atom_vocab=common_atom_vocab, rnn_type="LSTM",
        hidden_size=250, embed_size=250, depthT=20, depthG=20, dropout=0.0,
        diterT=1, diterG=5, latent_size=24, graph_hidden=graph.graph_proj.out_features,
        text_hidden=graph.graph_proj.out_features, normalize_latent=False,
        resume_training=False, seed=a.seed, epochs=a.epochs, latent_path="consistent_ln",
    )
    vae = HierVAE(settings)
    vae.ln_graph, vae.graph_proj, vae.encoder = graph.ln_graph, graph.graph_proj, graph.graph_encoder
    vae.load_state_dict(torch.load(str(files["vae"])))
    vae.latent_path = "consistent_ln"
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    batches = DataFolder(str(files["batches"].parent), 20)
    if len(batches) == 0:
        raise ValueError("No training batches found.")
    name = "cad_ar" if a.dataset == "chebi" else "cad_pubchem"
    network = CausalDiffusionModel(input_size=16, patch_size=1, latent_channels=1,
                                   hidden_size=24, num_cond_tokens=8 if a.dataset == "chebi" else 16,
                                   depth=8, num_heads=4).cuda()
    diffusion = GaussianDiffusion(network, timesteps=100, sampling_timesteps=50, loss_type="l2",
                                  beta_schedule="linear", p2_loss_weight_gamma=0, objective="pred_x0",
                                  ddim_sampling_eta=1, class_unconditional_prob=0.1, ar_step_decay=1.0).cuda()
    steps = a.epochs * len(batches)
    trainer = Trainer(settings, diffusion, batches, batches, None, vae,
                      train_batch_size=20, eval_batch_size=20, gradient_accumulate_every=1,
                      train_lr=0.001, train_num_steps=steps, lr_schedule="cosine", num_warmup_steps=1000,
                      ema_update_every=1, ema_decay=0.9999, adam_betas=(0.9, 0.999), adam_weight_decay=1e-5,
                      save_and_sample_every=min(1500, steps), num_samples=1000, results_folder=str(out),
                      amp=False, mixed_precision="no", experiment_name=name, dif_model_name=name)
    print("Training {} for {} updates; checkpoint: {}".format(name, steps, out / (name + ".pt")), flush=True)
    trainer.train()


def main():
    a = parse()
    files = asset_paths(a)
    missing = [str(v) for v in files.values() if not v.is_file()]
    if a.component == "diffusion" and a.scibert_dir and not a.scibert_dir.expanduser().is_dir():
        missing.append(str(a.scibert_dir))
    if missing:
        raise SystemExit("Missing training inputs:\n  " + "\n  ".join(missing))
    if a.component == "diffusion":
        # DataFolder iterates every entry in the processed directory as a pickle.
        unexpected = [p.name for p in files["batches"].parent.iterdir() if p.suffix != ".pkl" or not p.is_file()]
        if unexpected:
            raise SystemExit("Keep only the archived training .pkl files in the batch directory: " + ", ".join(unexpected))
    if a.check:
        print("Input paths verified: {} / {} ({} files). No training started.".format(a.dataset, a.component, len(files)))
        return
    out = a.output.expanduser().resolve()
    if out.exists():
        raise SystemExit("Choose a new output directory: " + str(out))
    out.mkdir(parents=True, exist_ok=False)
    if a.component == "diffusion":
        fit_diffusion(a, files, out)
    else:
        import torch
        from surrogate.train import train_surrogates
        torch.set_num_threads(2)
        config = {"seed": a.seed, "device": a.device, "paths": {k: str(v) for k, v in files.items()}}
        train_surrogates(config, out, steps=a.steps, batch_size=512)


if __name__ == "__main__":
    main()
