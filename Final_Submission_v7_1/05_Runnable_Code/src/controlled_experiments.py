"""Controlled follow-up experiments for PI-CLAW.

Repairs the confounds found in the v5 benchmark (see docs/protocol.md):
  data    collect training and validation scenes
  segnet  train the shared segmentation network
  train   train the visibility models for one training seed
  offline held-out prediction error of the trained models
  run     evaluate one shard of a study on held-out scenes (append-only CSV, resumable)

Studies:
  matched   every policy uses the same stopping rule, crossed with both grasp routines
  stop      the same policies with the stricter 0.80 stopping rule
  nooverhead  the three overhead cameras are unavailable
  cal/absent  empty scenes, used to calibrate and to test the abort rule
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from .config import CAMERA_SPECS, MIRROR_POSE_MAP, ExperimentConfig
from .energy_meter import RealEmbodiedEnergyMeter
from .models import CupBoxSegNet, PICLAWWorldModel, SimpleMLPVisibilityPredictor
from .policies import PolicyAblationFlags, run_episode

TEST_SEEDS = tuple(range(101, 111))
STRATA = ("low", "moderate", "high")
SIDE_VIEWS = (0, 1, 2, 4, 5)

# name -> (use_phys_prior, use_gru, ensemble_size)
WORLD_MODELS = {"full": (True, True, 5), "nophys": (False, True, 5), "nogru": (True, False, 5), "m1": (True, True, 1)}

# label -> (policy key, world model, uses a learned visibility model)
POLICIES = {
    "AlwaysTop": ("B_AlwaysTop", "full", False),
    "Random": ("C_RandomView", "full", False),
    "GeomRay": ("D_GeomRayNBV", "full", False),
    "MLP": ("F_MLP_CostGate", "full", True),
    "Greedy": ("G_GreedyNBV", "full", True),
    "PICLAW": ("H_PICLAW_Ours", "full", True),
    "PICLAW_noGRU": ("H_PICLAW_Ours", "nogru", True),
    "PICLAW_noPhys": ("H_PICLAW_Ours", "nophys", True),
    "PICLAW_M1": ("H_PICLAW_Ours", "m1", True),
}


def study_jobs(study: str):
    """Yield (label, grasp_mode, stop_vis, allowed_views, needs every training seed)."""
    if study == "matched":
        for grasp in ("adaptive", "single"):
            for lab in ("AlwaysTop", "Random", "GeomRay", "MLP", "Greedy", "PICLAW"):
                yield lab, grasp, 0.58, None
    elif study == "stop":
        for lab in ("GeomRay", "MLP", "Greedy", "PICLAW"):
            yield lab, "adaptive", 0.80, None
    elif study == "nooverhead":
        for lab in ("Random", "GeomRay", "MLP", "Greedy", "PICLAW", "PICLAW_noGRU", "PICLAW_noPhys", "PICLAW_M1"):
            yield lab, "adaptive", 0.58, SIDE_VIEWS
    elif study in ("cal", "absent"):
        for views in (None, SIDE_VIEWS):
            for lab in ("GeomRay", "MLP", "PICLAW"):
                yield lab, "adaptive", 0.58, views
    else:
        raise ValueError(study)


def scenes_for(study: str, n_per_seed: int, n_objects: int):
    if study == "cal":
        return [(0, 1_550_000 + i, "missing", 0) for i in range(100)]
    if study == "absent":
        return [(s, 1_900_000 + (s - 101) * 1000 + k, "missing", 0) for s in TEST_SEEDS for k in range(n_per_seed)]
    per = n_per_seed // 3
    return [
        (s, s * 10_000 + j * 200 + i, st, i % n_objects)
        for s in TEST_SEEDS for j, st in enumerate(STRATA) for i in range(per)
    ]


def make_env(sim_backend: str):
    import gymnasium as gym

    os.environ.setdefault("HIDDENCUP_ALLOW_PROCEDURAL", "1")  # this study uses the built-in objects
    from .env_maniskill import register_hidden_cup_lab_v5

    register_hidden_cup_lab_v5()
    return gym.make(
        "HiddenCupLab-v5", num_envs=1, obs_mode="rgb+depth+segmentation",
        control_mode="pd_ee_delta_pose", render_mode="rgb_array", sim_backend=sim_backend,
    )


def new_world_model(cfg: ExperimentConfig, name: str) -> PICLAWWorldModel:
    phys, gru, ens = WORLD_MODELS[name]
    return PICLAWWorldModel(len(CAMERA_SPECS), cfg.latent_dim, cfg.hidden_dim, cfg.phys_prior_dim, ens, phys, gru)


def train_world_model(d, cfg, device, name: str, epochs: int, batch_size: int = 64) -> PICLAWWorldModel:
    """Same loss, optimiser and augmentation as `benchmark_runner.train_piclaw_model`, with the
    loop over the eight candidate poses batched so that it runs on a CPU."""
    phys, _, ens = WORLD_MODELS[name]
    model = new_world_model(cfg, name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_p = len(CAMERA_SPECS)
    mirror = torch.tensor(MIRROR_POSE_MAP, device=device)
    mirror_phys = torch.cat([mirror, mirror + n_p])
    n, T = d["seq_x"].shape[:2]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb, pb = d["seq_x"][idx].to(device).float(), d["seq_p"][idx].to(device)
            phb, yv, ye = d["seq_phys"][idx].to(device).float(), d["y_vis"][idx].to(device), d["y_exist"][idx].to(device)
            if torch.rand(1).item() < 0.5:
                xb, pb, phb, yv = torch.flip(xb, dims=[-1]), mirror[pb], phb[:, :, mirror_phys], yv[:, mirror]
            b = len(idx)
            pose = model.pose_emb.weight.unsqueeze(0).expand(b, -1, -1)
            h, loss_vis, loss_ex = None, 0.0, 0.0
            for t in range(T):
                h = model.step_belief(xb[:, t], pb[:, t], phb[:, t], h)
                inp = [h.unsqueeze(1).expand(-1, n_p, -1), pose]
                if phys:
                    inp.append(torch.stack([phb[:, t, :n_p], phb[:, t, n_p:]], dim=-1))
                inp = torch.cat(inp, dim=-1)
                for head in model.vis_heads:
                    w = (torch.rand(b, device=device) < 0.85).float() if ens > 1 else torch.ones(b, device=device)
                    err = (torch.sigmoid(head(inp)).squeeze(-1) - yv) ** 2
                    loss_vis = loss_vis + (err * w[:, None]).sum() / w.sum().clamp(min=1.0)
                ex_in = torch.cat([h, model.phys_enc(phb[:, t])], dim=-1) if phys else h
                loss_ex = loss_ex + (0.4 if t == 0 else 1.0) * F.binary_cross_entropy_with_logits(model.exist_head(ex_in).squeeze(-1), ye)
            loss = loss_vis / (T * ens * n_p) + 0.15 * loss_ex / (0.4 + max(T - 1, 1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    return model.eval()


def cmd_data(args, cfg, device):
    from .benchmark_runner import collect_multistep_dataset, set_global_seed

    if os.path.exists(os.path.join(args.ckpt, "wm_data.pt")):
        print("wm_data.pt exists, skipping")
        return
    set_global_seed(42)
    env = make_env(args.sim_backend)
    tr = collect_multistep_dataset(env, args.n_train, cfg, seed_offset=10000)
    va = collect_multistep_dataset(env, args.n_val, cfg, seed_offset=30000)
    env.close()
    keys = ("seq_x", "seq_p", "seq_phys", "y_vis", "y_exist")
    torch.save({"tr": {k: tr[k] for k in keys}, "va": {k: va[k] for k in keys}}, os.path.join(args.ckpt, "wm_data.pt"))


def cmd_segnet(args, cfg, device):
    """Train the shared segmentation network on two views per scene: the front view and one other."""
    import json

    from .benchmark_runner import evaluate_segnet_heldout, set_global_seed, train_segnet

    if os.path.exists(os.path.join(args.ckpt, "segnet.pt")):
        print("segnet.pt exists, skipping")
        return
    d = torch.load(os.path.join(args.ckpt, "wm_data.pt"), weights_only=True)

    def frames(part):
        x = d[part]["seq_x"][::2, :2].flatten(0, 1).float()  # one trajectory per scene, first two views
        return x[:, :4], x[:, 4:]

    set_global_seed(42)
    net = train_segnet(*frames("tr"), device, epochs=args.seg_epochs)
    xv, yv = frames("va")
    res = evaluate_segnet_heldout(net, xv, yv, ["all"] * len(xv), device)
    print(res["overall_object"], flush=True)
    with open(os.path.join(args.ckpt, "segnet_val.json"), "w") as f:
        json.dump(res, f, indent=2)
    torch.save(net.state_dict(), os.path.join(args.ckpt, "segnet.pt"))


def cmd_train(args, cfg, device):
    from .benchmark_runner import set_global_seed, train_mlp_baseline

    d = torch.load(os.path.join(args.ckpt, "wm_data.pt"), weights_only=True, mmap=True)["tr"]
    out = os.path.join(args.ckpt, f"seed{args.train_seed}")
    os.makedirs(out, exist_ok=True)
    for name in args.models:
        path = os.path.join(out, f"{name}.pt")
        if os.path.exists(path):
            continue
        t0 = time.time()
        set_global_seed(args.train_seed)
        if name == "mlp":
            model = train_mlp_baseline(d["seq_x"], d["seq_p"], d["y_vis"], d["y_exist"], device, epochs=args.epochs)
        else:
            model = train_world_model(d, cfg, device, name, args.epochs)
        torch.save(model.state_dict(), path)
        print(f"seed {args.train_seed} {name} trained in {time.time() - t0:.0f}s", flush=True)


def cmd_offline(args, cfg, device):
    """Held-out prediction error of every trained model, one JSON file per training seed."""
    import json

    from .benchmark_runner import evaluate_world_model_ablations

    va = torch.load(os.path.join(args.ckpt, "wm_data.pt"), weights_only=True)["va"]
    for ts in args.train_seeds:
        def load(m, name):
            m.load_state_dict(torch.load(os.path.join(args.ckpt, f"seed{ts}", f"{name}.pt"), map_location=device, weights_only=True))
            return m.to(device).eval()

        models = {n: load(new_world_model(cfg, n), n) for n in WORLD_MODELS}
        res = evaluate_world_model_ablations(models, load(SimpleMLPVisibilityPredictor(), "mlp"), va, device)
        with open(os.path.join(args.out, f"offline_seed{ts}.json"), "w") as f:
            json.dump(res, f, indent=2)


def cmd_run(args, cfg, device):
    def load(m, path):
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return m.to(device).eval()

    segnet = load(CupBoxSegNet(), os.path.join(args.ckpt, "segnet.pt"))
    env = make_env(args.sim_backend)
    meter = RealEmbodiedEnergyMeter(cfg.p_idle_w, cfg.drive_eff, cfg.winding_r_coeff)
    scenes = scenes_for(args.study, args.n_per_seed, env.unwrapped.n_seen_objects)

    todo = []
    for lab, grasp, stop, views in study_jobs(args.study):
        if args.labels and lab not in args.labels:
            continue
        seeds = args.train_seeds if POLICIES[lab][2] else args.train_seeds[:1]
        todo += [(lab, grasp, stop, views, ts, sc) for ts in seeds for sc in scenes]
    todo = todo[args.shard::args.n_shards]

    path = os.path.join(args.out, f"{args.study}_{'-'.join(args.labels) if args.labels else 'all'}_{args.shard}of{args.n_shards}.csv")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            lines = f.readlines()
        columns = lines[0].count(",") if lines else 0
        keep = [ln for ln in lines if ln.endswith("\n") and ln.count(",") == columns]  # drop a row cut off by a disconnect
        with open(path, "w") as f:
            f.writelines(keep)
        with open(path) as f:
            done = {(r["label"], r["grasp_mode"], r["view_set"], r["train_seed"], r["scene_seed"]) for r in csv.DictReader(f)}
    cache, t0, k = {}, time.time(), 0
    no_abort = PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=False)
    with open(path, "a", newline="") as f:
        writer = None
        for lab, grasp, stop, views, ts, (es, ss, st, oi) in todo:
            view_set = "all" if views is None else "side"
            if (lab, grasp, view_set, str(ts), str(ss)) in done:
                continue
            method, wm_name, _ = POLICIES[lab]
            learned = POLICIES[lab][2]
            if not learned:
                cache[ts, wm_name] = cache[ts] = None
            elif cache.get((ts, wm_name)) is None:
                cache[ts, wm_name] = load(new_world_model(cfg, wm_name), os.path.join(args.ckpt, f"seed{ts}", f"{wm_name}.pt"))
            if learned and cache.get(ts) is None:
                cache[ts] = load(SimpleMLPVisibilityPredictor(), os.path.join(args.ckpt, f"seed{ts}", "mlp.pt"))
            cfg.grasp_mode, cfg.stop_vis, cfg.allowed_views = grasp, stop, views
            log = run_episode(env, segnet, cache[ts, wm_name], cache[ts], meter, cfg, device, method, ts, es, ss, st, oi, ablation=no_abort)
            row = {"study": args.study, "label": lab, "view_set": view_set, "stop_vis": stop, **asdict(log)}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerow(row)
            k += 1
            if k % 50 == 0:
                f.flush()
                print(f"{args.study} shard {args.shard}: {k + len(done)}/{len(todo)} ({(time.time() - t0) / k:.2f}s per episode)", flush=True)
    env.close()
    print(f"{args.study} shard {args.shard}: complete", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["data", "segnet", "train", "offline", "run"])
    ap.add_argument("--ckpt", default="checkpoints_controlled")
    ap.add_argument("--out", default="results_controlled")
    ap.add_argument("--study", default="matched")
    ap.add_argument("--train-seed", type=int, default=42)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", default=[*WORLD_MODELS, "mlp"])
    ap.add_argument("--n-train", type=int, default=900)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--seg-epochs", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-per-seed", type=int, default=30)
    ap.add_argument("--labels", nargs="*", help="only run these policies")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--v5-arm", action="store_true", help="use the v5 arm motion, without the three corrections")
    args = ap.parse_args()
    cfg = ExperimentConfig()
    if args.v5_arm:
        cfg.fit_gripper = cfg.start_at_view0 = False
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.ckpt, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    cuda = torch.cuda.is_available()
    args.sim_backend = "gpu" if cuda else "cpu"
    {"data": cmd_data, "segnet": cmd_segnet, "train": cmd_train, "offline": cmd_offline, "run": cmd_run}[args.command](args, cfg, torch.device("cuda" if cuda else "cpu"))


if __name__ == "__main__":
    main()
