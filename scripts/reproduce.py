#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "launch_experiment.py"
DEFAULT_WANDB_ENTITY = "anonymous"
DEFAULT_WANDB_PROJECT = "paper_reproduction"


EXPERIMENTS: Dict[str, Dict[str, object]] = {
    "cwq_dplus_r6i3_25x25": {
        "dataset": "cwq",
        "variant": "dplus",
        "latent_reasoning": True,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 25,
        "phase2_epochs": 25,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "CWQ main experiment: D+ / r6i3 / 25+25.",
        "reference_checkpoint": "paper/checkpoints/cwq_dplus_r6i3_25x25/best_checkpoint.pt",
    },
    "cwq_dplus_nolatent_r6i3_25x25": {
        "dataset": "cwq",
        "variant": "dplus",
        "latent_reasoning": False,
        "hidden_size": 0,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 25,
        "phase2_epochs": 25,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "CWQ no-latent control: D+ backbone / r6i3 / 25+25.",
        "reference_checkpoint": "",
    },
    "cwq_dplus_wide_nolatent_r6i3_25x25": {
        "dataset": "cwq",
        "variant": "dplus",
        "latent_reasoning": False,
        "hidden_size": 531,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 25,
        "phase2_epochs": 25,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "CWQ approximate parameter-matched no-latent control: D+ backbone / hidden=531 / r6i3 / 25+25.",
        "reference_checkpoint": "",
    },
    "cwq_dplus_strict_nolatent_r6i3_25x25": {
        "dataset": "cwq",
        "variant": "dplus",
        "latent_reasoning": False,
        "global_gate": False,
        "logit_global_fusion": False,
        "hidden_size": 0,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 25,
        "phase2_epochs": 25,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "CWQ strict no-z control: D+ backbone with latent, global gate, and score fusion disabled / r6i3 / 25+25.",
        "reference_checkpoint": "",
    },
    "cwq_dplus_strict_wide_nolatent_r6i3_25x25": {
        "dataset": "cwq",
        "variant": "dplus",
        "latent_reasoning": False,
        "global_gate": False,
        "logit_global_fusion": False,
        "hidden_size": 549,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 25,
        "phase2_epochs": 25,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "CWQ strict parameter-matched no-z control: no latent/gate/fusion, hidden=549 / r6i3 / 25+25.",
        "reference_checkpoint": "",
    },
    "cwq_dplus_resetz_r6i3_25x25": {
        "dataset": "cwq",
        "variant": "dplus",
        "latent_reasoning": True,
        "latent_persistence_mode": "reset_question",
        "hidden_size": 0,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 25,
        "phase2_epochs": 25,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "CWQ non-persistent latent control: D+ latent modules with z reset to the question at each recursive step / r6i3 / 25+25.",
        "reference_checkpoint": "",
    },
    "cwq_d_recurrent_r6i3_25x25": {
        "dataset": "cwq",
        "variant": "d",
        "latent_reasoning": True,
        "hidden_size": 0,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 25,
        "phase2_epochs": 25,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "CWQ recurrent-latent control: D / r6i3 / 25+25.",
        "reference_checkpoint": "",
    },
    "webqsp_dplus_r6i3_35x35": {
        "dataset": "webqsp",
        "variant": "dplus",
        "latent_reasoning": True,
        "hidden_size": 0,
        "model_impl": "trm_hier6",
        "recursion_steps": 6,
        "instructions": 3,
        "phase1_epochs": 35,
        "phase2_epochs": 35,
        "phase1_early_stop": False,
        "phase2_early_stop": False,
        "phase1_max_nodes": 2048,
        "phase1_max_edges": 8192,
        "phase2_max_nodes": 2048,
        "phase2_max_edges": 8192,
        "description": "WebQSP main experiment: D+ / r6i3 / 35+35.",
        "reference_checkpoint": "paper/checkpoints/webqsp_dplus_r6i3_35x35/best_checkpoint.pt",
    },
}


SUITES: Dict[str, List[str]] = {
    "cwq_attribution": [
        "cwq_dplus_nolatent_r6i3_25x25",
        "cwq_d_recurrent_r6i3_25x25",
        "cwq_dplus_r6i3_25x25",
    ],
    "cwq_parameter_matched": [
        "cwq_dplus_wide_nolatent_r6i3_25x25",
        "cwq_dplus_r6i3_25x25",
    ],
    "cwq_strict_parameter_matched": [
        "cwq_dplus_strict_wide_nolatent_r6i3_25x25",
        "cwq_dplus_r6i3_25x25",
    ],
    "cwq_persistence": [
        "cwq_dplus_nolatent_r6i3_25x25",
        "cwq_dplus_resetz_r6i3_25x25",
        "cwq_dplus_r6i3_25x25",
    ],
    "cwq_full_review": [
        "cwq_dplus_strict_nolatent_r6i3_25x25",
        "cwq_dplus_strict_wide_nolatent_r6i3_25x25",
        "cwq_dplus_nolatent_r6i3_25x25",
        "cwq_dplus_wide_nolatent_r6i3_25x25",
        "cwq_dplus_resetz_r6i3_25x25",
        "cwq_d_recurrent_r6i3_25x25",
        "cwq_dplus_r6i3_25x25",
    ],
}


def _variant_path_tag(variant: str) -> str:
    return "Dplus" if str(variant).strip().lower() == "dplus" else "D"


def _resolve_python(explicit: str) -> str:
    return explicit or sys.executable


def _quote(parts: List[str]) -> str:
    out: List[str] = []
    for part in parts:
        text = str(part)
        out.append(f'"{text}"' if any(ch.isspace() for ch in text) else text)
    return " ".join(out)


def _run(cmd: List[str], *, dry_run: bool) -> None:
    print(f"[run] {_quote(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def _common_args(
    *,
    exp_id: str,
    exp: Dict[str, object],
    mode: str,
    run_tag: str,
    wandb_mode: str,
    wandb_project: str,
    wandb_entity: str,
) -> List[str]:
    args = [
        "--dataset",
        str(exp["dataset"]),
        "--mode",
        mode,
        "--variant",
        str(exp["variant"]),
        "--model-impl",
        str(exp["model_impl"]),
        "--recursion-steps",
        str(exp["recursion_steps"]),
        "--instructions",
        str(exp["instructions"]),
        "--latent-reasoning-enabled" if bool(exp.get("latent_reasoning", True)) else "--no-latent-reasoning",
        "--latent-persistence-mode",
        str(exp.get("latent_persistence_mode", "persistent")),
        "--global-gate-enabled" if bool(exp.get("global_gate", True)) else "--no-global-gate",
        "--logit-global-fusion-enabled"
        if bool(exp.get("logit_global_fusion", True))
        else "--no-logit-global-fusion",
        "--run-tag",
        run_tag,
        "--wandb-mode",
        wandb_mode,
        "--wandb-project",
        wandb_project,
        "--wandb-entity",
        wandb_entity,
        "--wandb-group",
        f"paper-{exp_id}",
    ]
    if int(exp.get("hidden_size", 0)) > 0:
        args.extend(["--hidden-size", str(int(exp["hidden_size"]))])
    return args


def _phase2_ckpt_dir(exp: Dict[str, object], run_tag: str) -> Path:
    dataset = str(exp["dataset"])
    model_impl = str(exp["model_impl"])
    variant_tag = _variant_path_tag(str(exp["variant"]))
    return REPO_ROOT / "trm_agent" / "ckpt" / f"{dataset}_{model_impl}_rearev_{variant_tag}_phase2_{run_tag}"


def _reference_ckpt_path(exp: Dict[str, object]) -> Path:
    return REPO_ROOT / str(exp["reference_checkpoint"])


def _resolve_epoch(exp: Dict[str, object], key: str, override: int) -> int:
    return int(override) if int(override) > 0 else int(exp[key])


def _default_run_tag(exp_id: str, exp: Dict[str, object], phase1_epochs: int, phase2_epochs: int) -> str:
    if phase1_epochs == int(exp["phase1_epochs"]) and phase2_epochs == int(exp["phase2_epochs"]):
        return exp_id
    return f"{exp_id}_p{phase1_epochs}x{phase2_epochs}"


def _parse_seeds(raw: str) -> List[int]:
    seeds: List[int] = []
    for item in str(raw or "").replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        seeds.append(int(item))
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def _suite_run_tag(prefix: str, exp_id: str, exp: Dict[str, object], phase1_epochs: int, phase2_epochs: int, seed: int) -> str:
    base = _default_run_tag(exp_id, exp, phase1_epochs, phase2_epochs)
    if str(prefix).strip():
        base = f"{str(prefix).strip()}_{base}"
    return f"{base}_seed{int(seed)}"


def _prepare(python_bin: str, dataset: str, dry_run: bool, extra_args: List[str]) -> None:
    cmd = [python_bin, str(LAUNCHER), "--dataset", dataset, "--mode", "prepare", *extra_args]
    _run(cmd, dry_run=dry_run)


def _train(
    python_bin: str,
    exp_id: str,
    exp: Dict[str, object],
    run_tag: str,
    wandb_mode: str,
    wandb_project: str,
    wandb_entity: str,
    dry_run: bool,
    extra_args: List[str],
    seed: int,
    phase1_epochs: int,
    phase2_epochs: int,
) -> None:
    cmd = [
        python_bin,
        str(LAUNCHER),
        *_common_args(
            exp_id=exp_id,
            exp=exp,
            mode="train",
            run_tag=run_tag,
            wandb_mode=wandb_mode,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
        ),
        "--phase1-epochs",
        str(phase1_epochs),
        "--phase2-epochs",
        str(phase2_epochs),
        "--phase1-max-nodes",
        str(exp["phase1_max_nodes"]),
        "--phase1-max-edges",
        str(exp["phase1_max_edges"]),
        "--phase2-max-nodes",
        str(exp["phase2_max_nodes"]),
        "--phase2-max-edges",
        str(exp["phase2_max_edges"]),
        "--seed",
        str(seed),
        "--phase1-early-stop-enabled" if exp["phase1_early_stop"] else "--no-phase1-early-stop",
        "--phase2-early-stop-enabled" if exp["phase2_early_stop"] else "--no-phase2-early-stop",
        *extra_args,
    ]
    _run(cmd, dry_run=dry_run)


def _test_best(
    python_bin: str,
    exp_id: str,
    exp: Dict[str, object],
    run_tag: str,
    metric: str,
    wandb_mode: str,
    wandb_project: str,
    wandb_entity: str,
    dry_run: bool,
    extra_args: List[str],
    seed: int,
    phase2_epochs: int,
    dump_predictions: bool = False,
) -> None:
    cmd = [
        python_bin,
        str(LAUNCHER),
        *_common_args(
            exp_id=exp_id,
            exp=exp,
            mode="test-best",
            run_tag=run_tag,
            wandb_mode=wandb_mode,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
        ),
        "--metric",
        metric,
        "--phase2-epochs",
        str(phase2_epochs),
        "--seed",
        str(seed),
        "--ckpt-dir",
        str(_phase2_ckpt_dir(exp, run_tag)),
    ]
    if dump_predictions:
        dump_path = REPO_ROOT / "paper" / "results" / "predictions" / f"{run_tag}_test_best_{metric}.jsonl"
        cmd.extend(["--eval-dump-jsonl", str(dump_path)])
    cmd.extend(extra_args)
    _run(cmd, dry_run=dry_run)


def _run_suite(
    *,
    suite_id: str,
    python_bin: str,
    seeds: List[int],
    phase1_epochs_override: int,
    phase2_epochs_override: int,
    metric: str,
    run_tag_prefix: str,
    wandb_mode: str,
    wandb_project: str,
    wandb_entity: str,
    dry_run: bool,
    train_enabled: bool,
    test_enabled: bool,
    dump_predictions: bool,
    extra_args: List[str],
) -> None:
    exp_ids = SUITES[suite_id]
    for seed in seeds:
        for exp_id in exp_ids:
            exp = EXPERIMENTS[exp_id]
            phase1_epochs = _resolve_epoch(exp, "phase1_epochs", phase1_epochs_override)
            phase2_epochs = _resolve_epoch(exp, "phase2_epochs", phase2_epochs_override)
            run_tag = _suite_run_tag(run_tag_prefix, exp_id, exp, phase1_epochs, phase2_epochs, seed)
            print(f"[suite] {suite_id} exp={exp_id} seed={seed} run_tag={run_tag}")
            if train_enabled:
                _train(
                    python_bin=python_bin,
                    exp_id=exp_id,
                    exp=exp,
                    run_tag=run_tag,
                    wandb_mode=wandb_mode,
                    wandb_project=wandb_project,
                    wandb_entity=wandb_entity,
                    dry_run=dry_run,
                    extra_args=extra_args,
                    seed=seed,
                    phase1_epochs=phase1_epochs,
                    phase2_epochs=phase2_epochs,
                )
            if test_enabled:
                _test_best(
                    python_bin=python_bin,
                    exp_id=exp_id,
                    exp=exp,
                    run_tag=run_tag,
                    metric=metric,
                    wandb_mode=wandb_mode,
                    wandb_project=wandb_project,
                    wandb_entity=wandb_entity,
                    dry_run=dry_run,
                    extra_args=extra_args,
                    seed=seed,
                    phase2_epochs=phase2_epochs,
                    dump_predictions=dump_predictions,
                )


def _test_reference(
    python_bin: str,
    exp: Dict[str, object],
    dry_run: bool,
) -> None:
    dataset = str(exp["dataset"])
    variant = str(exp["variant"])
    recursion_steps = int(exp["recursion_steps"])
    instructions = int(exp["instructions"])
    model_impl = str(exp["model_impl"])
    ckpt_path = _reference_ckpt_path(exp)
    if not str(exp.get("reference_checkpoint", "")).strip():
        raise ValueError("This experiment does not define a bundled reference checkpoint; use train/test-best.")
    emb_dir = REPO_ROOT / "trm_agent" / "emb" / f"{dataset}_e5"
    phase2_max_nodes = str(exp["phase2_max_nodes"])
    phase2_max_edges = str(exp["phase2_max_edges"])
    latent_update_mode = "attn" if variant == "dplus" else "gru"
    gnn_variant = "rearev_dplus" if variant == "dplus" else "rearev_d"

    cmd = [
        python_bin,
        "-m",
        "trm_agent.run",
        "--dataset",
        dataset,
        "--stage",
        "test",
        "--model_impl",
        model_impl,
        "--ckpt",
        str(ckpt_path),
        "--override",
        "emb_tag=e5",
        f"emb_dir={emb_dir}",
        "batch_size=6",
        "eval_limit=-1",
        "debug_eval_n=5",
        "eval_no_cycle=true",
        "eval_max_steps=4",
        "eval_max_neighbors=256",
        "eval_prune_keep=64",
        "eval_beam=8",
        "eval_start_topk=5",
        "eval_pred_topk=5",
        "eval_use_halt=true",
        "eval_min_hops_before_stop=2",
        "subgraph_reader_enabled=true",
        "subgraph_hops=3",
        f"subgraph_max_nodes={phase2_max_nodes}",
        f"subgraph_max_edges={phase2_max_edges}",
        f"subgraph_recursion_steps={recursion_steps}",
        "subgraph_pred_threshold=0.5",
        "subgraph_split_reverse_relations=true",
        "subgraph_direction_embedding_enabled=true",
        f"subgraph_gnn_variant={gnn_variant}",
        f"subgraph_rearev_num_ins={instructions}",
        "subgraph_rearev_adapt_stages=2",
        "subgraph_rearev_latent_reasoning_enabled=true",
        "subgraph_rearev_latent_residual_alpha=0.25",
        f"subgraph_rearev_latent_update_mode={latent_update_mode}",
        "subgraph_rearev_global_gate_enabled=true",
        "subgraph_rearev_logit_global_fusion_enabled=true",
        "subgraph_rearev_dynamic_halting_enabled=true",
        "subgraph_rearev_dynamic_halting_min_steps=3",
        "subgraph_rearev_dynamic_halting_threshold=0.95",
    ]
    _run(cmd, dry_run=dry_run)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paper-facing reproduction entrypoint.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List named paper experiments.")

    suite_list = sub.add_parser("list-suites", help="List named experiment suites.")

    prep = sub.add_parser("prepare", help="Prepare CWQ or WebQSP.")
    prep.add_argument("--dataset", choices=["cwq", "webqsp"], required=True)
    prep.add_argument("--python-bin", default="")
    prep.add_argument("--dry-run", action="store_true")
    prep.add_argument("--extra-arg", action="append", default=[])

    train = sub.add_parser("train", help="Run a named paper experiment.")
    train.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    train.add_argument("--run-tag", default="")
    train.add_argument("--python-bin", default="")
    train.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "19960626")))
    train.add_argument("--phase1-epochs", type=int, default=0, help="Override the named experiment Phase I epoch budget.")
    train.add_argument("--phase2-epochs", type=int, default=0, help="Override the named experiment Phase II epoch budget.")
    train.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "offline"))
    train.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", DEFAULT_WANDB_PROJECT))
    train.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", DEFAULT_WANDB_ENTITY))
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--extra-arg", action="append", default=[])

    test_best = sub.add_parser("test-best", help="Run test for the best phase2 checkpoint.")
    test_best.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    test_best.add_argument("--metric", choices=["dev_hit1", "dev_f1"], default="dev_f1")
    test_best.add_argument("--run-tag", default="")
    test_best.add_argument("--python-bin", default="")
    test_best.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "19960626")))
    test_best.add_argument("--phase1-epochs", type=int, default=0, help="Match the train command's Phase I epoch override when deriving the default run tag.")
    test_best.add_argument("--phase2-epochs", type=int, default=0, help="Override the Phase II epoch fallback used if no best-dev file is available.")
    test_best.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "offline"))
    test_best.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", DEFAULT_WANDB_PROJECT))
    test_best.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", DEFAULT_WANDB_ENTITY))
    test_best.add_argument("--dry-run", action="store_true")
    test_best.add_argument("--dump-predictions", action="store_true", help="Write per-example JSONL metrics for paired bootstrap.")
    test_best.add_argument("--extra-arg", action="append", default=[])

    test_reference = sub.add_parser("test-reference", help="Run test for the bundled paper reference checkpoint.")
    test_reference.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    test_reference.add_argument("--python-bin", default="")
    test_reference.add_argument("--dry-run", action="store_true")

    suite = sub.add_parser("suite", help="Run a named multi-experiment suite.")
    suite.add_argument("--suite", choices=sorted(SUITES), required=True)
    suite.add_argument("--seeds", default="19960626,42,7")
    suite.add_argument("--mode", choices=["train-test", "train", "test"], default="train-test")
    suite.add_argument("--phase1-epochs", type=int, default=0)
    suite.add_argument("--phase2-epochs", type=int, default=0)
    suite.add_argument("--metric", choices=["dev_hit1", "dev_f1"], default="dev_f1")
    suite.add_argument("--run-tag-prefix", default="")
    suite.add_argument("--python-bin", default="")
    suite.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "offline"))
    suite.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", DEFAULT_WANDB_PROJECT))
    suite.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", DEFAULT_WANDB_ENTITY))
    suite.add_argument("--dry-run", action="store_true")
    suite.add_argument("--dump-predictions", action="store_true", help="Write per-example JSONL metrics for each test-best run.")
    suite.add_argument("--extra-arg", action="append", default=[])

    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.cmd == "list":
        for exp_id, spec in EXPERIMENTS.items():
            hidden = int(spec.get("hidden_size", 0))
            hidden_note = f" hidden={hidden}" if hidden > 0 else ""
            print(f"{exp_id}: {spec['description']}{hidden_note}")
        return

    if args.cmd == "list-suites":
        for suite_id, exp_ids in SUITES.items():
            print(f"{suite_id}: {', '.join(exp_ids)}")
        return

    if args.cmd == "prepare":
        _prepare(
            python_bin=_resolve_python(args.python_bin),
            dataset=args.dataset,
            dry_run=args.dry_run,
            extra_args=list(args.extra_arg),
        )
        return

    python_bin = _resolve_python(args.python_bin)

    if args.cmd == "suite":
        _run_suite(
            suite_id=args.suite,
            python_bin=python_bin,
            seeds=_parse_seeds(args.seeds),
            phase1_epochs_override=args.phase1_epochs,
            phase2_epochs_override=args.phase2_epochs,
            metric=args.metric,
            run_tag_prefix=args.run_tag_prefix,
            wandb_mode=args.wandb_mode,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            dry_run=args.dry_run,
            train_enabled=args.mode in {"train-test", "train"},
            test_enabled=args.mode in {"train-test", "test"},
            dump_predictions=args.dump_predictions,
            extra_args=list(args.extra_arg),
        )
        return

    exp = EXPERIMENTS[args.experiment]

    if args.cmd == "test-reference":
        _test_reference(
            python_bin=python_bin,
            exp=exp,
            dry_run=args.dry_run,
        )
        return

    phase1_epochs = _resolve_epoch(exp, "phase1_epochs", getattr(args, "phase1_epochs", 0))
    phase2_epochs = _resolve_epoch(exp, "phase2_epochs", getattr(args, "phase2_epochs", 0))
    run_tag = args.run_tag or _default_run_tag(args.experiment, exp, phase1_epochs, phase2_epochs)

    if args.cmd == "train":
        _train(
            python_bin=python_bin,
            exp_id=args.experiment,
            exp=exp,
            run_tag=run_tag,
            wandb_mode=args.wandb_mode,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            dry_run=args.dry_run,
            extra_args=list(args.extra_arg),
            seed=args.seed,
            phase1_epochs=phase1_epochs,
            phase2_epochs=phase2_epochs,
        )
        return

    _test_best(
        python_bin=python_bin,
        exp_id=args.experiment,
        exp=exp,
        run_tag=run_tag,
        metric=args.metric,
        wandb_mode=args.wandb_mode,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        dry_run=args.dry_run,
        extra_args=list(args.extra_arg),
        seed=args.seed,
        phase2_epochs=phase2_epochs,
        dump_predictions=args.dump_predictions,
    )


if __name__ == "__main__":
    main()
