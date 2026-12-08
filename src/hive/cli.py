"""Headless environment diagnostics; no renderer is initialized."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _font(path: str | None) -> dict:
    candidates = []
    if path:
        candidates.append(Path(path))
    if os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(os.environ["LOCALAPPDATA"]) / "Programs/MiKTeX/fonts/opentype/public/lm/lmroman10-regular.otf")
    candidates.extend([Path("/usr/share/fonts/opentype/ljk/lmroman10-regular.otf"), Path("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf")])
    for candidate in candidates:
        if candidate.is_dir():
            candidate = candidate / "lmroman10-regular.otf"
        if candidate.is_file():
            try:
                from PIL import ImageFont
                family, style = ImageFont.truetype(str(candidate), 16).getname()
                is_lm10 = (family.lower() == "lm roman 10" or
                           (family.lower() == "latin modern roman" and style.lower().startswith("10 ")))
                return {"path": str(candidate), "family": family, "style": style, "metadata_verified": is_lm10}
            except (ImportError, OSError) as exc:
                return {"path": str(candidate), "metadata_verified": False, "reason": str(exc)}
    return {"path": None, "metadata_verified": False, "reason": "Font not found in configured or known locations; other installations were not searched."}


def _ffmpeg() -> dict:
    executable = shutil.which("ffmpeg")
    if not executable:
        return {"path": None, "libx264": "unavailable: ffmpeg not on PATH"}
    try:
        result = subprocess.run([executable, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=15, check=True)
        return {"path": executable, "libx264": any("libx264 " in line for line in result.stdout.splitlines())}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"path": executable, "libx264": "unverified", "reason": str(exc)}


def doctor(font: str | None = None) -> dict:
    result = {"python": sys.version, "os": platform.platform(), "cpu": platform.processor() or "unknown", "logical_cpus": os.cpu_count(), "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
              "versions": {name: _version(name) for name in ("numpy", "mujoco", "torch", "pytest", "Pillow", "matplotlib")},
              "mujoco_import": "unverified", "torch_cpu": "unverified", "torch_cpu_only_build": "unverified",
              "renderer": "unverified; no OpenGL context created", "ffmpeg": _ffmpeg(), "font": _font(font)}
    try:
        import mujoco
        result["mujoco_import"] = f"ok ({mujoco.__version__})"
    except (ImportError, OSError) as exc:
        result["mujoco_import"] = f"failed: {exc}"
    try:
        import torch
        result["torch_cpu"] = str(torch.ones(1, device="cpu").device)
        result["torch_cpu_only_build"] = torch.version.cuda is None and getattr(torch.version, "hip", None) is None
        result["torch_cuda_build_version"] = torch.version.cuda
    except (ImportError, OSError, RuntimeError) as exc:
        result["torch_cpu"] = f"failed: {exc}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural Swarm Choreography utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)
    diagnostic = subparsers.add_parser("doctor", help="Report core and optional environment readiness")
    diagnostic.add_argument("--font", help="LM Roman 10 font file or directory")
    smoke = subparsers.add_parser("physics-smoke", help="Record a small scripted-velocity MuJoCo smoke run")
    smoke.add_argument("--config", default="configs/simulation.toml")
    smoke.add_argument("--seed", type=int, default=1)
    smoke.add_argument("--seconds", type=float, default=2.0)
    smoke.add_argument("--output", default="runs")
    development = subparsers.add_parser("validate-expert", help="Run five-seed nominal expert development checks")
    development.add_argument("--config", default="configs/simulation.toml")
    development.add_argument("--controller-config", default="configs/controllers.toml")
    development.add_argument("--output", default="runs")
    development.add_argument("--validation-config", default="configs/development_validation.toml")
    choreography = subparsers.add_parser("validate-choreography", help="Run five-seed 60-second development choreography")
    choreography.add_argument("--config", default="configs/simulation.toml")
    choreography.add_argument("--controller-config", default="configs/controllers.toml")
    choreography.add_argument("--output", default="runs")
    choreography.add_argument("--validation-config", default="configs/development_validation.toml")
    acquisition = subparsers.add_parser("study-acquisition", help="Compare paired development acquisition variants")
    acquisition.add_argument("--config", default="configs/simulation.toml")
    acquisition.add_argument("--controller-config", default="configs/controllers.toml")
    acquisition.add_argument("--output", default="runs")
    acquisition.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    initialize = subparsers.add_parser("init-mission", help="Create a unique resource-limited mission directory")
    initialize.add_argument("--output", default="runs")
    dataset = subparsers.add_parser("generate-data", help="Generate episode-isolated expert demonstrations")
    dataset.add_argument("--mission", required=True)
    dataset.add_argument("--profile", choices=["smoke", "full"], required=True)
    dataset.add_argument("--resume")
    validation = subparsers.add_parser("validate-dataset", help="Validate a generated dataset and its train-only scaler")
    validation.add_argument("--run", required=True)
    training = subparsers.add_parser("train", help="Train CPU shared MLPs from a verified dataset")
    training.add_argument("--mission", required=True)
    training.add_argument("--dataset", required=True)
    training.add_argument("--profile", choices=["smoke", "full"], required=True)
    training.add_argument("--resume")
    rollout = subparsers.add_parser("closed-loop", help="Record an actual headless closed-loop rollout")
    rollout.add_argument("--mission", required=True)
    rollout.add_argument("--controller", choices=["b0","b1","m1","m2"], required=True)
    rollout.add_argument("--model")
    rollout.add_argument("--seed", type=int, required=True)
    rollout.add_argument("--family", default="ring")
    rollout.add_argument("--dynamic", action="store_true")
    rollout.add_argument("--seconds", type=float, default=30.)
    rollout.add_argument("--agents", type=int)
    rollout.add_argument("--arena-size", type=float)
    rollout_validation = subparsers.add_parser("validate-rollout", help="Verify rollout bounds, replay and neural commands")
    rollout_validation.add_argument("--run", required=True)
    evaluation = subparsers.add_parser("evaluate", help="Run frozen paired P0 evaluation")
    evaluation.add_argument("--mission", required=True)
    evaluation.add_argument("--training", required=True)
    evaluation.add_argument("--stage", choices=["nominal","robustness"], required=True)
    evaluation.add_argument("--profile", choices=["smoke","full"], default="smoke")
    evaluation.add_argument("--resume")
    evaluation_export = subparsers.add_parser("export-evaluation", help="Export episode aggregates and paired confidence intervals")
    evaluation_export.add_argument("--run", required=True)
    evaluation_export.add_argument("--partial-output", help="Export an explicitly partial report into a new directory")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(doctor(args.font), indent=2))
    elif args.command == "init-mission":
        from hive.resources import init_mission
        print(init_mission(Path(args.output)))
    elif args.command == "generate-data":
        from hive.dataset import generate
        print(generate(Path(args.mission), args.profile, Path(args.resume) if args.resume else None))
    elif args.command == "validate-dataset":
        from hive.dataset import validate_dataset
        print(json.dumps(validate_dataset(Path(args.run)), indent=2))
    elif args.command == "train":
        from hive.training import train
        print(train(Path(args.mission), Path(args.dataset), args.profile, Path(args.resume) if args.resume else None))
    elif args.command == "closed-loop":
        from hive.rollout import record_rollout
        print(record_rollout(Path(args.mission),args.controller,args.seed,Path(args.model) if args.model else None,args.family,args.dynamic,args.seconds,
                             agent_count=args.agents,arena_size_m=args.arena_size))
    elif args.command == "validate-rollout":
        from hive.rollout import validate_rollout
        print(json.dumps(validate_rollout(Path(args.run)),indent=2))
    elif args.command == "evaluate":
        from hive.evaluation import evaluate
        print(evaluate(Path(args.mission),Path(args.training),args.stage,args.profile,Path(args.resume) if args.resume else None))
    elif args.command == "export-evaluation":
        from hive.evaluation import export_results
        print(json.dumps(export_results(Path(args.run),Path(args.partial_output) if args.partial_output else None),indent=2))
    elif args.command == "physics-smoke":
        from hive.config import load_world_config
        from hive.simulation.smoke import record_smoke
        print(record_smoke(load_world_config(args.config), args.seed, args.seconds, Path(args.output)))
    else:
        from hive.config import load_world_config
        from hive.controllers import load_controller_config
        from hive.development import load_validation_config, validate_expert, validate_choreography
        config = load_world_config(args.config)
        control = load_controller_config(args.controller_config, config.max_speed_m_per_s)
        if args.command == "study-acquisition":
            from hive.acquisition_study import run_study
            print(run_study(config, control, Path(args.output), args.seeds))
        else:
            criteria, seeds = load_validation_config(args.validation_config)
            if args.command == "validate-expert":
                print(validate_expert(config, control, Path(args.output), seeds))
            else:
                print(validate_choreography(config, control, Path(args.output), criteria, seeds))


if __name__ == "__main__":
    main()
