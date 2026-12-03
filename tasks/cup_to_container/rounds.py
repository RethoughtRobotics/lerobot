"""Correction rounds from one recipe: each round trains on the newest dataset plus a replay of every earlier one.

rounds.yaml lists the base dataset and one entry per round (its new dataset and the weights it starts from); the
recipe is fixed across rounds, so round N and round N+1 differ only in data. For a round, the replay is the base and
every earlier round's dataset, sampled per frame in their natural proportions (merged into one dataset, train.py's
demonstrations), and the new dataset is train.py's extra dataset. Two rules set the mix and the length:

- the new dataset is at least `new_share` of the samples: its weight is max(1, s R / (N (1 - s))) for R replay and N new
  frames (1 is per-frame sampling, when the new data is already that large a share);
- every dataset gets at least `min_passes` passes: steps = min_passes (R + w N) / batch, so each replay frame is seen
  min_passes times and each new frame w min_passes times.

The defaults are what the sim and round 1 support: a 25% share and about 15 passes (sim OOD success peaked at 14 to 34
passes over the new data and fell beyond about 50; round 1 kept 98% of the base at 16 passes). Usage:

    python rounds.py plan rounds.yaml [--round N]           # the mix, steps and train.sh environment
    python rounds.py merge rounds.yaml --out DIR [--round N] # the replay dataset (base + earlier rounds)
"""

import argparse
import json
import math
from dataclasses import dataclass

import yaml

PASS_WINDOW = (14, 34)  # passes over new data where sim OOD success peaked


@dataclass(frozen=True)
class Source:
    repo: str
    rev: str

    @classmethod
    def parse(cls, spec: str) -> "Source":
        repo, _, rev = spec.partition("@")
        if len(rev) != 40:
            raise ValueError(f"{spec}: pin the dataset to its full 40-character commit (repo@sha)")
        return cls(repo, rev)


@dataclass(frozen=True)
class Plan:
    replay: list[Source]
    new: Source
    init: str
    replay_frames: int
    new_frames: int
    weight: float
    steps: int
    decay_at: list[int]
    batch_size: int

    @property
    def new_share(self) -> float:
        return self.weight * self.new_frames / (self.replay_frames + self.weight * self.new_frames)

    @property
    def replay_passes(self) -> float:
        return self.steps * self.batch_size / (self.replay_frames + self.weight * self.new_frames)

    @property
    def new_passes(self) -> float:
        return self.weight * self.replay_passes


def mix(replay_frames: int, new_frames: int, new_share: float, min_passes: float, batch_size: int) -> tuple[float, int]:
    """The new dataset's sampling weight and the step count (rounded up to hundreds) for the two rules above."""
    weight = max(1.0, new_share * replay_frames / (new_frames * (1 - new_share)))
    steps = math.ceil(min_passes * (replay_frames + weight * new_frames) / batch_size / 100) * 100
    return round(weight, 3), steps


def decay_points(steps: int) -> list[int]:
    """Decay branches at a fifth, half and all of the run, as round 1's 1000/2500/5000 of 5000."""
    return sorted({max(100, round(steps * f / 100) * 100) for f in (0.2, 0.5, 1.0)})


def frames(source: Source) -> int:
    from huggingface_hub import hf_hub_download

    info = hf_hub_download(source.repo, "meta/info.json", repo_type="dataset", revision=source.rev)
    with open(info) as f:
        return json.load(f)["total_frames"]


def plan(config: dict, index: int | None = None, count=frames) -> Plan:
    """Round `index` (1-based; default the last) of a rounds.yaml config. `count` gives a dataset's frames."""
    recipe, rounds = config["recipe"], config["rounds"]
    index = index or len(rounds)
    if not 1 <= index <= len(rounds):
        raise ValueError(f"round {index}: rounds.yaml has rounds 1 to {len(rounds)}")
    replay = [Source.parse(config["base"])] + [Source.parse(r["new"]) for r in rounds[: index - 1]]
    new = Source.parse(rounds[index - 1]["new"])
    replay_frames, new_frames = sum(count(s) for s in replay), count(new)
    weight, steps = mix(replay_frames, new_frames, recipe["new_share"], recipe["min_passes"], recipe["batch_size"])
    return Plan(replay, new, rounds[index - 1]["init"], replay_frames, new_frames, weight, steps,
                decay_points(steps), recipe["batch_size"])


def describe(p: Plan, recipe: dict) -> str:
    lines = [f"replay {p.replay_frames} frames ({', '.join(s.repo.split('/')[-1] for s in p.replay)}), "
             f"new {p.new_frames} frames ({p.new.repo.split('/')[-1]})",
             f"weight {p.weight}: new share {p.new_share:.0%}; {p.steps} steps; passes replay {p.replay_passes:.1f}, "
             f"new {p.new_passes:.1f}; decay branches at {p.decay_at} (+{recipe['decay_steps']})"]
    if not PASS_WINDOW[0] <= p.new_passes <= PASS_WINDOW[1]:
        lines.append(f"WARNING: {p.new_passes:.1f} passes over the new data, outside the sim's {PASS_WINDOW} window")
    # One replay dataset trains as is; several are first merged (`merge`) and pushed, and that repo@sha goes here.
    replay_repo, replay_rev = (p.replay[0].repo, p.replay[0].rev) if len(p.replay) == 1 else ("<merged repo>", "<sha>")
    lines.append(
        f"train.sh: INIT=<{p.init} downloaded> EXTRA_DS={p.new.repo} EXTRA_REV={p.new.rev} EXTRA_WEIGHT={p.weight} "
        f"STEPS={p.decay_at[-1]} SAVE=1000 WARMUP={recipe['warmup']} PROBE=512 TRAIN_ARGS=\"--seed 0 --lr {recipe['lr']} "
        f"--schedule wsd --decay_at {' '.join(map(str, p.decay_at))} --decay_steps {recipe['decay_steps']} "
        f"--no_ckpt_push\" bash runpod/train.sh {replay_repo} {replay_rev} <run name>")
    return "\n".join(lines)


def merge(p: Plan, out: str, repo_id: str):
    """The replay dataset: the base and every earlier round's dataset merged (LeRobot's merge_datasets)."""
    from huggingface_hub import snapshot_download
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    datasets = [LeRobotDataset(s.repo, root=snapshot_download(s.repo, repo_type="dataset", revision=s.rev),
                               revision=s.rev) for s in p.replay]
    return merge_datasets(datasets, repo_id, output_dir=out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["plan", "merge"])
    p.add_argument("config")
    p.add_argument("--round", type=int, default=None, help="1-based; default the last round")
    p.add_argument("--out", help="merge: output folder of the replay dataset")
    p.add_argument("--repo_id", default="andnetdeboer/replay", help="merge: the replay dataset's repo id")
    args = p.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    round_plan = plan(config, args.round)
    if args.command == "plan":
        print(describe(round_plan, config["recipe"]))
    else:
        if not args.out:
            raise SystemExit("merge needs --out")
        merged = merge(round_plan, args.out, args.repo_id)
        print(f"merged {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames into {args.out}")


if __name__ == "__main__":
    main()
