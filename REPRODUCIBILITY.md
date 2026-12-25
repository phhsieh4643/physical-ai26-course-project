# Reproducibility Checklist

> The code, logs and full write-up are on the [`docs-readme-zh` branch](https://github.com/phhsieh4643/physical-ai26-course-project/tree/docs-readme-zh).

> 中文版：[REPRODUCIBILITY_zh.md](REPRODUCIBILITY_zh.md)

This file lists what is needed to reproduce the two submitted models and their evaluation results
(course PDF, Section 2.2). The full write-up is [README_zh.md](https://github.com/phhsieh4643/physical-ai26-course-project/blob/docs-readme-zh/README_zh.md); the experiment log
is [實驗紀錄.md](https://github.com/phhsieh4643/physical-ai26-course-project/blob/docs-readme-zh/%E5%AF%A6%E9%A9%97%E7%B4%80%E9%8C%84.md).

## Summary (Appendix A of the report)

| Item | Configuration / Resource |
|---|---|
| Source code | https://github.com/phhsieh4643/physical-ai26-course-project, branch `docs-readme-zh`, commit `a40f5ec` |
| Simulation environment | Isaac Sim 5.1.0, Isaac Lab 2.3.2, LeIsaac (Python environment `.venv-sim`) |
| Training framework | LeRobot 0.4.4, PyTorch 2.7.0 + CUDA 12.6 (Python environment `.venv`) |
| Hardware | 1 × NVIDIA RTX 4090 (24 GB) |
| Datasets | Hugging Face `OAO4643/cup_slow` @ `c38ac9a` (Entry Level); `OAO4643/cup_instruct_dart` @ `a71386e` (Advanced Level) |
| Dataset splits | No held-out validation split: every collected episode is used for training. Models are compared by closed-loop rollouts in the simulator, whose initial conditions come from the evaluation seed |
| Data collection | Scripted state machine (`cup_stacking.py`), no teleoperation; commands and collection seeds below |
| Data verification | Specs in `my_specs/*.ttl`; `scripts/store.py ingest` / `verify` (commands below) |
| Training | `lerobot-train` commands below; AMP on; single run per model |
| Training seed | 1000 |
| Evaluation seeds | 42, 7 (development), 1, 2, 3 (test); 100 episodes per seed, `--num_envs 2` |
| Entry Level checkpoint | `act_cup_slow`, 80k steps, `n_action_steps=100`; Hugging Face `OAO4643/act_cup_slow` @ `52f593c` |
| Advanced Level checkpoint | `smolvla_S4_dart`, 30k steps, `n_action_steps=50`; Hugging Face `OAO4643/smolvla_cup_instruct_dart` @ `f6507af` |
| Evaluation | `scripts/rollout.py` with the unmodified course evaluation files; 14-s stacking: `report/stable_test/rollout_watch.py` |
| Setup instructions | [README.md](README.md) (Python environments), [GUIDE.md](GUIDE.md), `scripts/install_sim_host.sh` |

## 1. Source code and environments

```bash
git clone https://github.com/phhsieh4643/physical-ai26-course-project.git
cd physical-ai26-course-project
git checkout a40f5ec            # code state used for the submitted results
```

- Two Python environments are needed, because Isaac Sim and LeRobot pin incompatible package
  versions. `.venv-sim` holds Isaac Sim 5.1.0 and Isaac Lab, and is used for data collection
  and evaluation. `.venv` holds LeRobot 0.4.4 and PyTorch 2.7.0, and is used for training and
  analysis. The setup steps are in [README.md](README.md) and [GUIDE.md](GUIDE.md).
- Before each simulator command, activate the simulator environment with `source scripts/sim_env.sh`.
- `--dataset.video_backend=pyav` is required for training: the default torchcodec backend could not
  decode the videos on our machine.

## 2. Datasets

All datasets use the LeRobot v3.0 format: 60 fps; front and wrist RGB at 640 × 480; a 9-D state;
an 8-D action. Load a dataset at the listed revision with `revision=<commit>`, or with the `v3.0`
tag on the Hub.

| Dataset | Use | Episodes | Frames | Hugging Face repo | Revision |
|---|---|---:|---:|---|---|
| `cup_slow` | **Entry Level final model** | 1,207 | 889,282 | `OAO4643/cup_slow` | `c38ac9ae3c09f71266f29252d316311b62029943` |
| `cup_rel2` | Entry Level, previous model (cup alignment) | 1,204 | 863,942 | `OAO4643/cup_rel2` | `ea0dd98076f1c23cc1987b82a4ae602754d92175` |
| `cup_rel` | Entry Level, demo-strategy comparison | 1,202 | 836,401 | `OAO4643/cup_rel` | `b5f793990cc50dfda8d9f3867c3827d37e769808` |
| `cup_final` | Entry Level, demo-strategy comparison | 1,189 | 774,353 | `OAO4643/cup_final` | `73cf42e177a0e1b5b5a9daa5da27260343f349ed` |
| `cup_abl_NN` / `NW` / `WN` / `WW` | Entry Level, sampling-range ablation | 250 / 251 / 250 / 251 | — | `OAO4643/cup_abl_<NN\|NW\|WN\|WW>` | `f6cc346` / `282105a` / `5a056d0` / `0ca0933` |
| `cup_v1` / `cup_v2` / `cup_v3` | Entry Level, early coverage iterations | 151 / 289 / 289 | — | `OAO4643/cup_v1` … `cup_v3` | `1b56f68` / `59fd3e6` / `247fe4b` |
| `cup_instruct_dart` | **Advanced Level final model** | 1,136 | 844,616 | `OAO4643/cup_instruct_dart` | `a71386e2979d064d4485fbc6c75a9b5ef5e5025b` |
| `cup_instruct` | Advanced Level baseline (S0) | 672 | 500,034 | — | not uploaded; rebuild it from batches a–c (Section 3) |

All Hugging Face commit hashes are also kept in [report/hf_commits.tsv](https://github.com/phhsieh4643/physical-ai26-course-project/blob/docs-readme-zh/report/hf_commits.tsv).

**Splits.** No episode is held out for validation. Offline loss on held-out demonstrations
does not predict closed-loop success in this task: models whose final training losses are within
0.034–0.040 range from 6.2% to 91.2% official success (README 3.5). Every model is therefore
evaluated by rollouts in the simulator. The evaluation script samples new cup positions, lighting
and (Advanced Level) instructions from the official wide range; the evaluation seed fixes these
draws, so all models see the same 100 initial conditions for a given seed. The seeds are used
as follows:

- **42 and 7** were used for every comparison and for model selection.
- **1, 2 and 3** are test seeds.
  - Advanced Level: they were used only on the final model, after it was chosen.
  - Entry Level: the final switch from `cup_rel2` to `cup_slow` looked at all five seeds
    (README 5.2), so these are not untouched test results there.

## 3. Data collection

Demonstrations come from the scripted state machine in
`packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py`. Our changes to it are
switched on by environment variables that default to off, so the course behaviour is unchanged.
Run the commands below in `.venv-sim`, from the repository root.

**Entry Level, `cup_slow`** (slow placement; 1,500 attempts, 1,207 kept, 94.9%):

```bash
SM_SLOW_PLACE=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-Wide-v0 \
  --num_demos 1500 --num_envs 8 --seed 41 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id OAO4643/cup_slow
```

**Advanced Level, `cup_instruct_dart`**: five batches, merged.

| Batch | Seed | Attempts | Environment variables |
|---|---|---:|---|
| `cup_instruct_a` / `b` / `c` | 201 / 202 / 203 | 320 each | none (instruction-following demos only) |
| `cup_dart_a` / `b` | 401 / 402 | 320 each | `SM_DART_PROB=0.5` (recovery demos) |

```bash
# one batch (repeat for each row of the table above, changing the seed, the name and SM_DART_PROB)
SM_DART_PROB=0.5 python scripts/datagen/generate.py --task HCIS-CupStacking-Instruct-v0 \
  --num_demos 320 --num_envs 4 --seed 401 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id tung/cup_dart_a
```

```python
# merge (.venv): cup_instruct = a + b + c; cup_instruct_dart = cup_instruct + cup_dart_a + cup_dart_b
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
ds = [LeRobotDataset(f"tung/{n}", root=f"datasets/tung/{n}", video_backend="pyav")
      for n in ("cup_instruct", "cup_dart_a", "cup_dart_b")]
merge_datasets(ds, output_repo_id="tung/cup_instruct_dart", output_dir="datasets/tung/cup_instruct_dart")
```

The complete scripts are `logs/collect_instruct.sh`, `logs/dart_pipeline.sh` and
`logs/slow_pipeline.sh`. The collection seeds seed the data generator only. They are separate
from the evaluation seeds, which go to `scripts/rollout.py`.

## 4. Data verification

The specifications are in `my_specs/`:

| Spec | What it checks |
|---|---|
| `object_pose.ttl` | Blue and pink cup start positions: 4 × 4 cells of 5 × 5 cm over the evaluation range, at least 3 demos per cell |
| `image_augmentation.ttl` | Lighting (intensity × color temperature): 3 × 3 cells, at least 5 demos per cell |
| `object_property.ttl` | Object descriptions: at least 30 demos per description type |
| `instruction_direction.ttl` | Added for the Advanced Level. Each stacking direction needs at least 150 demos, and the last frame must have the cup centers ≤ 2 cm apart and a height difference ≥ 8 cm |

```bash
uv run python scripts/store.py ingest --dataset datasets/OAO4643/cup_instruct_dart
uv run python scripts/store.py verify --store stores/cup_instruct_dart --format text \
  --spec my_specs/instruction_direction.ttl my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
```

The `instruction_direction` axis is in
`packages/data_verification/src/data_verification/axes/instruction_direction/`, registered in
`registry.py`. It lists 38 demos in `cup_instruct_dart` whose last frame fails the check (README 6.3).

## 5. Training

Training seed: 1000 for every model. Each model was trained once.

**Entry Level, ACT** (batch 16, lr 1e-5, chunk 100; image augmentation on):

```bash
lerobot-train --dataset.repo_id=OAO4643/cup_slow --dataset.root=datasets/OAO4643/cup_slow \
  --dataset.video_backend=pyav --dataset.image_transforms.enable=true \
  --policy.type=act --policy.device=cuda --policy.use_amp=true \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --batch_size=16 --steps=80000 --save_freq=20000 --log_freq=200 --seed=1000 --num_workers=8 \
  --output_dir=outputs/train/act_cup_slow --wandb.enable=false --policy.push_to_hub=false
```

**Advanced Level, SmolVLA.** The model is fine-tuned from `lerobot/smolvla_base` at revision
`5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`, with the default freezing (vision encoder frozen,
action expert trained). It uses batch 32, a peak lr of 1e-4 with 1,000 warm-up steps and cosine
decay, and chunk 50.

```bash
lerobot-train --dataset.repo_id=tung/cup_instruct_dart --dataset.root=datasets/tung/cup_instruct_dart \
  --dataset.video_backend=pyav --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base \
  --policy.device=cuda --policy.use_amp=true --batch_size=32 --steps=30000 --save_freq=10000 \
  --log_freq=200 --seed=1000 --num_workers=8 --output_dir=outputs/train/smolvla_S4_dart \
  --wandb.enable=false --policy.push_to_hub=false
```

The training logs are `logs/train_slow.log` and `logs/train_smolvla_S4_dart.log`. The final
logged losses are 0.034 (ACT) and 0.003 (SmolVLA).

## 6. Checkpoints

| Model | Local path | Inference setting | Hugging Face |
|---|---|---|---|
| Entry Level final: ACT, slow-placement demos | `outputs/train/act_cup_slow/checkpoints/080000/pretrained_model` | `n_action_steps=100` | `OAO4643/act_cup_slow` @ `52f593c399e3f736d91d7d00521e348872cbf5c7` |
| Advanced Level final: SmolVLA, recovery demos (S4) | `outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model` | `n_action_steps=50`, 10 flow-matching steps | `OAO4643/smolvla_cup_instruct_dart` @ `f6507af43ee5544d3dd1cabbee32d424bc32ad46` |

## 7. Evaluation

Run in `.venv-sim`. The evaluation files `eval/cup_stacking_eval.py` (course) and
`advanced/eval/cup_stacking_instruct_eval.py` are used unchanged. Keep `--num_envs 2`: the number of
parallel environments changes which initial conditions each episode gets.

```bash
# Entry Level, official success (repeat for --seed 42 7 1 2 3)
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_cup_slow/checkpoints/080000/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless

# Advanced Level, official-style success per direction
python scripts/rollout.py --task=advanced/eval/cup_stacking_instruct_eval.py --policy_type=lerobot-smolvla \
  --policy_checkpoint_path=outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless
python3 advanced/instruct_stats.py official outputs/rollout/<run>.jsonl
```

**14-s stacking success.** Use the same arguments with `report/stable_test/rollout_watch.py`.
It runs every episode for a fixed 14 s and logs both cup positions every 15 control steps. The
episode is judged at the last record (13.75 s): center distance ≤ 2 cm and height difference
8–10 cm.

```bash
CAPTURE_DIR=report/rollout_frames/seeds/stable_slow80k_s42 CAPTURE_EVERY=15 CAPTURE_IMAGES=0 \
python report/stable_test/rollout_watch.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_cup_slow/checkpoints/080000/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless
.venv/bin/python report/stack_stats.py report/rollout_frames/seeds/stable_slow80k_s42
# Advanced Level: python3 advanced/instruct_stats.py watch <capture dir> <run>.jsonl
#                 python3 report/advanced_watch_modes.py <capture dir> <run>.jsonl
```

Per-seed results are collected in `logs/seeds/results.tsv` and `logs/seeds/known.tsv`;
`report/seed_stats.py` writes the mean ± sample SD to `report/seed_stats.json`.

## 8. Expected results

Each figure is the mean ± sample SD over evaluation seeds 42, 7, 1, 2 and 3, with 100 episodes
per seed.

| Model | Official success | 14-s stacking success |
|---|---|---|
| Entry Level, `act_cup_slow` 80k | 97.8 ± 1.3% | 82.2 ± 2.5% |
| Advanced Level, `smolvla_S4_dart` 30k | 86.0 ± 4.5% (official-style) | 62.0 ± 4.5%; no wrong-direction stack in 500 episodes |

SmolVLA samples noise when it generates actions. A rerun with the same seed therefore sees the
same initial conditions, but individual Advanced Level episodes can end differently.
