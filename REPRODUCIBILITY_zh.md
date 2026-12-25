# 可重現性檢查清單（Reproducibility Checklist）

> 程式、實驗紀錄與完整說明位於 [`docs-readme-zh` 分支](https://github.com/phhsieh4643/physical-ai26-course-project/tree/docs-readme-zh)。

> English version: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

本文件依課程 PDF 第 2.2 節的要求，列出重現兩個提交模型及其評估結果所需的資訊。完整的實驗說明見 [README_zh.md](https://github.com/phhsieh4643/physical-ai26-course-project/blob/docs-readme-zh/README_zh.md)，各次改動與結果見 [實驗紀錄.md](https://github.com/phhsieh4643/physical-ai26-course-project/blob/docs-readme-zh/%E5%AF%A6%E9%A9%97%E7%B4%80%E9%8C%84.md)。

## 摘要（報告附錄 A）

| 項目 | 設定／資源 |
|---|---|
| 原始碼 | https://github.com/phhsieh4643/physical-ai26-course-project ，分支 `docs-readme-zh`，commit `a40f5ec` |
| 模擬環境 | Isaac Sim 5.1.0、Isaac Lab 2.3.2、LeIsaac（Python 環境 `.venv-sim`） |
| 訓練框架 | LeRobot 0.4.4、PyTorch 2.7.0 ＋ CUDA 12.6（Python 環境 `.venv`） |
| 硬體 | NVIDIA RTX 4090（24 GB）× 1 |
| 資料集 | Hugging Face `OAO4643/cup_slow` @ `c38ac9a`（基本題）；`OAO4643/cup_instruct_dart` @ `a71386e`（進階題） |
| 資料集切分 | 未另外切分驗證集，蒐集的示範全部用於訓練；模型之間以模擬器中的閉迴路評估（rollout）比較，初始條件由評估種子決定 |
| 資料蒐集 | 自動示範程式（狀態機，`cup_stacking.py`），未使用遙控操作；指令與蒐集種子見第 3 節 |
| 資料驗證 | 規格檔 `my_specs/*.ttl`；`scripts/store.py ingest`／`verify`（指令見第 4 節） |
| 訓練 | `lerobot-train` 指令見第 5 節；開啟混合精度訓練（AMP）；每個模型只訓練一次 |
| 訓練種子 | 1000 |
| 評估種子 | 42、7（開發驗證）；1、2、3（測試）；每個種子 100 回合，`--num_envs 2` |
| 基本題權重 | `act_cup_slow` 8 萬步，`n_action_steps=100`；Hugging Face `OAO4643/act_cup_slow` @ `52f593c` |
| 進階題權重 | `smolvla_S4_dart` 3 萬步，`n_action_steps=50`；Hugging Face `OAO4643/smolvla_cup_instruct_dart` @ `f6507af` |
| 評估 | `scripts/rollout.py`，搭配未經修改的課程評估程式；第 14 秒堆疊評估使用 `report/stable_test/rollout_watch.py` |
| 安裝說明 | [README.md](README.md)（Python environments）、[GUIDE.md](GUIDE.md)、`scripts/install_sim_host.sh` |

## 1. 原始碼與執行環境

```bash
git clone https://github.com/phhsieh4643/physical-ai26-course-project.git
cd physical-ai26-course-project
git checkout a40f5ec            # 提交結果所用的程式版本
```

- 需要兩個 Python 環境，因為 Isaac Sim 與 LeRobot 所依賴的套件版本互不相容。
  - `.venv-sim`：Isaac Sim 5.1.0 與 Isaac Lab，用於資料蒐集與模型評估。
  - `.venv`：LeRobot 0.4.4 與 PyTorch 2.7.0，用於模型訓練與分析。
  - 安裝步驟見 [README.md](README.md) 與 [GUIDE.md](GUIDE.md)。
- 執行模擬器相關指令前，先以 `source scripts/sim_env.sh` 啟用模擬環境。
- 訓練時必須加上 `--dataset.video_backend=pyav`：預設的 torchcodec 在本研究的電腦上無法正常讀取影片。

## 2. 資料集

所有資料集皆為 LeRobot v3.0 格式，內容如下：

- 取樣頻率 60 fps。
- 正面與腕部相機的 RGB 影像，皆為 640 × 480。
- 9 維關節狀態與 8 維動作。

讀取時以 `revision=<commit>` 指定下表的版本，或使用 Hub 上的 `v3.0` 標籤。

| 資料集 | 用途 | 筆數 | 幀數 | Hugging Face repo | 版本（commit） |
|---|---|---:|---:|---|---|
| `cup_slow` | **基本題最終模型** | 1,207 | 889,282 | `OAO4643/cup_slow` | `c38ac9ae3c09f71266f29252d316311b62029943` |
| `cup_rel2` | 基本題，前一版模型（杯體對準） | 1,204 | 863,942 | `OAO4643/cup_rel2` | `ea0dd98076f1c23cc1987b82a4ae602754d92175` |
| `cup_rel` | 基本題，示範策略比較 | 1,202 | 836,401 | `OAO4643/cup_rel` | `b5f793990cc50dfda8d9f3867c3827d37e769808` |
| `cup_final` | 基本題，示範策略比較 | 1,189 | 774,353 | `OAO4643/cup_final` | `73cf42e177a0e1b5b5a9daa5da27260343f349ed` |
| `cup_abl_NN`／`NW`／`WN`／`WW` | 基本題，取樣範圍消融實驗 | 250／251／250／251 | — | `OAO4643/cup_abl_<NN\|NW\|WN\|WW>` | `f6cc346`／`282105a`／`5a056d0`／`0ca0933` |
| `cup_v1`／`cup_v2`／`cup_v3` | 基本題，早期涵蓋範圍的迭代 | 151／289／289 | — | `OAO4643/cup_v1`～`cup_v3` | `1b56f68`／`59fd3e6`／`247fe4b` |
| `cup_instruct_dart` | **進階題最終模型** | 1,136 | 844,616 | `OAO4643/cup_instruct_dart` | `a71386e2979d064d4485fbc6c75a9b5ef5e5025b` |
| `cup_instruct` | 進階題基準模型（S0） | 672 | 500,034 | — | 未上傳；可依第 3 節由 a～c 三批重新建立 |

所有 Hugging Face repo 的 commit hash 另記錄於 [report/hf_commits.tsv](https://github.com/phhsieh4643/physical-ai26-course-project/blob/docs-readme-zh/report/hf_commits.tsv)。

**資料集切分。** 本研究未保留任何示範作為驗證集，原因是在此任務中，離線損失無法預測閉迴路的任務成功率。例如，最終訓練損失介於 0.034～0.040 的模型，官方任務成功率從 6.2% 到 91.2% 都有（README 3.5）。因此所有模型皆以模擬器中的評估比較。

評估程式依官方的寬範圍隨機取樣杯體位置、光照條件，以及進階題的指令。評估種子固定這些取樣結果，因此同一種子下，所有模型面對相同的 100 組初始條件。各種子的用途如下：

- **種子 42 與 7**：用於所有設定的比較與模型選擇。
- **種子 1、2、3**：測試種子。
  - 進階題：只在選定最終模型之後用於該模型。
  - 基本題：最終模型由 `cup_rel2` 改為 `cup_slow` 時，參考了全部 5 組種子的結果（README 5.2），因此基本題的這三組種子並非完全未參與選擇的測試結果。

## 3. 資料蒐集

示範由 `packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py` 中的自動示範程式產生。本研究的修改皆以環境變數啟用，預設關閉，因此課程原本的行為不受影響。下列指令在 `.venv-sim` 中、於 repo 根目錄執行。

**基本題 `cup_slow`**（緩降放置；嘗試 1,500 次，保留 1,207 筆，94.9%）：

```bash
SM_SLOW_PLACE=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-Wide-v0 \
  --num_demos 1500 --num_envs 8 --seed 41 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id OAO4643/cup_slow
```

**進階題 `cup_instruct_dart`**：由五批資料合併而成。

| 批次 | 蒐集種子 | 嘗試次數 | 環境變數 |
|---|---|---:|---|
| `cup_instruct_a`／`b`／`c` | 201／202／203 | 各 320 | 無（只有依指令完成的示範） |
| `cup_dart_a`／`b` | 401／402 | 各 320 | `SM_DART_PROB=0.5`（修正示範） |

```bash
# 蒐集一批（依上表逐列更換種子、名稱與 SM_DART_PROB）
SM_DART_PROB=0.5 python scripts/datagen/generate.py --task HCIS-CupStacking-Instruct-v0 \
  --num_demos 320 --num_envs 4 --seed 401 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id tung/cup_dart_a
```

```python
# 合併（.venv）：cup_instruct = a + b + c；cup_instruct_dart = cup_instruct + cup_dart_a + cup_dart_b
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
ds = [LeRobotDataset(f"tung/{n}", root=f"datasets/tung/{n}", video_backend="pyav")
      for n in ("cup_instruct", "cup_dart_a", "cup_dart_b")]
merge_datasets(ds, output_repo_id="tung/cup_instruct_dart", output_dir="datasets/tung/cup_instruct_dart")
```

- 完整的程式見 `logs/collect_instruct.sh`、`logs/dart_pipeline.sh` 與 `logs/slow_pipeline.sh`。
- 本機的 `datasets/tung` 是 `datasets/OAO4643` 的符號連結，兩者為同一份資料。
- 蒐集種子只用於示範程式的初始條件取樣，與傳給 `scripts/rollout.py` 的評估種子互相獨立。

## 4. 資料驗證

規格檔位於 `my_specs/`：

| 規格檔 | 檢查內容 |
|---|---|
| `object_pose.ttl` | 藍杯與粉杯的初始位置：評估範圍劃分為 4 × 4 格（每格 5 × 5 cm），每格至少 3 筆示範 |
| `image_augmentation.ttl` | 光照條件（強度 × 色溫）：劃分為 3 × 3 格，每格至少 5 筆示範 |
| `object_property.ttl` | 物件描述：每種描述至少 30 筆示範 |
| `instruction_direction.ttl` | 進階題新增。每個堆疊方向至少 150 筆示範；最後一幀兩杯中心的水平距離須 ≤ 2 cm，高度差須 ≥ 8 cm |

```bash
uv run python scripts/store.py ingest --dataset datasets/OAO4643/cup_instruct_dart
uv run python scripts/store.py verify --store stores/cup_instruct_dart --format text \
  --spec my_specs/instruction_direction.ttl my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
```

`instruction_direction` 面向的程式位於 `packages/data_verification/src/data_verification/axes/instruction_direction/`，並註冊於 `registry.py`。此面向在 `cup_instruct_dart` 中找出 38 筆最後一幀未通過檢查的示範（README 6.3）。

## 5. 模型訓練

所有模型的訓練種子皆為 1000，每個模型只訓練一次。

**基本題：ACT**（批次大小 16、學習率 1e-5、動作序列長度 100，開啟影像資料增強）

```bash
lerobot-train --dataset.repo_id=OAO4643/cup_slow --dataset.root=datasets/OAO4643/cup_slow \
  --dataset.video_backend=pyav --dataset.image_transforms.enable=true \
  --policy.type=act --policy.device=cuda --policy.use_amp=true \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --batch_size=16 --steps=80000 --save_freq=20000 --log_freq=200 --seed=1000 --num_workers=8 \
  --output_dir=outputs/train/act_cup_slow --wandb.enable=false --policy.push_to_hub=false
```

**進階題：SmolVLA**

- 預訓練權重：`lerobot/smolvla_base`，版本 `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`。
- 凍結策略：使用預設設定，凍結視覺編碼器，只訓練動作專家（action expert）。
- 批次大小 32，動作序列長度 50。
- 學習率峰值 1e-4：前 1,000 步線性增加（warmup），之後以 cosine 曲線衰減。

```bash
lerobot-train --dataset.repo_id=tung/cup_instruct_dart --dataset.root=datasets/tung/cup_instruct_dart \
  --dataset.video_backend=pyav --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base \
  --policy.device=cuda --policy.use_amp=true --batch_size=32 --steps=30000 --save_freq=10000 \
  --log_freq=200 --seed=1000 --num_workers=8 --output_dir=outputs/train/smolvla_S4_dart \
  --wandb.enable=false --policy.push_to_hub=false
```

訓練紀錄為 `logs/train_slow.log` 與 `logs/train_smolvla_S4_dart.log`。最後一次記錄的訓練損失：ACT 為 0.034，SmolVLA 為 0.003。

## 6. 模型權重

| 模型 | 本機路徑 | 推論設定 | Hugging Face |
|---|---|---|---|
| 基本題最終模型：ACT，緩降放置示範 | `outputs/train/act_cup_slow/checkpoints/080000/pretrained_model` | `n_action_steps=100` | `OAO4643/act_cup_slow` @ `52f593c399e3f736d91d7d00521e348872cbf5c7` |
| 進階題最終模型：SmolVLA，修正示範（S4） | `outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model` | `n_action_steps=50`，flow matching 積分 10 步 | `OAO4643/smolvla_cup_instruct_dart` @ `f6507af43ee5544d3dd1cabbee32d424bc32ad46` |

## 7. 模型評估

在 `.venv-sim` 中執行。課程的 `eval/cup_stacking_eval.py` 與進階題的 `advanced/eval/cup_stacking_instruct_eval.py` 皆未經修改。並行環境數必須固定為 `--num_envs 2`，因為環境數會改變各回合的初始條件。

```bash
# 基本題，官方任務成功率（種子依序改為 42、7、1、2、3）
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_cup_slow/checkpoints/080000/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless

# 進階題，各指令方向的官方式任務成功率
python scripts/rollout.py --task=advanced/eval/cup_stacking_instruct_eval.py --policy_type=lerobot-smolvla \
  --policy_checkpoint_path=outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless
python3 advanced/instruct_stats.py official outputs/rollout/<評估紀錄>.jsonl
```

**第 14 秒堆疊成功率**：以相同參數改用 `report/stable_test/rollout_watch.py`。

- 每回合固定執行 14 秒，不提前終止；每 15 個控制步記錄一次兩杯位置。
- 以最後一筆紀錄（13.75 秒）判定：兩杯中心的水平距離 ≤ 2 cm，且高度差介於 8～10 cm。

```bash
CAPTURE_DIR=report/rollout_frames/seeds/stable_slow80k_s42 CAPTURE_EVERY=15 CAPTURE_IMAGES=0 \
python report/stable_test/rollout_watch.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_cup_slow/checkpoints/080000/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless
.venv/bin/python report/stack_stats.py report/rollout_frames/seeds/stable_slow80k_s42
# 進階題：python3 advanced/instruct_stats.py watch <紀錄資料夾> <評估紀錄>.jsonl
#         python3 report/advanced_watch_modes.py <紀錄資料夾> <評估紀錄>.jsonl
```

各種子的結果記錄於 `logs/seeds/results.tsv` 與 `logs/seeds/known.tsv`。`report/seed_stats.py` 依此計算平均值 ± 樣本標準差，並寫入 `report/seed_stats.json`。

## 8. 預期結果

下表為評估種子 42、7、1、2、3 的平均值 ± 樣本標準差，每個種子 100 回合。

| 模型 | 官方任務成功率 | 第 14 秒堆疊成功率 |
|---|---|---|
| 基本題 `act_cup_slow` 8 萬步 | 97.8 ± 1.3% | 82.2 ± 2.5% |
| 進階題 `smolvla_S4_dart` 3 萬步 | 86.0 ± 4.5%（官方式） | 62.0 ± 4.5%；500 回合中從未疊錯方向 |

SmolVLA 生成動作時會取樣隨機雜訊。因此以相同種子重新評估時，初始條件相同，但進階題個別回合的結果可能不同。
