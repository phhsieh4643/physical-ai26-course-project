# Course Project：Robot Learning from Evaluation Feedback

> Physical AI · Fall 2026 · 專題實作與繳交指南（繁體中文）
>
> 依課程 PDF 第 2–7 章及官方 GitHub 技術文件整理。以下以 Entry Level 為主；示範參數與實驗設計是建議，並非官方指定。指令尚未在 Isaac Sim 實際執行。

## 目錄

1. [專題目標與要求](#1-專題目標與要求)
2. [任務與模型](#2-任務與模型)
3. [環境建置](#3-環境建置)
4. [完整實作流程](#4-完整實作流程)
5. [三種 Generalization Axes](#5-三種-generalization-axes)
6. [驗證與失敗分析](#6-驗證與失敗分析)
7. [建議實驗設計](#7-建議實驗設計)
8. [報告與繳交](#8-報告與繳交)
9. [評分與進度清單](#9-評分與進度清單)
10. [參考資源](#10-參考資源)

## 1. 專題目標與要求

建立完整的機器人模仿學習（Imitation Learning）系統。核心不是單純提高 Success Rate，而是透過評估回饋辨識訓練資料缺口，提出改善策略並以實驗檢驗。

| 項目 | Entry Level（必做） | Advanced Level（依各校安排選做） |
|---|---|---|
| 任務 | 指定三項擇一 | 自訂任務 |
| 環境 | 使用提供的模擬環境 | 自訂場景、物件與成功條件 |
| 資料 | 收集 demonstrations | 自訂收集流程、相機等 |
| 模型 | 選擇、訓練、部署 policy | 可擴充學習架構 |
| 評估 | 官方 evaluation framework | 自訂評估協議與指標 |
| 驗證 | 至少一個 Generalization Axis，說明 spec 理由 | 擴充 ontology-based verification |
| 重現性 | 記錄資料、模型版本及實驗配置 | 額外提供完整程式、設定指南及重現清單 |

Advanced 必須先完成 Entry，且所有工作在模擬環境進行。Entry 不要求自創模型、三個任務全部完成或三個 axis 全部驗證。評分期待改善前後的比較。

```mermaid
flowchart TD
 A[Task and Environment Setup] --> B[Data Collection]
 B --> C[Dataset Inspection and Verification]
 C --> D[Policy Training]
 D --> E[Rollout and Evaluation]
 E --> F[Coverage Comparison and Failure Analysis]
 F --> G[Dataset Refinement]
 G --> B
 F --> H[Report and Submission]
```

## 2. 任務與模型

### 2.1 指定任務

| 任務 | 目標 | 評估時間上限 | Task ID |
|---|---|---:|---|
| Cup Stacking | 藍杯堆疊於粉紅杯 | 20 s | `HCIS-CupStacking-SingleArm-v0` |
| Cutlery Arrangement | 指定餐具排列（模擬） | 40 s | `HCIS-CutleryArrangement-SingleArm-v0` |
| Toy Blocks Collection | 三個積木放入收納盒 | 60 s | `HCIS-ToyBlocksCollection-SingleArm-v0` |

建議初次實作選 Cup Stacking，步驟較少；Toy Blocks 涉及多次抓取及放置，任務較長。這是難度推估，非官方分級。Cup Stacking 成功條件為兩杯 x、y 差各在 2 cm 內，藍杯高出 8–10 cm；積木任務則要求所有積木進入收納盒指定範圍。詳細判定由官方 eval 檔案決定，不應修改評估條件來提高分數。

### 2.2 Policy

| 模型 | 特性 | 使用任務文字 |
|---|---|---|
| ACT | Transformer action chunking，適合 baseline | 否 |
| Diffusion Policy | 擴散式動作序列生成 | 否 |
| GR00T | Vision-Language-Action（VLA） | 是 |
| SmolVLA、π0、π0.5 | 其他語言條件 policy 選項 | 是 |

官方推薦 ACT、Diffusion Policy、GR00T。其他可用選項包含 XVLA；請依 `docs/lerobot_training.md` 檢查模型需求。

預設 rollout contract：

| Key | Shape | 說明 |
|---|---|---|
| `observation.state` | `(9,)` | 7 個關節與 2 個手指位置 |
| `observation.images.front` | `(480,640,3)` | RGB 固定相機 |
| `observation.images.wrist` | `(480,640,3)` | RGB 腕部相機 |
| `task` | string | 任務文字 |
| `action` | `(8,)` | 7 個絕對關節位置目標及 1 個夾爪控制值 |

ACT 與 Diffusion 不讀取 task，因此不適合用來證明語言泛化改善。

## 3. 環境建置

### 3.1 硬體需求

- Ubuntu 22.04+、Linux x86_64、Python 3.11、uv、Git、ffmpeg、cmake、gcc、make。
- NVIDIA RTX GPU（具 RT cores），至少 16 GB VRAM，driver 570+。A100/H100/V100 可用於訓練，但不適用本專題需要相機渲染的模擬流程。
- 模擬環境約 40 GB 磁碟空間，資料與模型另計。
- Hugging Face 帳號與 token、Weights & Biases 帳號。亦可依課程安排使用 GlowsAI。

### 3.2 Fork 與安裝

#### 3.2.1 Git Repository 建立與管理

先在 GitHub Fork 官方 repository，邀請組員為 collaborators。以下指令中的 `<github-user>` 請替換成建立 Fork 的 GitHub 使用者名稱，再執行指令。

```bash
# 下載自己 Fork 的 Repository 至本機
git clone https://github.com/<github-user>/physical-ai26-course-project

# 進入專題目錄
cd physical-ai26-course-project

# 新增官方 Repository 為 upstream，方便同步官方更新
git remote add upstream https://github.com/HCIS-lab/physical-ai26-course-project

# 檢查遠端 Repository 名稱及 URL
git remote -v
```

| Remote | 對應 Repository | 用途 |
|---|---|---|
| `origin` | 自己 Fork 的 Repository | 上傳修改、組員協作 |
| `upstream` | 課程官方 Repository | 取得官方更新 |

只 push 到自己的 `origin`，不要 push 到 `upstream`。不要 commit token 或大型資料與 checkpoint。

```bash
# 將指定的修改加入暫存區（請替換檔案名稱）
git add path/to/modified_file
# 建立 commit，記錄本次修改
git commit -m "Update project configuration"
# 上傳至自己的 Fork
git push origin main
```

同步官方更新時（假設目前位於 main 分支）：

```bash
# 取得官方最新的遠端分支資訊
git fetch upstream
# 將官方 main 分支合併至目前分支
git merge upstream/main
# 將合併後的結果上傳至自己的 Fork
git push origin main
```

若出現 merge conflict，應先處理衝突再 push。

#### 3.2.2 為什麼需要兩套 Python 環境？

Isaac Sim 5.1.0 需要較舊版本的依賴套件（例如 NumPy 1.26、PyTorch 2.7），而模型訓練與資料驗證可使用較新的套件版本。因此官方將兩套虛擬環境獨立安裝，以避免 Dependency Conflict。兩套環境共用同一個 Repository 及本機資料目錄，不是重複安裝同一套環境。

| 項目 | General Environment | Simulator Environment |
|---|---|---|
| 虛擬環境 | `.venv` | `.venv-sim` |
| Shell 前綴 | `(general)` | `(simulator)` |
| Data Collection | — | ✓ |
| Data Verification | ✓ | — |
| Policy Training | ✓ | — |
| Policy Rollout | — | ✓ |
| 安裝 | `make install-gen` | `make install-sim` |
| 啟動 | `make launch-gen` | `make launch-sim` |

```mermaid
graph TD
    A[Project Repository] --> B[General .venv]
    A --> C[Simulator .venv-sim]
    B --> D[Policy Training / Data Verification]
    C --> E[Data Collection / Policy Rollout]
    D --> F[Shared datasets / checkpoints / outputs]
    E --> F
```

#### 3.2.3 首次安裝（Installation）

在 Repository 根目錄執行。若已啟動其他 Conda 環境，先執行 `conda deactivate`，避免環境變數與 Python 路徑衝突。以下為官方流程的簡化版本；將 `your-hf-username` 換成自己的 Hugging Face 使用者名稱。

```bash
# 安裝 General Environment（.venv），用於訓練與資料驗證
make install-gen

# 安裝 Simulator Environment（.venv-sim），約需下載 20 GB
make install-sim

# 在原始 Shell 設定 HF_USER，讓後續子 Shell 繼承
export HF_USER="your-hf-username"

# 啟動 General Environment，進入新的 Shell
make launch-gen

# 登入 Hugging Face，用於上傳及下載 Dataset / Checkpoint
hf auth login

# 登入 Weights & Biases，用於記錄模型訓練過程
wandb login

# 確認環境變數是否正確繼承
echo "$HF_USER"

# 離開 General Environment，返回原始 Shell
exit
```

`make` 會執行 Repository 的 `Makefile` 中定義的 target。兩個 install target 原則上只需執行一次；兩個 launch target 則用於日常進入對應的 Shell。登入時依提示輸入 Hugging Face Access Token 或 W&B API Key，不要將它們寫入 README、程式碼或 Git。

#### 3.2.4 為什麼官方指令重複設定 HF_USER？

`export` 設定的環境變數只會傳給目前 Shell 及其子程序，不會反向傳回父 Shell。如果在 `make launch-gen` 之後才設定 `HF_USER`，執行 `exit` 離開 General Shell 後，這個設定不會傳回原始 Shell，因此下一次進入 Simulator Shell 時可能需要重新設定。

```mermaid
graph TD
    A[原始 Shell] -->|make launch-gen| B[General Shell]
    B --> C[export HF_USER]
    C -->|exit| D[返回原始 Shell：不會取得子 Shell 的新變數]
    D -->|make launch-sim| E[Simulator Shell]
    E --> F[重新設定 HF_USER]
```

簡化方法是在原始 Shell 先執行 `export HF_USER="your-hf-username"`，再啟動子 Shell；通常會自動繼承。若啟動腳本清除或覆蓋變數，仍需在子 Shell 內重新設定。可使用 `echo "$HF_USER"` 確認。

#### 3.2.5 日常使用（Usage）

資料收集與模型評估：

```bash
# 在 Repository 根目錄設定 HF_USER（若尚未設定）
export HF_USER="your-hf-username"
# 進入 Simulator Environment
make launch-sim
# 在此執行 Data Collection / Policy Rollout 指令
# 完成工作後執行 exit 返回原始 Shell
```

模型訓練與資料驗證：

```bash
# 在 Repository 根目錄設定 HF_USER（若尚未設定）
export HF_USER="your-hf-username"
# 進入 General Environment
make launch-gen
# 在此執行 Policy Training / Data Verification 指令
# 完成工作後執行 exit 返回原始 Shell
```

兩套環境也可以分別開在不同 Terminal，切換前確認提示字元與 `HF_USER`。不要在尚未退出的 General Shell 中再啟動 Simulator Shell，反之亦然。

#### 3.2.6 避免每次手動設定 HF_USER（選用）

若使用 Bash，可將使用者名稱寫入 `~/.bashrc`，讓之後開啟的互動式 Bash 自動設定。以下追加指令只需執行一次；若已有相同設定，請直接編輯原有設定而非重複追加。

```bash
# 將 HF_USER 加入 Bash 啟動設定（先替換使用者名稱）
echo 'export HF_USER="your-hf-username"' >> ~/.bashrc
# 重新載入 Bash 設定
source ~/.bashrc
# 確認設定
echo "$HF_USER"
```

後續指令可使用 `"$HF_USER/cup_v1"` 代表 Hugging Face Dataset Repository ID。此處只儲存使用者名稱，不是 Access Token。其他 Shell 或容器可能使用不同啟動設定，仍需確認環境變數。

#### 3.2.7 指令功能與執行頻率

| 指令 | 功能 | 執行頻率 |
|---|---|---|
| `make install-gen` | 安裝 General Environment | 首次安裝或需要重建時 |
| `make install-sim` | 安裝 Simulator Environment | 首次安裝或需要重建時 |
| `make launch-gen` | 啟動 General Shell | 每次需要訓練或驗證時 |
| `make launch-sim` | 啟動 Simulator Shell | 每次需要收集或評估時 |
| `hf auth login` | Hugging Face 認證 | 首次登入或認證失效時 |
| `wandb login` | W&B 認證 | 首次登入或認證失效時 |
| `export HF_USER=...` | 設定目前 Shell 與子程序的變數 | 新 Shell 尚未繼承或設定時 |
| `echo "$HF_USER"` | 確認環境變數 | 有需要時 |
| `exit` | 離開目前 Shell | 工作完成或切換環境時 |

Hugging Face 登入資訊通常儲存在使用者的本機認證快取，不必每次啟動虛擬環境都重新登入；若切換使用者、容器或機器，請使用 `hf auth whoami` 確認認證狀態，必要時重新登入。

替代容器方案：`make launch-isaaclab`；GlowsAI 有 `make launch-isaaclab-glowsai-4090` 與 `make launch-isaaclab-glowsai-l40s`。依硬體選擇，並在容器中確認 `HF_USER` 與認證是否可用。上述簡化流程與 Bash 設定為使用建議，尚未在本專題的實際啟動腳本中測試；若有差異，以官方 PDF 第 4.3–4.5 節及 Repository 文件為準。

### 3.3 Repository 重點路徑

| 路徑 | 用途 |
|---|---|
| `packages/simulator/src/simulator/tasks/` | 場景、物件、randomization、成功條件 |
| `packages/simulator/src/simulator/datagen/state_machine/` | 自動示範流程 |
| `packages/simulator/src/simulator/utils/` | Recorder、randomization、rollout log |
| `packages/data_verification/` | ontology、SHACL、各 axis verifier |
| `eval/` | 官方評估設定 |
| `specs/` | 各任務的 TTL 模板 |
| `scripts/store.py` | ingest、verify、compare、explore、query |
| `docs/` | 詳細官方操作指南 |
| `datasets/`, `outputs/`, `checkpoints/`, `stores/` | 執行產物，不透過 Git 共享 |

## 4. 完整實作流程

以下命令以 Cup Stacking + ACT 為示範，所有 `<...>` 為需替換的內容。假設在 repository 根目錄執行。

### Step 1：收集 Baseline Dataset（Simulator）

State machine 自動收集；keyboard teleoperation 可由人示範，需 GUI；也可自行設計收集法。兩種官方方法可擇一。記錄各方法貢獻的 episode 比例。

```bash
python scripts/datagen/generate.py \
  --task HCIS-CupStacking-SingleArm-v0 \
  --num_demos 50 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id "$HF_USER/cup_v1" --seed 42
```

`--num_demos` 在 state machine 代表嘗試數，不等於成功儲存數。使用 `--resume` 可追加既有資料；建議保留第一輪資料版本以利比較。`--use_lerobot_recorder` 是必要選項，否則一般 HDF5 無法供此流程訓練與驗證。資料以 60 FPS 記錄，reset 後前五步略過；正常以 Ctrl+C 結束而非強制 kill。

### Step 2：檢查 Dataset（General）

利用 LeRobot Dataset Visualizer 檢查首幀、最後一幀、兩個相機、關節曲線及任務完成情況。

```python
import os
from lerobot.datasets.lerobot_dataset import LeRobotDataset
repo = f"{os.environ['HF_USER']}/cup_v1"
ds = LeRobotDataset(repo, root=f"datasets/{repo}")
print(ds.num_episodes, ds.num_frames, ds.fps)
print(list(ds.features))
```

### Step 3：資料驗證（General）

先依第 5 章填寫 spec，再執行：

```bash
uv run python scripts/store.py ingest --dataset "datasets/$HF_USER/cup_v1"
uv run python scripts/store.py verify --store stores/cup_v1 \
  --spec my_specs/object_pose.ttl
```

### Step 4：訓練（General）

```bash
lerobot-train \
  --dataset.repo_id="$HF_USER/cup_v1" \
  --dataset.root="datasets/$HF_USER/cup_v1" \
  --policy.type=act --policy.device=cuda \
  --policy.repo_id="$HF_USER/cup_act_v1" \
  --output_dir=outputs/train/cup_act_v1 \
  --job_name=cup_act_v1 --wandb.enable=true
```

記錄 learning rate、batch size、training steps、optimizer、normalization、augmentation、seed、chunk size、n_action_steps。GPU OOM 時可調低 batch size。保留 loss curve 與 checkpoint 的完整 `pretrained_model` 目錄（含 config、權重、前後處理與 normalization stats）。輸出目錄需尚未存在。

### Step 5：Rollout（Simulator）

```bash
python scripts/rollout.py \
  --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/cup_act_v1/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=50 --seed=42 --headless
```

`--eval_rounds` 必須為正值才會自動停止並輸出成功率。使用官方時間上限；`--policy_action_horizon` 可覆寫模型設定，但比較時須記錄並控制。自動產生 `outputs/rollout/<timestamp>.jsonl`，包含 checkpoint、seed、初始條件、任務文字及結果。50 次為文件示例，不是硬性最低值。

### Step 6：比較與改善（General）

```bash
uv run python scripts/store.py compare --store stores/cup_v1 \
  --spec my_specs/object_pose.ttl \
  --rollout-log outputs/rollout/<timestamp>.jsonl
```

依資料覆蓋不足區域、實際失敗案例與模型表現調整收集設定，建立 v2，重新執行 Step 2–6。不要用 private test 作為訓練或調參依據。

## 5. 三種 Generalization Axes

### 5.1 總覽

本專題參考 STAR-Gen taxonomy，選取三種因素，而非實作完整 taxonomy。三種 axis 分別對應空間／視覺／語意變化。

| Axis | STAR-Gen | 變因 | 驗證資料 | Spec |
|---|---|---|---|---|
| Object Poses | VB-POSE | 初始位置 | `object_position.<name>` | `object_pose.ttl` |
| Image Augmentations | V-AUG | 光強度與色溫 | `lighting.rect_light` | `image_augmentation.ttl` |
| Object Properties | S-PROP | 名稱或顏色稱呼 | `task_index`、task text、`object_color.<name>` | `object_property.ttl` |

Entry 至少選一種。建議 ACT/Diffusion 選前兩種；若欲研究語意則選語言條件模型。選擇 spec 應以 public evaluation 條件、任務需求及收集預算為基礎，不能只依已收集資料反推容易通過的要求。

### 5.2 Object Poses（VB-POSE）：物體初始位置

**目的：** 檢查資料是否涵蓋不同起始位置，使模型有機會學會不同空間條件的操作。僅檢查起始 x、y，不檢查旋轉、完整 6-DoF pose 或軌跡覆蓋。z 雖有記錄，但不納入平面 grid。

- 每個物體獨立設定矩形區域與 grid；座標為環境座標，單位 m。
- 從 `eval/<task>_eval.py` 的 `init_state.pos`、`pose_range` 確認公開測試範圍。
- 資料欄位為 float32 `(3,)`，使用每個 episode 第一個記錄幀。

**Spec 參數（修改官方模板的 TODO，保留原有 RDF links 與 prefixes）：**

| 欄位 | 說明 | 示範 |
|---|---|---|
| `cp:name` | scene 物件名稱 | `blue_cup` |
| `cp:areaXMin`, `cp:areaXMax` | x 範圍 | 8.80, 9.00 |
| `cp:areaYMin`, `cp:areaYMax` | y 範圍 | 6.38, 6.58 |
| `cp:numCellW`, `cp:numCellH` | x/y 分格數 | 4, 4 |
| `cp:minEpisodesPerCell` | 每格最低 episode 數 | 5 |

範例範圍依官方 Object Poses 指南中的藍杯 public eval 位置；4×4 與最低 5 筆為本 README 示範。其他物體需各自確認，不可直接複製藍杯座標。

以此例，每格 5 cm × 5 cm，理想均勻分布下單一物體至少需 80 個成功 episode。隨機收集通常需要更多；不同物體可共享同一 episode，不能直接將各物體最低數量相加。

示意（非實際數據）：

| y \\ x | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 3 | 2 | 5 | 7 | 0 |
| 2 | 6 | 8 | 9 | 4 |
| 1 | 7 | 10 | 6 | 5 |
| 0 | 1 | 4 | 8 | 6 |

符合要求的格子為 11/16（68.75%）。0、1、2、4 筆的格子需要補充資料。這是 grid coverage，不等於 rollout coverage 或成功率。

**改善方法：** 修改收集環境的初始位置 randomization 範圍，優先收集失敗較多且資料不足的 cell；檢查相機視野、可達性、示範是否真正成功。若 rollout 落於 spec 外，檢查是否應擴大目標範圍；若修改 spec，保留舊版供公平比較。

**輸出與判讀：** `object_pose__<object>.png` 熱圖；紅色代表低於最低數，綠色代表符合。所有被指定物體均符合覆蓋才算該 episode 在此 axis 內。物體各自覆蓋不代表其相對位置或聯合分布充分。

### 5.3 Image Augmentations（V-AUG）：光照條件

**目的：** 測試不同亮度、冷暖色調下，視覺 policy 能否保持穩定。此處只驗證模擬場景光照，不是一般影像 augmentation（blur、contrast、crop 等）。

資料欄位 `lighting.rect_light` 為 float32 `(2,)`，內容 `[intensity, color_temperature]`；前者為 USD 光強設定值（不應直接稱為 lux），後者單位 K。低色溫偏暖、高色溫偏冷。

官方 repository 指南列出的範圍（以實際 checkout 的 eval/config 為準）：

| 因素 | 收集預設 | Public evaluation |
|---|---:|---:|
| Intensity | 4500–5500 | 2500–8000 |
| Color temperature | 5300–5900 K | 3000–6500 K |

因此原始資料可能只涵蓋測試條件的一小部分。

**Spec 參數：**

| 欄位 | 說明 | 示範 |
|---|---|---|
| `cp:lightName` | 光源 | `rect_light` |
| `cp:intensityMin`, `cp:intensityMax` | 光強範圍 | 2500, 8000 |
| `cp:colorTemperatureMin`, `cp:colorTemperatureMax` | 色溫範圍 | 3000, 6500 |
| `cp:numBinsIntensity` | 光強分格 | 4 |
| `cp:numBinsColorTemperature` | 色溫分格 | 3 |
| `cp:minEpisodesPerCell` | 每格最低數 | 5 |

此示範需至少 60 筆均勻分布的成功資料，光強每格 1375、色溫每格約 1167 K。實際隨機採樣需要更多。

**改善方法：** 在收集用 task config 的 `randomize_light_conditions` 中調整 `intensity_range` 與 `color_temperature_range`，優先補充缺少的光照組合。例如偏暗且暖色的區域樣本不足，先補該區而非盲目增加原始光照的資料。保持 eval 檔不變。

**輸出與判讀：** `image_augmentation__rect_light.png`，x 軸光強、y 軸色溫。以 cell 中成功／總次數比較 rollout；落在 spec 外或樣本數不足均為 uncovered。光照覆蓋充分不等於影像對比、遮擋、其他光源或位置×光照的聯合覆蓋充分。

### 5.4 Object Properties（S-PROP）：任務文字的物體指稱

**目的：** 檢查 policy 是否能理解同一物體以名稱或顏色描述的不同語意形式。此 axis 不改變物體實際顏色、形狀或任務目標。

以 Cup Stacking 為例，`blue cup` 與 `blue object` 指同一藍杯；Toy Blocks 中 `bridge` 與 `green object` 指同一積木。官方預填詞組應保持不變。餐具任務的官方模板亦包含兩種指稱，詳見原始文件。

| 欄位 | 說明 |
|---|---|
| `task_index` | 對應 `meta/tasks.parquet` 中任務文字 |
| `object_color.<name>` | RGB diffuse material color，float32 `(3,)`，確認外觀一致 |
| `cp:phrase` | 官方預填名稱／顏色詞組 |
| `cp:minEpisodesPerReference` | 每一種詞組的最低 episode 數 |

若設定最低 20 筆，名稱形式與顏色形式各需 20 筆。每個 episode 使用同一種指稱形式，所以理想平衡時至少 40 筆即可涵蓋兩種形式，而非每個物體各收 40 筆。

**收集設定：** 調整 task config 中 `reference_weights`。官方 GitHub 指南的設定表列收集預設 name=0.99、color=0.01，公開評估為各 0.5；指南部分敘述仍稱預設只有名稱形式，存在不一致，因此以實際程式設定為準。建議改善資料時採平衡比例，並用實際成功儲存的 episode 統計確認。

```python
# 示範：收集環境設定，並非完整 task config
reference_weights = {"name": 0.5, "color": 0.5}
```

**Spec：** 複製 `object_property.ttl`，將每個物體的 `cp:minEpisodesPerReference` 的 TODO 改為正整數，例如 `20`，保留官方 `cp:phrase` 和原有連結。數字不加引號。

**結果判讀：**

| Reference | Dataset episodes（假設） | Minimum | 狀態 |
|---|---:|---:|---|
| blue cup | 98 | 20 | seen |
| blue object | 2 | 20 | unseen |

`seen` 表示詞組樣本數達標；`unseen` 表示不足（包含零筆）；`unrecognized` 表示沒有匹配 spec 詞組，不計入覆蓋。物體顏色若意外改變，驗證也會指出問題。使用文字統計與 per-reference 成功率表呈現，不假設此 axis 一定輸出 grid heatmap。

**改善方法：** 增加不足指稱形式的收集權重，避免任意更改官方 phrase；用語言條件模型比較兩種文字形式下的成功率。ACT/Diffusion 不讀取文字，不能將其兩組成功率差異解釋為語言理解能力。即使用 VLA，固定任務也可能只靠視覺完成，因此成功率不能單獨證明真正的 language grounding。

## 6. 驗證與失敗分析

### 6.1 共通操作

```bash
mkdir -p my_specs
# 依實際 specs 子目錄名稱替換 <task-directory>
cp specs/<task-directory>/object_pose.ttl my_specs/
cp specs/<task-directory>/image_augmentation.ttl my_specs/
cp specs/<task-directory>/object_property.ttl my_specs/
# 以編輯器填完選用 spec 的 TODO 後執行
uv run python scripts/store.py ingest --dataset "datasets/$HF_USER/cup_v1"
uv run python scripts/store.py verify --store stores/cup_v1 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
uv run python scripts/store.py explore --store stores/cup_v1
```

若僅選一個 axis，刪除其他 spec 參數即可。`verify` 可回傳 exit code 1 表示未符合要求，不一定是程式壞掉。ERROR 表示驗證無法執行；VIOLATION 表示未達要求；WARNING 表示需留意；RESULT 為整體是否通過。

```bash
uv run python scripts/store.py compare --store stores/cup_v1 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl \
  --rollout-log outputs/rollout/<timestamp>.jsonl
uv run python scripts/store.py query --store stores/cup_v1 \
  --query-file queries/uncovered_cells.rq
```

每一 dataset 有獨立 store；`dataset.ttl` 儲存 episode 初始因素，`findings/` 儲存驗證發現，`figures/` 與 `figures/compare/` 儲存圖表。重新 ingest 或 verify 可能覆蓋舊結果，先保存每輪圖表及 log。

### 6.2 知識表示工具

| 工具 | 用途 |
|---|---|
| Ontology / OWL | 定義 episode、物體、axis、requirement 等概念及關係 |
| RDF / Turtle | 儲存資料與 spec 的結構化事實 |
| SHACL | 驗證數值範圍、數量門檻與約束 |
| SPARQL | 查詢缺資料區域、episode 統計等 |

Entry 使用既有框架，不必重寫 ontology。

### 6.3 指標及分組

- Overall SR = 成功 rollout 數 / 完成 rollout 數。
- Grid coverage = 達標 cell 數 / spec 的 cell 總數（位置與光照）。
- Rollout coverage = covered rollout 數 / 完成 rollout 數。
- ID SR = covered 組成功數 / covered 組總數。
- OOD SR = uncovered 組成功數 / uncovered 組總數。
- 多個 spec 同時比較：只有各 axis 都 covered 才算 combined ID；此判定並不保證因素的聯合分布有充分樣本。

分母為零時應報 N/A，而非 0%。同時報成功數與總數，避免小樣本百分比誤導。

| 觀察 | 可能原因 | 後續驗證 |
|---|---|---|
| uncovered 區域失敗較多 | 資料分布缺口 | 針對缺口補資料，重新訓練 |
| covered 區域仍常失敗 | demonstration 品質、模型能力、控制參數等 | 觀看 rollout、檢查資料與 loss、做控制變因實驗 |
| 覆蓋改善但 SR 未改善 | 所選因素不足以解釋失敗 | 分析其他因素、動作品質與聯合分布 |
| loss 下降但 SR 不升 | 模仿誤差累積或訓練／測試分布差異 | 對照 trajectory 與不同 checkpoint |

這些只是待檢驗假設。Coverage 是診斷證據，不是失敗原因的因果證明。

## 7. 建議實驗設計

### 7.1 最小完整方案

建議 Cup Stacking + ACT + Object Poses；可再加入 Lighting。先收約 100–200 筆成功示範做 baseline（非官方門檻），依 grid 數、每格最低數與計算資源調整。公開評估可固定 seed 42、100 次 rollout（建議值），必要時以多個預先固定 seed 評估穩定性。

| Experiment | Dataset | Policy | 目的 |
|---|---|---|---|
| E1 Baseline | 原始收集分布 | ACT | 建立初始表現 |
| E2 Refined | 補充覆蓋不足區域 | ACT | 驗證 feedback-driven refinement |
| E3（選做） | 與 E2 同樣資料量、隨機追加 | ACT | 區分資料量與針對性收集 |
| E4（選做） | 同 E2 | Diffusion | 比較架構 |

若使用語意 axis，改採語言條件 policy，控制其餘因素，對照 name-heavy 與 balanced datasets。

### 7.2 結果表模板（待填真實數據）

| Metric | Baseline | Refined | Random-add（選做） |
|---|---|---|---|
| Successful dataset episodes | — | — | — |
| Object pose coverage | — | — | — |
| Lighting coverage | — | — | — |
| Reference coverage | — | — | — |
| Overall SR (success/total) | — | — | — |
| Rollout coverage | — | — | — |
| ID SR (success/total) | — | — | — |
| OOD SR (success/total) | — | — | — |
| Training steps / seed | — | — | — |

維持相同 eval、timeout、seed、模型架構及主要訓練配置。固定 baseline 的 covered/uncovered 分組另做比較，否則 v2 覆蓋改變會導致 ID/OOD 樣本組成不同。報告同時呈現每輪當下的 coverage 與固定分組的改善。若重新調參，記錄差異與理由。保留成功與失敗案例截圖。

## 8. 報告與繳交

### 8.1 資源上傳與重現性

```bash
hf auth login
hf upload "$HF_USER/cup_v1" "datasets/$HF_USER/cup_v1" --repo-type dataset
hf upload "$HF_USER/cup_act_v1" outputs/train/cup_act_v1/checkpoints/last/pretrained_model --repo-type model
```

對每個報告使用的 dataset/checkpoint 記錄 HF commit hash；必要時以 `hf download ... --revision <commit>` 取回指定版本。記錄 Git commit、環境版本、seed、eval 檔、完整訓練及 rollout 參數。公開 GitHub 放原始碼與填妥的 specs；HF 放使用的 datasets 和最終最佳 checkpoint。確認連結可公開存取，不提交密鑰。

### 8.2 報告格式（官方）

單一英文 PDF，最多 15 頁（含 references、appendices）。以下章節順序必須保持：

| Section | 內容 |
|---|---|
| 1. Task Description | 任務與目標 |
| 2. Data Collection | episode 總數、state machine/teleop/自訂方法占比、資料視覺化、改動理由 |
| 3. Policy Training | 架構、訓練流程、hyperparameters、optimization |
| 4. Experimental Results | axis 選擇理由、spec、驗證達標與否、coverage figures、ID/OOD SR、後續資料改善、loss curves、rollout SR／次數／成功條件、截圖、改善前後比較 |
| 5. Discussion | 困難、洞察、限制與改善方向 |
| 6. Work Distribution | 各組員工作與貢獻百分比（合計 100%） |
| 7. Resources | 公開 GitHub、HF datasets、最終最佳 HF checkpoint |

Advanced 組另加入自訂任務動機、設計、評估準則、驗證工具擴充與重現清單，清楚區分兩級內容。

### 8.3 Presentation 與 ZIP

英文簡報，最多 15 分鐘（含 Advanced）。內容包括任務、pipeline/method 修改、關鍵學習與反思；影片是否需要由各校公告決定。若有 Advanced，兩級放在同一影片。

```text
<group-id>_cp.zip
├── report.pdf
└── video.mp4  # 僅在校方要求時
```

不要額外包一層資料夾；datasets、weights、原始碼不需塞進 ZIP，依規定以公開資源連結提供。繳交期限、平台、遲交規則、leaderboard 及進階級開放狀況需確認校方公告。

## 9. 評分與進度清單

評分包含資料品質、policy 表現、評估方法、資料驗證與迭代改善、重現性、報告及簡報品質。PDF 未指定各項百分比，也未承諾 leaderboard 加分。

### Phase 1：環境

- [ ] 選定任務、Fork repo、分工
- [ ] 安裝兩套環境並確認模擬器可運作
- [ ] 設定 HF/W&B 帳號

### Phase 2：Baseline

- [ ] 收集與視覺檢查 demonstrations
- [ ] 選定至少一個 axis、填妥 spec、記錄理由
- [ ] Ingest、verify、保存圖表
- [ ] 訓練 policy、保存 loss 與 checkpoint
- [ ] Rollout、保存 log 和截圖
- [ ] Compare，分析 ID/OOD 與失敗案例

### Phase 3：Improvement

- [ ] 提出可檢驗的失敗原因
- [ ] 依資料缺口補充 v2 dataset
- [ ] 重複 verify、train、rollout、compare
- [ ] 比較兩輪結果與限制

### Phase 4：Submission

- [ ] HF datasets、最佳 checkpoint 已公開並記錄 commit hash
- [ ] GitHub 原始碼、specs、重現說明已更新
- [ ] 英文報告七章完整且不超過 15 頁
- [ ] 貢獻比例合計 100%
- [ ] 確認簡報／影片要求、期限及平台
- [ ] 正確打包 ZIP

## 10. 參考資源

- 課程原始 PDF：`Course_Project_Robot_Learning_from_Evaluation_Feedback.pdf`，§2–3（要求與流程）、§4–5（實作）、§6–7（評分與繳交）。
- [Official repository](https://github.com/HCIS-lab/physical-ai26-course-project)
- [Data Verification](https://github.com/HCIS-lab/physical-ai26-course-project/blob/main/docs/data_verification.md)
- [Object Poses](https://github.com/HCIS-lab/physical-ai26-course-project/blob/main/docs/object_pose.md)
- [Image Augmentations](https://github.com/HCIS-lab/physical-ai26-course-project/blob/main/docs/image_augmentation.md)
- [Object Properties](https://github.com/HCIS-lab/physical-ai26-course-project/blob/main/docs/object_property.md)
- [LeRobot Training](https://github.com/HCIS-lab/physical-ai26-course-project/blob/main/docs/lerobot_training.md)
- [Rollout](https://github.com/HCIS-lab/physical-ai26-course-project/blob/main/docs/rollout.md)
- [STAR-Gen](https://arxiv.org/abs/2503.01238)

GitHub 補充資料查閱日期：2026-12-01。官方 repo 可能更新，實際參數應以組內固定的 commit 為準。本文件不是正式課程公告，且未實際執行命令或驗證模型效能。
