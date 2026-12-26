# Physical AI · Fall 2026 Course Project: Robot Learning from Evaluation Feedback

Affiliation: Department of Electrical Engineering, National Cheng Kung University

## Team Members

| Student ID | Name |
|------------|------|
| N28141513 | Hsieh, Ping-Hung |
| N2615XXXX | |
| N2615XXXX | |
| N2615XXXX | |

## 1. Task Description

Cup Stacking 任務（`HCIS-CupStacking-SingleArm-v0`）要求 Franka Panda 機械手臂依相機影像與關節狀態，將藍杯堆疊於粉杯上。每回合隨機改變杯體位置、光照及文字描述。本研究以 Action Chunking Transformer（ACT）探討示範資料與訓練設定對任務成功率及堆疊品質的影響。

### (Advanced) Instruction-conditioned Cup Stacking

基本題的堆疊方向固定。為檢驗模型是否能依文字指令改變操作，本研究設計雙方向杯體堆疊任務，要求機械手臂依指令選擇待抓取杯體與目標杯體。兩種方向使用相同場景、感測資訊及寬範圍初始條件，文字指令決定正確的堆疊方向。

蒐集任務為 `HCIS-CupStacking-Instruct-v0`，評估任務為 `Advanced-CupStacking-Instruct-Eval-v0`，評估程式為 `advanced/eval/cup_stacking_instruct_eval.py`。藍疊粉與粉疊藍皆要求依指令移動的杯體高於另一杯 8–10 cm，且兩杯 x、y 偏差各不超過 2 cm；疊錯方向判定為失敗。

### Experimental Environment

本研究使用 NVIDIA Isaac Sim 與 Isaac Lab 建立機械手臂模擬環境，並透過 LeRobot 框架進行模仿學習模型訓練。

*Table I. Experiments Environments.*

| 項目 | 實驗設定 |
|------|---------|
| GPU | NVIDIA RTX 4090 (24 GB) |
| Robot | Franka Panda (7-DoF) |
| Simulation Platform | Isaac Sim 5.1.0、Isaac Lab |
| Imitation Learning Framework | LeRobot 0.4.4 |
| Deep Learning Framework | PyTorch 2.7.0 |
| Control Frequency | 60 Hz |
| Evaluation Time Limit | 20 sec / episode |

### Task Success Criteria

根據課程提供的官方評估程式 `eval/cup_stacking_eval.py`，若機械手臂於 20 秒內滿足以下兩項條件，即判定任務成功並終止該回合：
1. 藍杯與粉杯在 x 軸及 y 軸方向上的位置偏差皆不超過 2 cm。
   -  $|x_b-x_p|\leq 0.02\ \mathrm{m}$
   -  $|y_b-y_p|\leq 0.02\ \mathrm{m}$
2. 藍杯相對於粉杯的垂直高度差介於 8–10 cm。 
   - $0.08\ \mathrm{m}\leq z_b-z_p\leq 0.10\ \mathrm{m}$

其中， $(x_b,y_b,z_b)$ 與 $(x_p,y_p,z_p)$ 分別代表藍杯與粉杯的位置座標。

然而官方評估僅判斷任務執行過程中是否曾達到上述條件，未進一步確認夾爪釋放後的堆疊狀態。因此本研究後續另外引入固定終止時刻的堆疊成功率作為補充評估指標，以分析模型的實際堆疊品質。
## 2. Data Collection

### 2.1. Data Collection Method

示範由課程提供的 State Machine 及其改良版本產生。示範程式可直接取得杯體位置，依 Fig. 1 的流程操作手臂；模仿學習模型則以影像與關節狀態推斷動作。

![Fig. 1](./figures/en/fig01_state_machine_flow.png)

*Fig. 1. State machine workflow for expert demonstration generation.*

資料收集時使用平行模擬環境，各環境獨立隨機取樣初始條件，並以 60 Hz 記錄感測資訊與控制動作。多數批次使用四個環境，`cup_slow` 使用八個。示範依對應版本的保留條件篩選，並以 LeRobot Dataset 格式儲存。

所有示範資料均由原始或改良 State Machine 自動產生（100%），未使用 Keyboard Teleoperation（0%）或其他獨立實作的資料收集方法（0%）。依各批資料的組成推算，基本題共收集 5,942 筆不重複示範，進階題共 1,324 筆，合計 7,266 筆。此數量包含 `cup_v3` 新增的 138 筆，以及建立 `cup_instruct_s5` 時新增的 188 筆；後者刪除的 38 筆已收集示範仍計入總數。資料欄位如 Table II 所示。

*Table II. Data fields of the collected demonstration dataset.*

| Data | Dimension / Format | Description |
|------|--------------------|-------------|
| Front Camera | 640 × 480 × 3 (W × H × C) | 正面 RGB 相機影像 |
| Wrist Camera | 640 × 480 × 3 (W × H × C) | 腕部 RGB 相機影像 |
| Robot State | 9 | 七個手臂關節及兩個夾爪手指的位置 |
| Action | 8 | 七個關節目標角度及一個夾爪控制指令 |
| Object Positions | 3 per object | 杯體的三維位置 |
| Lighting Conditions | 2 | 光照強度及色溫 |
| Task Instruction | Text | 任務文字描述 |

相機影像與關節狀態作為模型輸入，控制動作作為訓練目標。杯體位置與光照條件用於資料驗證，而任務文字描述除用於資料驗證外，亦作為進階題 SmolVLA 模型的額外輸入。Fig. 2 為 LeRobot Dataset Visualizer 以 Hugging Face repository ID 載入 `cup_slow` 後的第 0 筆示範：第一幀為重置後的場景，最後一幀藍杯已疊於粉杯上，兩台相機的視角正確，狀態曲線與手臂及夾爪的動作一致。

![Fig. 2](./figures/en/fig02_demonstration_example.png)

*Fig. 2. Episode 0 of `cup_slow` in the LeRobot Dataset Visualizer. (a) First and (b) last frame from the wrist (left) and front (right) cameras. (c) Action (orange) and joint-state (blue) curves; the visualizer groups series of similar scale, and action dim_7 is the gripper command (+1 open, −1 closed).*

### 2.2. Dataset Configuration

杯體初始位置與光照各分為課程預設的窄範圍（N）及官方評估使用的寬範圍（W），如 Table III 所示。

*Table III. Sampling ranges of object positions and lighting conditions.*

| Parameter | Narrow (N) | Wide (W) |
|-----------|------------|----------|
| Blue Cup Position | x: 8.90–9.00 m / y: 6.47–6.57 m | x: 8.80–9.00 m / y: 6.38–6.58 m |
| Pink Cup Position | x: 9.09–9.12 m / y: 6.45–6.48 m | x: 9.00–9.20 m / y: 6.38–6.58 m |
| Lighting Intensity | 4500–5500 | 2500–8000 |
| Color Temperature | 5300–5900 K | 3000–6500 K |

杯體位置為 Isaac Sim 世界座標系中的水平座標，機械手臂基座位於 (9.00, 6.00) m。光照強度為 RectLight 的 `intensity` 參數，並非實際照度（lux）。兩杯的初始取樣距離至少為 11 cm，不符時重新取樣；實際記錄的位置可能與取樣設定存在些微偏差。寬範圍使用本研究新增的 `CupStackingWideEnvCfg`（`HCIS-CupStacking-SingleArm-Wide-v0`），課程原有環境設定保留不變。

同時包含窄範圍與寬範圍示範資料的資料集定義為混合分布（Mixed）。此外，課程預設的物體名稱與顏色描述取樣比例為 99% 與 1%，後續部分資料集調整為各占 50%，以符合官方評估設定。由於 ACT 不接收文字指令，因此此項設定主要用於資料驗證。

### 2.3. Dataset Description

Table IV 列出各資料集的收集範圍、筆數與用途。

*Table IV. Summary of datasets used in the Entry and Advanced Level experiments.*

| Dataset | Sampling Range | Episodes | Description |
|---------|----------------|---------:|-------------|
| **Entry Level** | | | |
| `cup_v1` | N/N | 151 | 初始收集資料集，作為研究起點 |
| `cup_v2` / `cup_v3` | Mixed / N/N | 289 / 289 | 皆含 `cup_v1`，分別新增 138 筆寬／窄範圍示範 |
| `cup_final` | Mixed | 1189 | `cup_v2` + 900 筆改良對準示範資料 |
| `cup_rel` | W/W | 1202 | 改善夾爪釋放策略與資料保留條件 |
| `cup_rel2` | W/W | 1204 | 加入杯體中心偏差補償 |
| `cup_slow` | W/W | 1207 | 加入緩降放置策略，作為最終提交模型的訓練資料 |
| `cup_abl_NN` / `NW` / `WN` / `WW` | N/N / N/W / W/N / W/W | 250 / 251 / 250 / 251 | 位置與光照範圍的消融實驗 |
| **Advanced Level** | | | |
| `cup_instruct` | W/W | 672 | 指令條件示範資料 |
| `cup_instruct_dart` | W/W | 1136 | `cup_instruct` + 464 筆採用擾動修正策略收集的資料 |
| `cup_instruct_s5` | W/W | 1286 | 移除 38 筆未通過檢查的示範，新增 188 筆長距離粉疊藍示範 |

*Note: Sampling Range represents object position and lighting ranges, respectively. N: Narrow; W: Wide; Mixed: a combination of N/N and W/W demonstrations. Ablation dataset suffixes, ranges, and episode counts are listed in corresponding order.*

`cup_final` 含 `cup_v1` 的 151 筆原始示範、138 筆夾取前對準的寬範圍示範，以及 900 筆同時使用夾取前與放杯前對準的寬範圍示範。前兩批合併為 `cup_v2`。

基本題以 `cup_final`、`cup_rel`、`cup_rel2` 和 `cup_slow` 比較示範策略。四組 `cup_abl` 採用 `cup_rel2` 的示範程式及相近筆數，以 2 × 2 設計分析杯體位置與光照範圍的影響。策略比較中的保留條件及部分模型的訓練步數亦不同。

#### Demonstration Refinement

為改善專家示範的操作品質，本研究逐步調整 State Machine 的操作策略：

1. **Pre-grasp Alignment：** 當夾爪中心與待抓取杯體中心的水平偏差不超過 8 mm 時，才執行下降與夾取動作。

2. **Pre-release Alignment：** 當夾爪中心與目標杯體中心的水平偏差不超過 8 mm 時，才執行下降與放置動作。

3. **In-place Release：** 夾爪於原地開啟並停留 30 個控制步（0.5 秒），隨後機械手臂再抬升離開，以減少釋放時的杯體偏移。

4. **Cup Center Offset Compensation：** 補償被抓取杯體中心與夾爪中心的水平位置偏差，使兩杯中心的水平偏差不超過 4 mm 時才執行下降動作。

5. **Slow Lowering and Placement：** 藍杯先降至放置位置上方 3 cm，再以每個控制步 0.15 cm 緩慢下降；坐穩後於當前高度開啟夾爪，再垂直抬升離開。

杯體中心偏差補償策略可表示為：

$$\Delta\mathbf{p}=\mathbf{p}_{blue}-\mathbf{p}_{gripper}$$

$$\mathbf{p}_{target}=\mathbf{p}_{pink}-\Delta\mathbf{p}$$

其中，$`\mathbf{p}_{\mathrm{blue}}`$、$`\mathbf{p}_{\mathrm{pink}}`$ 與 $`\mathbf{p}_{\mathrm{gripper}}`$ 分別為藍杯、粉杯及夾爪中心的水平位置，$`\Delta\mathbf{p}`$ 為杯體中心偏差，而 $`\mathbf{p}_{\mathrm{target}}`$ 為補償後的夾爪目標位置。偏差量於抬起階段結束時記錄一次，並假設其於後續搬運過程中近似不變。

此外，原始示範程式僅檢查兩杯的水平位置偏差，改良後的程式則於夾爪釋放、機械手臂撤離後檢查下列條件：

- x、y 方向的位置偏差皆不超過 5 cm。
- 藍杯相對於粉杯的高度差介於 8–10 cm。

改良後的資料保留條件應用於 `cup_rel`、`cup_rel2`、`cup_slow`、四組消融資料集及進階題資料集。由於其判定門檻與判定時機不同於官方評估，因此保留的示範不一定全部符合官方任務成功條件。

### 2.4. (Advanced) Instruction-conditioned Data Collection

本研究於改良的 State Machine 中加入指令條件控制，依文字指令選擇待抓取與目標杯體。資料收集採用寬範圍初始條件，藍杯疊於粉杯（Blue-to-Pink）與粉杯疊於藍杯（Pink-to-Blue）的指令取樣機率各為 50%。

為改善推論時的位置偏差，本研究引入受 DART（Disturbances for Augmenting Robot Trajectories）啟發的擾動修正示範。收集新增資料時，每回合以 50% 的機率在初始懸停階段加入方向隨機、幅度為 1.5–4 cm 的水平擾動。State Machine 隨後重新對準杯體，待水平偏差不超過 8 mm 才下降夾取，藉此記錄從偏離位置回到正確位置的修正動作。

`cup_instruct` 包含 672 筆指令條件示範；`cup_instruct_dart` 在此基礎上新增 464 筆擾動修正策略收集的示範，共 1136 筆。實際指令方向分布如 Table V 所示。

*Table V. Distribution of stacking directions in the Advanced Level datasets.*

| Dataset | Blue-to-Pink | Pink-to-Blue |
|---------|-------------:|-------------:|
| `cup_instruct` | 360 (53.6%) | 312 (46.4%) |
| `cup_instruct_dart` | 624 (54.9%) | 512 (45.1%) |
| `cup_instruct_s5` | 612 (47.6%) | 674 (52.4%) |

比較兩組資料集可分析新增修正示範對模型成功率的影響；但由於資料量也不同，效能差異無法完全歸因於擾動修正策略。

## 3. Policy Training

### 3.1. Model Architecture

#### 3.1.1. Action Chunking Transformer (Entry Level)

Action Chunking Transformer（ACT）透過動作序列預測（Action Chunking），根據目前的相機影像與關節狀態，一次預測未來 100 個控制步（約 1.67 秒）的動作，以減少逐步預測的誤差累積並提升動作連續性。ACT 採用 Conditional Variational Autoencoder（CVAE）與 Transformer 架構。訓練時，CVAE Encoder 根據專家示範動作與關節狀態取得潛在變數的分布，並與影像特徵及關節狀態共同輸入 Transformer，以預測動作序列。推論時不使用 CVAE Encoder，並將潛在變數固定為零。

本研究使用 LeRobot 0.4.4 內建的 ACT，未修改模型架構。模型架構如 Fig. 3 所示，詳細設定如 Table VI 所示。

*Table VI. Configuration of the ACT model.*

| Component | Configuration |
|-----------|---------------|
| Input | 正面與腕部相機影像（640 × 480 pixels）、9 維關節狀態 |
| Output | 100 × 8 動作序列 |
| Visual Encoder | ResNet-18，使用 ImageNet 預訓練權重，兩個相機共享權重 |
| Transformer | 4 Encoder Layers、1 Decoder Layer |
| Embedding Dimension | 512 |
| Attention Heads | 8 |
| CVAE Latent Dimension | 32 |

![Fig. 3](./figures/zh/fig03_act_architecture.png)

*Fig. 3. Architecture of the ACT model used in this study.*

#### 3.1.2. SmolVLA (Advanced Level)

由於進階題需要根據文字指令決定杯體堆疊方向，本研究採用 LeRobot 0.4.4 內建的 SmolVLA，並以預訓練模型`lerobot/smolvla_base` 進行微調。SmolVLA 由視覺語言模型（Vision-Language Model, VLM）與動作專家（Action Expert）組成。視覺語言模型負責擷取影像與文字指令的特徵，動作專家則根據編碼後的條件資訊與關節狀態，透過 Flow Matching 產生未來 50 個控制步的動作序列。

為降低模型訓練成本，本研究採用預設的參數凍結策略，保留預訓練視覺語言模型的權重，主要微調動作專家。模型架構如 Fig. 4 所示，詳細設定如 Table VII 所示。

*Table VII. Configuration of the SmolVLA model.*

| Component | Configuration |
|-----------|---------------|
| Input | 正面與腕部相機影像（縮放並補邊至 512 × 512 pixels）、9 維關節狀態、文字指令 |
| Output | 50 × 8 動作序列 |
| Vision-Language Model | SmolVLM |
| Action Generation | Flow Matching |
| Pretrained Checkpoint | `lerobot/smolvla_base` |
| State / Action Adaptation | 關節狀態及動作於模型內部補零至 32 維 |
| Fine-tuning Strategy | `freeze_vision_encoder=True`、`train_expert_only=True` |

![Fig. 4](./figures/zh/fig04_smolvla_architecture.png)

*Fig. 4. Architecture of the SmolVLA model used in this study.*

此外，本研究亦採用與基本題相同架構的 ACT 作為進階題的對照模型，以比較模型是否接收文字指令對任務執行效能的影響。

### 3.2. Training Procedure

LeRobot 0.4.4 將示範影像、關節狀態及動作序列前處理後用於訓練；進階題的 SmolVLA 另接收文字指令。

#### 3.2.1. Training Objective

**(1) Action Chunking Transformer (ACT)**

ACT 採用條件變分自動編碼器（Conditional Variational Autoencoder, CVAE）進行動作序列學習，其訓練目標包含 L1 動作預測誤差與 KL 散度正則化項，損失函數定義如下：

$$\mathcal{L}_{ACT}=\mathcal{L}_{L1}+\beta \mathcal{L}_{KL}$$

其中，L1 損失用於降低預測動作與專家示範之間的差異：

$$\mathcal{L}_{L1}=\frac{1}{BTD}\sum_{b=1}^{B}\sum_{t=1}^{T}\sum_{d=1}^{D}m_{b,t}\left|a_{b,t,d}-\hat{a}_{b,t,d}\right|$$

KL 散度則用於約束 CVAE 編碼器所產生的潛在變數分布，使其接近標準常態分布：

$$\mathcal{L}_{KL}=\frac{1}{B}\sum_{b=1}^{B}D_{\mathrm{KL}}\left(q_\phi(z \mid a_{b,1:T},s_b)\parallel\mathcal{N}(0,I)\right)$$

其中，$`a`$ 與 $`\hat{a}`$ 分別代表專家示範動作與模型預測動作，$`s_b`$ 為第 $`b`$ 筆樣本的關節狀態，$`B`$ 為批次大小，$`T=100`$ 為動作序列長度，$`D=8`$ 為動作維度。$`m_{b,t}`$ 為 Padding Mask，有效動作位置設為 1，補齊位置設為 0。依 LeRobot 的實作方式，L1 損失仍以全部元素數 $BTD$ 進行平均。本研究採用預設的 KL 權重 $`\beta=10`$。

**(2) SmolVLA**

SmolVLA 採用 Flow Matching 作為動作序列的訓練方法。模型透過學習隨機雜訊與專家示範動作之間的速度場（Velocity Field），建立由雜訊分布轉換至目標動作序列的生成過程。訓練時以預測速度與目標速度之間的均方誤差（Mean Squared Error, MSE）作為最佳化目標，使模型能根據相機影像、關節狀態及文字指令生成對應的動作序列。

本研究以預訓練模型 `lerobot/smolvla_base` 進行微調，並採用預設的參數凍結策略，僅訓練動作專家（Action Expert）。

#### 3.2.2. Training Hyperparameters

本研究依不同資料集與實驗目的調整訓練步數及影像資料增強設定。ACT 與 SmolVLA 的主要訓練超參數如 Table VIII 所示。

*Table VIII. Training hyperparameters and optimization settings.*

| Parameter | ACT | SmolVLA |
|-----------|-----|---------|
| Initialization | ImageNet-pretrained backbone | `lerobot/smolvla_base` |
| Batch Size | 16 | 32 |
| Learning Rate | $1\times10^{-5}$ | $1\times10^{-4}$ |
| Training Steps | 40k–120k | 30k；S5 從 S4 權重另訓練 10k |
| Action Chunk Size | 100 | 50 |
| Training Objective | L1 Loss + KL Divergence | Flow Matching |
| KL Weight | 10 | — |
| Random Seed | 1000 | 1000 |

ACT 使用 AdamW 最佳化器進行訓練；SmolVLA 則採用預設的學習率排程，包含 1000 步的 Warm-up 與 Cosine Decay。各實驗依據資料集規模、訓練策略及模型評估結果調整訓練設定，詳細實驗組別將於 Experimental Results 章節說明。

#### 3.2.3. Image Data Augmentation

為提升模型對不同光照條件與視覺變化的泛化能力，本研究於部分實驗中啟用 LeRobot 內建的影像資料增強功能，其設定如 Table IX 所示。

*Table IX. Image augmentation methods and parameter ranges.*

| Augmentation | Range |
|--------------|-------|
| Brightness | 0.8–1.2 |
| Contrast | 0.8–1.2 |
| Saturation | 0.5–1.5 |
| Hue | −0.05–0.05 |
| Sharpness | 0.5–1.5 |
| Affine Transformation | 旋轉 ±5°；水平與垂直平移各 ±5% |

訓練時，兩台相機各自從六種變換中隨機選取三種，依預設順序套用；不使用影像翻轉。推論與評估時不套用增強，原始資料集亦不受影響。

## 4. Experimental Results

### 4.1. Data Quality Analysis

#### 4.1.1. Generalization Axes and Verification Specification

基本題以藍杯位置、粉杯位置與光照條件檢查示範是否涵蓋官方評估情境。藍杯初始位置決定夾取點，粉杯初始位置決定搬運終點，光照強度與色溫則改變兩台相機觀察到的杯體外觀。ACT 的輸入為影像與關節狀態，物體描述僅用於檢查指令資料的完整性。

*Table X. Verification specifications for cup stacking.*

| 驗證面向 | 驗證範圍 | 分區 | 達標門檻 |
|---|---|---|---|
| 藍杯位置 | x 8.80–9.00 m，y 6.38–6.58 m | 4 × 4 | 每區 ≥ 3 筆 |
| 粉杯位置 | x 9.00–9.20 m，y 6.38–6.58 m | 4 × 4 | 每區 ≥ 3 筆 |
| 光照條件 | 強度 2500–8000，色溫 3000–6500 K | 3 × 3 | 每區 ≥ 5 筆 |
| 物體描述 | 以杯名或顏色描述物體 | 依描述類別 | 每類 ≥ 30 筆 |

驗證範圍採用第 2.2 節的官方評估範圍，使訓練資料與測試情境可用同一尺度比較。位置每格為 5 × 5 cm，光照以強度及色溫等寬分區。每筆示範依起始條件計數，覆蓋率為達標分區數除以總分區數。位置分區大小設定為 5 × 5 cm，其尺度約為杯體半徑，可用於區分不同的夾取與放置位置。光照條件採用較粗略的 3 × 3 分區，以檢查不同光照強度與色溫的涵蓋程度。

#### 4.1.2. Data Coverage Analysis

`cup_v1` 的藍杯示範集中於評估區域右上方，粉杯的取樣範圍僅 3 × 3 cm。藍杯、粉杯與光照分別只有 6/16、3/16 與 2/9 個分區達標。加入 138 筆寬範圍示範後，`cup_v2` 的粉杯與光照已全面達標，藍杯左側中段仍有兩格不足。加入同樣筆數的窄範圍示範（`cup_v3`）則僅多涵蓋一個粉杯分區。

*Table XI. Training coverage and official rollout results across dataset revisions.*

| 資料集 | 示範筆數 | 藍杯位置 | 粉杯位置 | 光照 | 官方成功回合（種子 42） |
|---|---:|---:|---:|---:|---:|
| `cup_v1` | 151 | 6/16 | 3/16 | 2/9 | 2/100 |
| `cup_v2` | 289 | 14/16 | 16/16 | 9/9 | 81/100 |
| `cup_v3` | 289 | 6/16 | 4/16 | 2/9 | 4/100 |
| `cup_final` | 1,189 | 16/16 | 16/16 | 9/9 | 98/100 |

*Note: `cup_v1`–`cup_v3` 的模型訓練 4 萬步且未開啟影像增強；`cup_final` 的模型訓練 6 萬步並開啟影像增強，因此最後一列同時包含訓練設定的差異。*

![起始與擴充資料集的示範分布及評估回合](./figures/en/fig05_baseline_vs_final_coverage.png)

*Fig. 5. 左為 cup_v1，右為 cup_final。灰點為訓練示範，淺綠底為達標分區，綠點與紅叉分別為成功與失敗的評估回合。*

#### 4.1.3. Rollout Success Rate Analysis

每個官方評估回合依其模型的訓練資料分類。藍杯位置、粉杯位置與光照三者都落在達標分區時，該回合列為「已涵蓋」，其餘列為「未涵蓋」。現有評估摘要提供了 `cup_v1` 與 `cup_v2` 依此規則分組的結果（Table XII）。四個模型的整體成功率見 Table XI。

*Table XII. Official success by coverage group (seed 42).*

| 訓練資料集 | 已涵蓋 | 未涵蓋 |
|---|---:|---:|
| `cup_v1` | 0 回合（N/A） | 2/100（2.0%） |
| `cup_v2` | 69/85（81.2%） | 12/15（80.0%） |

以 `cup_v1` 的分區為準，種子 42 的 100 回合中有 5 回合的兩杯位置皆達標，這 5 回合的光照均落在未達標分區。因此三項皆達標的回合數為 0，該組成功率的分母為 0。

另將初始條件限制於原始窄取樣範圍時，`cup_v1` 模型成功 26/30 回合（86.7%）。這組獨立評估顯示模型在熟悉條件下能執行任務，與官方評估的落差支持優先擴大取樣範圍。`cup_v2` 的兩組成功率接近，但未涵蓋組僅 15 回合，差異的估計仍有限。

#### 4.1.4. Coverage Improvement and Ablation Study

同為 289 筆示範、相同訓練設定，補入寬範圍資料的 `cup_v2` 成功 81 回合，補入窄範圍資料的 `cup_v3` 成功 4 回合（Table XI）。後續針對寬範圍補充 900 筆具夾取前及放杯前對準的示範，形成 `cup_final`。其所有位置與光照分區均達標，但從 `cup_v1` 到 `cup_final` 同時改變資料量、範圍及示範策略，各自的貢獻需透過控制實驗分析。

四組消融資料集固定杯體對準策略、示範筆數（250–251 筆）、訓練步數（4 萬步），並關閉訓練時的影像增強。資料集後綴依序表示位置與光照的窄（N）、寬（W）範圍。Table XIII 的成功率為五組種子（42、7、1、2、3）各 100 回合的平均值 ± 樣本標準差。

*Table XIII. Effect of position and lighting ranges on coverage and success.*

| 資料集 | 藍杯位置 | 粉杯位置 | 光照 | 官方成功率（%） | 第 14 秒堆疊成功率（%） |
|---|---:|---:|---:|---:|---:|
| `cup_abl_NN` | 6/16 | 3/16 | 2/9 | 6.4 ± 2.7 | 1.8 ± 1.5 |
| `cup_abl_NW` | 5/16 | 3/16 | 9/9 | 6.2 ± 2.6 | 1.6 ± 1.5 |
| `cup_abl_WN` | 16/16 | 16/16 | 2/9 | 85.0 ± 2.2 | 25.8 ± 3.8 |
| `cup_abl_WW` | 16/16 | 16/16 | 9/9 | 91.2 ± 1.8 | 50.6 ± 3.4 |

![各資料集每個分區的示範筆數](./figures/en/fig06_dataset_coverage.png)

*Fig. 6. 四組分布消融資料集在官方評估範圍內的示範分布。每欄代表一個資料集（`cup_abl_NN`、`NW`、`WN`、`WW`），由上至下依序為藍杯初始位置、粉杯初始位置及光照條件。兩個位置列各依 x、y 座標劃分為 4 × 4 格，每格涵蓋 5 × 5 cm。光照列依強度與色溫劃分為 3 × 3 格。格內數字表示有多少筆示範從該格的條件開始。*

灰格表示 0 筆示範，橘格表示已有示範但筆數不足（位置 1–2 筆，光照 1–4 筆），綠格表示達到驗證門檻（位置至少 3 筆，光照至少 5 筆）。例如，同樣標示「3」的格子，在位置列為綠色，在光照列則為橘色。同一列使用相同色階（色階見圖下方），綠色越深表示該分區的示範越多。

以 `cup_abl_WN`（位置寬、光照窄）為例，藍杯與粉杯的位置圖各有 16 個綠格，光照圖只有 2 個綠格。沿同一列比較 `cup_abl_WW`，可見擴大光照取樣範圍後，光照達標分區從 2/9 增至 9/9。Table XIII 的覆蓋分數即由各圖的綠格數除以總格數得到。

光照固定為窄範圍時，擴大杯體位置使官方成功率從 6.4% 升至 85.0%。位置範圍擴大後，再擴大光照使第 14 秒堆疊成功率從 25.8% 升至 50.6%。據此，後續收集以寬位置與寬光照為基礎。`cup_final`、`cup_rel`、`cup_rel2` 與最終模型採用的 `cup_slow` 均已達到 16/16、16/16 與 9/9 的覆蓋，後續改善集中於釋放與放置動作。

#### 4.1.5. (Advanced) Instruction-conditioned Data Quality Analysis

進階題以文字指令決定堆疊方向。為檢查兩個方向的示範數量與完成品質，本研究新增 `instruction_direction` 驗證面向，每個方向至少須有 150 筆示範。最後一幀須同時滿足兩杯中心水平距離 ≤ 2 cm，以及指定搬運杯高於目標杯至少 8 cm。方向平衡度為較少方向筆數除以較多方向筆數。

此面向在 `ontology.ttl` 定義方向、杯體角色與最後位置，透過 SHACL 檢查指令及位置欄位。資料匯入新增最後一幀的杯體位置，`coverage.py` 依指令統計方向與放置結果，並在 rollout 比較時依方向分組。每方向 150 筆為自訂門檻，約為每種物體描述 75 筆，參考既有每種描述 30 筆的規格。最後高度檢查只有 8 cm 下限，未限制 10 cm 上限，故不能視為完整官方成功條件；水平距離採圓形門檻，亦與官方 x、y 分別判定不同。

*Table XIV. Instruction direction and final-frame verification.*

| 資料集 | 藍疊粉 | 粉疊藍 | 平衡度 | 最後一幀未通過 |
|---|---:|---:|---:|---:|
| `cup_instruct` | 360 | 312 | 0.87 | 24（3.6%） |
| `cup_instruct_dart` | 624 | 512 | 0.82 | 38（3.3%） |
| `cup_instruct_s5` | 612 | 674 | 0.91 | 13（1.0%） |

三組資料的方向筆數、位置與光照分區均達標。`cup_instruct_dart` 未通過的 38 筆中有 26 筆為粉疊藍；移除這 38 筆並新增 188 筆長距離粉疊藍示範後，得到 `cup_instruct_s5`。粉疊藍示範中長距離比例由 27% 升至 46%，但新增資料仍有 13 筆未通過檢查。模型改善結果見 4.2.10。

### 4.2. Quantitative and Qualitative Results

#### 4.2.1. Evaluation Protocol

本節比較兩種成功判定方式，分別衡量手臂能否將杯體對準，以及釋放後能否維持堆疊。基本題的 ACT 模型在官方寬範圍內取樣，使用兩個平行環境，以 60 Hz 控制手臂。各模型在相同種子下面對相同的初始條件。除另有註明，每項評估使用種子 42、7、1、2、3，各 100 回合，推論時每 100 步重新預測。表中的百分比為五組種子的平均值 ± 樣本標準差。每個模型僅訓練一次，因此標準差反映評估情境之間的變異。初期模型比較與訓練過程中各版本權重的比較另列種子 42 的結果。

*Table XV. Success criteria for the two rollout evaluations.*

| 評估指標 | 兩杯水平條件 | 藍杯相對粉杯高度 | 判定時機 |
|---|---|---|---|
| 官方任務成功率 | x、y 偏差各 ≤ 2 cm | 8–10 cm | 20 秒內首次符合即成功並結束回合 |
| 第 14 秒堆疊成功率 | 兩杯中心距離 ≤ 2 cm | 8–10 cm | 固定執行 14 秒，每 0.25 秒記錄一次，以最後一筆（13.75 秒）判定 |

![兩種成功條件的判定時間軸](./figures/en/fig07_evaluation_timeline.png)

*Fig. 7. 同一段堆疊過程中，藍杯經過粉杯正上方時可能已符合官方條件，固定時長評估則能觀察夾爪釋放後的狀態。*

兩項指標的差距同時受到判定時機、水平門檻及觀測時長影響（Table XV、Fig. 7）。

#### 4.2.2. Training Loss Analysis

本節比較不同示範策略、取樣範圍與影像增強設定下的 ACT 訓練損失，並檢查損失相近的模型是否也有相近的任務成功率。

![ACT 各組訓練損失曲線](./figures/en/fig08_act_training_loss.png)

*Fig. 8. ACT 訓練損失（L1 ＋ 10 × KL，對數刻度）。三個子圖依序比較示範策略、取樣範圍及影像增強。*

各模型的損失在前 1 萬步快速下降，之後下降趨緩，訓練末期未見明顯回升。四種示範策略與四組分布消融模型的最終損失都落在 0.034–0.040，但分布消融模型的官方成功率介於 6.2% 至 91.2%。因此，損失曲線可用來觀察模型擬合示範的進度，權重選擇仍需檢查模型實際控制手臂的結果。

#### 4.2.3. Effects of Expert Demonstration Strategies

本節比較四種示範策略，檢查哪種策略最容易達到官方條件，以及哪種策略最能讓藍杯在釋放後維持堆疊。各模型均取訓練 8 萬步的權重，並固定每 100 步重新預測。

*Table XVI. Demonstration strategies at 80,000 training steps.*

| 示範策略 | 資料集 | 官方成功率（%） | 第 14 秒堆疊成功率（%） |
|---|---|---:|---:|
| 基本示範 | `cup_final` | 94.4 ± 2.1 | 65.6 ± 3.4 |
| 原地釋放 | `cup_rel` | 94.6 ± 2.1 | 55.4 ± 2.3 |
| 杯體對準 | `cup_rel2` | **99.8 ± 0.4** | 58.8 ± 6.7 |
| 緩降放置 | `cup_slow` | 97.8 ± 1.3 | **82.2 ± 2.5** |

杯體對準最常使藍杯到達官方指定位置，但其第 14 秒堆疊成功率與原地釋放模型均低於基本示範模型。改用緩降放置後，第 14 秒成功率比杯體對準提高 23.4 個百分點。不同策略也改變了保留示範的條件，且基本示範資料含早期窄範圍樣本，因此此比較仍包含訓練資料組成的差異。

#### 4.2.4. Ablation Study on Data Distribution

本節以 2 × 2 消融實驗比較杯體位置與光照取樣範圍的影響。每次固定一項範圍，觀察另一項由窄變寬時兩種成功率的變化（Table XIII）。各組均使用杯體對準策略、約 250 筆示範與 4 萬個訓練步，並關閉影像增強。

固定光照範圍後，擴大杯體位置使官方成功率提高 78.6 個百分點（NN → WN）或 85.0 個百分點（NW → WW）。位置範圍窄時，僅擴大光照使第 14 秒成功率從 1.8% 變為 1.6%。位置範圍寬時，相同的光照調整使官方成功率從 85.0% 升至 91.2%，第 14 秒成功率從 25.8% 升至 50.6%。這說明光照多樣性帶來的效益隨位置覆蓋程度而變化。

#### 4.2.5. Effects of Image Data Augmentation

本節固定杯體位置為寬範圍，分別在窄光照（WN）與寬光照（WW）資料集上，比較開啟及關閉訓練影像增強的結果。各模型均訓練 4 萬步。

*Table XVII. Training-time image augmentation at 40,000 steps.*

| 資料集 | 影像增強 | 最終訓練損失 | 官方成功率（%） | 第 14 秒堆疊成功率（%） |
|---|---|---:|---:|---:|
| `cup_abl_WN` | 關 | 0.040 | 85.0 ± 2.2 | 25.8 ± 3.8 |
| `cup_abl_WN` | 開 | 0.046 | 58.6 ± 4.3 | 20.8 ± 1.9 |
| `cup_abl_WW` | 關 | 0.039 | 91.2 ± 1.8 | 50.6 ± 3.4 |
| `cup_abl_WW` | 開 | 0.045 | 90.6 ± 3.4 | 46.2 ± 7.3 |

開啟第 3 章所述的增強後，窄光照資料集的官方成功率下降 26.4 個百分點，寬光照資料集僅下降 0.6 個百分點。在本次訓練規模下，收集不同光源條件的示範比對窄光照影像施加隨機變換更有效。亮度變換所及範圍有限、幾何變換可能干擾杯體定位，均為待驗證的解釋。表中損失各自取自原始或隨機變換的影像，兩者的擬合難度亦不同。

#### 4.2.6. Effects of Training and Inference Settings

本節比較兩項設定。訓練階段以種子 42 對不同訓練步數的權重各評估 100 回合（Fig. 9）。推論階段固定權重，將 `n_action_steps` 從 100 改為 50，使重新取得觀測並預測動作的間隔從 1.67 秒縮短至 0.83 秒（Table XVIII）。

![兩個模型各版本權重的評估結果](./figures/en/fig09_training_steps.png)

*Fig. 9. 同一次訓練中不同步數的權重，在種子 42 的官方與第 14 秒評估結果。左為基本示範模型（`cup_final`），右為杯體對準模型（`cup_rel2`）。*

*Table XVIII. Success rates (%) at two action execution lengths.*

| 模型（訓練步數） | 官方，100 步 | 官方，50 步 | 第 14 秒，100 步 | 第 14 秒，50 步 |
|---|---:|---:|---:|---:|
| 基本示範（6 萬） | 98.0 ± 0.0 | 95.8 ± 2.3 | 37.8 ± 4.0 | 66.8 ± 2.2 |
| 基本示範（8 萬） | 94.4 ± 2.1 | 93.4 ± 3.0 | 65.6 ± 3.4 | 74.0 ± 2.8 |
| 原地釋放（8 萬） | 94.6 ± 2.1 | 97.6 ± 0.9 | 55.4 ± 2.3 | 52.6 ± 5.5 |
| 杯體對準（8 萬） | 99.8 ± 0.4 | 97.0 ± 0.7 | 58.8 ± 6.7 | 65.6 ± 5.2 |

**訓練步數。** 從 4 萬步到 6 萬步，基本示範與杯體對準模型的官方成功率分別從 59% 升至 98%、從 55% 升至 96%。基本示範模型的第 14 秒成功率於 8 萬步達 69%，至 10 萬與 12 萬步降為 57% 與 47%，其中 10 萬步的官方成功率仍達 99%。杯體對準模型在 5 萬至 8 萬步的第 14 秒成功率則介於 52%–59%。

**動作執行步數。** 較頻繁地重新預測使基本示範模型（6 萬步）的第 14 秒成功率提高 29.0 個百分點。原地釋放模型則呈不同趨勢，其官方成功率提高 3.0 個百分點，第 14 秒成功率下降 2.8 個百分點。緩降放置模型僅評估每 100 步重新預測的設定。

#### 4.2.7. Comparison of Task Success and Stacking Success

為定位兩項指標差距的來源，將固定 14 秒評估的 500 回合依取樣紀錄分為三類。維持率為「最後仍堆疊」除以「曾觀察到堆疊」的回合數。此分類使用固定時長評估的軌跡，官方成功率另由 20 秒評估取得。

*Table XIX. Fixed-horizon outcomes for the four 80,000-step models (100 action steps).*

| 策略 | 兩項成功率差距（百分點） | 最後仍堆疊 | 曾堆疊但未維持 | 從未觀察到堆疊 | 維持率 |
|---|---:|---:|---:|---:|---:|
| 基本示範 | 28.8 | 328 | 67 | 105 | 83.0% |
| 原地釋放 | 39.2 | 277 | 154 | 69 | 64.3% |
| 杯體對準 | 41.0 | 294 | 162 | 44 | 64.5% |
| 緩降放置 | 15.6 | 411 | 63 | 26 | 86.7% |

![正面相機的堆疊成功與失敗回合](./figures/en/fig10_stacking_rollouts.png)

*Fig. 10. 杯體對準模型的兩個回合。上排在夾爪撤離後仍維持堆疊，下排一度對準後傾倒。各欄依序為放杯前、首次符合條件及最後一筆紀錄（13.75 秒）的狀態。藍框標示符合堆疊條件的取樣時刻。*

杯體對準模型有 162 回合曾堆疊但未維持，其中 125 回合在首次符合條件後的下一筆紀錄（0.25 秒後）即失去堆疊。這使示範改善的重點轉向放杯時的下降速度與釋放高度。改用緩降放置後，曾堆疊但未維持的回合減至 63，維持率從 64.5% 升至 86.7%。

最終提交模型為 `act_cup_slow` 的 8 萬步權重，每 100 步重新預測。相較杯體對準模型，其官方成功率降低 2.0 個百分點（99.8% 至 97.8%），第 14 秒堆疊成功率則提高 23.4 個百分點（58.8% 至 82.2%），更符合釋放後仍須堆穩的任務目標。此次選模參考了全部五組種子，因此這些數值屬於參與選模的評估結果。

#### 4.2.8. (Advanced) Instruction-conditioned Rollout Results

進階題比較 ACT 對照模型與 SmolVLA 在同一場景中執行「藍疊粉」和「粉疊藍」的能力。ACT 僅讀取影像與關節狀態，SmolVLA 另讀取指令。評估沿用 Table XV 的位置門檻與時限，並依指令決定哪個杯子應在上方。下文稱 20 秒內依指令完成的比例為「官方式成功率」。同一種子下各模型面對相同的 100 組初始條件與指令。兩項指標分開執行，SmolVLA 的動作取樣也有隨機性。

*Table XX. Instruction-conditioned success by evaluation seed. Each reported percentage covers 100 episodes.*

| 模型 | 官方式成功率（42／7） | 第 14 秒成功率（42／7） | 藍疊粉官方式成功數（兩種子） | 粉疊藍官方式成功數（兩種子） |
|---|---|---|---:|---:|
| ACT 對照（8 萬步） | 3%／6% | 1%／2% | 9/109 | 0/91 |
| SmolVLA 基準（3 萬步） | 25%／25% | 16%／18% | 30/109 | 20/91 |
| SmolVLA 修正示範（3 萬步） | 84%／89% | 60%／61% | 103/109 | 70/91 |
| SmolVLA 長距離補充（接續 1 萬步） | 84%／89% | 68%／未排入 | 106/109 | 67/91 |

![兩種指令下的成功與疊錯方向案例](./figures/en/fig11_instruction_rollouts.png)

*Fig. 11. 種子 42 的正面相機影像。各欄依序為起始、夾取及 13.75 秒的狀態。前兩列為 SmolVLA 基準模型依指令完成兩種方向，第三列為 ACT 收到粉疊藍指令後將藍杯疊到粉杯上的案例。*

ACT 的 9 次成功全為藍疊粉。SmolVLA 基準模型在兩種方向均有成功案例，但每組種子的 100 個評估回合中僅有 25 個回合成功。加入夾取修正示範後，兩個方向的成功數均增加，粉疊藍仍較困難（76.9%，藍疊粉為 94.5%）。

修正示範模型的獨立測試種子 1、2、3，官方式成功率依序為 89%、89%、79%，第 14 秒成功率為 69%、63%、57%。五組種子平均分別為 86.0 ± 4.5% 與 62.0 ± 4.5%，第 14 秒評估的 500 回合均未疊錯方向。

#### 4.2.9. (Advanced) Training and Inference Settings

本節比較 SmolVLA 的訓練損失與實際成功率，並檢查更換訓練權重、縮短動作執行步數或開啟影像增強能否改善基準模型。推論預設每 50 步重新預測，設定比較使用種子 42。

![SmolVLA 不同訓練及動作執行步數的成功率](./figures/en/fig12_instruction_training_steps.png)

*Fig. 12. 左圖比較基準與修正示範模型在不同訓練步數的權重，右圖固定基準模型 3 萬步權重，只改變重新預測的頻率。*

基準模型與修正示範模型在 3 萬步的損失皆為 0.003，官方式成功率卻相差 59 個百分點。基準模型在 1、2、3 萬步分別成功 10、30、25 回合，修正示範模型在 2、3 萬步分別成功 85、84 回合。固定基準模型的 3 萬步權重，將動作執行步數從 50 縮短至 25、10 步時，成功率從 25% 降至 22%、13%。另以相同資料開啟影像增強重新訓練，已完成的 66 回合中成功 7 回合（10.6%），此組僅能作部分評估參考。

#### 4.2.10. (Advanced) Failure Analysis and Dataset Refinement

本節檢查兩輪資料改善是否減少其針對的失敗。第一輪加入偏離杯心後重新對準的夾取示範，第二輪依第 4.1.5 節的驗證結果清除有誤的示範，並補充長距離粉疊藍。第一輪以固定 14 秒評估定位失敗階段，第二輪另以官方式評估比較長距離任務的成功數。

![依指令方向區分的固定時長評估結果](./figures/en/fig13_instruction_failure_modes.png)

*Fig. 13. 種子 42、每個模型 100 回合。色塊區分未夾起、搬運後未疊上、疊錯方向、曾疊上但未維持，以及最後仍維持堆疊等結果。*

**夾取修正。** 檢視基準模型的 20 個回合，夾爪第一次關閉時，水平偏差 ≤ 13 mm 的 5 回合均成功夾起，偏差 ≥ 15 mm 的 15 回合均失敗。加入修正示範後，種子 42 的「未夾起」從 77/100 降至 3/100，第 14 秒仍依指令疊好的回合從 16 增至 60。這次同時將資料量從 672 增至 1,136 筆，因此成功率提升包含示範內容與資料量的共同影響。

**長距離補充。** 修正示範模型在種子 42 有 11 回合夾起後未接近目標，全為粉疊藍，其中 7 回合的起始距離大於 25 cm。補充資料後，兩種子合計的長距離粉疊藍由 21/33 變為 19/33，官方式總成功數同為 173/200。種子 42 的第 14 秒成功率由 60% 升至 68%，增加的 8 回合中有 7 回合來自藍疊粉。這次補充改善了資料的方向平衡度，但在目標情境中仍可觀察到手臂提早下降、搬運距離不足。

進階題最終選用 `smolvla_S4_dart` 的 3 萬步權重，每 50 步重新預測。長距離補充模型在目標情境中的成功數未增加，兩模型固定時長評估的直接比較僅有種子 42；修正示範模型的五種子結果見 4.2.8。

## 5. Discussion

### 5.1. Main Findings

資料分布消融顯示，擴大杯體位置範圍可大幅提高官方成功率；在位置範圍寬的條件下，擴大光照範圍亦改善堆疊品質（4.2.4）。緩降放置模型的第 14 秒成功率高於杯體對準模型，因此選為基本題最終模型（4.2.7）。

進階題的 SmolVLA 能依兩種指令方向完成任務，加入夾取修正示範後未夾起的回合減少。修正示範與資料量同時增加，兩者的效果尚待分開驗證（4.2.8、4.2.10）。

### 5.2. Coverage and Generalization

資料驗證以分區筆數辨識初始條件缺口；等量的 `cup_v2` 與 `cup_v3` 對照支持擴大位置分布有助於泛化（4.1.2）。各面向分區達標仍不代表所有位置與光照的組合都曾出現，或模型能修正執行時的偏差。

### 5.3. Implementation Challenges

模擬與訓練套件的版本不同，因此分別建立 Isaac Sim 與 LeRobot 環境，以 LeRobot 格式銜接資料。官方評估在首次符合條件時結束，故另以固定 14 秒的 rollout 觀察釋放後的狀態，並依失敗案例改善放置策略。進階題則透過擾動修正示範與指令方向驗證，處理夾取偏差及示範品質問題。

### 5.4. Limitations and Future Work

每個模型只訓練一次，五組評估種子的標準差反映評估條件之間的變化，尚未涵蓋重新訓練的隨機性。基本題最終模型的選擇參考了全部五組種子，後續應使用新的評估種子與多次獨立訓練確認結果。進階題僅最終模型完成五組種子的兩項評估，其餘模型主要使用開發種子 42、7。

基本題的示範策略比較仍有資料組成與保留條件差異；影像增強只測試一組預設設定。進階題的修正示範同時增加資料量，長距離補充模型也只接續訓練 1 萬步。後續可控制示範數量與保留條件，分別測試修正動作、更長訓練及不同增強設定，並補充搬運過短後重新對準目標的示範。

第 14 秒評估每 0.25 秒記錄一次，可能漏掉短暫狀態，最後一筆位置也無法確認杯體是否仍在滑動或晃動。後續可增加取樣頻率，結合速度、姿態與較長時間的穩定性判定。所有結果目前均來自模擬環境，仍需在實體機械手臂上檢驗感測、控制與物理差異的影響。

### 5.5. Lessons Learned

透過「驗證資料、分析 rollout、改善示範、重新評估」的流程，本專題體會到覆蓋圖與逐回合觀察能互補；控制比較條件並記錄限制，則有助於辨識改善的可能原因。

## 6. Work Distribution

| Team Member | Responsibility | Contribution (%) |
|-------------|----------------|------------------|
| Hsieh, Ping-Hung | | |
| | | |
| | | |
| | | |
| Total | | 100% |

## 7. Resources

- GitHub Repository: [Link](https://github.com/phhsieh4643/physical-ai26-course-project.git)（程式與實驗紀錄：[`docs-readme-zh` 分支](https://github.com/phhsieh4643/physical-ai26-course-project/tree/docs-readme-zh)）
- Reproducibility Checklist: [REPRODUCIBILITY.md](../REPRODUCIBILITY.md)
- Hugging Face Dataset:
  - Baseline Dataset（`cup_v1`）: [Link](https://huggingface.co/datasets/OAO4643/cup_v1)
  - Refined Dataset, Entry Level（`cup_slow`）: [Link](https://huggingface.co/datasets/OAO4643/cup_slow)
  - Refined Dataset, Advanced Level（`cup_instruct_dart`）: [Link](https://huggingface.co/datasets/OAO4643/cup_instruct_dart)
- Hugging Face Model Checkpoint:
  - Best Policy Checkpoint, Entry Level（`act_cup_slow`，8 萬步）: [Link](https://huggingface.co/OAO4643/act_cup_slow)
  - Best Policy Checkpoint, Advanced Level（`smolvla_cup_instruct_dart`，3 萬步）: [Link](https://huggingface.co/OAO4643/smolvla_cup_instruct_dart)
