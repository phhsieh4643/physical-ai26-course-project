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

> - 介紹所選擇的機械手臂任務及其目標。
> - 說明模擬環境、操作物體及任務成功的判定條件。

本研究所選擇的機械手臂任務為 Cup Stacking 任務（Task ID: `HCIS-CupStacking-SingleArm-v0`）。任務目標為操控 Franka Panda 七自由度機械手臂，將藍色杯體抓取並堆疊於粉紅色杯體上。機械手臂需根據相機影像及自身關節狀態，依序完成杯體抓取、移動、對準及釋放等操作。

在模擬環境中，每個回合的杯體初始位置、光照強度、光照色溫及任務文字描述皆會隨機變化，以評估模型在不同初始條件下的泛化能力。本研究採用 Action Chunking Transformer（ACT）作為模仿學習模型，透過資料驗證與模型評估結果，探討訓練資料分布、模型訓練策略及專家示範策略對任務成功率與堆疊品質的影響。

![Fig .1](./assets/fig1.png)
*Fig. 1. Illustration of the cup stacking task, including the initial state, cup grasping, cup alignment, and cup stacking.*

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

本研究透過專家示範建立感測資訊與控制動作之間的映射關係。示範資料由課程提供的自動示範程式（State Machine）及其改良版本產生，該程式可直接取得杯體的真實位置，並依預先定義的控制流程操作機械手臂。相較之下，模仿學習模型無法直接取得杯體位置。專家示範的操作流程如 Fig. 2 所示。

```mermaid
flowchart LR
    A[Approach] --> B[Grasp]
    B --> C[Lift]
    C --> D[Transfer]
    D --> E[Align and Lower]
    E --> F[Release]
    F --> G[Retract]
```

*Fig. 2. State machine workflow for expert demonstration generation.*

資料收集過程中同時執行四個模擬環境，各環境獨立進行初始條件的隨機取樣，並以 60 Hz 記錄感測資訊與控制動作。示範資料依對應版本的保留條件進行篩選，並以 LeRobot Dataset 格式儲存。

本研究所有資料均透過 State Machine 自動收集，未使用 Keyboard Teleoperation。基本題與進階題分別收集 4735 筆及 1136 筆不重複的示範資料，共計 5871 筆。其中，課程原始示範程式產生的資料占 2.6%（151 筆），改良示範程式則占 97.4%（5720 筆）。資料欄位如 Table II 所示。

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

相機影像與關節狀態作為模型輸入，控制動作作為訓練目標。杯體位置與光照條件用於資料驗證，而任務文字描述除用於資料驗證外，亦作為進階題 SmolVLA 模型的額外輸入。單筆示範資料的視覺化結果如 Fig. 3 所示。

![Fig. 3](./assets/fig3.png)

*Fig. 3. Visualization of a sample demonstration episode, including camera observations, robot states, and control actions.*

### 2.2. Dataset Configuration

為探討資料分布對模型泛化能力的影響，本研究針對杯體初始位置與光照條件分別設定窄範圍（Narrow, N）與寬範圍（Wide, W）。窄範圍採用課程預設的資料收集設定，寬範圍則依據官方評估環境設定，詳細參數如 Table III 所示。

*Table III. Sampling ranges of object positions and lighting conditions.*

| Parameter | Narrow (N) | Wide (W) |
|-----------|------------|----------|
| Blue Cup Position | 中心 (8.95, 6.52)，±5 cm | 中心 (8.90, 6.48)，±10 cm |
| Pink Cup Position | 約 3 × 3 cm | 中心 (9.10, 6.48)，±10 cm |
| Lighting Intensity | 4500–5500 | 2500–8000 |
| Color Temperature | 5300–5900 K | 3000–6500 K |

杯體位置為 Isaac Sim 世界座標系中的水平座標，單位為公尺。光照強度為 RectLight 的 `intensity` 參數，並非實際照度（lux）。兩杯的初始取樣距離設定為至少 11 cm，而實際記錄的位置可能與取樣設定存在些微偏差。

同時包含窄範圍與寬範圍示範資料的資料集定義為混合分布（Mixed）。此外，課程預設的物體名稱與顏色描述取樣比例為 99% 與 1%，後續部分資料集調整為各占 50%，以符合官方評估設定。由於 ACT 不接收文字指令，因此此項設定主要用於資料驗證。

### 2.3. Dataset Description

本研究透過調整資料收集範圍、資料數量及示範策略，建立不同資料集，以分析資料分布與示範品質對模型效能的影響。各資料集的設定與用途如 Table IV 所示。

*Table IV. Summary of datasets used in the Entry and Advanced Level experiments.*

| Dataset | Sampling Range | Episodes | Description |
|---------|----------------|---------:|-------------|
| **Entry Level** | | | |
| `cup_v1` | N/N | 151 | 原始示範資料集 |
| `cup_v2` | Mixed | 289 | `cup_v1` + 138 筆寬範圍資料 |
| `cup_v3` | N/N | 289 | `cup_v1` + 138 筆窄範圍資料（等量對照組） |
| `cup_final` | Mixed | 1189 | `cup_v2` + 900 筆改良對準示範資料 |
| `cup_rel` | W/W | 1202 | 改善夾爪釋放策略與資料保留條件 |
| `cup_rel2` | W/W | 1204 | 加入杯體中心偏差補償，作為最終提交模型的訓練資料 |
| `cup_abl_NN` / `NW` / `WN` / `WW` | N/N / N/W / W/N / W/W | 250 / 251 / 250 / 251 | 位置與光照範圍的消融實驗 |
| **Advanced Level** | | | |
| `cup_instruct` | W/W | 672 | 指令條件示範資料 |
| `cup_instruct_dart` | W/W | 1136 | `cup_instruct` + 464 筆採用擾動修正策略收集的資料 |

*Note: Sampling Range represents object position and lighting ranges, respectively. N: Narrow; W: Wide; Mixed: a combination of N/N and W/W demonstrations. Ablation dataset suffixes, ranges, and episode counts are listed in corresponding order.*

其中，`cup_v2` 與 `cup_v3` 的新增資料採用相同示範策略，且兩個資料集具有相同的示範筆數與總幀數，用於比較擴大資料分布與增加資料數量的效益。四組 `cup_abl` 資料集則採用與 `cup_rel2` 相同的示範程式，並維持近似的資料量，以分析杯體位置與光照條件的個別及共同影響。

#### Demonstration Refinement

為改善專家示範的操作品質，本研究逐步調整 State Machine 的操作策略，包含以下四項方法：

1. **Pre-grasp Alignment：** 當夾爪中心與待抓取杯體中心的水平偏差不超過 8 mm 時，才執行下降與夾取動作。

2. **Pre-release Alignment：** 當夾爪中心與目標杯體中心的水平偏差不超過 8 mm 時，才執行下降與放置動作。

3. **In-place Release：** 夾爪於原地開啟並停留 30 個控制步（0.5 秒），隨後機械手臂再抬升離開，以減少釋放時的杯體偏移。

4. **Cup Center Offset Compensation：** 補償被抓取杯體中心與夾爪中心的水平位置偏差，使兩杯中心的水平偏差不超過 4 mm 時才執行下降動作。

杯體中心偏差補償策略可表示為：

$$\Delta\mathbf{p}=\mathbf{p}_{blue}-\mathbf{p}_{gripper}$$

$$\mathbf{p}_{target}=\mathbf{p}_{pink}-\Delta\mathbf{p}$$

其中，$`\mathbf{p}_{\mathrm{blue}}`$、$`\mathbf{p}_{\mathrm{pink}}`$ 與 $`\mathbf{p}_{\mathrm{gripper}}`$ 分別為藍杯、粉杯及夾爪中心的水平位置，$`\Delta\mathbf{p}`$ 為杯體中心偏差，而 $`\mathbf{p}_{\mathrm{target}}`$ 為補償後的夾爪目標位置。偏差量於抬起階段結束時記錄一次，並假設其於後續搬運過程中近似不變。

此外，原始示範程式僅檢查兩杯的水平位置偏差，改良後的程式則於夾爪釋放、機械手臂撤離後檢查下列條件：

- x、y 方向的位置偏差皆不超過 5 cm。
- 藍杯相對於粉杯的高度差介於 8–10 cm。

改良後的資料保留條件應用於 `cup_rel`、`cup_rel2`、四組消融資料集及進階題資料集。由於其判定門檻與判定時機不同於官方評估，因此保留的示範不一定全部符合官方任務成功條件。

### 2.4. (Advanced) Instruction-conditioned Data Collection

本研究於改良的 State Machine 中加入指令條件控制，依文字指令選擇待抓取與目標杯體。資料收集採用寬範圍初始條件，藍杯疊於粉杯（Blue-to-Pink）與粉杯疊於藍杯（Pink-to-Blue）的指令取樣機率各為 50%。

為改善推論時的位置偏差，本研究引入受 DART（Disturbances for Augmenting Robot Trajectories）啟發的擾動修正示範。收集新增資料時，每回合以 50% 的機率在初始懸停階段加入方向隨機、幅度為 1.5–4 cm 的水平擾動。State Machine 隨後重新對準杯體，待水平偏差不超過 8 mm 才下降夾取，藉此記錄從偏離位置回到正確位置的修正動作。

`cup_instruct` 包含 672 筆指令條件示範；`cup_instruct_dart` 在此基礎上新增 464 筆擾動修正策略收集的示範，共 1136 筆。實際指令方向分布如 Table V 所示。

*Table V. Distribution of stacking directions in the Advanced Level datasets.*

| Dataset | Blue-to-Pink | Pink-to-Blue |
|---------|-------------:|-------------:|
| `cup_instruct` | 360 (53.6%) | 312 (46.4%) |
| `cup_instruct_dart` | 624 (54.9%) | 512 (45.1%) |

比較兩組資料集可分析新增修正示範對模型成功率的影響；但由於資料量也不同，效能差異無法完全歸因於擾動修正策略。

## 3. Policy Training

### 3.1. Model Architecture

> - 介紹所使用的 Policy 模型及其架構。
> - 說明模型的輸入與輸出。
> - 若有修改模型架構，說明修改內容及原因。

#### 3.1.1. Action Chunking Transformer (Entry Level)

Action Chunking Transformer（ACT）透過動作序列預測（Action Chunking），根據目前的相機影像與關節狀態，一次預測未來 100 個控制步（約 1.67 秒）的動作，以減少逐步預測的誤差累積並提升動作連續性。ACT 採用 Conditional Variational Autoencoder（CVAE）與 Transformer 架構。訓練時，CVAE Encoder 根據專家示範動作與關節狀態取得在變數，並與影像特徵及關節狀態共同輸入 Transformer，以預測動作序列。推論時不使用 CVAE Encoder，並將潛在變數固定為零。

本研究使用 LeRobot 0.4.4 內建的 ACT，未修改模型架構。模型架構如 Fig. 4 所示，詳細設定如 Table VI 所示。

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

![Fig. 4](./assets/fig4.png)

*Fig. 4. Architecture of the ACT model used in this study.*

#### 3.1.2. SmolVLA (Advanced Level)

由於進階題需要根據文字指令決定杯體堆疊方向，本研究採用 LeRobot 0.4.4 內建的 SmolVLA，並以預訓練模型`lerobot/smolvla_base` 進行微調。SmolVLA 由視覺語言模型（Vision-Language Model, VLM）與動作專家（Action Expert）組成。視覺語言模型負責擷取影像與文字指令的特徵，動作專家則根據編碼後的條件資訊與關節狀態，透過 Flow Matching 產生未來 50 個控制步的動作序列。

為降低模型訓練成本，本研究採用預設的參數凍結策略，保留預訓練視覺語言模型的權重，主要微調動作專家。模型架構如 Fig. 5 所示，詳細設定如 Table VII 所示。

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

![Fig. 5](./assets/fig5.png)

*Fig. 5. Architecture of the SmolVLA model used in this study.*

此外，本研究亦採用與基本題相同架構的 ACT 作為進階題的對照模型，以比較模型是否接收文字指令對任務執行效能的影響。

### 3.2. Training Procedure

> - 說明模型訓練流程。
> - 列出主要 Hyperparameters 與 Optimization Settings，  例如 Learning Rate、Batch Size、Training Steps 等。

本研究使用 LeRobot 0.4.4 框架進行模仿學習模型訓練。訓練過程中從專家示範資料集讀取相機影像、關節狀態及對應的動作序列，經資料前處理與正規化後輸入模型，再透過損失函數計算預測結果與訓練目標之間的差異，並更新模型參數。進階題的 SmolVLA 模型則額外接收任務文字指令。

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
| Training Steps | 40k–120k | 30k |
| Action Chunk Size | 100 | 50 |
| Training Objective | L1 Loss + KL Divergence | Flow Matching |
| KL Weight | 10 | — |
| Mixed Precision (AMP) | 依實驗設定 | Enabled |
| Image Augmentation | 依實驗設定 | 依實驗設定 |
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

每次進行影像資料增強時，從上述六種方法中以相同權重隨機選取三種，並依預設順序執行。正面與腕部相機影像分別進行隨機增強，且不使用影像翻轉，以避免改變機械手臂操作方向的空間語意。

上述資料增強僅於訓練階段對讀入的影像即時執行，不修改原始資料集，也不應用於模型推論與效能評估，以分析影像資料增強對模型泛化能力的影響。

## 4. Experimental Results

### 4.1. Data Quality Analysis

> - 說明所選擇的 Generalization Axes 及選擇原因。
> - 說明 Spec 參數設定及其依據。
> - 呈現 Data Verification 結果與 Coverage Figures。
> - 分析符合及不符合資料覆蓋要求的區域。
> - 比較資料覆蓋範圍內外的 Rollout Success Rate。
> - 根據分析結果提出後續資料改善策略。
> - 比較資料改善前後的 Coverage。

### 4.2. Quantitative and Qualitative Results

> - 呈現 Training Loss Curves 並分析模型收斂情況。
> - 說明 Rollout 評估設定、測試次數及成功判定條件。
> - 呈現各組實驗的 Success Rate。
> - 比較資料改善前後的模型表現。
> - 提供 Rollout 過程截圖及成功、失敗案例分析。

## 5. Discussion

> - 討論實驗結果及主要發現。
> - 說明實作過程遇到的困難及解決方法。
> - 討論資料覆蓋率與模型泛化能力之間的關係。
> - 說明目前方法的限制及未來改善方向。
> - 整理本次專題的學習心得。

## 6. Work Distribution

| Team Member | Responsibility | Contribution (%) |
|-------------|----------------|------------------|
| Hsieh, Ping-Hung | | |
| | | |
| | | |
| | | |
| Total | | 100% |

## 7. Resources

- GitHub Repository: [Link](https://github.com/phhsieh4643/physical-ai26-course-project.git)
- Hugging Face Dataset:
  - Baseline Dataset: [Link]()
  - Refined Dataset: [Link]()
- Hugging Face Model Checkpoint:
  - Best Policy Checkpoint: [Link]()
