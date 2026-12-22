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

> - 說明資料收集方法及流程。
> - 統計收集的 Episode 數量及各收集方法的占比。
> - 說明 Dataset 的內容與資料分布。
> - 提供資料視覺化結果。
> - 說明不同輪次的資料收集策略及調整方式。

### 2.1. Data Collection Method

本研究透過專家示範建立感測資訊（相機影像與關節狀態）和控制動作之間的映射關係。所有示範資料皆由課程提供的自動示範程式（State Machine）及其改良版本產生。該程式可直接取得杯體的真實位置，並根據預先定義的狀態與控制流程操作機械手臂。相較之下，模仿學習模型無法直接取得杯體位置，僅根據相機影像與關節狀態預測控制動作。專家示範的操作流程如下：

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

資料收集過程中同時執行四個模擬環境，各環境獨立進行初始條件的隨機取樣，並以 60 Hz 記錄感測資訊與控制動作。各次示範依據對應版本的資料保留條件進行篩選，並將符合條件的示範以 LeRobot Dataset 格式儲存。本研究所有資料均透過 State Machine 自動收集（100%），未使用 Keyboard Teleoperation 或其他資料收集方法。每筆示範資料所包含的資訊如 Table II 所示。

*Table II. Data fields of the collected demonstration dataset.*

| Data | Dimension / Format |	Description |
|------|--------------------|-------------|
| Front Camera | 640 × 480 × 3 (W × H × C) | 正面 RGB 相機影像 |
| Wrist Camera | 640 × 480 × 3 (W × H × C) | 腕部 RGB 相機影像 |
| Robot State |	9 |	七個手臂關節及兩個夾爪手指的位置 |
| Action | 8 | 七個關節目標角度及一個夾爪控制指令 |
| Object Positions | 3 per object |	杯體的三維位置 |
| Lighting Conditions |	2	| 光照強度及色溫 |
| Task Instruction	|Text |	任務文字描述 |

![Fig. 3](./assets/fig3.png)
*Fig. 3. Visualization of a sample demonstration episode, including camera observations, robot states, and control actions.*

### 2.2. Dataset Configuration

為探討訓練資料分布對模型泛化能力的影響，本研究針對杯體初始位置與光照條件分別設定兩種取樣範圍，分為窄範圍（Narrow, N）與寬範圍（Wide, W），詳細參數設定如 Table III 所示。

*Table III. Sampling ranges of object positions and lighting conditions.*

| Parameter |	Narrow (N) | Wide (W) |
|-----------|------------|----------|
| Blue Cup Position	| 中心 (8.95, 6.52)，±5 cm | 中心 (8.90, 6.48)，±10 cm |
| Pink Cup Position	| 取樣範圍約 3 × 3 cm	| 中心 (9.10, 6.48)，±10 cm |
| Lighting Intensity | 4500–5500 | 2500–8000 |
| Color Temperature	| 5300–5900 K | 3000–6500 K |

其中，杯體位置為 Isaac Sim 世界座標系中的水平座標，單位為公尺，而光照強度為模擬環境中 RectLight 的 intensity 參數。為避免杯體初始位置重疊，兩杯之間的取樣距離限制為至少 11 cm。

此外，將窄範圍與寬範圍取樣所得的示範資料合併，形成混合範圍（Mixed）的資料集，以逐步擴大原始訓練資料的涵蓋範圍。

### 2.3. Dataset Description

本研究透過調整資料收集範圍、資料數量及專家示範策略，建立不同資料集，以探討資料分布對模型泛化能力的影響，並進一步改善杯體堆疊品質。各資料集的設定與用途如 Table IV 所示。

*Table IV. Summary of datasets used in the experiments.*

| Dataset | Object Positions | Lighting Conditions | Episodes | Description |
|---------|------------------|---------------------|----------|-------------|
| `v1` | Narrow | Narrow | 151 | 初始資料集 |
| `v2` | Mixed | Mixed | 289 | 在 `v1` 基礎上新增 138 筆寬範圍資料，以擴大資料分布 |
| `v3` | Narrow | Narrow | 289 | 	在 `v1` 基礎上新增 138 筆窄範圍資料，作為與 `v2` 資料量相同的對照組 |
| `final` | Mixed | Mixed | 1189 | 在 `v2` 基礎上新增 900 筆採用改良對準策略的寬範圍資料 |
| `cup_rel2` | Wide | Wide | 1204 | 改善夾爪釋放策略並加入杯體中心偏差補償，以提升杯體對準精度及堆疊品質 |
| `cup_abl_NN` | Narrow | Narrow | 250 | 作為資料分布消融實驗的基準組 |
| `cup_abl_NW` | Narrow | Wide | 251 | 僅擴大光照取樣範圍 |
| `cup_abl_WN` | Wide | Narrow | 250 | 僅擴大杯體位置取樣範圍 |
| `cup_abl_WW` | Wide | Wide | 251 | 同時擴大位置與光照取樣範圍 |

其中，四組 `cup_abl` 消融資料集皆使用與 `cup_rel2` 相同的專家示範程式，並維持近似的資料數量，使實驗能集中分析杯體位置與光照條件取樣範圍的影響。

## 3. Policy Training

### 3.1. Model Architecture

> - 介紹所使用的 Policy 模型及其架構。
> - 說明模型的輸入與輸出。
> - 若有修改模型架構，說明修改內容及原因。

### 3.2. Training Procedure

> - 說明模型訓練流程。
> - 列出主要 Hyperparameters 與 Optimization Settings，
  例如 Learning Rate、Batch Size、Training Steps 等。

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
