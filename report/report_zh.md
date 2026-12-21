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

![Fig,1](./assets/fig1.png)
*Fig. 1. Illustration of the cup stacking task, including the initial state, cup grasping, cup alignment, and cup stacking.*

### Experimental Environment

本研究使用 NVIDIA Isaac Sim 與 Isaac Lab 建立機械手臂模擬環境，並透過 LeRobot 框架進行模仿學習模型訓練。實驗所使用的軟硬體配置如下表所示。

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
