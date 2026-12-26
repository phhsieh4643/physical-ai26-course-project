# Table and Figure List

本清單依 `report_zh.md` 的順序整理。Caption 沿用報告原文；「說明」概述用途。

## Tables

| 編號 | Caption | 說明 |
|---|---|---|
| Table I | Experiments Environments. | 列出硬體、模擬與訓練環境及控制頻率。 |
| Table II | Data fields of the collected demonstration dataset. | 說明相機、狀態、動作及驗證資料欄位。 |
| Table III | Sampling ranges of object positions and lighting conditions. | 比較杯體位置與光照的窄、寬取樣範圍。 |
| Table IV | Summary of datasets used in the Entry and Advanced Level experiments. | 彙整基本題與進階題的資料集、筆數及用途。 |
| Table V | Distribution of stacking directions in the Advanced Level datasets. | 比較進階題資料集中兩種堆疊方向的筆數。 |
| Table VI | Configuration of the ACT model. | 列出 ACT 的輸入、輸出及架構參數。 |
| Table VII | Configuration of the SmolVLA model. | 列出 SmolVLA 的輸入、輸出與微調設定。 |
| Table VIII | Training hyperparameters and optimization settings. | 比較 ACT 與 SmolVLA 的主要訓練參數。 |
| Table IX | Image augmentation methods and parameter ranges. | 列出訓練時使用的影像增強方式與範圍。 |
| Table X | Verification specifications for cup stacking. | 列出位置、光照及物體描述的驗證範圍與門檻。 |
| Table XI | Training coverage and official rollout results across dataset revisions. | 比較 `cup_v1` 至 `cup_final` 的資料覆蓋與官方成功數。 |
| Table XII | Official success by coverage group (seed 42). | 比較 `cup_v1`、`cup_v2` 涵蓋與未涵蓋回合的成功數。 |
| Table XIII | Effect of position and lighting ranges on coverage and success. | 呈現四組消融資料集的覆蓋分區與兩項成功率。 |
| Table XIV | Instruction direction and final-frame verification. | 比較進階題資料集的方向分布與最後一幀驗證結果。 |
| Table XV | Success criteria for the two rollout evaluations. | 比較官方評估與第 14 秒堆疊評估的條件。 |
| Table XVI | Demonstration strategies at 80,000 training steps. | 在相同訓練步數下比較四種示範策略的成功率。 |
| Table XVII | Training-time image augmentation at 40,000 steps. | 比較開啟與關閉影像增強的訓練損失及成功率。 |
| Table XVIII | Success rates (%) at two action execution lengths. | 比較每 100 步與每 50 步重新預測的結果。 |
| Table XIX | Fixed-horizon outcomes for the four 80,000-step models (100 action steps). | 比較四個模型的固定時長結果與堆疊維持率。 |
| Table XX | Instruction-conditioned success by evaluation seed. Each reported percentage covers 100 episodes. | 比較進階題模型在不同種子與指令方向的成功率。 |

報告另有未編號的 Team Members 與 Work Distribution 表格，分別列出成員資訊及工作分配。

## Figures

| 編號 | Caption | 說明 | 來源 |
|---|---|---|---|
| Fig. 1 | State machine workflow for expert demonstration generation. | 呈現自動示範從接近杯體到撤離的流程。 | `figures/en/fig01_state_machine_flow.png` |
| Fig. 2 | Episode 0 of `cup_slow` in the LeRobot Dataset Visualizer. | 以課程指定的 LeRobot Dataset Visualizer 呈現單筆示範的第一幀、最後一幀與狀態曲線。 | `figures/en/fig02_demonstration_example.png` |
| Fig. 3 | Architecture of the ACT model used in this study. | 說明基本題 ACT 模型的架構。 | `figures/en/fig03_act_architecture.png` |
| Fig. 4 | Architecture of the SmolVLA model used in this study. | 說明進階題 SmolVLA 模型的架構。 | `figures/en/fig04_smolvla_architecture.png` |
| Fig. 5 | 左為 cup_v1，右為 cup_final。灰點為訓練示範，淺綠底為達標分區，綠點與紅叉分別為成功與失敗的評估回合。 | 比較資料改善前後的分布與評估結果。 | `figures/en/fig05_baseline_vs_final_coverage.png` |
| Fig. 6 | 四組分布消融資料集在官方評估範圍內的示範分布。每欄代表一個資料集（`cup_abl_NN`、`NW`、`WN`、`WW`），由上至下依序為藍杯初始位置、粉杯初始位置及光照條件。兩個位置列各依 x、y 座標劃分為 4 × 4 格，每格涵蓋 5 × 5 cm。光照列依強度與色溫劃分為 3 × 3 格。格內數字表示有多少筆示範從該格的條件開始。 | 顯示各資料集在位置與光照分區中的示範筆數及達標情形。 | `figures/en/fig06_dataset_coverage.png` |
| Fig. 7 | 同一段堆疊過程中，藍杯經過粉杯正上方時可能已符合官方條件，固定時長評估則能觀察夾爪釋放後的狀態。 | 說明兩項成功率的判定時機。 | `figures/en/fig07_evaluation_timeline.png` |
| Fig. 8 | ACT 訓練損失（L1 ＋ 10 × KL，對數刻度）。三個子圖依序比較示範策略、取樣範圍及影像增強。 | 比較基本題模型的訓練損失曲線。 | `figures/en/fig08_act_training_loss.png` |
| Fig. 9 | 同一次訓練中不同步數的權重，在種子 42 的官方與第 14 秒評估結果。左為基本示範模型（`cup_final`），右為杯體對準模型（`cup_rel2`）。 | 比較訓練步數與兩項成功率。 | `figures/en/fig09_training_steps.png` |
| Fig. 10 | 杯體對準模型的兩個回合。上排在夾爪撤離後仍維持堆疊，下排一度對準後傾倒。各欄依序為放杯前、首次符合條件及最後一筆紀錄（13.75 秒）的狀態。藍框標示符合堆疊條件的取樣時刻。 | 以正面相機比較堆疊成功與傾倒案例。 | `figures/en/fig10_stacking_rollouts.png` |
| Fig. 11 | 種子 42 的正面相機影像。各欄依序為起始、夾取及 13.75 秒的狀態。前兩列為 SmolVLA 基準模型依指令完成兩種方向，第三列為 ACT 收到粉疊藍指令後將藍杯疊到粉杯上的案例。 | 展示進階題兩種正確方向與疊錯方向案例。 | `figures/en/fig11_instruction_rollouts.png` |
| Fig. 12 | 左圖比較基準與修正示範模型在不同訓練步數的權重，右圖固定基準模型 3 萬步權重，只改變重新預測的頻率。 | 比較進階題訓練步數與動作執行步數的影響。 | `figures/en/fig12_instruction_training_steps.png` |
| Fig. 13 | 種子 42、每個模型 100 回合。色塊區分未夾起、搬運後未疊上、疊錯方向、曾疊上但未維持，以及最後仍維持堆疊等結果。 | 比較進階題模型在固定時長評估中的失敗類型。 | `figures/en/fig13_instruction_failure_modes.png` |

圖檔路徑相對於 `report/`。Fig. 2 為 LeRobot Dataset Visualizer 的截圖；Fig. 3、4 為英文標籤的架構圖（`figures/zh/` 保留中文版）。

## 圖片重繪與版面精簡建議

優先處理 Fig. 6 與 Fig. 11。重繪時應依原始數據或現有圖檔保留數值、座標軸、圖例及統計條件。

| 圖 | 調整方式 | 應保留的資訊 |
|---|---|---|
| Fig. 1 | 將流程圖改為一行橫向流程，縮減高度。 | 示範的操作順序。 |
| Fig. 5 | 縮減圖例與座標軸留白，維持左右並排。 | `cup_v1` 與 `cup_final` 的達標分區、示範分布和成功／失敗回合。 |
| Fig. 6 | 以四組 `cup_abl` 為主，將各組的藍杯、粉杯及光照小圖排成緊湊矩陣。`cup_final` 的完整覆蓋結果保留於 Table XI。 | 各分區筆數、位置與光照的達標門檻及色彩圖例；修改後需同步更新 caption 與正文中「八個資料集」的說明。 |
| Fig. 7 | 重繪為窄幅橫向時間軸。 | 官方評估與固定時長評估的判定時機。 |
| Fig. 8 | 三個子圖改為緊湊橫排，共用圖例及 y 軸標題。 | 三組比較、損失數值與對數刻度。 |
| Fig. 9 | 兩個模型並排，共用成功率 y 軸與圖例。 | 各訓練步數的評估點及兩項成功率。 |
| Fig. 10 | 成功與失敗案例各保留放杯前、釋放及最終狀態三個對應時刻。 | 兩個案例的比較、時間點與成功條件標記。 |
| Fig. 11 | 每個案例保留初始、夾取及最終三個時刻，裁去不影響判讀的背景。 | 兩種正確堆疊方向及 ACT 疊錯方向的案例；修改後同步更新 caption。 |
| Fig. 12 | 兩個子圖共用圖例，縮小標題與留白。 | 訓練步數及動作執行步數的比較。 |
| Fig. 13 | 縮減圖例及標籤留白。 | 失敗類型的顏色區別、分組與重要回合數。 |

Fig. 2、3、4 已改為英文版，可依報告排版需求調整大小。
