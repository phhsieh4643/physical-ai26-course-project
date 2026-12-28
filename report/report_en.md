# Physical AI · Fall 2026 Course Project: Robot Learning from Evaluation Feedback

Affiliation: Department of Electrical Engineering, National Cheng Kung University
Team Members: Hsieh, Ping-Hung (N28141513); Tung, Wan-Chen (N26150320); Liu, Chun-Yi (N26150590); Chen, Chun-Shou (N26150435).

## 1. Task Description

In Cup Stacking (`HCIS-CupStacking-SingleArm-v0`), a Franka Panda stacks a blue cup on a pink cup using camera images and joint states. Cup positions, lighting, and task descriptions vary across episodes. We use Action Chunking Transformer (ACT) to study how demonstrations and training settings affect task success and stacking quality.

### (Advanced) Instruction-conditioned Cup Stacking

The advanced task tests whether a policy can use text to choose which cup to pick and where to place it. Both stacking directions share the same scene, observations, and wide initial-condition ranges.

The collection task is `HCIS-CupStacking-Instruct-v0`; the evaluation task is `Advanced-CupStacking-Instruct-Eval-v0`, implemented in `advanced/eval/cup_stacking_instruct_eval.py`. For either direction, the instructed cup must be 8–10 cm above the other, with x and y offsets each at most 2 cm. Reversing the instructed order is a failure.

### Experimental Environment

Simulation uses NVIDIA Isaac Sim and Isaac Lab; policies are trained with LeRobot.

*Table I. Experimental environment.*

| Item | Setting |
|---|---|
| GPU | NVIDIA RTX 4090 (24 GB) |
| Robot | Franka Panda (7-DoF) |
| Simulation | Isaac Sim 5.1.0, Isaac Lab |
| Imitation learning | LeRobot 0.4.4 |
| Deep learning | PyTorch 2.7.0 |
| Control frequency | 60 Hz |
| Evaluation limit | 20 s per episode |

### Task Success Criteria

The course evaluator `eval/cup_stacking_eval.py` ends an episode as soon as both conditions hold within 20 s:

1. Blue and pink cup offsets satisfy $|x_b-x_p|\leq 0.02\,\mathrm{m}$ and $|y_b-y_p|\leq 0.02\,\mathrm{m}$.
2. Their height difference satisfies $0.08\,\mathrm{m}\leq z_b-z_p\leq 0.10\,\mathrm{m}$.

Here $(x_b,y_b,z_b)$ and $(x_p,y_p,z_p)$ are the cup positions. A fixed-horizon metric additionally measures stacking after release.

## 2. Data Collection

### 2.1. Data Collection Method

The course state machine and its modified versions generate demonstrations using ground-truth cup positions (Fig. 1). The learned policies instead infer actions from images and joint states.

![Fig. 1](./figures/en/fig01_state_machine_flow.png)

*Fig. 1. State machine workflow for expert demonstration generation.*

Parallel simulation environments independently sample initial conditions and record observations and actions at 60 Hz. Most collection batches use four environments; `cup_slow` uses eight. Episodes are filtered using the corresponding version's retention criteria and saved as LeRobot datasets.

All demonstrations use the original or modified state machine (100%); keyboard teleoperation and other independent collection methods account for 0%. Based on batch composition, the study collected 5,942 unique entry-level and 1,324 unique advanced demonstrations, totaling 7,266. This includes 138 episodes added to `cup_v3` and 188 added for `cup_instruct_s5`; the latter's 38 removed episodes remain in the collection count.

*Table II. Data fields of the collected demonstration dataset.*

| Data | Dimension / format | Description |
|---|---|---|
| Front camera | 640 × 480 × 3 (W × H × C) | Front RGB image |
| Wrist camera | 640 × 480 × 3 (W × H × C) | Wrist RGB image |
| Robot state | 9 | Seven arm joint and two finger positions |
| Action | 8 | Seven joint targets and one gripper command |
| Object positions | 3 per object | 3D cup positions |
| Lighting conditions | 2 | Light intensity and color temperature |
| Task instruction | Text | Task description |

Images and joint states are policy inputs; actions are training targets. Cup positions and lighting support data verification. Instructions also serve as SmolVLA inputs. Fig. 2 shows one `cup_slow` episode in the LeRobot Dataset Visualizer, which loads a dataset by its Hugging Face repository ID. The first frame shows the reset scene, the last frame shows the completed stack, both cameras show the expected views, and the curves follow the arm and gripper motion.

![Fig. 2](./figures/en/fig02_demonstration_example.png)

*Fig. 2. Episode 0 of `cup_slow` in the LeRobot Dataset Visualizer. (a) First and (b) last frame from the wrist (left) and front (right) cameras. (c) Action (orange) and joint-state (blue) curves; the visualizer groups series of similar scale, and action dim_7 is the gripper command (+1 open, −1 closed).*

### 2.2. Dataset Configuration

Cup positions and lighting use either the course's narrow range (N) or the official evaluation's wide range (W), shown in Table III.

*Table III. Sampling ranges of object positions and lighting conditions.*

| Parameter | Narrow (N) | Wide (W) |
|---|---|---|
| Blue cup position | x: 8.90–9.00 m / y: 6.47–6.57 m | x: 8.80–9.00 m / y: 6.38–6.58 m |
| Pink cup position | x: 9.09–9.12 m / y: 6.45–6.48 m | x: 9.00–9.20 m / y: 6.38–6.58 m |
| Lighting intensity | 4500–5500 | 2500–8000 |
| Color temperature | 5300–5900 K | 3000–6500 K |

Positions are horizontal Isaac Sim world coordinates; the robot base is at (9.00, 6.00) m. Intensity is the RectLight `intensity` parameter, not illuminance in lux. Initial cup positions are resampled until their separation is at least 11 cm; recorded positions may differ slightly. The added `CupStackingWideEnvCfg` (`HCIS-CupStacking-SingleArm-Wide-v0`) supplies the wide range while retaining the course configuration.

Mixed datasets contain both ranges. The course samples object-name and color descriptions at 99% and 1%; some later datasets use 50% each to match evaluation. ACT does not consume text, so this setting primarily supports verification.

### 2.3. Dataset Description

*Table IV. Datasets used in the entry- and advanced-level experiments.*

| Dataset | Range | Episodes | Description |
|---|---|---:|---|
| **Entry level** | | | |
| `cup_v1` | N/N | 151 | Initial dataset |
| `cup_v2` / `cup_v3` | Mixed / N/N | 289 / 289 | Both contain `cup_v1` plus 138 wide/narrow demonstrations |
| `cup_final` | Mixed | 1,189 | `cup_v2` plus 900 improved alignment demonstrations |
| `cup_rel` | W/W | 1,202 | Improved release and retention criteria |
| `cup_rel2` | W/W | 1,204 | Cup-center offset compensation |
| `cup_slow` | W/W | 1,207 | Slow placement; final submitted policy's training data |
| `cup_abl_NN` / `NW` / `WN` / `WW` | N/N / N/W / W/N / W/W | 250 / 251 / 250 / 251 | Position and lighting ablations |
| **Advanced level** | | | |
| `cup_instruct` | W/W | 672 | Instruction-conditioned demonstrations |
| `cup_instruct_dart` | W/W | 1,136 | `cup_instruct` plus 464 demonstrations collected with a perturbation-correction strategy |
| `cup_instruct_s5` | W/W | 1,286 | Removes 38 failed checks and adds 188 long-distance pink-on-blue demonstrations |

Range pairs denote position and lighting. N and W mean narrow and wide; Mixed combines N/N and W/W. Ablation suffixes, ranges, and counts correspond in order.

`cup_final` contains 151 original `cup_v1` episodes, 138 wide-range episodes with pre-grasp alignment, and 900 wide-range episodes with both pre-grasp and pre-release alignment. The first two batches form `cup_v2`.

The entry-level strategy comparison uses `cup_final`, `cup_rel`, `cup_rel2`, and `cup_slow`. The four similarly sized `cup_abl` datasets use the `cup_rel2` state machine in a 2 × 2 position–lighting design. Retention criteria and some training steps also differ in the strategy comparison.

#### Demonstration Refinement

The state machine was refined through five changes:

1. **Pre-grasp alignment:** descend only when the gripper is within 8 mm of the cup center horizontally.
2. **Pre-release alignment:** descend only when the gripper is within 8 mm of the target cup center.
3. **In-place release:** open the gripper and wait 30 control steps (0.5 s) before lifting.
4. **Cup-center offset compensation:** compensate for the held cup's offset from the gripper and descend once the cup centers are within 4 mm horizontally.
5. **Slow lowering and placement:** descend to 3 cm above the placement position, then lower at 0.15 cm per control step. Open at the settled height and lift vertically.

The offset compensation is

$$\Delta\mathbf{p}=\mathbf{p}_{blue}-\mathbf{p}_{gripper}$$

$$\mathbf{p}_{target}=\mathbf{p}_{pink}-\Delta\mathbf{p}$$

where the positions are horizontal cup or gripper centers. The offset is recorded at the end of the lift and assumed approximately constant during transfer.

The original state machine checks only horizontal offsets. The modified retention criterion, used for `cup_rel`, `cup_rel2`, `cup_slow`, all four ablation datasets, and advanced datasets, checks after release and withdrawal that x and y offsets are each at most 5 cm and the blue cup is 8–10 cm above the pink cup. Its thresholds and timing differ from official evaluation, so retained episodes need not all meet the official success criterion.

### 2.4. (Advanced) Instruction-conditioned Data Collection

The modified state machine selects the cup to move and the target from the instruction. Both stacking directions are sampled with 50% probability under wide initial conditions.

To improve recovery from positional errors, DART-inspired demonstrations introduce a random 1.5–4 cm horizontal perturbation during the initial hover with 50% probability per episode. The state machine then realigns within 8 mm before descending.

`cup_instruct_dart` extends the 672-episode `cup_instruct` with 464 episodes collected under this correction strategy. Their direction counts are in Table V. Dataset size also changes, so the effect of correction cannot be isolated from the effect of additional data.

*Table V. Stacking directions in the advanced datasets.*

| Dataset | Blue on pink | Pink on blue |
|---|---:|---:|
| `cup_instruct` | 360 (53.6%) | 312 (46.4%) |
| `cup_instruct_dart` | 624 (54.9%) | 512 (45.1%) |
| `cup_instruct_s5` | 612 (47.6%) | 674 (52.4%) |

## 3. Policy Training

### 3.1. Model Architecture

#### 3.1.1. Action Chunking Transformer (Entry Level)

ACT predicts the next 100 control steps (about 1.67 s) from camera images and joint states. Its CVAE encoder estimates a latent distribution from demonstration actions and joint states during training; the Transformer uses the latent, image features, and state to predict an action sequence. At inference the CVAE encoder is omitted and the latent is set to zero. We use the unmodified LeRobot 0.4.4 implementation (Table VI, Fig. 3).

*Table VI. ACT configuration.*

| Component | Configuration |
|---|---|
| Input | Front and wrist images (640 × 480 pixels), 9D joint state |
| Output | 100 × 8 action sequence |
| Visual encoder | ImageNet-pretrained ResNet-18, shared across cameras |
| Transformer | 4 encoder layers, 1 decoder layer |
| Embedding dimension | 512 |
| Attention heads | 8 |
| CVAE latent dimension | 32 |

![Fig. 3](./figures/en/fig03_act_architecture.png)

*Fig. 3. ACT architecture.*

#### 3.1.2. SmolVLA (Advanced Level)

The advanced task uses LeRobot 0.4.4 SmolVLA, fine-tuned from `lerobot/smolvla_base`. A vision-language model encodes images and text; an action expert uses these features and joint state to generate 50 control steps via flow matching. The pretrained vision-language model is frozen and the action expert is primarily trained (Table VII, Fig. 4).

*Table VII. SmolVLA configuration.*

| Component | Configuration |
|---|---|
| Input | Front and wrist images (resized and padded to 512 × 512), 9D state, text instruction |
| Output | 50 × 8 action sequence |
| Vision-language model | SmolVLM |
| Action generation | Flow matching |
| Pretrained checkpoint | `lerobot/smolvla_base` |
| State / action adaptation | Zero-padded internally to 32 dimensions |
| Fine-tuning | `freeze_vision_encoder=True`, `train_expert_only=True` |

![Fig. 4](./figures/en/fig04_smolvla_architecture.png)

*Fig. 4. SmolVLA architecture.*

An ACT model with the entry-level architecture serves as a text-free advanced-task baseline.

### 3.2. Training Procedure

LeRobot 0.4.4 preprocesses demonstration images, states, and action sequences for training; SmolVLA also receives text.

#### 3.2.1. Training Objective

**ACT.** The objective combines L1 action prediction loss and KL regularization:

$$\mathcal{L}_{ACT}=\mathcal{L}_{L1}+\beta \mathcal{L}_{KL}$$

$$\mathcal{L}_{L1}=\frac{1}{BTD}\sum_{b=1}^{B}\sum_{t=1}^{T}\sum_{d=1}^{D}m_{b,t}\left|a_{b,t,d}-\hat{a}_{b,t,d}\right|$$

$$\mathcal{L}_{KL}=\frac{1}{B}\sum_{b=1}^{B}D_{\mathrm{KL}}\left(q_\phi(z \mid a_{b,1:T},s_b)\parallel\mathcal{N}(0,I)\right)$$

Here $a$ and $\hat a$ are demonstrated and predicted actions, $s_b$ is joint state, $B$ is batch size, $T=100$, and $D=8$. The padding mask $m_{b,t}$ is 1 for valid actions and 0 for padding. LeRobot averages L1 over all $BTD$ elements; the default KL weight is $\beta=10$.

**SmolVLA.** Flow matching learns a velocity field from random noise to demonstration actions. Training minimizes mean squared error between predicted and target velocities. We fine-tune `lerobot/smolvla_base` using its default parameter-freezing strategy for the action expert.

#### 3.2.2. Training Hyperparameters

*Table VIII. Training hyperparameters and optimization settings.*

| Parameter | ACT | SmolVLA |
|---|---|---|
| Initialization | ImageNet-pretrained backbone | `lerobot/smolvla_base` |
| Batch size | 16 | 32 |
| Learning rate | $1\times10^{-5}$ | $1\times10^{-4}$ |
| Training steps | 40k–120k | 30k; S5 trains another 10k from S4 |
| Action chunk size | 100 | 50 |
| Objective | L1 loss + KL divergence | Flow matching |
| KL weight | 10 | — |
| Random seed | 1000 | 1000 |

ACT uses AdamW. SmolVLA uses its default schedule, with 1,000 warm-up steps and cosine decay. Training steps and augmentation vary by experiment.

#### 3.2.3. Image Data Augmentation

Some experiments use LeRobot's image augmentation (Table IX).

*Table IX. Image augmentation methods and parameter ranges.*

| Augmentation | Range |
|---|---|
| Brightness | 0.8–1.2 |
| Contrast | 0.8–1.2 |
| Saturation | 0.5–1.5 |
| Hue | −0.05–0.05 |
| Sharpness | 0.5–1.5 |
| Affine transformation | Rotation ±5°; horizontal and vertical translation ±5% each |

During training, each camera independently samples three of the six transformations in their default order. Images are not flipped. Augmentation is disabled for inference and evaluation and does not alter the stored dataset.

## 4. Experimental Results

### 4.1. Data Quality Analysis

#### 4.1.1. Generalization Axes and Verification Specification

We verify blue-cup position, pink-cup position, and lighting against the official evaluation range. The first two affect grasp and placement locations; lighting affects the camera observations. Object descriptions are checked for instruction-data completeness; ACT receives images and joint state.

*Table X. Verification specifications for cup stacking.*

| Axis | Evaluation range | Grid | Minimum |
|---|---|---|---|
| Blue cup position | x 8.80–9.00 m, y 6.38–6.58 m | 4 × 4 | 3 episodes/cell |
| Pink cup position | x 9.00–9.20 m, y 6.38–6.58 m | 4 × 4 | 3 episodes/cell |
| Lighting | Intensity 2500–8000, temperature 3000–6500 K | 3 × 3 | 5 episodes/cell |
| Object description | Cup-name or color descriptions | By category | 30 episodes/category |

The official range provides a common scale for training and evaluation. Position cells are 5 × 5 cm, approximately a cup-radius scale, to distinguish grasp and placement locations. Lighting intensity and temperature use a coarser equal-width 3 × 3 grid. Episodes are counted by initial condition; coverage is the fraction of cells meeting the minimum.

#### 4.1.2. Data Coverage Analysis

In `cup_v1`, blue-cup demonstrations cluster at the upper right of the evaluation area, while pink-cup sampling spans only 3 × 3 cm. Blue position, pink position, and lighting cover 6/16, 3/16, and 2/9 cells. Adding 138 wide-range episodes in `cup_v2` covers all pink and lighting cells, but leaves two blue cells below threshold. Adding the same number of narrow-range episodes in `cup_v3` covers only one additional pink cell.

*Table XI. Training coverage and official rollout results across dataset revisions.*

| Dataset | Episodes | Blue position | Pink position | Lighting | Official successes (seed 42) |
|---|---:|---:|---:|---:|---:|
| `cup_v1` | 151 | 6/16 | 3/16 | 2/9 | 2/100 |
| `cup_v2` | 289 | 14/16 | 16/16 | 9/9 | 81/100 |
| `cup_v3` | 289 | 6/16 | 4/16 | 2/9 | 4/100 |
| `cup_final` | 1,189 | 16/16 | 16/16 | 9/9 | 98/100 |

*Note: `cup_v1`–`cup_v3` models trained for 40k steps without image augmentation; `cup_final` trained for 60k steps with augmentation, so its comparison also changes training settings.*

![Initial and expanded dataset coverage](./figures/en/fig05_baseline_vs_final_coverage.png)

*Fig. 5. `cup_v1` (left) and `cup_final` (right). Gray dots are demonstrations; light green cells meet the threshold. Green dots and red crosses denote successful and failed evaluation episodes.*

#### 4.1.3. Rollout Success Rate Analysis

An official rollout is covered when its blue position, pink position, and lighting all lie in cells meeting their respective demonstration thresholds. Table XII reports the available grouped results; overall results for all four models are in Table XI.

*Table XII. Official success by coverage group (seed 42).*

| Training dataset | Covered | Uncovered |
|---|---:|---:|
| `cup_v1` | 0 episodes (N/A) | 2/100 (2.0%) |
| `cup_v2` | 69/85 (81.2%) | 12/15 (80.0%) |

For `cup_v1`, five of the 100 episodes had both cup positions in covered cells, but all five had lighting in uncovered cells. Thus no episode met all three conditions, and the covered success rate has a zero denominator.

In a separate evaluation restricted to the original narrow sampling range, the `cup_v1` model succeeded in 26/30 episodes (86.7%). This contrast supports expanding the initial-condition range. The `cup_v2` rates are similar, but only 15 episodes were uncovered.

#### 4.1.4. Coverage Improvement and Ablation Study

With 289 demonstrations and identical training settings, wide-range `cup_v2` succeeded in 81 episodes versus 4 for narrow-range `cup_v3` (Table XI). Adding another 900 wide-range demonstrations with pre-grasp and pre-release alignment produced `cup_final`, whose position and lighting cells all meet the thresholds. Dataset size, range, and strategy also change between `cup_v1` and `cup_final`, so their individual contributions require controlled comparisons.

The four ablation datasets use the same cup-alignment strategy, 250–251 demonstrations, 40k training steps, and no image augmentation. Their suffixes denote narrow (N) or wide (W) position and lighting. Success rates are means ± sample standard deviations over seeds 42, 7, 1, 2, and 3, with 100 episodes each.

*Table XIII. Effect of position and lighting ranges on coverage and success.*

| Dataset | Blue position | Pink position | Lighting | Official success (%) | 14-s stacking success (%) |
|---|---:|---:|---:|---:|---:|
| `cup_abl_NN` | 6/16 | 3/16 | 2/9 | 6.4 ± 2.7 | 1.8 ± 1.5 |
| `cup_abl_NW` | 5/16 | 3/16 | 9/9 | 6.2 ± 2.6 | 1.6 ± 1.5 |
| `cup_abl_WN` | 16/16 | 16/16 | 2/9 | 85.0 ± 2.2 | 25.8 ± 3.8 |
| `cup_abl_WW` | 16/16 | 16/16 | 9/9 | 91.2 ± 1.8 | 50.6 ± 3.4 |

![Demonstration counts by cell](./figures/en/fig06_dataset_coverage.png)

*Fig. 6. Initial-condition coverage of the four distribution ablations. Columns show `cup_abl_NN`, `NW`, `WN`, and `WW`; rows show blue position, pink position, and lighting. Position grids are 4 × 4 with 5 × 5 cm cells; lighting grids are 3 × 3. Numbers are demonstration counts.*

Gray cells contain no episodes; orange cells have fewer than the minimum (1–2 for position, 1–4 for lighting); green cells meet the minimum (3 for position, 5 for lighting). Thus a count of 3 is green for position but orange for lighting. Darker green indicates more episodes; each row shares a color scale.

For `cup_abl_WN`, both position grids have 16 green cells, while lighting has two. In `cup_abl_WW`, wider lighting increases covered lighting cells from 2/9 to 9/9. Table XIII reports green cells divided by total cells.

With narrow lighting, wider positions increase official success from 6.4% to 85.0%. With wide positions, wider lighting increases 14-s success from 25.8% to 50.6%. Later datasets use wide ranges; `cup_final`, `cup_rel`, `cup_rel2`, and `cup_slow` all cover 16/16, 16/16, and 9/9 cells. Further changes target release and placement.

#### 4.1.5. (Advanced) Instruction-conditioned Data Quality Analysis

The added `instruction_direction` axis checks demonstration counts and final placement for both instructions. Each direction requires at least 150 episodes; final cup centers must be within 2 cm horizontally, with the moved cup at least 8 cm above the base. Direction balance is the smaller count divided by the larger.

`ontology.ttl` defines direction, object roles, and final positions; SHACL checks instruction and position fields. Ingestion reads final-frame cup positions, while `coverage.py` counts directions, checks placements, and groups rollout results. The custom 150-per-direction threshold corresponds to roughly 75 per description, compared with 30 per description in the existing specification. The height check has no 10 cm upper bound, and its circular horizontal threshold differs from the official per-axis threshold.

*Table XIV. Instruction direction and final-frame verification.*

| Dataset | Blue on pink | Pink on blue | Balance | Final-frame failures |
|---|---:|---:|---:|---:|
| `cup_instruct` | 360 | 312 | 0.87 | 24 (3.6%) |
| `cup_instruct_dart` | 624 | 512 | 0.82 | 38 (3.3%) |
| `cup_instruct_s5` | 612 | 674 | 0.91 | 13 (1.0%) |

All three datasets meet direction-count and position/lighting coverage thresholds. Of the 38 final-frame failures in `cup_instruct_dart`, 26 are pink on blue. Removing these 38 and adding 188 long-distance pink-on-blue demonstrations yields `cup_instruct_s5`. The long-distance share of pink-on-blue demonstrations increases from 27% to 46%; 13 new episodes still fail the final-frame check. Model results appear in 4.2.10.

### 4.2. Quantitative and Qualitative Results

#### 4.2.1. Evaluation Protocol

We compare official alignment success with stacking after release. Entry-level evaluation samples the official wide range, runs two parallel environments at 60 Hz, and presents the same initial conditions to models evaluated with the same seed. Unless stated otherwise, each setting uses seeds 42, 7, 1, 2, and 3 with 100 episodes each and replans every 100 steps. Percentages are means ± sample standard deviations across evaluation seeds; each model was trained once. Early models and individual training checkpoints are also evaluated using seed 42 alone.

*Table XV. Success criteria for the two rollout evaluations.*

| Metric | Horizontal condition | Blue above pink | Decision time |
|---|---|---|---|
| Official task success | x and y offsets each ≤ 2 cm | 8–10 cm | First success within 20 s ends the episode |
| 14-s stacking success | Horizontal center distance ≤ 2 cm | 8–10 cm | Run 14 s; sample every 0.25 s and judge the last sample at 13.75 s |

![Evaluation timeline](./figures/en/fig07_evaluation_timeline.png)

*Fig. 7. Passing over the pink cup may satisfy the official criterion; fixed-horizon evaluation also observes the state after release.*

Differences between metrics also reflect their horizontal thresholds and observation periods.

#### 4.2.2. Training Loss Analysis

We compare ACT training losses across demonstration strategies, sampling ranges, and image augmentation settings (Fig. 8).

![ACT training losses](./figures/en/fig08_act_training_loss.png)

*Fig. 8. ACT training loss (L1 + 10 × KL, logarithmic scale). Panels compare demonstration strategies, sampling ranges, and image augmentation.*

Loss falls rapidly during the first 10k steps, then decreases more slowly without a clear late increase. Final losses for the four strategy models and four distribution-ablation models lie between 0.034 and 0.040, while ablation models' official success ranges from 6.2% to 91.2%. Rollout performance is therefore needed alongside training loss for checkpoint selection.

#### 4.2.3. Effects of Expert Demonstration Strategies

We compare the four strategies at 80k training steps, replanning every 100 steps.

*Table XVI. Demonstration strategies at 80,000 training steps.*

| Strategy | Dataset | Official success (%) | 14-s stacking success (%) |
|---|---|---:|---:|
| Basic demonstration | `cup_final` | 94.4 ± 2.1 | 65.6 ± 3.4 |
| In-place release | `cup_rel` | 94.6 ± 2.1 | 55.4 ± 2.3 |
| Cup-center alignment | `cup_rel2` | **99.8 ± 0.4** | 58.8 ± 6.7 |
| Slow placement | `cup_slow` | 97.8 ± 1.3 | **82.2 ± 2.5** |

Cup-center alignment achieves the highest official success, but its 14-s result and that of in-place release are below the basic model's. Slow placement increases 14-s success by 23.4 percentage points relative to alignment. Retention criteria and dataset composition also differ; the basic dataset includes early narrow-range demonstrations.

#### 4.2.4. Ablation Study on Data Distribution

The 2 × 2 ablation compares narrow and wide position and lighting ranges (Table XIII). Each model uses cup-alignment demonstrations, about 250 episodes, 40k training steps, and no image augmentation.

Widening positions increases official success by 78.6 percentage points with narrow lighting (NN → WN) and 85.0 with wide lighting (NW → WW). With narrow positions, widening lighting changes 14-s success from 1.8% to 1.6%. With wide positions, it increases official success from 85.0% to 91.2% and 14-s success from 25.8% to 50.6%.

#### 4.2.5. Effects of Image Data Augmentation

We compare augmentation on and off for wide-position datasets with narrow (WN) or wide (WW) lighting, using 40k training steps.

*Table XVII. Training-time image augmentation at 40,000 steps.*

| Dataset | Augmentation | Final training loss | Official success (%) | 14-s stacking success (%) |
|---|---|---:|---:|---:|
| `cup_abl_WN` | Off | 0.040 | 85.0 ± 2.2 | 25.8 ± 3.8 |
| `cup_abl_WN` | On | 0.046 | 58.6 ± 4.3 | 20.8 ± 1.9 |
| `cup_abl_WW` | Off | 0.039 | 91.2 ± 1.8 | 50.6 ± 3.4 |
| `cup_abl_WW` | On | 0.045 | 90.6 ± 3.4 | 46.2 ± 7.3 |

Augmentation reduces official success by 26.4 percentage points for narrow lighting and 0.6 points for wide lighting. At this training scale, demonstrations collected under varied lighting outperform random transforms of narrow-lighting images. Limited brightness variation and geometric interference with precise localization are possible explanations, but were not independently tested. Training losses also reflect different input distributions.

#### 4.2.6. Effects of Training and Inference Settings

We evaluate checkpoints from different training steps using 100 seed-42 episodes (Fig. 9). At inference, we also hold weights fixed and reduce `n_action_steps` from 100 to 50, shortening the replanning interval from 1.67 s to 0.83 s (Table XVIII).

![Training steps and success](./figures/en/fig09_training_steps.png)

*Fig. 9. Official and 14-s success at checkpoints from the same training run, evaluated with seed 42. Left: basic demonstration (`cup_final`); right: cup-center alignment (`cup_rel2`).*

*Table XVIII. Success rates (%) at two action execution lengths.*

| Model (training steps) | Official, 100 | Official, 50 | 14 s, 100 | 14 s, 50 |
|---|---:|---:|---:|---:|
| Basic (60k) | 98.0 ± 0.0 | 95.8 ± 2.3 | 37.8 ± 4.0 | 66.8 ± 2.2 |
| Basic (80k) | 94.4 ± 2.1 | 93.4 ± 3.0 | 65.6 ± 3.4 | 74.0 ± 2.8 |
| In-place release (80k) | 94.6 ± 2.1 | 97.6 ± 0.9 | 55.4 ± 2.3 | 52.6 ± 5.5 |
| Cup alignment (80k) | 99.8 ± 0.4 | 97.0 ± 0.7 | 58.8 ± 6.7 | 65.6 ± 5.2 |

**Training steps.** From 40k to 60k, official success rises from 59% to 98% for the basic model and from 55% to 96% for cup alignment. The basic model's 14-s success reaches 69% at 80k, then falls to 57% at 100k and 47% at 120k, while official success at 100k remains 99%. Cup alignment's 14-s success is 52%–59% from 50k to 80k.

**Action execution steps.** More frequent replanning raises the basic 60k model's 14-s success by 29.0 percentage points. For in-place release, official success rises by 3.0 points while 14-s success falls by 2.8 points. Slow placement was evaluated only at 100 action steps.

#### 4.2.7. Comparison of Task Success and Stacking Success

We classify the 500 fixed-horizon episodes by sampled outcome. Retention is the number still stacked at the end divided by the number ever observed stacked. Official success is measured in separate 20-s evaluations.

*Table XIX. Fixed-horizon outcomes for the four 80,000-step models (100 action steps).*

| Strategy | Metric gap (percentage points) | Stacked at end | Stacked, not maintained | Never observed stacked | Retention |
|---|---:|---:|---:|---:|---:|
| Basic | 28.8 | 328 | 67 | 105 | 83.0% |
| In-place release | 39.2 | 277 | 154 | 69 | 64.3% |
| Cup alignment | 41.0 | 294 | 162 | 44 | 64.5% |
| Slow placement | 15.6 | 411 | 63 | 26 | 86.7% |

![Successful and failed stacking rollouts](./figures/en/fig10_stacking_rollouts.png)

*Fig. 10. Two cup-alignment rollouts: the top row remains stacked after withdrawal; the bottom row aligns and then topples. Columns show pre-placement, first satisfaction of the criterion, and the last sample at 13.75 s. Blue borders mark samples satisfying the criterion.*

Of 162 cup-alignment episodes that stacked but failed to remain stacked, 125 lost the stack by the next sample, 0.25 s later. This motivated changes to lowering speed and release height. Slow placement reduces such episodes to 63 and increases retention from 64.5% to 86.7%.

The submitted entry-level policy is `act_cup_slow` at 80k steps with 100-step replanning. Relative to cup alignment, official success decreases from 99.8% to 97.8%, while 14-s success rises from 58.8% to 82.2%, better matching the goal of stable stacking. All five evaluation seeds informed this selection.

#### 4.2.8. (Advanced) Instruction-conditioned Rollout Results

We compare ACT and SmolVLA on blue-on-pink and pink-on-blue instructions. ACT receives images and state; SmolVLA also receives text. The official-style criterion applies Table XV's thresholds within 20 s to the instructed direction. Each seed supplies the same 100 initial conditions and instruction order to every model. The two metrics use separate rollouts, and SmolVLA samples actions stochastically.

*Table XX. Instruction-conditioned success by evaluation seed. Each percentage covers 100 episodes.*

| Model | Official-style success (42 / 7) | 14-s success (42 / 7) | Blue-on-pink successes (both seeds) | Pink-on-blue successes (both seeds) |
|---|---|---|---:|---:|
| ACT baseline (80k) | 3% / 6% | 1% / 2% | 9/109 | 0/91 |
| SmolVLA baseline (30k) | 25% / 25% | 16% / 18% | 30/109 | 20/91 |
| SmolVLA correction demonstrations (30k) | 84% / 89% | 60% / 61% | 103/109 | 70/91 |
| SmolVLA long-distance addition (another 10k) | 84% / 89% | 68% / not scheduled | 106/109 | 67/91 |

![Instruction-conditioned rollout cases](./figures/en/fig11_instruction_rollouts.png)

*Fig. 11. Front-camera images for seed 42 at the start, grasp, and 13.75 s. The first two rows show SmolVLA completing both directions; the third shows ACT stacking blue on pink despite a pink-on-blue instruction.*

All nine ACT successes are blue on pink. SmolVLA's baseline succeeds in both directions, but only in 25 episodes per seed. Correction demonstrations improve both directions; pink on blue remains harder (76.9% versus 94.5% for blue on pink).

For the correction model, independent test seeds 1, 2, and 3 yield official-style success of 89%, 89%, and 79%, and 14-s success of 69%, 63%, and 57%. Five-seed means are 86.0 ± 4.5% and 62.0 ± 4.5%, respectively; none of the 500 fixed-horizon episodes ended stacked in the wrong direction.

#### 4.2.9. (Advanced) Training and Inference Settings

We compare SmolVLA loss and rollout performance, checkpoints, action execution lengths, and image augmentation. Inference defaults to replanning every 50 steps; setting comparisons use seed 42.

![SmolVLA training and action execution steps](./figures/en/fig12_instruction_training_steps.png)

*Fig. 12. Left: baseline and correction-demonstration checkpoints at different training steps. Right: different replanning frequencies with fixed baseline 30k weights.*

Both models have a 30k training loss of 0.003, but official-style success differs by 59 percentage points. The baseline succeeds in 10, 30, and 25 episodes at 10k, 20k, and 30k; the correction model succeeds in 85 and 84 at 20k and 30k. With baseline 30k weights, reducing action execution from 50 to 25 and 10 steps changes success from 25% to 22% and 13%. A separately trained augmented baseline succeeds in 7 of 66 completed episodes (10.6%); this incomplete evaluation is for reference.

#### 4.2.10. (Advanced) Failure Analysis and Dataset Refinement

We examine two refinements: correction demonstrations that realign the gripper after a deliberate offset, followed by removal of failed demonstrations and addition of long-distance pink-on-blue examples. Fixed-horizon rollouts identify failure stages; official-style evaluation compares the long-distance outcome.

![Instruction-conditioned failure modes](./figures/en/fig13_instruction_failure_modes.png)

*Fig. 13. Seed 42, 100 episodes per model. Categories distinguish failed grasps, failed transfers or placements, wrong-direction stacks, stacks not maintained, and stacks maintained at the end.*

**Grasp correction.** In 20 baseline episodes, all five with horizontal offset ≤ 13 mm at first gripper closure lifted the cup; all 15 with offset ≥ 15 mm failed. With correction demonstrations, seed-42 failed grasps fall from 77/100 to 3/100 and stacks maintained at 14 s rise from 16 to 60. Dataset size also rises from 672 to 1,136, so the result combines both changes.

**Long-distance addition.** For the correction model, 11 seed-42 episodes lifted the cup but did not approach the target; all were pink on blue and seven began more than 25 cm apart. After the addition, long-distance pink-on-blue successes across seeds 42 and 7 change from 21/33 to 19/33; official-style totals remain 173/200. Seed-42 14-s success rises from 60% to 68%, with seven of the eight additional successes in blue on pink. The target condition still shows premature lowering and short transfers.

The final advanced policy is `smolvla_S4_dart` at 30k steps, replanning every 50 steps. Long-distance additions did not increase success in the targeted condition, and their fixed-horizon comparison has only seed 42. Five-seed correction-model results are in 4.2.8.

## 5. Discussion

### 5.1. Main Findings

Wider cup-position sampling substantially improves official success; with wide positions, wider lighting also improves stacking quality (4.2.4). Slow placement has higher 14-s success than cup alignment and is selected as the final entry-level policy (4.2.7).

SmolVLA completes both instruction directions, and correction demonstrations reduce failed grasps. The data quantity and correction content changed together, so their individual effects remain unmeasured (4.2.8, 4.2.10).

### 5.2. Coverage and Generalization

Cell counts expose gaps in initial-condition coverage. The equal-size `cup_v2` and `cup_v3` comparison supports wider position sampling for this task (4.1.2). Meeting each marginal threshold does not ensure that every position–lighting combination was demonstrated or that the policy can recover from execution errors.

### 5.3. Implementation Challenges

Isaac Sim and LeRobot require different package versions, so collection and training use separate environments connected by the LeRobot dataset format. Official evaluation ends at first success; fixed 14-s rollouts reveal post-release failures and inform placement refinements. For the advanced task, perturbation-correction demonstrations and instruction-direction verification address grasp offsets and demonstration quality.

### 5.4. Limitations and Future Work

Each policy was trained once, so evaluation-seed standard deviations do not capture training variability. All five seeds informed the entry-level final selection; new seeds and independent training runs are needed. Only the advanced final policy has both metrics for five seeds; other advanced models primarily use development seeds 42 and 7.

Entry-level strategy datasets differ in composition and retention criteria, and only one default augmentation setting was tested. Advanced correction demonstrations also increase data volume; the long-distance model continues training for only 10k steps. Future work can control dataset size and retention criteria, test longer training and other augmentations, and add correction demonstrations for short transfers.

The 14-s evaluation samples every 0.25 s and can miss brief states; its last position sample does not determine whether cups are still moving. Higher-frequency measurements, velocity and orientation checks, and longer stability tests would improve assessment. All results are simulated and require validation on a physical robot.

### 5.5. Lessons Learned

The cycle of verifying data, analyzing rollouts, refining demonstrations, and reevaluating showed that coverage plots and episode-level inspection complement each other. Controlled comparisons and stated limitations help identify plausible causes of improvement.

## 6. Work Distribution

| Student ID | Team Member | Responsibility | Contribution (%) |
|---|---|---|---:|
| N28141513 | Hsieh, Ping-Hung | Implementation and report writing | 30 |
| N26150320 | Tung, Wan-Chen | Implementation and testing | 30 |
| N26150590 | Liu, Chun-Yi | Presentation preparation and delivery | 20 |
| N26150435 | Chen, Chun-Shou | Presentation preparation and delivery | 20 |
| | Total | | 100% |

## 7. Resources

- GitHub repository: [Link](https://github.com/phhsieh4643/physical-ai26-course-project.git) (code and experiment records: [`docs-readme-zh` branch](https://github.com/phhsieh4643/physical-ai26-course-project/tree/docs-readme-zh))
- Reproducibility checklist: [REPRODUCIBILITY.md](../REPRODUCIBILITY.md)
- Dataset visualization: [LeRobot Dataset Visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset) (`cup_slow` episode 0: [Link](https://lerobot-visualize-dataset.hf.space/OAO4643/cup_slow/episode_0))
- Hugging Face datasets:
  - Baseline (`cup_v1`): [Link](https://huggingface.co/datasets/OAO4643/cup_v1)
  - Refined entry level (`cup_slow`): [Link](https://huggingface.co/datasets/OAO4643/cup_slow)
  - Refined advanced level (`cup_instruct_dart`): [Link](https://huggingface.co/datasets/OAO4643/cup_instruct_dart)
- Hugging Face checkpoints:
  - Entry-level final policy (`act_cup_slow`, 80k): [Link](https://huggingface.co/OAO4643/act_cup_slow)
  - Advanced-level final policy (`smolvla_cup_instruct_dart`, 30k): [Link](https://huggingface.co/OAO4643/smolvla_cup_instruct_dart)
