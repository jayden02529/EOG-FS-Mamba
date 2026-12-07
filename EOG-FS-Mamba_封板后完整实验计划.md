# EOG-FS-Mamba 封板后完整实验执行计划（投稿级）

> **适用代码基线**：`EOG-FS-Mamba`（当前 `HEAD = 9035c0b`，含严格逐帧因果 `GroupNorm`、因果 DSO 观测器、`causal_decoupled` 刚体头姿解耦、`shared_fast_frozen` 归一化及 50+ 因果单元测试）  
> **覆盖数据集**：
> - `Dataset_Stationary`（University of Malta，固定头姿，`S1–S10` 共 10 人，256→64 Hz，约 `804–841 s/人`，10 折 LOSO）
> - `Dataset_NonStationary`（University of Malta，自由头动，`S1–S8` 共 8 人，含 `Head_Pose.mat`，8 折 LOSO）  
> **目标**：完成论文投稿所需的四大实验支柱——**① 完整消融实验、② 外部基线对比实验、③ Within-Subject 个体化上限实验、④ 轻量校准（Lightweight Calibration）实验**，并保证零前瞻因果合规、统计检验严谨、产物目录与论文图表一一对应。

---

## 0. 封板锚点与统一实验规范（Phase 0 已完成）

### 0.1 最终锁定封板配置（Frozen Anchor）

`9035c0b`（`--scale_mode shared_fast_frozen`）双数据集 3 组单变量验收已完成（详见 `eog_sff_clean/SFF_DUAL_DATASET_SUMMARY.md`，52 折全量通过校验）：在 Stationary（`+0.091°`, H 显著退化 `p=0.0397`）、Non-Stationary Decoupled（显著退化 `+0.301°, p=0.0296`, 1/8）与 Non-Stationary EOG-only（`+0.088°`）上均劣于 `adaptive`。**Phase 0 闸门正式关闭，全局锁定 `SCALE_ANCHOR="adaptive"`**（建议立即执行 `git tag -a v1.0-freeze -m "Frozen anchor: fs_mamba_v2 + dso_asym_8ch + adaptive + euc_mix"`）。

| 配置项 | Stationary 封板锚点（`ST_ANCHOR`） | Non-Stationary 封板锚点（`NS_ANCHOR`） |
| :--- | :--- | :--- |
| **模型骨干** | `fs_mamba_v2`（`d_model=32, n_layers=2, d_state=16, dropout=0.25`） | 同左 + `--hp_fusion early` |
| **参数量** | `26,636`（8ch） | `28,076`（14ch） |
| **因果前端** | `--frontend dso_asym_8ch --dso_theta 3.5 --vcm_mode none` | 同左 + `--use_head_pose --head_pose_mode causal_decoupled` |
| **在线归一化** | `--scale_mode adaptive`（已锁定） | 同左 |
| **推理范式** | `--tta_mode stat --full_stream`（零前瞻连续流式，无块重置） | 同左（含精确 `-DC` 刚体补偿） |
| **损失与增强** | `--gaze_loss euc_mix --v_axis_weight 1.0 --late_transition_weight 0.30 --cs3_weight 0.5 --rot_deg 0.0 --gain_aug 0.0 --lambda_drift 0.1 --ema_decay 0.985` | 同左 |
| **训练超参** | `win_sec=8.0, stride_sec=2.0, epochs=25, batch_size=32, lr=1e-3, wd=1e-3, num_val=1` | 同左 |
| **封板锚点实测** | Steady 2D **`6.963° ± 1.058°`**（`R²=0.822`），H `4.952°`，V `4.852°` | Steady 2D **`7.004° ± 0.710°`**（`R²=0.716`），H `5.190°`，V `4.654°` |

### 0.2 全实验硬性纪律

1. **零数据泄漏与严格因果**：
   - 所有预处理、滤波、归一化、头姿解耦、推理均不得访问当前帧之后的样本；新增任何基线模型前必须通过前缀不变性单测（固定前 32 帧、扰动后 32 帧，前缀输出最大绝对误差 `< 1e-6`）。
   - Within-Subject 与轻量校准切分必须按时间顺序切分并设置 **Guard Band（8 s）**，严禁随机打乱滑窗。
2. **统一评估指标体系**：
   - **主指标**：`Steady 2D RMSE / MAE / R²`、`Steady H RMSE / CC / R²`、`Steady V RMSE / CC / R²`。
   - **瞬态与伪影指标**：`Non-blink 2D RMSE`、`All 2D RMSE`、`CS=3 (Blink) 2D & V RMSE`、`Jump 0–250 ms`、`Jump 250–500 ms`。
   - **长时程抗漂移指标**：按每人有效帧四等分 `Q1 / Q2 / Q3 / Q4` 及 `Q4 − Q1` 漂移差。
   - **部署效率指标**：参数量（Params）、单帧摊销推理耗时（`ms/frame`，区分 GPU 与 CPU）、块式部署时的出块等待延迟（`chunk_sec`）与单步/端到端 p50/p95 延迟。
3. **统一配对统计检验**：
   - 统计样本单元固定为**受试者**（Stationary `n=10`，Non-Stationary `n=8`），绝不把时间相关的帧当作独立样本。
   - 所有成对比较按 `实验组 − 对照组` 计算，统一汇报：`Mean ± Std (ddof=0)`、`Mean Δ`、`Median Δ`、`95% CI`、双侧 **Paired $t$-test** $p$ 值、双侧 **Wilcoxon signed-rank** $p$ 值、**Cohen's $d_z$** 与改善人数（如 `8/10`）。
4. **多种子复核范围**：
   - 单变量消融全量使用 `seed=42` 执行；
   - **论文主表核心组**（Stationary 封板、Non-Stationary 封板、Top-2 最强外部基线）额外补跑 `seed ∈ {42, 1024, 2026}`，汇报 3-seed 平均后的被试均值与跨种子标准差。
5. **目录命名规范**：
   所有封板后产物统一归档至 `results_final/`，避免与历史开发目录混淆：
   ```text
   results_final/
   ├── 00_anchors/          # 封板锚点（3 seeds: s42, s1024, s2026）
   ├── 01_ablations_st/     # Stationary 单变量消融（A/B/C/D/E 组）
   ├── 01_ablations_ns/     # Non-Stationary 专项消融
   ├── 02_baselines_st/     # Stationary 外部基线（10 折 LOSO）
   ├── 02_baselines_ns/     # Non-Stationary 外部基线（8 折 LOSO）
   ├── 02_cross_dataset/    # Stationary → Non-Stationary 跨协议零样本迁移
   ├── 03_within_subject/   # Within-Subject 个体化上限（ST & NS）
   ├── 04_calibration/      # 轻量校准（Tier 0/1a/1b/2/3 × 5 时长 × ST/NS）
   └── 99_paper_tables/     # 自动汇总的 CSV / Markdown / LaTeX 表与统计检验报告
   ```

---

## 1. 完整消融实验计划（Ablation Study）

采用 **严格单变量（One-Factor-at-a-Time, OFAT）** 设计：每组仅改变相对封板锚点的 1 个变量，其余所有超参、种子、折划分 100% 锁定。

### 1.1 环境变量模板（所有命令复用）

```bash
export ST="/path/to/Dataset_Stationary"
export NS="/path/to/Dataset_NonStationary"
export SCALE_ANCHOR="adaptive"   # 若 shared_fast_frozen 验收胜出则改为 shared_fast_frozen
export OUT="results_final"

export COMMON_ARGS="--model fs_mamba_v2 --frontend dso_asym_8ch --dso_theta 3.5 \
  --vcm_mode none --no-cnsso_head --tta_mode stat --scale_mode $SCALE_ANCHOR \
  --full_stream --gaze_loss euc_mix --v_axis_weight 1.0 \
  --late_transition_weight 0.30 --cs3_weight 0.5 --rot_deg 0.0 --gain_aug 0.0 \
  --lambda_drift 0.1 --ema_decay 0.985 --seed 42"
```

### 1.2 Stationary 完整消融矩阵（10 折 LOSO）

| 编号 | 消融分组 | 唯一变动参数 | 核心科学问题 | 成本 |
| :--- | :--- | :--- | :--- | :---: |
| **S0** | **封板锚点** | 无（全默认 `$COMMON_ARGS`），补 `seed=42/1024/2026` | 确立主表锚点与跨种子稳定性 | 3×10 折 |
| **A1** | **前端与观测器** | `--frontend hpf`（移除 `--dso_theta`） | 量化因果速度门控 DSO 相对线性 HPF 的净收益 | 10 折 |
| **A2** | | `--frontend dso_6ch` | 6ch 瞬态优先 vs 8ch 非对称稳态优先的物理权衡 | 10 折 |
| **A3** | | `--frontend dso_8ch` | 验证 H/V 轴非对称频段（`asym`）的必要性 | 10 折 |
| **A4** | | `--no_blink_suppress` | 验证零延迟 `6·tanh(x/6)` 软限幅对眨眼与稳态的贡献 | 10 折 |
| **A5** | | `--dso_theta 2.0` 与 `--dso_theta 5.0` | 速度门控阈值敏感性分析（验证非超参过拟合） | 2×10 折 |
| **B1** | **因果归一化与 TTA** | `--scale_mode fixed --tta_mode none` | Source-Only 固定缩放基线（`/150`） | 10 折 |
| **B2** | | `--scale_mode fixed_ema` | 剥离变步长冷启动（Variable-Step Huber）的净贡献 | 10 折 |
| **B3** | | `--eval_only --ckpt_dir S0 --eval_scale_mode fixed` | **同检查点重放**：严格隔离测试端统计适配的净收益 | 0 训练 |
| **B4** | | `--eval_only --ckpt_dir S0 --tta_mode full --no-full_stream --tta_chunk_sec 8 --overlap_sec 4` | **同检查点重放**：梯度在线 TTA 相对 `stat` 的精度/延迟权衡 | 0 训练 |
| **C1** | **骨干与漂移解耦** | `--model mamba_v0` | 验证显式快/慢双分支（Fast-Slow）架构的净收益 | 10 折 |
| **C2** | | `--model fs_mamba_v1` | 验证 v2 门控融合 + 显式漂移支路的净收益 | 10 折 |
| **C3** | | `--no_drift_subtraction` | 保留漂移头但关闭输出减法，验证显式漂移减法机理 | 10 折 |
| **C4** | | `--lambda_drift 0.0` | 关闭合成漂移监督与平滑损失，验证物理监督必要性 | 10 折 |
| **C5** | *负向设计权衡对照* | `--cnsso_head` / `--vcm_mode causal` / `--model fs_mamba_v3` | 证明精简 `fs_mamba_v2` 的结构帕累托最优性 | `cnsso`/`vcm` 可直接复用 |
| **D1** | **损失与物理增强** | `--gaze_loss smooth_l1` 与 `--gaze_loss rmse_mix` | 验证 `euc_mix` 联合欧氏误差对 2D 注视精度的收益 | 2×10 折 |
| **D2** | | 移除 `--late_transition_weight`（置默认 `None`） | 验证反应时后半窗监督对扫视瞬态与落稳的净收益 | 10 折 |
| **D3** | | `--cs3_weight 1.0` | 验证眨眼帧降权（`0.5`）的净收益 | 10 折 |
| **D4** | | `--no_mask_aug` | 验证三类物理感知掩码增强（跨度/子带/眨眼脉冲）的贡献 | 10 折 |
| **D5** | | `--rot_deg 8.0` 与 `--ema_decay 0.0` | 分别验证关闭跨轴旋转与 EMA 权重平滑的各自贡献 | 2×10 折 |
| **E1** | **流式推理与延迟** | `--eval_only --ckpt_dir S0 --no-full_stream --tta_chunk_sec 8 --overlap_sec 4` | 量化 `--full_stream` 消除块重置边界效应的净收益 | 0 训练 |
| **E2** | | `--eval_only --ckpt_dir S0 --no-full_stream` 分别测 `chunk=4s/ov=2s` 与 `chunk=1s/ov=1s` | 给出实时部署“出块等待延迟 vs 精度”完整权衡表 | 0 训练 |

#### 直接可执行的重放消融命令示例（零训练成本，优先运行）

```bash
# B3: 仅关闭测试端在线尺度适配
python3 train_loso.py --data_root "$ST" $COMMON_ARGS \
  --eval_only --ckpt_dir "$OUT/00_anchors/st_s42" \
  --eval_scale_mode fixed --save_dir "$OUT/01_ablations_st/B3_eval_fixed"

# B4: 同检查点梯度在线 TTA (full)
python3 train_loso.py --data_root "$ST" $COMMON_ARGS \
  --eval_only --ckpt_dir "$OUT/00_anchors/st_s42" \
  --tta_mode full --no-full_stream --tta_chunk_sec 8 --overlap_sec 4 \
  --save_dir "$OUT/01_ablations_st/B4_tta_full"

# E1 / E2: 块式推理延迟-精度曲线
for cfg in "8 4" "4 2" "1 1"; do
  set -- $cfg
  python3 train_loso.py --data_root "$ST" $COMMON_ARGS \
    --eval_only --ckpt_dir "$OUT/00_anchors/st_s42" \
    --no-full_stream --tta_chunk_sec "$1" --overlap_sec "$2" \
    --save_dir "$OUT/01_ablations_st/E_chunk${1}_ov${2}"
done
```

### 1.3 Non-Stationary 自由头动专项消融（8 折 LOSO）

`eog_nonstat_clean` 已完成 5 组干净单变量对照，只需补跑 **`N1`（`vel_only`）** 与 **3-seed 锚点** 即可成表：

| 编号 | 变体 | 说明 | 状态 |
| :--- | :--- | :--- | :--- |
| **N0** | `causal_decoupled` + `early`（封板锚点，3 seeds） | AC 姿态+角速度入 Mamba + 精确 `-DC` 刚体补偿（`7.004°`） | `s42` 已有，补 `s1024/s2026` |
| **N1** | `--head_pose_mode vel_only` | 仅输入头动角速度，验证位置 AC + 刚体 `-DC` 的净增益 | **新增** |
| **N2** | `EOG-only` / `raw` / `causal_hpf` / `dual_stream` | 完整 6 方对照（剥离慢头姿漂移污染与双流隔离效应） | 直接复用 `eog_nonstat_clean` |
| **N3** | `--eval_only` + `--tta_mode full --no-full_stream` | 验证自由头动下梯度 TTA 是否产生额外收益 | **新增（0 训练）** |

---

## 2. 对比实验计划（External Baselines & SOTA Comparison）

### 2.1 公平对比原则

1. **同一切分与同一评分**：所有外部模型直接接入 `train_loso.py` 的 LOSO 折划分（8 训 / 1 验 / 1 测或 6 训 / 1 验 / 1 测）与 `compute_metrics`。
2. **输入特征对齐**：
   - 所有深度时序基线均使用与 `FS-Mamba v2` 完全一致的因果前端（`dso_asym_8ch` + `$SCALE_ANCHOR`）与训练协议（`euc_mix`, `ltw=0.30`, `cs3=0.5`, `ema=0.985`, `epochs=25`），保证**比的是时序建模架构本身**，而非预处理红利。
   - 为避免审稿人质疑“基线只吃你的前端”，额外为最强深度基线（如 `Uni-GRU`）补跑一组标准 `hpf` 前端，同时明确标注经典信号处理基线的原生输入与标定权限。
3. **参数量对齐**：将轻量因果深度基线的隐藏维度调至 **`25k–50k` 参数区间**（与 `FS-Mamba v2` 的 `26.6k` 同量级），避免“参数量悬殊导致不公平”。

### 2.2 外部基线矩阵（需新增 `models/baselines.py` 与 `scripts/run_classical_baselines.py`）

| 类别 | 模型标识 | 核心结构设计（确保严格因果） | 目标参数量 | 因果性 / 校准权限 | 对比目的 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **传统/物理方法** | `lagged_ridge` | 多尺度因果滞后岭回归（当前帧 + 过去 `{2,4,8,16,32,64}` 帧拼接） | ~0.5k | 严格因果 / 零校准 | 线性映射下限，量化深度非线性时序建模净增益 |
| | `dual_kalman` | 复现 Barbara et al. (Univ. of Malta) 双 Kalman 漂移补偿模型 | 物理参数 | 严格因果 / 注明群体先验 vs 个体标定 | 直接对话同数据集经典文献 SOTA |
| **经典因果深度模型** | `causal_tcn` | 4 层左填充因果空洞卷积（`k=3, d=1,2,4,8`）+ 逐帧 `GroupNorm` | ~30k | 严格因果 / 零校准 | 纯快分支卷积基线，量化 Mamba 慢分支长程记忆收益 |
| | `uni_gru` | 2 层单向 GRU（`hidden=48`）+ 残差投影 | ~34k | 严格因果 / 零校准 | 最核心递归神经网络基线 |
| | `uni_lstm` | 2 层单向 LSTM（`hidden=44`）+ 残差投影 | ~40k | 严格因果 / 零校准 | 传统门控循环网络对照 |
| | `causal_eegnet` / `causal_resnet1d` | 生物医学时序经典架构（全部卷积改为左填充因果卷积 + 逐帧归一化） | ~30k | 严格因果 / 零校准 | 响应 TBME/JBHI 审稿人对生物信号域内基线的常规要求 |
| | `causal_transformer` | 2 层因果多头自注意力（`d=32, heads=4`，8s 滑动因果窗） | ~38k | 严格因果 / 零校准 | 对比 $O(L)$ 注意力与 $O(1)$ 状态空间在 800s 流中的精度与延迟 |
| **非因果上限参考** | `bi_gru_oracle` | 2 层双向 GRU（`hidden=36`，**明确标注 Non-Causal Oracle**） | ~45k | **非因果** / 零校准 | 量化严格因果约束付出的精度代价，展示接近非因果上限 |

### 2.3 双数据集与跨协议覆盖

1. **Table 1 — Stationary 主对比表（10 折 LOSO）**：上述全部 8 个基线 vs 封板 `EOG-FS-Mamba v2`（`FS-Mamba v2` 与 Top-2 基线补 3-seed）。
2. **Table 2 — Non-Stationary 主对比表（8 折 LOSO）**：选取 Stationary 最强 4 个基线（`lagged_ridge`, `causal_tcn`, `uni_gru`, `causal_transformer`），分别测试：
   - **EOG-only**（8ch）
   - **EOG + `causal_decoupled` 头姿**（14ch，验证物理刚体解耦的跨架构普适性与 `FS-Mamba v2` 的绝对优势）
3. **Table 3 — 跨协议零样本迁移（加分实验）**：
   - 使用 Stationary 全 10 人训练（9 训 / 1 验或全 10 折集成）的 EOG-only 封板模型，**零微调**直接测试 Non-Stationary 8 人（对比 `uni_gru` 与 `causal_tcn`），验证跨采集范式泛化能力。

---

## 3. Within-Subject 实验计划（被试内个体化上限）

### 3.1 实验目的

1. 给出在**无跨人域偏移**（同一受试者、同一次电极贴片）条件下 `EOG-FS-Mamba` 的真实精度天花板，与文献中大量 Within-Subject EOG 方法（通常报道 `2°–4°`）建立公平对话。
2. 精确量化跨人域间隙：
   $$\Delta_{\text{domain}}^{(i)} = \text{RMSE}_{\text{LOSO-SameSlice}}^{(i)} - \text{RMSE}_{\text{Within-Subject}}^{(i)}$$
   证明当前 LOSO 的 `~6.96°` 中有多大比例源自跨人解剖/增益差异，而非模型时序建模失效。

### 3.2 严格防泄漏切分协议（新增 `train_within_subject.py`）

单名受试者有效记录约 `804–841 s`，滑窗长 `8 s`、步长 `1–2 s`。**严禁随机打乱窗口！** 采用双协议交叉验证：

1. **主协议 — 严格前向时间切分（Chronological Forward Split）**：
   - **训练集**：前 `60%`（约 `0–480 s`）
   - **Guard Band 1**：丢弃 `[480 s, 488 s]`（`8 s`，防止任何训练滑窗与验证段重叠）
   - **验证集**：中 `10%`（约 `488–568 s`）
   - **Guard Band 2**：丢弃 `[568 s, 576 s]`（`8 s`）
   - **测试集**：后 `30%`（约 `576 s–end`，约 `230–265 s`）
   - **预处理防泄漏**：前端因果 DSO 与在线归一化按时间轴自然单向推进（测试帧状态仅依赖历史帧，绝不引入未来帧统计）。
2. **辅助协议 — 5 折分块时间交叉验证（5-Fold Blocked Chronological CV）**：
   - 将全长按时间均分为 5 个连续块（每块约 `160 s`），相邻块边界保留 `8 s` Guard Band；
   - 每折取 3 块训练、1 块验证、1 块测试，轮转 5 折求均值，消除单一切分恰好落在漂移低谷或高峰的偶然性。

### 3.3 训练配置与对比对象

- **覆盖数据**：`Dataset_Stationary`（10 人逐人训练）+ `Dataset_NonStationary`（8 人逐人训练，`causal_decoupled`）。
- **单人小样本适配超参**：保持模型结构与损失完全不变，调整 `stride_sec=1.0`、`batch_size=16`、`epochs=40`（验证集 EMA 早停）。
- **同切分对比对象**：
  1. `EOG-FS-Mamba v2`（封板配置，Within-Subject）
  2. `Lagged Ridge`（Within-Subject）
  3. `Causal TCN`（Within-Subject）
  4. `Uni-GRU`（Within-Subject）
  5. `LOSO-SameSlice`（直接从 `00_anchors` 预测 `.npz` 中截取完全相同的 `[576 s, end]` 测试段计分，作为零校准下限参照）

---

## 4. 轻量校准实验计划（Lightweight Subject Calibration）

### 4.1 实验目的

回答临床与穿戴式落地最核心的问题：**新用户戴上设备后，只需做 15–60 秒极短引导注视校准（无需重训全网），能用多少参数、多少毫秒，把零样本 `~6.96°` 压到什么水平？且一次性校准能否在 10 分钟后依然抗漂移？**

### 4.2 严格公平的“公共后段评估区”协议（新增 `eval_calibration.py`）

- **初始模型**：直接加载封板 LOSO 检查点 `results_final/00_anchors/{st|ns}_s42/fs_mamba_v2_fold-S_i.pt`（源训练阶段严格未见过测试受试者 $S_i$）。
- **校准预算梯度**：取测试流开头的 $T_{\text{cal}}$ 秒作为有标签校准段：
  $$T_{\text{cal}} \in \{0\text{ s (Zero-Shot)},\ 15\text{ s},\ 30\text{ s},\ 60\text{ s},\ 120\text{ s}\}$$
  （同时在报告中换算平均包含的刺激目标跳变点数，例如 30 s 约含 7–8 个注视点）。
- **公共测试区锁定**：所有 $T_{\text{cal}}$ 档位统一在 **`[128 s, end]`**（预留 `8 s` Guard Band）上评估，保证 0 s / 15 s / 30 s / 60 s / 120 s 比较的是**完全相同的测试帧集合**。

### 4.3 四档校准方法阶梯

| 档位 | 方法名称 | 可调参数量（占比） | 数学形式与求解方式 | 校准耗时 | 核心定位 |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Tier 0** | **Zero-Shot LOSO** | `0`（0%） | 直接 `--full_stream` 流式预测 | `0 ms` | 无校准即戴即用基线 |
| **Tier 1a** | **轴独立缩放+偏置校准** | `4`（0.015%） | $\hat{y}^{\text{cal}}_h = a_h \hat{y}_h + b_h,\ \hat{y}^{\text{cal}}_v = a_v \hat{y}_v + b_v$（带向 $a=1, b=0$ 收缩的闭式岭回归） | `< 1 ms` CPU | 仅修正个体 H/V 增益与零点偏移 |
| **Tier 1b** | **2×2 仿射岭回归校准（主推）** | **`6`**（0.023%） | $\hat{\mathbf{y}}^{\text{cal}}_t = \mathbf{A}\hat{\mathbf{y}}_t + \mathbf{b}$，求解 $\min_{\mathbf{A},\mathbf{b}} \sum_{t\in\mathcal{S}_{\text{cal}}} \|\mathbf{A}\hat{\mathbf{y}}_t + \mathbf{b} - \mathbf{y}_t\|_2^2 + \lambda(\|\mathbf{A}-\mathbf{I}\|_F^2 + \|\mathbf{b}\|_2^2)$ | `< 1 ms` CPU | **物理可解释闭式最优**：一次性吸收个体增益、电极微小旋转串扰、视距差异与零点偏置，零过拟合 |
| **Tier 2** | **TTA 子集微调（Norm + Head）** | `~2,600`（~9.8%） | 冻结骨干 SSM，仅微调 `model.get_tta_parameters()`，`euc_mix` + 源权重锚定正则，Adam 20 步（`lr=5e-4`） | `< 1 s` GPU | 特征分布与非线性映射轻量微调 |
| **Tier 3** | **全参数微调（Full FT）** | `26,636`（100%） | 全网低学习率微调（`lr=2e-4`，20 步）+ 源权重锚定正则 | `~1–2 s` GPU | 有监督微调上限参考（同时检验 15–30 s 极短校准下是否过拟合） |

> **关键实现细节**：
> 1. Tier 1a/1b 仅在校准段的**稳态非眨眼帧**（`CS ∈ {1, 2} & steady_mask`）上求解，避免反应时滞后帧拉偏斜率。
> 2. 正则系数 $\lambda$ 在留一法或固定先验（如按样本数归一化 $\lambda = \lambda_0 N_{\text{cal}}$，先验取 $\lambda_0 = 0.05$）上预先锁定，严禁在测试区调参。
> 3. Tier 2/3 若采用流式微调，校准段窗口严格截断在 `[0, T_cal]` 内，绝不触碰 Guard Band 与测试区。

### 4.4 必做专项分析（论文核心图）

1. **校准时长–精度收敛曲线（Fig. Calibration Curve）**：横轴 `T_cal ∈ {0, 15, 30, 60, 120 s}`，纵轴 `Steady 2D RMSE`，对比 Tier 1a / 1b / 2 / 3，并绘制 `Within-Subject` 水平参考线，直观呈现 **“30 s + 6 参数”回收了百分之多少的跨人域间隙**。
2. **难例与视距组拆解**：单独对比 Stationary 近视距高误差组（`S7–S10`）与远视距组（`S1–S6`）在 Tier 1b 前后的误差变化，验证“跨人误差主因是线性几何/增益缩放而非特征崩溃”。
3. **一次性校准的长时程抗漂移验证**：将 `[128 s, end]` 公共评估区再三等分（Early / Mid / Late，覆盖至 `~800 s`），检验仅用前 `30 s` 拟合的 6 参数矩阵在 10 分钟后是否保持误差平稳（无漂移反弹）。
4. **双数据集同步验证**：在 `Dataset_Stationary`（10 人）与 `Dataset_NonStationary`（8 人，自由头动）上全套执行，证明轻量校准在自由头动场景下同样有效。

---

## 5. 执行排期与工程交付清单

### 5.1 需新增的 4 个轻量脚本

| 脚本路径 | 核心职责 | 依赖 |
| :--- | :--- | :--- |
| `models/baselines.py` | 实现 6 个严格因果/对照深度基线（`CausalTCN`, `UniGRU`, `UniLSTM`, `CausalEEGNet`, `CausalTransformer`, `BiGRUOracle`），附带因果前缀不变性单测 | 接入 `train_loso.py --model` |
| `scripts/run_classical_baselines.py` | 实现 `Lagged Ridge` 与 `Dual Kalman` 在相同 LOSO 划分与 `compute_metrics` 下的评估并输出统一格式 CSV/manifest | 复用 `data/dataset.py` |
| `train_within_subject.py` | 实现 Within-Subject 严格前向切分（60/10/30 + 8s Guard Band）与 5-Fold Blocked CV，支持 `FS-Mamba v2` 及主要基线 | 复用 `data/dataset.py`、`train_loso.py` |
| `eval_calibration.py` | 读取封板 LOSO 检查点，执行 Tier 0 / 1a / 1b / 2 / 3 × 5 档校准时长 × 双数据集，输出公共测试区与三段长时程稳定性报告 | 复用 `train_loso.py`、`manifest.json` |
| `scripts/summarize_paper_tables.py` | 自动读取 `results_final/` 下所有 `manifest.json` 与 `*_predictions.npz`，校验 SHA-256，生成双侧配对检验报告与论文 Markdown/LaTeX 主表 | 独立汇总脚本 |

### 5.2 分阶段执行里程碑

- **Phase 0（封板闸门）**：完成 `shared_fast_frozen` 验收 → 锁定 `$SCALE_ANCHOR` → `git tag v1.0-freeze` → 跑完 `00_anchors` 的 3-seed（Stationary + Non-Stationary）。
- **Phase 1（消融全量收口）**：
  1. 先跑零训练成本的重放组（`B3`, `B4`, `E1`, `E2`, `N3`）；
  2. 再批量跑训练消融组（`A1–A5`, `B1–B2`, `C1–C4`, `D1–D5`, `N1`）；
  3. 跑完立即用 `summarize_paper_tables.py` 核验所有配对 $p$ 值与 CI。
- **Phase 2（外部基线对比）**：完成 `models/baselines.py`（先过因果单测）与 `run_classical_baselines.py` → 跑完 Stationary 10 折全矩阵 → 跑完 Non-Stationary Top-4 基线（EOG-only & `causal_decoupled`）→ 跑跨协议零样本迁移 → Top-2 基线补 3-seed。
- **Phase 3（Within-Subject 与轻量校准）**：跑完 `train_within_subject.py`（前向切分 + 5-fold blocked CV）与 `eval_calibration.py`（双数据集全梯度与长时程三段稳定性）。
- **Phase 4（投稿主表与图件定稿）**：运行 `summarize_paper_tables.py` 一键输出最终论文 5 张核心表（主对比表、自由头动表、模块消融表、Within-Subject 域间隙表、轻量校准与长时程稳定性表）及全部配对检验附表。
