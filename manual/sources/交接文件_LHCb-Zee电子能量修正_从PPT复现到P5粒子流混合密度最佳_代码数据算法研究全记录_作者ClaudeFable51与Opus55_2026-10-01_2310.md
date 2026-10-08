# 交接文件：LHCb Z→ee 电子能量修正（Cell Transformer + 径迹 + 粒子流 + 混合密度输出）

- **生成时间**：2026-10-01 23:10（北京时间）
- **作者**：Claude Fable 5.1（主体工作），Claude Opus 5.5（整理本文件）
- **会话**：`55ee1b20-2ba3-4d76-a3c8-3f02f63b63f6`，完整对话记录在 `/Users/lihengne/.claude/projects/-Users-lihengne-local-ai-projects-20260929ElectronReco/55ee1b20-2ba3-4d76-a3c8-3f02f63b63f6.jsonl`
- **项目根目录**：`/Users/lihengne/local/ai/projects/20260929ElectronReco`（下文所有相对路径都相对于它）
- **本文件已加锁**（chmod 444 + `chflags uchg`）。修改前先 `chflags nouchg <文件>; chmod 644 <文件>`。

---

## 0. 一页摘要

**任务**：先复现幻灯片 `energy regression.pdf`（CCNU / LHCb，“Enhancing Electron Energy resolution at LHCb with Cell Transformer Regression”，29 页），再在本地 Z→ee MC 上继续研究电子能量修正。

**现状**（2026-10-01 23:10）：

| 项目 | 结果 |
|---|---|
| 幻灯片复现 | 完成，结果可信。默认重建 m_ee 峰 84.0 GeV，Cell Transformer 修正后 90.61 GeV；响应 σ68 从 0.138 降到 0.069（3 万参数）/ 0.063（8 万参数） |
| 目前最好的单电子算法 | **P5**（`runs_v2/pf_mdn_reco`）：响应 σ68 **0.0458**，±2% 内 40.3%，m_ee DSCB σ 3.46 GeV |
| 第二 | **P4**（`runs_v2/pf_mdn_trk`）：0.0467 |
| 此前最好 | T9（`runs_v2/trk_T9_mdn_big`）：0.0485；另一会话的 T10（加径迹击中 token）：0.0481 |
| 天花板参考 | Z→μμ 缪子（只用径迹）：0.0144；“径迹 + 真值光子能量”理想上限：0.0151 |
| 根本瓶颈 | ECAL cell 在 ADC = 3839 饱和，电子能量的中位 46%、磁铁前光子能量的 73% 落在饱和 cell 里 |

**最重要的三条研究结论**：
1. **输出概率分布比输出一个数好**（T6 → T9，同输入同网络，0.0521 → 0.0485）。原因不是更准，而是不偏：单值回归对没辐射的电子多加、对辐射大的少加（回归到平均）。
2. **把更多输入（全部 96 个 cell、邻近簇、80 个全局量、逐 cell 光子真值监督）和分布输出结合**，得到 P4 / P5，进一步到 0.046。
3. **径迹本身看不到磁铁前的辐射**（无磁场区，方向不变），径迹分段信息只对磁铁内辐射（约 2% 的电子）有用。

**下一步最值得做的**：见第 12 节。

---

## 1. 用户的工作要求（必须遵守）

这些是用户在会话里明确提出的规则，也已存进记忆目录 `/Users/lihengne/.claude/projects/-Users-lihengne-local-ai-projects-20260929ElectronReco/memory/`。

1. **文件命名唯一、带日期时间、加锁**。严禁 `报告.html`、`两级算法.html` 这类简单名字，其他模型会话共用这个目录，会被覆盖。格式：`<主题>_<说明>_作者<模型>_<YYYY-MM-DD_HHMM>.html`。生成后 `chmod 444` + `chflags uchg`，并用 `pipeline/publish.sh <文件> <主题>` 在 `deliverables/` 里留一份带 `YYYYMMDD-HHMM_` 前缀的加锁副本。同一分钟重复生成时文件名加秒数（`..._HHMMSSs.html`）。重新生成永远是新文件，不覆盖旧的（用户明确要求原地更新时例外，见 `t9_explain_page.py --update`）。
2. **每个结果页都必须放“标准对比图”**，不用用户提醒：p_T、p_x、p_y、p_z、p、E、m_ee 七个变量，每个一张图，左边是分布叠加（MC 真值灰底 + 各算法），右边是“重建 − 真值”的残差（越窄越好），附 σ68 汇总表。用户嫌曲线太多时要减少到 5 到 6 条。最近的约定是同时画 Z→μμ 缪子的**重建**曲线（黑虚线，按电子条目数归一），**不画缪子真值**。
3. **每个页面开头先放“代号定义表”**，再使用 T6、P3 这类代号。用户为此发过火（“否则谁他妈知道你说的是什么”）。在对话里也要先说清楚算法是什么，不能只报代号。
4. **长任务要布防看门狗并主动处理**，不能被动等待。用 `pipeline/watch_runs.sh` + Monitor 工具（每次最长 30 分钟，到期重布）。
5. **语音输入的同音错字**：“竞技 / 经济 / JetCharge” = **径迹**；“认知辐射 / 韧致辐射” = **轫致辐射**；“量子器” = **量能器**；“静息动量” = **径迹动量**；“妞妞” = μμ。
6. 全局规则（`~/.claude/CLAUDE.md`）：节约模式，可外包给 `claude-call` / `codex` / `mmx`；GLM 模型禁止读图。

---

## 2. 数据位置

| 路径 | 内容 | 大小 |
|---|---|---|
| `zeeroot/zee_mc_subjob_0000…0206.root` | 原始 Z→ee MC ntuple，207 个文件，树 `zee/DecayTree`。事件类型 42122001，全部 MagDown，已预选 60 < Z0_M < 120 GeV。共 276,696 个事件 | 27 GB |
| `zmumu_mc_cell_tracker_subjob_0000.root` | Z→μμ MC，树 `zmumu/DecayTree`，12,274 个候选（大多是组合本底），MagDown | 164 MB |
| `energy regression.pdf` | 要复现的幻灯片 | 3.7 MB |
| `data_v2/{train,val,test}.npz` | 基线数据（幻灯片复现用）：cell 64×15、全局 25、meta 12 | 1.7 GB |
| `data_v3/{train,val,test}.npz` | + 径迹信息：cell 64×22、全局 56、meta 14、`target_trk` | 3.5 GB（含下两行） |
| `data_v3/pf_{split}.npz` | 粒子流真值：每个 cell 的真实沉积 `w_e`、其中磁铁前光子的部分 `w_up`、标量 `scal`（8 个）、径迹拟合残差统计 `trkfit`（14 个） | |
| `data_v3/seg_{split}.npz`，`seg_info.json` | **另一会话（想法 2）** 生成：径迹击中 56×14、分段拟合量 26 个 | |
| `data_v4/{train,val,test}.npz` | 最全的数据：cell 96×23（不做 ΔR 截断）、邻近簇 8×12、全局 80、meta 14 | 4.4 GB |
| `data_v4/pf_{split}.npz` | 与 data_v4 对齐的粒子流真值（cell 96 个） | |
| `runs_v2/<运行名>/` | 每个训练运行：`best.pt`、`history.json`、`test_pred.npz`、`val_pred.npz`；日志 `runs_v2/<运行名>.log`，进程号 `runs_v2/<运行名>.pid` | 954 MB |
| `eval_v2/<研究名>/` | 各结果页的图片和 `metrics.json` | 61 MB |
| `deliverables/` | 所有交付页面的加锁副本 | |

**数据切分**（按文件切分，防止同一事件泄漏）：165 / 20 / 22 个文件 → 训练 355,587 / 验证 43,362 / 测试 46,901 个电子。训练时去掉 |y| > 1.5 的 253 个极端样本，实际 355,334。**data_v2、v3、v4 的电子集合和顺序完全相同**，所有 `test_pred.npz` 都能逐个电子对齐（脚本里都有 `assert np.allclose(meta[:, :12], ...)`）。

**meta 列**（data_v3 / v4）：`file_idx, event_idx, charge, pt_reco, pt_true, eta, phi, z0_m, true_px, true_py, true_pz, true_e, pt_trk, p_trk`。能量单位 GeV。

**目标量**：`target` = y = log(p_T,真 / p_T,默认重建)；`target_trk` = log(p_T,真 / p_T,径迹)。

**旧目录不要用**：`code/`、`data/`、`runs/`、`eval/`、`eval_final/`、`eval_final_v2/`、`复现报告.html`、`解读.html` 是用户之前 DeepSeek / ARK 尝试的产物，**已证明无效**：测试集泄漏、Inner / Outer ECAL 区域对调、cell 尺寸错误、cell 重复计数。

---

## 3. 探测器与数据的关键事实

- **CaloCellID 位布局**：列 bit 0–5，行 bit 6–11，区域 bit 12–13（0 = Outer，1 = Middle，2 = Inner），calo bit 14–15 = 2。cell 中心 = (索引 − 31.5) × 尺寸。拟合得到的尺寸：Outer 122.1 mm，Middle 61.24 mm，Inner 40.9 mm，z ≈ 12.65 m。
- **饱和**：ADC 恰好 3839 时饱和（约 10 GeV 横能量）。99% 的电子至少有一个饱和 cell。
- **cell 重复**：每个电子的 digit 列表按簇串接（电子簇 Hypothesis 10 + 辐射光子簇 Hypothesis 4），必须去重。
- **默认重建**：ep_PT / em_PT 是 BremAdder 修正后的动量，94% 的电子等于径迹动量；Z0_M 就是由它算出的 m_ee。
- **磁铁前辐射的几何**：光子落点 B = 第一个径迹态线性外推到 z = 12650 mm；电子落点 E = `EcalMatch_TrackX/Y`。|x_E − x_B| ≈ 9440 mm·GeV / p（中位 28 mm）。
- **辐射区域的判定**（MC 真值）：u = (tx_γ − tx_e) × p_trk × q，磁铁前 u ≈ 0，磁铁后 u ≈ 1.23 GeV（磁场横动量冲量）。
- **真值沉积**：`CaloMCTruth_EcalDigit_*` 和 `EcalLink_*` 分支给出每个 cell 里每个 MC 粒子的真实能量（权重包含子粒子），包括饱和 cell。
- **Z→μμ 选择**（`pipeline/pf2_mu_page.py: load_mu`）：两条径迹真值都是来自 Z 的 μ⁺μ⁻（789 个）→ 60 < M_重建 < 120 GeV（704）→ 两个缪子都在 2 < η < 4.5（573）→ 每事件一个候选。最终 **573 个事件、1146 个缪子**。缪子真值能量谱比电子硬（中位 456 vs 403 GeV），p_T 谱一致（中位都是 42 GeV），真值质量形状一致（KS p = 0.24）。

---

## 4. 代码结构（`pipeline/`）

所有脚本用绝对路径，可在任意目录运行。Python 3，PyTorch（Apple MPS），uproot，numpy，matplotlib，scipy。

### 4.1 数据提取

| 脚本 | 作用 | 输出 |
|---|---|---|
| `extract.py` | 正确的几何、cell 去重、ΔR < 0.2、最多 64 个 cell、15 个 cell 量 + 25 个全局量 | `data_v2/` |
| `extract_trk.py` | + 7 个 cell 量（相对落点 E、B 的偏移，能量 / 径迹动量等）+ 31 个径迹全局量 | `data_v3/` |
| `extract_pf.py` | 粒子流真值（`w_e`、`w_up`、`scal`、`trkfit`），环境变量 `PF_DATA_DIR` 选择 data_v3 或 data_v4 | `data_v*/pf_*.npz` |
| `extract_v4.py` | 96 个 cell（不做 ΔR 截断）、23 个 cell 量（含到光子道距离）、8 个邻近簇 × 12 个量、80 个全局量 | `data_v4/` |
| `extract_seg.py` | **另一会话**：径迹击中 token 和分段拟合 | `data_v3/seg_*.npz` |

### 4.2 模型与训练

| 脚本 | 训练的算法 | 关键参数 |
|---|---|---|
| `model.py` | `CellTransformerRegressor`（cell token Transformer + 全局量 MLP）、`FeatureNorm`、`MLPOnlyRegressor` | |
| `train.py` | 只用 Cell Transformer（幻灯片复现） | `--d_model --n_layers --n_heads --seed` |
| `train_trk.py` | T1–T9：CT + 径迹 | `--mode reg/gate/mdn --anchor reco/track --features base/trk --K 4 --val_clip` |
| `train_pf.py` | P1–P3：粒子流 | `--lam`（逐 cell 监督权重，0 = P2）`--unsat`（P1c 对照） |
| `train_pf2.py` | S1–S4：两级算法及消融 | `--n_layers_b --dr_cut --no_clus` |
| `train_pf_mdn.py` | **P4 / P5**：粒子流输入 + 混合密度输出 | `--anchor track`（P4，含固定“没辐射”分量）/ `--anchor reco`（P5） |
| `train_trk_hits.py` | **另一会话**：T10–T12（想法 2） | |
| `train_mass.py`、`train_chi2.py`、`zfit.py` | **另一会话**：质量约束、χ² 形状约束、Z 质量约束配对拟合（Z1） | |

训练设置（所有大模型共同）：AdamW，lr 3e-4，weight decay 1e-4，批大小 1024，50 轮，3% 预热 + 余弦退火，梯度裁剪 1.0，dropout 0.1，种子 42，按验证损失选最优轮。M3 Max 的 MPS 上每轮 80–300 秒，取决于同时在跑的任务数。

### 4.3 评估与页面生成

| 脚本 | 生成什么 |
|---|---|
| `evaluate.py` | `Run` 类、`fit_peak`（m_ee 的 DSCB 拟合，1 GeV 分箱）、`sigma68`、`mee` |
| `reference_plots.py` | 标准对比图 `figure()`（按字典顺序画各算法）、颜色 `C`、标签 `LAB`、`m4()` |
| `pf_page.py` | `metrics()`（全部标准指标）、`width_stats()`、`fit_bw_gauss()`（Breit–Wigner ⊗ 高斯，Γ_Z 固定 2.4952） |
| `pf2_page.py` | S1 两级算法讲解页，含变量说明字典 `CELL_DESC / CLUS_DESC / GLOB_DESC` |
| `pf2_mu_page.py` | S1 页 + 缪子；**`load_mu()`** 和 **`publish()`** 在这里 |
| `best_vs_mu_page.py` | 在所有运行里自动选最好的算法，与缪子对比 |
| `t9_explain_page.py` | T9 详解页；`fig_mu()`（标准对比图 + 缪子重建）、`mixture()`、`quantiles()`；`--update <文件>…` 原地更新加锁文件 |
| `p4_page.py` | **P4 / P5 结果页** |
| `pf_slides.py`、`six_algo_slides.py` | HTML → PDF 幻灯片（无头 Chrome `--print-to-pdf`） |
| `kinematics_page.py`、`make_report.py`、`make_trk_report.py` | 早期报告页 |
| `t10_page.py`、`six_algo_page.py`、`algo_page*.py` | **另一会话**的页面 |

### 4.4 运维脚本

| 脚本 | 用法 |
|---|---|
| `launch_run.sh / launch_pf.sh / launch_pf2.sh / launch_pf_mdn.sh` | `./launch_pf_mdn.sh <运行名> <训练参数…>`：nohup 后台启动，写 `runs_v2/<名>.log` 和 `.pid` |
| `watch_runs.sh` | `watch_runs.sh <状态文件> 运行1 运行2…`：每个事件只报一次 DONE / EARLY_STOP / CRASH / ERROR / STALL（10 分钟无日志），全部结束时报 ALL_TERMINAL |
| `publish.sh` | `publish.sh <文件> <主题>`：复制到 `deliverables/YYYYMMDD-HHMM_<主题>_<原名>` 并加锁 |

---

## 5. 算法代号与结果总表

**所有数字都在同一个测试集上（46,901 个电子、18,600 对）重新计算过。** 响应 R = p_T,修正 / p_T,真；σ68 = R 的 16%–84% 分位半宽。“无辐射”= 径迹动量在真值 ±3% 内（31% 的电子）。

| 代号 | 是什么 | 运行名 | 参数 | 响应 σ68 | ±2% 内 | 无辐射 σ68 | m_ee DSCB σ [GeV] |
|---|---|---|---|---|---|---|---|
| 默认重建 | LHCb 标准，径迹 + BremAdder | — | — | 0.1375 | 25% | 0.0133 | 5.45 |
| 只用 CT | 只看量能器的 Cell Transformer（幻灯片复现） | `cellT_big_seed42` | 80,833 | 0.0633 | 29% | 0.0305 | 4.75 |
| T1 | CT + 径迹，单值回归，小网络 | `trk_T1_feat` | 31,217 | 0.0576 | 30% | 0.0296 | 4.32 |
| T4 | CT + 径迹，混合密度，小网络，径迹锚 | `trk_T4_mdn` | 31,580 | 0.0602 | 34% | 0.0312 | 3.87 |
| T6 | CT + 径迹，**单值回归**，大网络 | `trk_T6_feat_big` | 82,273 | 0.0521 | 33% | 0.0257 | 3.75 |
| T7 | CT + 径迹，混合密度，小网络 | `trk_T7_mdn_reco` | 31,580 | 0.0575 | 34% | 0.0293 | 3.96 |
| T8 | CT + 径迹，**门控**，大网络 | `trk_T8_gate_big` | 82,339 | 0.0534 | 38% | 0.0341 | 3.80 |
| T9 | CT + 径迹，**混合密度**，大网络 | `trk_T9_mdn_big` | 82,636 | 0.0485 | 39.5% | 0.0246 | 3.44 |
| T10 | T9 + 径迹击中 token + 分段拟合（**另一会话，想法 2**） | `trk_T10_hits_seg` | 86,604 | 0.0481 | 38.9% | — | 3.32 |
| P1 | 粒子流，小网络 | `pf_small` | 34,356 | 0.0566 | 36% | 0.0319 | 3.94 |
| P2 | P1 去掉逐 cell 真值监督 | `pf_small_nodense` | 34,356 | 0.0580 | 34% | 0.0306 | 4.14 |
| P3 | 粒子流，大网络 | `pf_big` | 85,924 | 0.0501 | 38% | 0.0309 | 3.48 |
| S1 | 两级：P3 式第一级 + 两层第二级 Transformer | `pf2_full` | 158,629 | 0.0528 | 36.5% | 0.0265 | 3.65 |
| S2 | S1 去掉第二级（30 轮） | `pf2_noB` | 89,476 | 0.0595 | 33% | 0.0300 | 4.11 |
| S3 | S1 但 cell 仍做 ΔR 截断（30 轮） | `pf2_drcut` | 158,629 | 0.0734 | 27% | 0.0359 | 5.09 |
| S4 | S1 但不用邻近簇（30 轮） | `pf2_noclus` | 158,629 | 0.0584 | 34% | 0.0310 | 3.84 |
| **P4** | 粒子流输入 + 混合密度，**径迹锚**，固定“没辐射”分量 | `pf_mdn_trk` | 96,078 | 0.0467 | 38.9% | 0.0236 | 3.48 |
| **P5（最好）** | 同 P4 网络，**默认重建锚** | `pf_mdn_reco` | 96,174 | **0.0458** | **40.3%** | 0.0244 | 3.46 |
| P1c | 对照：饱和 cell 用真值能量，**不是可用算法** | `pf_small_unsat` | 34,356 | 0.0261 | 58.5% | 0.0158 | 2.40 |
| Z1 | T9 + 两电子 Z 质量约束拟合（另一会话），**只对已知 Z→ee 有效，m_ee 被约束不能当检验** | `trk_T9_mdn_big_zfit` | — | 0.0428 | 42.6% | 0.0222 | 1.04 |
| 缪子 | Z→μμ，径迹动量 | — | — | 0.0144 | 77% | — | 2.37 |

统计误差：σ68 的统计误差约 0.0003。

**⚠ 代号冲突**：`runs_v2/trk_T10_mdn_cellonly_big`（另一会话早期的运行，σ68 0.0611）和想法 2 的 T10（`trk_T10_hits_seg`）用了同一个编号。本文件中 T10 指后者。

**其他会话做的、未在本会话深入的**：`mass_*`（质量约束训练）、`chi2_*`（χ² 形状约束）、`cellT_seed7/123`、`cellT11_seed42`、`mlp_seed42`、`global_seed42`（基线消融），见 `best_vs_mu_page.py` 生成的排名表。

---

## 6. 各算法细节

### 6.1 只用 Cell Transformer（幻灯片复现）
- 每个 ECAL cell（ΔR < 0.2，最多 64 个）是一个 token，15 个量；25 个全局量经 MLP 后与池化结果拼接。
- 小模型：d_model 48、3 头、2 层、FFN 32，约 3 万参数。大模型：64 维、4 头、3 层，约 8 万参数。
- 损失：log-cosh(log(p_T,真/p_T,默认) − ŷ)。读出 p = p_reco · e^ŷ。

### 6.2 T 系列（CT + 径迹）
- 输入：22 个 cell 量 + 56 个全局量（径迹动量、拟合质量、电子落点 E、光子落点 B、各种“能量 / 径迹动量”之比）。
- **T6 / T8 / T9 是严格对照**：输入、网络、训练完全相同，只有输出头和损失不同。
  - T6：1 个数，log-cosh。
  - T8：3 个数 = P(无辐射) + 全体回归 + 有辐射专家；P > 0.5 时直接用径迹动量 × e^0.0073（29% 的电子走这条路，其中 78% 真的没辐射）。
  - T9：12 个数 = 4 个高斯（权重 π、中心 μ、宽度 σ），负对数似然训练，读出取**中位数**（验证集上比众数的平均绝对误差小）。
- T7 = T9 的小网络版；T4 = T7 以径迹动量为锚。

### 6.3 P 系列（粒子流：径迹 + 光子）
- p = p_trk + p_ref (Σ_cell t_up + δ)。每个 cell 输出 t_up（磁铁前光子能量）和 t_tot（去饱和后的真实能量），用 `pf_*.npz` 的逐 cell 真值监督（权重 λ = 5）。另有门控头 P(无光子)。
- 损失：10 × logcosh(log F − y) + 门控交叉熵 + λ × 逐 cell 误差。

### 6.4 S 系列（两级）
- 第一级 = P3 式粒子流，第二级 = 2 层 Transformer，token = 第一级的 cell 向量（+ t_up、t_tot）+ 邻近簇 + 一个摘要 token（12 个第一级输出量），输出整体修正 r_B，p = p_A · exp(r_B)。第二级输出层初始化为 0。
- 最终损失作用在四动量分量 (p_x, p_y, p_z, E) 上。
- 结论：第二级几乎什么也没改（0.0527 → 0.0528），本征分辨率其实最好（去偏后 0.0461），但辐射大时系统性偏低（> 40% 时中位数 0.892）。

### 6.5 P4 / P5（本会话最后的工作，“想法 3”）
- 输入 = S1 的全部（96 个 cell、8 个邻近簇、80 个全局量），三类 token 加类型嵌入进**同一个** 3 层 Transformer；保留逐 cell 光子真值监督。
- 输出 4 个高斯的混合分布：
  - P4：目标 u = log(p_真 / p_trk)。**分量 0 固定代表“没辐射”**：中心 μ₀ 和宽度 σ₀ 是两个全局可学参数（学到 μ₀ = +0.0070、σ₀ = 0.0111，即径迹分辨率），每个电子只学它的权重 π₀ = P(没辐射)。
  - P5：目标 y = log(p_真 / p_reco)，没有固定分量。原计划是 P4 的对照，结果最好。
- 读出：验证集上在中位数 / 众数 / 均值里按平均绝对误差选（P4 选了均值，P5 选了中位数）。
- 结果：P5 0.0458、P4 0.0467，都好于 T9 0.0485。P4 在辐射 > 40% 时中位数 0.940（低估），P5 0.977，所以径迹锚略差。68% 区间实际覆盖 70%，不确定度可信。

### 6.6 不在主线但重要的检查
- **P1c 对照**：饱和 cell 用真值能量，σ68 0.057 → 0.026、m_ee DSCB σ 3.94 → 2.40。证明瓶颈是饱和。
- **理想上限**：p_trk + 真值磁铁前光子能量，σ68 0.0151。
- **径迹分段（想法 1 / 想法 2 的前期论证）**：径迹拟合残差特征分辨“有没有辐射”的 AUC 0.713，只用 (p, η) 是 0.710；只对磁铁内辐射（约 2%）有用（AUC 0.79 vs 0.62）。各存储态的 q/p 沿径迹只变 2×10⁻⁴（来自同一次拟合，没有独立信息）。
- **方向**：径迹方向误差折算到 p_x、p_y 只有 10–20 MeV，是动量误差的约 1/200，不需要修正方向。

---

## 7. 研究结论

1. **瓶颈是饱和 cell**。电子能量的中位 46%、磁铁前光子能量的 73% 在饱和 cell 里。所有算法在辐射 > 40% 的电子上 σ68 都在 0.10–0.115。
2. **输出分布赢在“不偏”**。按真实辐射比例分 6 档（< 0.5%、0.5–3%、3–10%、10–20%、20–40%、> 40%），把每档中位数偏差除掉后再算 σ68，可以把本征分辨率和偏差分开：

   | 算法 | 总体 σ68 | 去偏后 | 偏差贡献 |
   |---|---|---|---|
   | P4 | 0.0467 | 0.0431 | +0.0036 |
   | P5 | 0.0458 | 0.0443 | +0.0015 |
   | T9 | 0.0485 | 0.0474 | +0.0011 |
   | T6 | 0.0521 | 0.0477 | +0.0044 |
   | P3 | 0.0501 | 0.0485 | +0.0016 |
   | S1 | 0.0528 | 0.0461 | +0.0068 |
   | T8 | 0.0534 | 0.0526 | +0.0008 |

   T9 与 T6 本征分辨率几乎一样，差别全在偏差。P4 本征分辨率最好，但大辐射时低估。
3. **混合密度需要容量**：小网络（T7 0.0575）和小网络单值回归（T1 0.0576）一样。
4. **混合密度给出可信的逐电子不确定度**：只保留预测最准的一半电子，σ68 降到约 0.026（T9 0.0262，P4 0.0265）。Z1 的配对拟合就是用这个分布做的。
5. **两级第二级没用**（S1 vs S2 的同轮验证损失差很小）；补回 ΔR 截掉的 cell 收益最大（S3 最差）。
6. **缪子是电子修正的天花板**：σ68 0.0144，与“无辐射电子的径迹”（0.0133）和理想上限（0.0151）同一水平。最好的电子算法仍差 3.2 倍。
7. **剩余偏差**：所有分布输出的算法对“没辐射”的电子仍偏高约 1.4%–1.5%（中位数被宽峰拉高）。

---

## 8. 评价指标定义

| 指标 | 定义 | 代码 |
|---|---|---|
| 响应 R | p_T,修正 / p_T,真 | `pf_page.metrics` |
| σ68 | 16% 到 84% 分位的半宽 | `reference_plots.s68` |
| ±2% 内 | |R − 1| < 0.02 的比例 | |
| 无辐射 / 有辐射 | 径迹动量在真值 ±3% 内 / 之外 | `spike` |
| m_ee 峰位、DSCB σ | 双边 Crystal Ball 拟合 m_ee（1 GeV 分箱），m_ee 用 (p_T, η, φ) 无质量近似 | `evaluate.fit_peak` |
| m_ee σ68（指标表里） | m_ee 分布本身的 σ68（宽度） | `metrics()['m_s68']` |
| m_ee 差 σ68（对比图里） | 用四动量算的 m_ee − m_ee,真 的 σ68（另一个量，数值较小） | `reference_plots.figure` |
| BW⊗高斯 σ | 相对论 Breit–Wigner（Γ_Z 固定 2.4952）卷积高斯，[80, 102] GeV，0.5 GeV 分箱平均模型；峰不在窗口内时标“拟合无意义” | `pf_page.fit_bw_gauss` |
| 去偏 σ68 | 按真实辐射比例分 6 档，每档除以中位数后的总体 σ68（用到真值，只作诊断） | `t9_explain_page.py`、`p4_page.py` |
| PIT / 覆盖率 | 真值在预测分布中的累积概率；68% 区间覆盖率 | 同上 |

**注意两种 m_ee σ68 不要混淆**：例如 P4 的指标表 m_ee σ68 = 4.80（分布宽度），对比图里 m_ee 差 σ68 = 3.64（与真值之差）。

---

## 9. 如何复现 / 运行

```bash
cd /Users/lihengne/local/ai/projects/20260929ElectronReco/pipeline
```

```bash
python3 extract.py && python3 extract_trk.py && python3 extract_v4.py
```

```bash
PF_DATA_DIR=/Users/lihengne/local/ai/projects/20260929ElectronReco/data_v4 python3 extract_pf.py
```

训练（后台，带进程号文件）：

```bash
./launch_pf_mdn.sh pf_mdn_reco --anchor reco
```

```bash
./launch_run.sh trk_T9_mdn_big --mode mdn --anchor reco --features trk --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64 --val_clip 1 --patience 50
```

看门狗（在 Claude 里用 Monitor 工具，timeout 1800000，到期重布）：

```bash
./watch_runs.sh /tmp/watch_state.txt pf_mdn_trk pf_mdn_reco
```

生成页面（自动带时间戳、加锁、发布到 deliverables）：

```bash
python3 p4_page.py
```

```bash
python3 t9_explain_page.py
```

```bash
python3 best_vs_mu_page.py
```

查看训练进度：

```bash
tail -n 1 ../runs_v2/pf_mdn_trk.log ../runs_v2/pf_mdn_reco.log
```

防止电脑睡眠（训练期间）：

```bash
caffeinate -i -w $(cat ../runs_v2/pf_mdn_trk.pid) &
```

---

## 10. 交付文件清单（每个主题的最新版）

所有文件都在项目根目录，`deliverables/` 里有带前缀的加锁副本。

| 主题 | 最新文件 |
|---|---|
| 幻灯片复现报告 | `复现报告_PPT复现_CellTransformer基线_2026-09-30_1235.html` |
| 运动学七变量与二维图 | `运动学对比_CellTransformer基线_七变量与二维图_2026-09-30_1447.html` |
| 径迹融合 T1–T8 | `径迹融合研究_T1到T8方案对比与门控_2026-09-30_2007.html` |
| 参考对比图（小 / 大模型） | `参考对比图_真值默认CT径迹_小模型3万参数_2026-09-30_2252.html`、`..._大模型8万参数_2026-09-30_2252.html` |
| 粒子流讲解 + 幻灯片 PDF | `粒子流算法讲解_径迹+光子_含只用CellTransformer对比_作者ClaudeFable51_2026-10-01_0923.html`、`粒子流算法幻灯片_..._0923.pdf` |
| 两级算法 S1 + 消融 | `两级粒子流算法讲解_PF加二级修正Transformer_作者ClaudeFable51_2026-10-01_1404.html` |
| 两级算法 + 缪子 | `两级粒子流算法讲解_PF加二级修正Transformer_含Zmumu缪子对比_作者ClaudeFable51_2026-10-01_1450.html` |
| 最佳算法与缪子对比 | `deliverables/20261001-1459_最佳算法与缪子对比_fable_..._145943s.html` |
| T9 详解（含代号定义表、缪子） | `最佳算法详解_CellTransformer加径迹混合密度输出_与其他新算法对比_作者ClaudeFable51_2026-10-01_1533.html`（15:35 原地更新过） |
| **P4 / P5 结果页（最新）** | `P4P5粒子流混合密度输出_结果页_与T9_P3_S1及缪子对比_作者ClaudeFable51_2026-10-01_2040.html` |
| 复现提示词（全流程任务书） | `复现提示词_LHCb-Zee电子能量修正_CellTransformer+径迹+粒子流_全流程分步任务书_作者ClaudeFable51_2026-10-01_0911.md` |
| 其他会话：六算法对比讲解 / 幻灯片 | `六算法对比讲解_..._2026-10-01_1629.html`、`六算法对比幻灯片_..._作者ClaudeOpus55_2026-10-01_1635.pdf` |
| 其他会话：想法 2（T10） | `想法2结果_径迹击中token与分段拟合加入T9_T10与消融_作者ClaudeFable51_2026-10-01_2236.html` |

被取代的旧版（同主题较早时间戳）仍保留并加锁，以最新时间戳为准。

---

## 11. 已知问题与坑

1. **scipy 和 torch 不能在同一进程里导入**（重复的 libomp 崩溃）。训练脚本里用 `torch.erf` 代替 scipy；页面脚本只用 scipy 不用 torch。
2. **matplotlib 中文字体**：用 `PingFang HK / Heiti TC / STHeiti`；“⊗”“远”等个别字形缺失，图里换成文字。
3. **工作目录会在工具调用间漂移**：一律用绝对路径。
4. **GPU 争用**：其他会话的训练会让每轮从 80 秒变成 300 秒。机器上还有一个 `hermes_cli gateway` 进程常占满一个 CPU 核（不是本项目的）。
5. **电脑睡眠会暂停训练**，看门狗会报 STALL，醒来后自动继续，不是程序故障。
6. **同一分钟重复生成会撞名**，加锁会让写入失败（`PermissionError`）。新脚本已自动加秒数。
7. **加锁文件的删除 / 修改**：先 `chflags nouchg`。
8. **代号冲突**：两个不同的 T10（见第 5 节）。
9. **余弦学习率按总轮数缩放**：30 轮和 50 轮的运行在“同一轮”不处于同一训练阶段，消融比较要注意（S2–S4 只训练了 30 轮）。
10. **DSCB 拟合**用对数空间实现以防溢出；BW⊗高斯用分箱平均模型 + 固定长度卷积核。
11. 用户的语音输入有同音错字（第 1 节第 5 条）。

---

## 12. 下一步建议（按优先级）

1. **把 T10 的径迹击中 token 加进 P5**：T10 对 T9 只提升 0.0004，但 P5 的输入里还没有击中级信息；两者合起来是最直接的下一个实验。
2. **修正“没辐射”电子的 +1.4% 偏差**：在混合分布读出之后按 π₀ 或预测宽度做一次校准（用验证集），预期改善无辐射子集和整体 σ68。
3. **多种子**：P4、P5、T9 都只有种子 42。差距 0.001–0.003，应补 2–3 个种子确认排名和统计误差。
4. **在 P5 上做 Z 质量约束拟合（Z1 的方法）**：只适用于已知 Z→ee 的分析，但单电子 σ68 预期能到 0.04 以下。
5. **饱和问题**：P1c 证明饱和是天花板。可尝试用饱和 cell 周围的未饱和 cell 形状估计真实能量（显式的去饱和网络，用 `w_e` 真值监督），这是唯一可能大幅超越现在水平的方向。
6. 为 P4 / P5 做幻灯片 PDF（`pf_slides.py` 的方式）。

---

## 13. 记忆文件

`/Users/lihengne/.claude/projects/-Users-lihengne-local-ai-projects-20260929ElectronReco/memory/`：

- `electron-reco-project.md`：数据与几何事实、旧尝试的问题
- `proactive-run-monitoring.md`：看门狗规则
- `always-include-reference-plots.md`：标准对比图规则
- `deliverable-naming-and-locking.md`、`deliverable-naming-no-collisions.md`、`unique-filenames-multi-session.md`：命名与加锁
- `define-codenames-first.md`：代号定义表规则 + 已约定的全部代号（T1–T9、P1–P5、P1c、S1–S4、Z1）
- `MEMORY.md`：索引
