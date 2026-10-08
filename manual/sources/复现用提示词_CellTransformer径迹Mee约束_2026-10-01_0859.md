---
文档性质: 复现用提示词（任务书）。把本文件整体交给执行模型，让它一步不漏地复现下述工作。不是分析报告，不是设计文档。
生成日期时间: 2026-10-01 08:59 CST
来源: Claude Code 会话 "径迹动量融合研究"（Claude Fable 5.1），项目 /Users/lihengne/local/ai/projects/20260929ElectronReco
版本: v1（取代被同名文件覆盖的 2026-10-01 06:40 版 复现提示词.md；注意现在目录里的 复现提示词.md 是另一个会话的"粒子流算法"任务书，不是本文件）
适用范围: 复现以下页面对应的全部工作：复现报告_PPT复现_CellTransformer基线_2026-09-30_1235.html、运动学对比_CellTransformer基线_七变量与二维图_2026-09-30_1447.html、参考对比图_真值默认CT径迹_小模型3万参数_2026-09-30_2252.html、径迹融合研究_T1到T8方案对比与门控_2026-09-30_2007.html、算法讲解_两级算法_MDN加Z质量约束拟合_2026-10-01_0013.html、算法讲解_两级算法_含无径迹对照_2026-10-01_0251.html、算法讲解_chi2形状约束版_2026-10-01_0841.html
不覆盖范围: 另一个会话的工作（质量约束实验报告.html、基础变量对比*.html、Zmumu对比.html、pipeline/train_mass.py、pipeline/*pf*.py、复现提示词.md）
---

# 复现用提示词：LHCb Z→ee 电子能量修正（Cell Transformer → + 径迹 → + Z 质量约束）

> 这是一个已经完成的工作，目标是**一步不漏地复现**，而不是重新设计。所有脚本都已存在于 `pipeline/` 目录，优先运行现成脚本；只有在脚本缺失或损坏时才按第 6 节的规格重写。

---

## 0. 对执行模型的总要求（先读完再动手）

1. **只做复现，不做发挥。** 不要改模型结构、超参数、特征定义、切分方式或随机种子。发现脚本有 bug 才允许改，改完要在报告里说明改了什么、为什么。
2. **每一步都有验收标准。** 跑完一步，把实际数字和第 4 节的预期数字对照。单电子分辨率、质量峰宽度这类指标允许 ±10% 的差异（随机种子、库版本会带来涨落）；样本数、特征维度、几何常数必须完全一致。偏差超出范围时停下来排查，不要带着错误往下跑。
3. **测试集是神圣的。** 训练只能见 `train.npz`，模型选择只能看 `val.npz`，所有报告数字只能来自 `test.npz`。任何脚本如果出现"在全量数据上随机按电子切分"再评估的做法，就是错的（上一轮失败的根源，见 5.1）。
4. **每一份结果页面都必须包含标准参考图**：pT、px、py、pz、p、E、m_ee 七个变量，每个变量一组图，固定叠加 MC 真值 / 默认重建 / Cell Transformer / 新方案 几条线，外加"与真值之差"面板和 σ68 汇总表。生成器是 `pipeline/reference_plots.py`（及 `algo_page*.py` 里的同名逻辑）。不要用一大堆诊断图代替它。
5. **长任务必须挂看门狗。** 用 `pipeline/launch_run.sh` 启动训练（它写 `.pid` 和 `.log`），用 `pipeline/watch_runs.sh` 监视（完成 / 早停 / 崩溃 / 报错 / 停滞都会立刻输出一行）。不要用"睡一会儿再看"的方式空等。
6. **如实报告。** 结果不如预期也要原样写出来（本工作里 χ² 形状约束就是负结果）。不要为了好看而挑数据、改窗口、换指标。
7. **不要覆盖已有文件。** 这个目录里同时有好几个会话在工作。你新建的每一个文件（页面、报告、提示词、导出数据）文件名都必须带"用途限定 + 主题 + 日期_时间"，例如 `复现验收记录_CellTransformer径迹Mee约束_2026-10-02_1430.md`，文件开头写一个元数据块（文档性质、生成日期时间、来源、版本、适用范围）。写文件前先 `ls` 目标路径，已存在且不是你创建的就换名字。不要改名、不要删除任何已有页面。
8. **路径一律用绝对路径。** 这台机器上工作目录可能在两次命令之间被切换。项目根目录是 `/Users/lihengne/local/ai/projects/20260929ElectronReco`（下文记作 `$P`）。运行 `pipeline/` 里的脚本时先 `cd $P/pipeline`，因为脚本之间互相 import。
9. **GPU 是共享的。** 启动训练前先 `ps aux | grep train_` 看有没有别的训练在跑。几个训练并行时每个都会按比例变慢（单独跑约 10–40 秒一个 epoch，五个并行时 150–200 秒），总时间不会缩短。
10. **scipy 和 torch 不能在同一个 Python 进程里 import**（两份 OpenMP 运行库冲突，报 `OMP: Error #15`）。用 torch 的脚本（训练、`zfit.py`）和用 scipy 的脚本（`evaluate.py`、`algo_page*.py`）已经分开，不要把它们合并到一个进程。

---

## 1. 环境与目录

| 项目 | 内容 |
|---|---|
| 机器 | macOS，Apple M3 Max，128 GB 统一内存，GPU 通过 PyTorch MPS 后端使用，没有 CUDA |
| Python | 3.11（miniconda base） |
| 关键库 | torch 2.14（MPS 可用）、uproot 5.7、awkward 2.9、numpy、scipy 1.15、scikit-learn 1.4、matplotlib |
| 中文字体 | matplotlib 需设置 `font.sans-serif = ["PingFang HK", "Heiti TC", "STHeiti", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]`，`axes.unicode_minus = False`；"⊗"这类符号字体里没有，用文字代替 |
| 工具 | `pdftoppm`（把 PPT 页渲染成 PNG 做并排对比）、`open`（在本机浏览器打开 HTML） |

目录结构（本工作涉及的部分；复现完成后应当如此）：

```
$P/
  energy regression.pdf      要复现的 29 页幻灯片（CCNU/LHCb，2026-09-28）
  zeeroot/                   207 个 ROOT 文件 zee_mc_subjob_XXXX.root（0026 缺失），树 zee/DecayTree
  pipeline/                  全部脚本（见第 3、6 节）
  data_v2/{train,val,test}.npz      基线特征（15 维 cell + 25 维全局）
  data_v3/{train,val,test}.npz      加径迹特征（22 维 cell + 56 维全局），电子顺序与 data_v2 完全一致
  runs_v2/<run>/{best.pt,history.json,test_pred.npz[,val_pred.npz]}  每个训练一个目录，另有 <run>.log 和 <run>.pid
  eval_v2/<...>/             评估图与 metrics.json
  复现报告_PPT复现_CellTransformer基线_2026-09-30_1235.html  运动学对比_CellTransformer基线_七变量与二维图_2026-09-30_1447.html  参考对比图_真值默认CT径迹_小模型3万参数_2026-09-30_2252.html  径迹融合研究_T1到T8方案对比与门控_2026-09-30_2007.html  算法讲解_两级算法_MDN加Z质量约束拟合_2026-10-01_0013.html  算法讲解_两级算法_含无径迹对照_2026-10-01_0251.html  算法讲解_chi2形状约束版_2026-10-01_0841.html
```

同一目录里还有**其他会话**的文件，复现时不要动、也不要把它们当成本工作的一部分：`质量约束实验报告.html`、`基础变量对比*.html`、`Zmumu对比.html`、`复现提示词.md`（粒子流算法的任务书）、`pipeline/train_mass.py`、`pipeline/mass_report.py`、`pipeline/*pf*.py`、`pipeline/zmumu_compare.py`、`pipeline/basic_compare.py`、`runs_v2/mass_*`、`runs_v2/pf_*`。

旧目录 `code/`、`data/`、`runs/`、`eval*/`、`复现报告.html` 是上一轮失败的尝试，**不要使用、不要引用它们的数字**。

---

## 2. 必须先理解的事实（物理与数据）

### 2.1 物理问题
- Z→ee 的电子动量在 LHCb 有两个测量：径迹（磁铁中的偏转，本身精度约 1.3%）和 ECAL 量能器。
- 电子在磁铁**之前**发生轫致辐射时，径迹测到的是辐射之后剩下的动量，偏低；磁铁**之后**辐射则径迹仍正确。约 31% 的电子磁铁前基本没辐射。
- 辐射光子沿磁铁前的方向直线飞到 ECAL，落点与电子落点的间距 = 9440 mm·GeV / p（本样本实测），中位数 28 mm，小于一个 cell，所以光子和电子落进同一个或相邻的 cell。
- ECAL 单个 cell 在横能量约 10 GeV 处饱和（ADC 计数顶到 3839），99% 的电子至少有一个饱和 cell，可见能量只有真实能量的一半左右。
- LHCb 默认重建 = 径迹动量 + BremAdder 找回的光子；本样本里只有 6% 的电子找回了光子，所以默认重建基本等于径迹动量，中位数低估 7–8%。
- 回归目标：y = log(pT_true / pT_reco)，修正后 pT = pT_reco · exp(ŷ)；方向取径迹，整个动量矢量和能量乘同一个因子。

### 2.2 数据事实（全部在本样本上核实过）
- 276,696 个事件，全部 MagDown（`Polarity = -1`），ntuple 预选 60 < Z0_M < 120 GeV。`Z0_M` 与用 `ep_PT, em_PT, ETA, PHI` 算出的 m_ee 完全相同。
- 真值：`*_TRUEPT`、`*_TRUEP_X/Y/Z/E`；训练要求 `*_TRUEID = ±11` 且 `*_MC_MOTHER_ID = 23`。
- `CaloCellID` 位结构：col = 第 0–5 位，row = 6–11 位，area = 12–13 位（0 外区 / 1 中区 / 2 内区），calo = 14–15 位（ECAL 为 2）。cell 中心 x = (col − 31.5) × size，y = (row − 31.5) × size；size 在簇深度处为 122.1 / 61.24 / 40.9 mm（外 / 中 / 内），z ≈ 12650 mm（内区 12658）。这些常数由 5 万个簇的 seed cell 对簇心位置最小二乘拟合得到，残差 10–20 mm。
- 每个电子的 digit 列表是各 cluster 拼接的（电子簇 Hypothesis = 10，轫致辐射光子簇 Hypothesis = 4），两簇共享的 cell 会重复出现（最多 9 个），必须按 CellID 去重。
- 径迹：`Track_P/PT/PX/PY/PZ`、`Track_FirstState_{X,Y,Z,TX,TY}`（磁铁前首态）、`EcalMatch_TrackX/Y`（径迹外推到 ECAL 的落点）、拟合 χ² 等。约 1% 的电子径迹动量不到真值的 7%。

---

## 3. 分阶段复现步骤

每步格式：**目的 → 命令 → 预期输出 → 验收 → 常见错误**。时间以单独占用 GPU 为准。

### 阶段 A：数据检查与基线特征提取

**A1 读幻灯片。** 用 PDF 阅读工具看完 `energy regression.pdf` 全部 29 页。要抓住：第 4/24 页模型结构（cell 分支 Transformer 2 层 3 头 FFN 48→32→48 + 全局 MLP + 回归头，约 32k 参数，Log-Cosh 损失）、第 5 页特征（11 维 cell + 18 维全局）、第 6 页选择（pT > 20 GeV，2 < η < 4.5，CaloEoverP > 0.1，hasCaloHypo；ΔR < 0.2，按能量排序，64 cell）、第 8 页五个核心面板（响应 before/after、target vs prediction、三条 pT、m_ee before/after、极性稳定性）、第 11 页 scale & smearing、第 12 页多种子、第 19 页 toy。

**A2 检查 ROOT 文件。** 用 uproot 打开一个文件，列出 `zee/DecayTree` 的分支；核对 2.2 节的每一条事实（位结构、饱和值 3839、digit 重复、Hypothesis 值、极性）。验收：全部一致。

**A3 提取基线特征。**
```bash
cd $P/pipeline && python3 extract.py --workers 12          # 输出 $P/data_v2/{train,val,test}.npz
```
预期输出（12 进程约 10 秒）：
```
train:  355587 electrons from 165 files | cells/e mean 28.5 | target mean 0.145 std 0.197 | sat cells/e 1.28
val:     43362 electrons from 20 files
test:    46901 electrons from 22 files
```
验收：三个样本数必须完全一致（切分用 `np.random.default_rng(42).permutation(207)`，前 80% 文件训练、10% 验证、10% 测试，**按文件切**，保证同一事件的 e⁺e⁻ 在同一份里）。cell 特征 15 维 `[e, et, x, y, z, col, row, eta, phi, dx, dy, adc, saturated, is_brem, fraction]`，全局 25 维（前 18 维对应 PPT 第 5 页，后 7 维是扩展：PrsE、SpdE、BremMatch、簇数、cell 数、饱和 cell 数、Track pT）。
常见错误：把 Inner/Outer 认反、cell 尺寸用错、不去重、按电子随机切分。

### 阶段 B：PPT 复现（基线）

**B1 训练基线与消融。** 全部在 `$P/pipeline` 下运行，顺序执行（或用 `$P/runs_v2/queue.sh`）：
```bash
python3 train.py --out ../runs_v2/cellT_seed42   --seed 42
python3 train.py --out ../runs_v2/cellT11_seed42 --seed 42 --cell_features 11 --glob_features 18
python3 train.py --out ../runs_v2/mlp_seed42     --seed 42 --model mlp
python3 train.py --out ../runs_v2/global_seed42  --seed 42 --model global
python3 train.py --out ../runs_v2/cellT_seed7    --seed 7
python3 train.py --out ../runs_v2/cellT_seed123  --seed 123
python3 train.py --out ../runs_v2/cellT_big_seed42 --seed 42 --d_model 64 --n_heads 4 --d_ffn 64 --n_layers 3
```
设置（已是脚本默认）：AdamW，lr 3e-4，余弦退火 + 3% 预热，batch 1024，50 epoch，权重衰减 1e-4，梯度裁剪 1.0，dropout 0.1，训练集去掉 |y| > 1.5 的样本，验证集早停 patience 10，整份数据常驻 MPS 按索引取 batch（比 DataLoader 快得多）。
预期：cellT_seed42 参数 29,889，约 9–20 秒/epoch，best epoch ≈ 47，val ≈ 0.0072，test ≈ 0.0068；cellT_big 参数 80,833，val ≈ 0.0067。
验收：`runs_v2/<run>/` 里有 `best.pt`、`history.json`、`test_pred.npz`（`pred` = log(pT_corr/pT_reco)，`target`、`meta`、`glob`）。

**B2 评估并生成报告。**
```bash
python3 evaluate.py --run cellT_seed42 --tag "Cell Transformer, seed 42" \
    --compare cellT11_seed42 mlp_seed42 global_seed42 cellT_big_seed42 \
    --seeds cellT_seed42 cellT_seed7 cellT_seed123
python3 toy_test.py --run cellT_seed42
python3 calibration_check.py
python3 make_report.py --run cellT_seed42         # → $P/复现报告_PPT复现_CellTransformer基线_2026-09-30_1235.html（已存在，复现时写到带日期时间的新文件名：--out 复现报告_复现验证_YYYY-MM-DD_HHMM.html）
mkdir -p $P/eval_v2/ppt && for p in 7 8 10 12 16 19 25 26; do pdftoppm -f $p -l $p -r 110 -png "$P/energy regression.pdf" $P/eval_v2/ppt/slide$p; done
```
预期（测试集 46,901 电子、18,600 对）：响应中位数 0.925 → 1.014，σ68 0.138 → 0.069；m_ee DSCB 峰位 83.96 → 90.61 ± 0.07 GeV，σ 5.45 → 5.02，σ68 10.5 → 5.75；三种子峰位 90.14 ± 0.41；消融 σ68：global 0.089 > mlp 0.079 > cellT11 0.074 > cellT 0.069 > big 0.063。
验收：报告页打开后每节都有图（文件里不能出现 `missing:`），第 3 节与 PPT 第 8 页并排对比。峰位用 DSCB（双边 Crystal Ball）拟合 1 GeV bin，**不要**用直方图最高 bin。
重要解释（写进报告）：修正后峰位比 PDG 低 1–1.5 GeV 不是模型偏差，三部分原因：真值 e⁺e⁻ 质量因 FSR 只有 91.07；与 5–7% 分辨率卷积后众数被低尾拖低 0.6–0.8 GeV；残差与运动学相关再贡献约 0.8 GeV。`calibration_check.py` 做这个分解。

### 阶段 C：运动学对比页与参考对比图

**C1**
```bash
python3 kinematics_page.py --run cellT_seed42 --out 运动学对比_复现验证_YYYY-MM-DD_HHMM.html      # 图在 eval_v2/cellT_seed42/kinematics/
```
内容：pT 三线叠加；修正后 pT − 真值 的分布；m_ee 三线；px、py、pz 各一组；E；相对残差；二维图（X 真值、Y 修正前 / 后）；Pearson、Spearman、线性拟合、协方差、跨变量相关矩阵。修正值 = 默认重建分量 × exp(ŷ)。
预期：pT 与真值之差 σ68 5.92 → 2.88 GeV；Pearson r 0.808 → 0.914；pT 拟合斜率 0.773 → 0.866（向均值回归，是已知缺陷）。

**C2** 参考对比图（阶段 D 完成后再跑，需要 `trk_T5_gate_reco`）：
```bash
python3 reference_plots.py --out 参考对比图_复现验证_YYYY-MM-DD_HHMM.html                                     # 3 万参数对：cellT_seed42 vs trk_T5_gate_reco
python3 reference_plots.py --ct cellT_big_seed42 --trk trk_T8_gate_big --tag big --out 参考对比图_大模型_复现验证_YYYY-MM-DD_HHMM.html
```
每个变量左图叠加四条线（真值填充灰、默认蓝、Cell Transformer 橙、+径迹 红），右图是三种重建减真值；颜色在所有页面里固定不变。

### 阶段 D：加入径迹信息

**D1 提取带径迹的特征。**
```bash
python3 extract_trk.py --workers 12          # → $P/data_v3，约 40 秒
```
验收（脚本自己会打印）：样本数与 data_v2 完全相同；用 numpy 核对 `data_v3` 的前 15 个 cell 列、前 25 个全局列、`meta` 前 12 列与 `data_v2` **逐元素相等**；无辐射比例（|pT_trk/pT_true − 1| < 3%）train/val/test ≈ 0.312 / 0.315 / 0.313。
新增特征：cell 7 维（相对电子落点、相对辐射落点的位置，单位为 cell 尺寸；E_cell/p_trk；ET_cell/pT_trk；cell 尺寸），全局 31 维（径迹动量矢量、电荷、各 χ²、击中数、首态斜率、两个落点、偏转位移、各种"量能器能量 / 径迹动量"比值等）。`meta` 多两列 `pt_trk, p_trk`，另有 `target_trk = log(pT_true/pT_trk)`。

**D2 训练八个方案。** 用 `launch_run.sh`（后台 + pid + log）并挂看门狗；GPU 空闲时顺序跑，每个 10–30 分钟：
```bash
L=$P/pipeline/launch_run.sh
$L trk_T1_feat     --anchor reco  --mode reg                        # 径迹作为特征
$L trk_T2b_anchor  --anchor track --mode reg  --val_clip 1 --patience 50   # 以径迹为锚（首版 trk_T2_anchor 因验证损失抖动在第 14 epoch 早停，是教训）
$L trk_T3_gate     --anchor track --mode gate                       # 门控双头（径迹锚）
$L trk_T4_mdn      --anchor track --mode mdn                        # 混合密度（径迹锚）
$L trk_T5_gate_reco --anchor reco --mode gate --val_clip 1 --patience 50   # 门控双头（默认重建锚）
$L trk_T6_feat_big --anchor reco --mode reg  --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64 --val_clip 1 --patience 50
$L trk_T7_mdn_reco --anchor reco --mode mdn  --val_clip 1 --patience 50
$L trk_T8_gate_big --anchor reco --mode gate --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64 --val_clip 1 --patience 50
$P/pipeline/watch_runs.sh /tmp/watch_state.txt trk_T1_feat trk_T2b_anchor ...   # 一行一个事件；配合 Monitor 类工具或后台运行
```
模式说明：`reg` 一个输出 + log-cosh；`gate` 三个输出（logit 无辐射、全体回归、仅辐射电子回归），标签 |pT_trk/pT_true − 1| < 0.03，推断时 P 超过验证集选出的阈值就直接取径迹动量；`mdn` 输出 4 个高斯分量（π, μ, σ），负对数似然训练，读出众数和中位数，P(无辐射) = 分布落在径迹窗口内的概率。`--anchor track` 时目标是 `target_trk`。所有径迹模型输入归一化后截断在 ±8σ。
预期（见第 4 节表）。`trk_T1..T4` 旧版没有存 `val_pred.npz`，需要时用 `python3 predict_run.py trk_T1_feat trk_T3_gate trk_T4_mdn` 补生成。
如果 `runs_v2/` 里这些目录已经存在（原会话的结果），复现时用新的 run 名（例如加后缀 `_rep1`），并在评估脚本里用对应参数指向新名字，不要覆盖。

**D3 评估与报告。**
```bash
python3 evaluate_trk.py                      # → eval_v2/track_study/，含混合读出（回归 + 混合密度门控，阈值在验证集选）
python3 make_trk_report.py                   # → 径迹融合研究_T1到T8方案对比与门控_2026-09-30_2007.html（已存在；复现时改 make_trk_report.py 的输出名或先备份）
```
验收：无辐射分类 AUC：T5 ≈ 0.894，T8 ≈ 0.905；真值门控上限 σ68 ≈ 0.041。报告要写明：31% 的电子径迹精确到 1.3% 而基线把它们修成 3.6%；门控的天花板由量能器饱和决定（误判电子真实辐射占比中位数约 4.5%）；默认重建在 94% 的电子上就等于径迹动量。

### 阶段 E：两级算法（逐电子概率分布 + Z 质量约束拟合）

**E1 训练第一级（混合密度，默认重建锚，大模型）。**
```bash
$L trk_T9_mdn_big --anchor reco --mode mdn --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64 --val_clip 1 --patience 50
$L trk_T10_mdn_cellonly_big --anchor reco --mode mdn --features base --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64 --val_clip 1 --patience 50   # 无径迹对照
```
预期：T9 全体电子 σ68 ≈ 0.0485（迄今最好的单电子模型）；T10 ≈ 0.061。两者都会写 `val_pred.npz`（第二级要用）。

**E2 第二级：解析的 Z 质量约束拟合。**
```bash
python3 zfit.py trk_T9_mdn_big            # → runs_v2/trk_T9_mdn_big_zfit/{val,test}_pred.npz, mixed_test.npz, history.json；CPU 约 4 分钟
python3 zfit.py trk_T10_mdn_cellonly_big
```
原理：p(y₁,y₂) ∝ p₁(y₁)·p₂(y₂)·P_Z(log m_reco + (y₁+y₂)/2)，P_Z 是训练样本真值 e⁺e⁻ 质量在 log m 上拟合的 4 高斯混合（sklearn GaussianMixture，预期分量：主峰 ≈ 90.8 GeV 宽 2.0%，低尾 ≈ 84.7 GeV，高侧 ≈ 95.4 GeV，宽分量 ≈ 75 GeV）。三者都是高斯混合，后验 4×4×4 个分量有闭式解；读出各电子边缘后验的中位数（验证集上在中位数 / 众数 / 均值中选）。脚本还会对"不同事件的电子随机配对"做同样的拟合，存成 `mixed_test.npz`。
预期（配对的 37,200 个测试电子）：σ68 0.049 → 0.042；±2% 内 39% → 43%；pT 残差 σ68 2.08 → 1.77 GeV；m_ee 被拉向 Z 线形（DSCB σ 1.04，比真值 1.21 还窄）；混合事件落在 81–101 GeV 的比例 23% → 32%（凭空造峰）。

**E3 讲解页。**
```bash
python3 algo_page.py --out 算法讲解_复现验证_YYYY-MM-DD_HHMM.html                                                   # 模板 algo_page_template.html
python3 algo_page.py --ctfit trk_T10_mdn_cellonly_big_zfit --tag final_ctfit --out 算法讲解_对比无径迹_复现验证_YYYY-MM-DD_HHMM.html   # 多一条"无径迹 + Mee 约束"
```
页面内容：五/六条线参考图、SVG 流程图（输入 → 预处理 → 特征 → 第一级网络 → 逐电子输出 A → 第二级 Z 约束 → 输出 B → 评估）、逐步讲解、阶梯图、配对电子可信度对改善的影响、PIT 校准图（实测高端偏少，预测分布高动量尾偏宽，要如实写）、混合事件造峰图、真实事件示例。**结论必须写明**：输出 B 只对确认是 Z→ee 的事件有效，m_ee 不再是独立检验。

### 阶段 F：χ² 质量形状约束（训练目标里的约束）

**F1 训练 λ 扫描。**（脚本默认大模型、batch 2048、patience 50；`launch_run.sh` 只支持 `train_trk.py`，这里直接 nohup 并手写 pid）
```bash
cd $P/pipeline; R=$P/runs_v2
for cfg in "chi2_trk_l00005 --lam 0.00005" "chi2_trk_l0005 --lam 0.0005" "chi2_trk_l002 --lam 0.002" "chi2_trk_l01 --lam 0.01" "chi2_cell_l002 --lam 0.002 --features base"; do
  set -- $cfg; name=$1; shift
  nohup python3 train_chi2.py --out $R/$name "$@" > $R/$name.log 2>&1 & echo $! > $R/$name.pid
done
$P/pipeline/watch_runs.sh /tmp/watch_chi2.txt chi2_trk_l00005 chi2_trk_l0005 chi2_trk_l002 chi2_trk_l01 chi2_cell_l002
```
原理：batch 由完整事件组成（e⁺e⁻ 相邻），m_corr = m_reco·exp((ŷ₁+ŷ₂)/2)，三角核做可微直方图（60–120 GeV，2 GeV 一个 bin），与训练集真值质量直方图的期望计数算 χ²/ndf = (1/30)Σ(n_b − N p_b)²/(N p_b + 1)，总损失 = log-cosh + λ·χ²。验证集的 χ² 必须**按训练 batch 的规模分块求平均**（否则随对数线性放大 20 倍，模型选择会被 χ² 项绑架，这是修过的 bug）。真值修正时 χ²/ndf ≈ 0.5，不修正 ≈ 400。
预期结果是**负的**：配对测试电子的响应 σ68：无约束 0.052 → λ 5e-5: 0.059 → 5e-4: 0.075 → 2e-3: 0.100 → 1e-2: 0.140；无径迹 λ 2e-3: 0.064 → 0.116；修正后 m_ee 分布宽度不变（σ68 5.1–5.7 GeV），与真值分布的 χ²/ndf 不降（8.7 → 11–12）。原因：修正后分布 = 真值分布 ⊗ 单电子分辨率，要形状一致就要分辨率为零，χ² 项只能靠雕刻（误差与真值质量负相关）下降。指纹：模型与"真值 ⊗ 打乱后的模型响应"参考分布的 χ²/ndf，无约束 1.7，有约束 3–10。

**F2 讲解页 v2（含公式与宽度表）。**
```bash
python3 algo_page_chi2.py --fit chi2_trk_l0005 --ctfit chi2_cell_l002 \
    --scan chi2_trk_l00005 chi2_trk_l0005 chi2_trk_l002 chi2_trk_l01 --tag chi2 --out 算法讲解_v2_复现验证_YYYY-MM-DD_HHMM.html
```
页面必须包含：第 0 节各算法最终公式表；六条线参考图；更新后的流程图（约束在训练损失里，推理不配对）；阶梯图与表；m_ee 宽度表（RMS 60–120、RMS 80–100、σ68、Breit–Wigner(Γ_Z = 2.4952 GeV 固定) ⊗ 高斯拟合的峰位与高斯 σ，拟合区间 75–107 GeV）；λ 扫描图表；分布宽度对照真值（含"真值卷积模型分辨率"参考线和上一版逐事件拟合）；混合事件与偏峰事件检验；原因分析；建议（Z 质量线形当检验或 2–3 参数刻度，不当训练目标）。
预期宽度表（高斯 σ，GeV）：真值 0.83，默认 5.79，Cell Transformer 4.48，无径迹 + 约束 4.54，+径迹 3.83，+径迹 + 约束 4.67；上一版逐事件拟合 σ → 0 且误差发散（比纯 BW 还窄）。

---

## 4. 预期数值总表（验收用，测试集）

| 项目 | 预期值 | 允许偏差 |
|---|---|---|
| data_v2 / data_v3 样本数 train / val / test | 355,587 / 43,362 / 46,901 | 必须一致 |
| cell/电子，饱和 cell/电子 | 28.5，1.28 | ±0.2 |
| 无辐射电子比例（径迹 ±3%） | 31.3% | ±0.5% |
| 偏转间距常数 | 9440 mm·GeV | ±2% |
| 基线 cellT_seed42：R 中位 / σ68 | 1.014 / 0.069 | ±10% |
| 基线 m_ee DSCB：before / after μ、after σ | 83.96 / 90.61 GeV、5.02 GeV | ±0.5 GeV |
| 三种子 after 峰位 | 90.14 ± 0.41 GeV | — |
| 大基线 cellT_big：σ68 / m_ee σ | 0.063 / 4.75 | ±10% |
| T1 径迹作为特征：σ68 / m_ee σ | 0.058 / 4.32 | ±10% |
| T5 门控（默认锚）：σ68 / ±2% / m_ee σ | 0.057 / 35% / 3.97 | ±10% |
| T6 径迹 + 大模型：σ68 / m_ee σ | 0.052 / 3.75 | ±10% |
| T8 门控 + 大模型：σ68 / ±2% / m_ee σ | 0.053 / 38% / 3.80 | ±10% |
| T7 混合密度众数：无辐射电子 σ68 | 1.9% | ±0.5 个百分点 |
| 无辐射分类 AUC：T5 / T8 | 0.894 / 0.905 | ±0.02 |
| T9（全体电子）σ68 | 0.0485 | ±10% |
| 两级（配对电子）：σ68 第一级 → 第二级 | 0.049 → 0.042 | ±10% |
| 两级 pT 残差 σ68（默认 / CT / +径迹 / +Mee） | 6.10 / 2.73 / 2.08 / 1.77 GeV | ±10% |
| 混合事件 81–101 GeV：真值 / 第一级 / 第二级 | 23.0% / 23.9% / 32.2% | ±1.5 个百分点 |
| χ² 约束 λ 扫描 σ68（5e-5 / 5e-4 / 2e-3 / 1e-2） | 0.059 / 0.075 / 0.100 / 0.140 | 趋势必须单调变差 |
| BW ⊗ 高斯的 σ：真值 / 默认 / CT / +径迹 / +径迹+Mee | 0.83 / 5.79 / 4.48 / 3.83 / 4.67 GeV | ±0.3 GeV |

---

## 5. 已知的坑与规避办法

1. **测试集泄漏（上一轮失败的根源）**：旧代码在全量 npz 上随机按电子切分训练，又按文件切分取"测试集"，80% 的测试电子参与过训练。规避：提取阶段就按文件切成三个 npz；训练脚本只读 train/val；评估只读 test。
2. **几何解码**：按 CellID 数值范围猜区域会把 Inner/Outer 认反。必须用位结构，并用 seed cell 对簇心做拟合验证。
3. **digit 重复**：不去重会双计共享 cell 的能量。
4. **峰位估计**：直方图最高 bin 精度只有半个 bin，用 DSCB 拟合；DSCB 的幂次要在对数空间算，否则溢出。
5. **径迹锚的灾难尾**：约 1% 电子的目标 log(pT_true/pT_trk) 超过 2.7，验证损失被它们主导、剧烈抖动，导致提前早停。规避：`--val_clip 1`（验证用与训练相同的截断）、`--patience 50`。
6. **验证集 χ² 的尺度**：χ² 随对数线性增长，整份验证集算一个值比训练 batch 大 20 倍。要分块求平均。
7. **scipy 与 torch 的 OpenMP 冲突**：同一进程里 import 两者会崩。训练 / zfit 用 torch，评估 / 页面用 scipy + numpy，用 numpy 重写需要的小函数（softmax、softplus、配对）。
8. **GPU 共享**：另一个会话可能在同一台机器训练。启动前 `ps aux | grep train_`；并行只会按比例变慢。
9. **工作目录漂移**：命令之间 cwd 可能被重置，所有路径写绝对路径；脚本要在 `pipeline/` 下运行。
10. **matplotlib 中文与特殊符号**：设置字体列表；"⊗"等符号用文字。
11. **MDN 读出**：众数估计峰芯最锐但尾部差（判错时对辐射电子修正不足）；中位数读出最均衡。页面里两种都要报。
12. **第二级拟合的过窄**：用点估计做逐事件约束会让 m_ee 比真值还窄（DSCB 1.04 vs 1.21）；这不是独立检验，且对非 Z 电子对会造峰。只能用于确认是 Z 的事件。
13. **形状约束的物理极限**：修正后分布 = 真值 ⊗ 分辨率，要求形状一致等于要求分辨率为零；无论 χ² 还是 Wasserstein（另一会话试过），放进训练损失都只会雕刻。正确用法是检验（和"真值 ⊗ 分辨率"比）或 2–3 参数的在位刻度。
14. **文件名冲突**：同一目录多个会话并行，用通用文件名（如 `复现提示词.md`）会被别人覆盖，本提示词的前一版就是这样丢的。所有新文件名带"用途限定 + 主题 + 日期_时间"。

---

## 6. 若必须从零重写：各脚本的规格

只在脚本缺失或损坏时使用。每个脚本的输入 / 输出格式必须与下表一致，否则后面的脚本接不上。

| 脚本 | 输入 | 输出 | 关键逻辑 |
|---|---|---|---|
| `extract.py` | `zeeroot/*.root` | `data_v2/{train,val,test}.npz`：`cell_feats (N,64,15)`、`cell_mask (N,64)`、`glob_feats (N,25)`、`target (N,)`、`meta (N,12)`=[file_idx, event_idx, charge, pt_reco, pt_true, eta, phi, z0_m, true_px, true_py, true_pz, true_e]（GeV） | 选择（真值匹配 + 第 6 页物理 cut + 有主簇）；按 CellID 去重（保留主簇那份，记 is_brem）；位结构解码；几何常数见 2.2；et = e·ρ/√(ρ²+z²)；η = asinh(z/ρ)；ΔR < 0.2 相对电子 η、φ；按能量降序取 64；E1/E4/E9 用主簇 seed 周围同区域 cell 求和；多进程按文件并行；文件切分 seed 42 |
| `model.py` | — | `CellTransformerRegressor(cell_dim, glob_dim, cell_mean, cell_std, glob_mean, glob_std, d_model=48, n_heads=3, n_layers=2, d_ffn=32, d_global=32, d_head=32, dropout=0.1, use_cells=True, n_out=1, clip=None)`、`MLPOnlyRegressor` | 固定统计量归一化（可选 ±clip 截断）→ cell：Linear → `nn.TransformerEncoder`（batch_first，norm_first，GELU，`src_key_padding_mask=~mask`，`enable_nested_tensor=False`）→ LayerNorm → 掩码平均池化；全局：Linear + LayerNorm + ReLU + Dropout；拼接 → Linear(d_head) → ReLU → Dropout → Linear(n_out)。MLP 消融用 cell 特征的掩码均值 / 标准差 / 数量代替注意力 |
| `train.py` | `data_v2` | `runs_v2/<run>/best.pt, history.json, test_pred.npz` | 见 B1；log-cosh 用稳定公式 |d| + softplus(−2|d|) − log 2；掩码统计量来自训练集；`test_pred.npz` 键：pred, target, meta, glob, ncell, nsat |
| `evaluate.py` | 若干 run | `eval_v2/<run>/*.png, metrics.json` | 配对：按 (file_idx, event_idx) 排序找相邻相同键；m_ee 用 pT-η-φ 公式；DSCB 对 60–120 GeV 1 GeV bin 拟合（参数 N, μ, σ, αL, nL, αR, nR，对数空间）；σ68 = 中心 68% 区间半宽；第 8 页六面板图、训练曲线、因子随 pT/η/区域、残差随饱和 cell 数、多种子、模型对比 |
| `extract_trk.py` | 同上 | `data_v3`，cell 22 维、全局 56 维、`target_trk`、`meta` 14 列（多 pt_trk, p_trk） | 与 extract.py 相同的选择与顺序；新增径迹参照系：x_e,y_e = `EcalMatch_TrackX/Y`；x_b,y_b = 首态位置 + 斜率 × (12650 − z0)；cell 相对两落点的位置除以 cell 尺寸，截断 ±10；E_cell/p_trk；全局比值截断 [0,10]，χ² 截断，BremChi2 用 log1p |
| `train_trk.py` | `data_v3` | 同 train.py，另存 `val_pred.npz`；gate/mdn 多存 `prob_nobrem`、`pred_regall`、`pred_bremexpert` 或 `pred_mode`、`pred_median`、`raw` | 见 D2；`pred` 始终换算成 log(pT_corr/pT_reco)；gate 阈值在验证集按 MAE(log R) 从 0.30–0.95 扫描；mdn 众数 = 混合密度在各分量均值处取最大者，中位数用网格 CDF 插值，P(无辐射) = 混合 CDF 在窗口 [log(1/1.03), log(1/0.97)]（按锚换算）内的质量 |
| `zfit.py` | mdn + reco 锚的 run（含 `raw`） | `<run>_zfit/{val,test}_pred.npz`（pred, paired, log_evidence, pit, pred_stage1, pred_median/mode/mean）、`mixed_test.npz`、`history.json`（含先验参数与读出方式） | 见 E2 的公式；先验 4 高斯用 sklearn 拟合训练集 log m_true；读出在验证集按 MAE 选；混合事件用固定种子 3 打乱 j |
| `train_chi2.py` | `data_v3` | 同 train.py + `val_pred.npz`；history 含 train/val 的 e 项与 χ² 项 | 见 F1；事件打乱、电子按事件排序；软直方图三角核半宽 = bin 宽；验证 χ² 分块 |
| `reference_plots.py` | 两个 run | `参考对比图*.html`，图在 `eval_v2/reference/<tag>/` | `figure(name, unit, v, rng, res_rng, path)`：v 是有序字典 true/reco/ct/trk[/fit/ctfit]，左叠加右残差；颜色 reco #1f77b4、ct #ff7f0e、trk #d62728、fit #2ca02c、ctfit #9467bd |
| `algo_page.py` / `algo_page_chi2.py` + 模板 | 各 run | `算法讲解*.html`，图在 `eval_v2/algo/<tag>/` | 模板用 `@@NAME@@` 占位符替换（不要用 f-string，HTML 里花括号太多）；流程图是程序生成的 inline SVG（band / box / arrow 三个辅助函数，1200 宽的 viewBox）；替换完要断言没有剩余占位符 |
| `launch_run.sh` / `watch_runs.sh` | — | `<run>.pid/.log`；事件行 DONE / EARLY_STOP / CRASH / ERROR / STALL / ALL_TERMINAL | 看门狗每 20 秒检查：log 里 `^done:`；`early stop`；进程不存在且无结果；`Traceback|Error|nan|Killed|out of memory`；log 超过 600 秒未更新；每个事件只报一次（状态文件去重） |

---

## 7. 交付清单与报告格式

复现完成后应交付（文件名全部带"用途限定 + 主题 + 日期_时间"，文件头带元数据块，与本文件开头格式相同）：
1. 七个 HTML 页面（第 1 节列表的复现验证版），每个都能在本机浏览器打开且不缺图。
2. 一份对照第 4 节表格的验收记录：每一项的"预期 / 实际 / 是否通过"。
3. 一份变更记录：改过的任何脚本、原因、影响范围。
4. 一段不超过 300 字的结论，必须包含：加径迹是否有效（预期：有效，σ68 改善约 20%）；两级 Z 约束拟合的适用范围（仅 Z 事件，m_ee 不再是独立检验）；χ² 形状约束的结论（负结果及物理原因）。

报告里数字一律给到与第 4 节相同的位数，并注明是在哪个样本、哪些电子（全体 46,901 还是配对的 37,200）上算的。
