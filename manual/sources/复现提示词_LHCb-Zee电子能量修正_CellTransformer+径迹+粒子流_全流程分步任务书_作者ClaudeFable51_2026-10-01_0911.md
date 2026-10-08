# 复现提示词：LHCb Z→ee 电子能量修正全流程（2026-10-01 版）

| 文档信息 | |
|---|---|
| 文档写成时间 | 2026-10-01 09:00（北京时间） |
| 参照的目录快照时间 | 2026-10-01 08:59（第 2 节的清单就是这一刻的状态） |
| 本文档描述的流水线作者与时间 | Claude Fable 5.1 的一个会话，2026-09-30 11:00 至 2026-10-01 08:45 |
| 文件名 | `复现提示词_LHCb-Zee电子能量修正_CellTransformer+径迹+粒子流_全流程分步任务书_作者ClaudeFable51_2026-10-01_0911.md`<br>文件名本身写明用途（复现提示词）、范围（LHCb Z→ee 电子能量修正，Cell Transformer + 径迹 + 粒子流）、性质（全流程分步任务书）、作者（Claude Fable 5.1）、写成日期与时间（2026-10-01 09:11）。原先的通用名 `复现提示词.md` 已废弃：通用名会被别的会话同名覆盖。 |
| 文档本身的归属 | 属于"复现任务"，由执行本任务的模型只读使用，**不要改写它** |

> 这是一份交给执行模型的任务书。**同一个项目目录里同时有好几个模型在工作，它们彼此看不见，已经发生过互相改写文件的情况。** 所以本文档的第 1 节（隔离协议）和第 3 节（禁止事项）比后面的技术步骤更重要：先把自己关进自己的目录，再开始干活。
>
> 按顺序执行，每一步都有"验收"：把要求的数字打印出来，与期望值比较；在容差之外就停下来排查，不要带着错误继续。所有路径都用绝对路径。

---

## 0. 先读这一段

**现实情况。** 项目目录 `/Users/lihengne/local/ai/projects/20260929ElectronReco/`（下称"原目录"）里，截至 2026-10-01 08:59，至少有三类东西混在一起：

1. 输入数据与原始资料（ROOT 文件、幻灯片 PDF），只读。
2. 本任务要复现的流水线及其产物（`pipeline/` 里的一部分脚本、`data_v2/`、`data_v3/`、`runs_v2/` 和 `eval_v2/` 里的一部分、若干 HTML/PDF）。
3. **其他模型会话**的脚本和产物（例如 `pipeline/train_mass.py`、`pipeline/train_chi2.py`、`pipeline/zfit.py`、`pipeline/algo_page*.py`、`runs_v2/mass_*`、`runs_v2/chi2_*`、`runs_v2/trk_T9*`、`runs_v2/trk_T10*`、`算法讲解*.html` 等）。其中有些在 2026-10-01 08:41 还在被修改，说明有别的会话**此刻正在活动**。

**你的任务。** 在你自己的独立目录里，复现第 5 到 7 节的三个阶段（幻灯片结果复现 → 加入径迹信息 → 粒子流算法），产出同样的一套网页和幻灯片，并逐步与期望数字核对。

**你的边界。** 原目录里除了你自己新建的 `repro_*` 目录，**任何文件都不要新建、修改、重命名或删除**。需要什么就复制到自己的目录里用。

**两种执行模式。** 第 1 节把脚本复制到你的目录后，检查是否齐全（第 4.3 节）。齐全就按第 5–7 节逐步运行（模式 A）；缺失的脚本按附录 A 的规格重写后再运行（模式 B）。

---

## 1. 隔离协议（必须第一步做，做完才能开始任何其他操作）

### 1.1 建立自己的根目录

把 `<模型名>` 换成你自己的名字（只用字母数字和下划线），日期用当天：

```bash
ROOT=/Users/lihengne/local/ai/projects/20260929ElectronReco/repro_LHCb电子能量修正_<模型名>_$(date +%Y%m%d_%H%M)
mkdir -p "$ROOT" && cd "$ROOT" && pwd
```

**命名规则（对你新建的每个目录和顶层文件都适用）：** 名字里必须同时包含用途、你的模型名、日期和时间，例如 `repro_LHCb电子能量修正_<模型名>_20261001_0930/`、`README_WHOAMI_复现任务_<模型名>_20261001_0930.md`。像 `report.html`、`notes.md`、`复现提示词.md` 这种通用名字会被别的会话同名覆盖，也会覆盖别人的；日期不带时间也不够，同一天可能有好几个会话。

之后**每一条命令都以 `ROOT=...;` 开头重新声明变量**（不同工具调用之间 shell 变量不一定保留），例如：

```bash
ROOT=/Users/lihengne/local/ai/projects/20260929ElectronReco/repro_LHCb电子能量修正_<模型名>_20261001_0930; cd "$ROOT/pipeline" && python3 extract.py --workers 12
```

### 1.2 写身份文件

在 `$ROOT/README_WHOAMI_复现任务_<模型名>_<日期>_<时分>.md` 写明：模型名、开始时间（精确到分钟）、目的（"按 复现提示词_LHCb-Zee电子能量修正_CellTransformer+径迹+粒子流_全流程分步任务书_作者ClaudeFable51_2026-10-01_0911.md 复现"）、本目录里哪些是你生成的。每完成一个阶段追加一行"<时间> 完成阶段 X"。这样别的模型看到这个目录就知道是谁的。

### 1.3 复制脚本并重定向路径（已实测可行）

所有脚本里只有一个绝对路径常量 `/Users/lihengne/local/ai/projects/20260929ElectronReco`。把它整体替换成 `$ROOT`，脚本就会把一切读写都转到你的目录：

```bash
ROOT=...; cd "$ROOT" \
 && cp -r /Users/lihengne/local/ai/projects/20260929ElectronReco/pipeline ./pipeline \
 && rm -rf ./pipeline/__pycache__ \
 && sed -i '' "s#/Users/lihengne/local/ai/projects/20260929ElectronReco#$ROOT#g" ./pipeline/*.py ./pipeline/*.sh \
 && ln -s /Users/lihengne/local/ai/projects/20260929ElectronReco/zeeroot ./zeeroot \
 && cp "/Users/lihengne/local/ai/projects/20260929ElectronReco/energy regression.pdf" "./energy regression.pdf" \
 && grep -L "$ROOT" ./pipeline/extract.py ./pipeline/train.py ./pipeline/pf_page.py; echo "替换完成（上面若有输出说明该文件没被替换，要检查）"
```

验收：`grep -c "$ROOT" pipeline/extract.py` ≥ 1；`ls -la zeeroot/ | head -3` 能看到 ROOT 文件；原目录里 **没有** 新增任何文件（`ls -la /Users/lihengne/local/ai/projects/20260929ElectronReco/ | wc -l` 与之前相同，多出的只有你的 `repro_*` 目录）。

这一步在 2026-10-01 08:59 实测过：用 12 个文件做提取、1 个 epoch 训练，产物全部落在新根目录，原目录的 `data_v2/test.npz` 修改时间仍为 2026-09-30 11:13。

### 1.4 现场核对（检查快照之后有没有人改过脚本）

```bash
ROOT=...; python3 - <<EOF
import os
snap = {"extract.py":12071,"model.py":4929,"train.py":7818,"evaluate.py":20351,"toy_test.py":3501,"calibration_check.py":4838,
        "make_report.py":18476,"kinematics_page.py":22321,"reference_plots.py":9107,"extract_trk.py":13323,"train_trk.py":13867,
        "evaluate_trk.py":21783,"make_trk_report.py":21564,"predict_run.py":2424,"extract_pf.py":8870,"train_pf.py":13218,
        "pf_page.py":47204,"pf_slides.py":9055,"launch_run.sh":401,"launch_pf.sh":398,"watch_runs.sh":1955}
orig = "/Users/lihengne/local/ai/projects/20260929ElectronReco/pipeline"
for f, size in snap.items():
    p = os.path.join(orig, f)
    now = os.path.getsize(p) if os.path.exists(p) else None
    print(f"{f:22s} 快照 {size:6d}  现在 {now}  {'一致' if now == size else '!!! 不一致：快照之后被改过或缺失'}")
EOF
```

已知的一次改动：`extract_pf.py` 在 2026-10-01 09:07 被另一个会话从 8798 字节改成 8870 字节，只是把输出目录 `D3` 改成可由环境变量 `PF_DATA_DIR` 覆盖（默认仍是 `data_v3`），逻辑未变，上表已按 8870 记录。其他不一致的脚本：仍然用它（你复制的就是当前版本），但在最后汇报里列出来，并说明"该脚本在 2026-10-01 08:59 之后被某个会话修改过，本次复现用的是修改后的版本"。缺失的脚本按附录 A 重写。

### 1.5 开工前检查 GPU 占用

```bash
ps aux | grep "[t]rain_" | awk '{print $2, $12, $13, $14}'
```

这些是别的会话的训练进程。**不要杀。** 本机是 Apple M3 Max，用 PyTorch 的 MPS 后端。单个 3 万参数模型独占 GPU 时每个 epoch 约 10–15 秒，50 个 epoch 约 10 分钟；多个进程并行按比例变慢（曾出现 8 个进程并行时每个 epoch 130 秒）。如果已有 ≥ 2 个别人的训练在跑，你自己一次只启动 1 个。

---

## 2. 文件归属与用途清单（快照时间 2026-10-01 08:59）

### 2.1 输入（只读，可以符号链接）

| 路径 | 修改时间 | 用途 |
|---|---|---|
| `zeeroot/` | 2026-09-29 16:30 | 207 个 `zee_mc_subjob_XXXX.root`（缺 0026），约 27 GB，Z→ee MC，树 `zee/DecayTree` |
| `energy regression.pdf` | 2026-09-28 21:54 | 要复现的幻灯片，29 页 |
| `rsync_zee.sh` | 2026-09-29 14:31 | 当初从 lxplus 同步数据的命令，不用管 |
| `PYTORCH_README.md` | 2026-09-29 20:06 | PyTorch/MPS 安装说明 |

### 2.2 本任务的流水线与参考产物（只读，用来比对；你的复现品放在 `$ROOT`）

脚本（`pipeline/`）：

| 文件 | 修改时间 | 大小 | 用途 |
|---|---|---|---|
| `extract.py` | 2026-09-30 11:12 | 12071 | 阶段一特征提取 → `data_v2/` |
| `model.py` | 2026-09-30 16:45 | 4929 | Cell Transformer 与消融模型（**其他会话也 import 它，绝不要改原件**） |
| `train.py` | 2026-09-30 11:13 | 7818 | 阶段一训练 |
| `evaluate.py` | 2026-09-30 11:18 | 20351 | 阶段一评估（DSCB 拟合、配对、各图） |
| `toy_test.py` | 2026-09-30 11:27 | 3501 | 幻灯片 18–19 页的 toy 实验 |
| `calibration_check.py` | 2026-09-30 12:35 | 4838 | m_ee 峰位缺口分解 |
| `make_report.py` | 2026-09-30 12:35 | 18476 | 生成 `复现报告_v2.html` |
| `kinematics_page.py` | 2026-09-30 14:47 | 22321 | 生成 `运动学对比.html` |
| `reference_plots.py` | 2026-10-01 00:00 | 9107 | 固定格式参考对比图 |
| `extract_trk.py` | 2026-09-30 16:42 | 13323 | 阶段二提取（加径迹量）→ `data_v3/` |
| `train_trk.py` | 2026-09-30 18:36 | 13867 | 阶段二训练（reg / gate / mdn） |
| `evaluate_trk.py` | 2026-09-30 20:07 | 21783 | 阶段二对比评估 |
| `make_trk_report.py` | 2026-09-30 20:07 | 21564 | 生成 `径迹融合研究.html` |
| `predict_run.py` | 2026-09-30 18:37 | 2424 | 补算验证集预测 |
| `extract_pf.py` | 2026-10-01 09:07（另一会话加了 `PF_DATA_DIR` 环境变量；原版 2026-10-01 00:02，8798 字节） | 8870 | 阶段三真值标签 → `data_v3/pf_*.npz` |
| `train_pf.py` | 2026-10-01 00:52 | 13218 | 阶段三粒子流网络训练 |
| `pf_page.py` | 2026-10-01 08:45 | 47204 | 生成 `粒子流算法*.html` |
| `pf_slides.py` | 2026-10-01 08:45 | 9055 | 网页 → 幻灯片 PDF |
| `launch_run.sh` / `launch_pf.sh` | 2026-09-30 18:24 / 2026-10-01 00:13 | 401 / 398 | 后台启动训练并记录 pid |
| `watch_runs.sh` | 2026-09-30 18:24 | 1955 | 看门狗 |

数据与结果：

| 路径 | 修改时间 | 用途 |
|---|---|---|
| `data_v2/{train,val,test}.npz` | 2026-09-30 11:13 | 阶段一特征（1459 / 178 / 192 MB） |
| `data_v3/{train,val,test}.npz` | 2026-09-30 16:43 | 阶段二特征（2148 / 262 / 283 MB） |
| `data_v3/pf_{train,val,test}.npz` | 2026-10-01 00:10 | 阶段三真值标签（213 / 26 / 28 MB） |
| `runs_v2/cellT_seed42, cellT_seed7, cellT_seed123, cellT11_seed42, mlp_seed42, global_seed42, cellT_big_seed42` | 2026-09-30 11:26–12:29 | 阶段一的 7 个训练 |
| `runs_v2/trk_T1_feat, trk_T2_anchor(首版,早停), trk_T2b_anchor, trk_T3_gate, trk_T4_mdn, trk_T5_gate_reco, trk_T6_feat_big, trk_T7_mdn_reco, trk_T8_gate_big` | 2026-09-30 17:58–20:06 | 阶段二的 9 个训练 |
| `runs_v2/pf_small, pf_small_nodense, pf_big, pf_small_unsat` | 2026-10-01 00:51–01:43 | 阶段三的 4 个训练 |
| `eval_v2/cellT_seed42, ppt, reference, track_study, pf_study, pf_study_ct` | 2026-09-30 11:20 – 2026-10-01 08:42 | 对应各阶段的图与 `metrics.json` |
| `复现报告_v2.html` | 2026-09-30 12:35 | 阶段一报告 |
| `运动学对比.html` | 2026-09-30 14:47 | 运动学对比页 |
| `参考对比图.html` / `参考对比图_大模型.html` | 2026-09-30 22:52 | 参考对比图（3 万 / 8 万参数对） |
| `径迹融合研究.html` | 2026-09-30 20:07 | 阶段二报告 |
| `粒子流算法.html` / `粒子流算法_含CellTransformer.html` | 2026-10-01 08:45 | 阶段三讲解页 |
| `粒子流算法_幻灯片.pdf`（及同名 `.html`） | 2026-10-01 08:45 | 幻灯片，26 页 |
| `复现提示词_LHCb-Zee电子能量修正_CellTransformer+径迹+粒子流_全流程分步任务书_作者ClaudeFable51_2026-10-01_0911.md` | 2026-10-01 09:11 | 本文档 |

### 2.3 其他会话的东西（禁止读写、禁止引用、禁止"顺手修复"）

| 路径 | 修改时间 | 说明 |
|---|---|---|
| `pipeline/train_mass.py`, `mass_report.py`, `runs_v2/mass_*`, `eval_v2/mass_constraint`, `质量约束实验报告.html` | 2026-09-30 16:33–19:01 | 别的会话做的"质量约束"实验 |
| `pipeline/zmumu_compare.py`, `Zmumu对比.html` | 2026-09-30 16:55 | 别的会话做的 Z→μμ 对比 |
| `pipeline/basic_compare.py`, `eval_v2/basic_compare`, `基础变量对比.html`, `基础变量对比_温和版.html` | 2026-09-30 22:51–22:52 | 别的会话的对比页 |
| `pipeline/zfit.py`, `runs_v2/trk_T7_mdn_reco_zfit`, `trk_T9_mdn_big*`, `trk_T10_mdn_cellonly_big*` | 2026-09-30 23:54 – 2026-10-01 02:51 | 别的会话的 Z 拟合实验 |
| `pipeline/train_chi2.py`, `runs_v2/chi2_*`, `eval_v2/algo`, `pipeline/algo_page.py`, `algo_page_chi2.py`, `算法讲解*.html` | 2026-10-01 00:06 – 08:41 | 别的会话的 χ² 实验与讲解页，**08:41 仍在修改** |
| `pipeline/extract_v4.py`, `pipeline/train_pf2.py`（及其后产生的 `data_v4/`、`runs_v2/pf2_*` 等） | 2026-10-01 09:07 起 | 别的会话在粒子流算法基础上的续作，09:07 正在用 12 个进程重跑 `extract_pf.py` |
| `复现用提示词_CellTransformer径迹Mee约束_2026-10-01_0859.md` | 2026-10-01 09:02 | 别的会话写的另一份复现提示词，与本文档无关，不要混用 |
| `code/`, `data/`, `runs/`, `eval/`, `eval_final/`, `eval_final_v2/`, `复现报告.html`, `解读.html` | 2026-09-29 – 2026-09-30 11:06 | 更早一次失败的复现（有数据泄漏和几何错误），只作历史参考 |

快照之后新出现的、不在上面三张表里的任何文件或目录，一律视为别人的，不碰。

---

## 3. 禁止事项（负向清单）

1. **不要在原目录新建、修改、重命名、删除任何文件**，包括"看起来没人用"的文件。你唯一可以写的地方是 `$ROOT`。
2. **不要修改原目录 `pipeline/` 里的任何脚本**，尤其是 `model.py`（别的会话在 import 它）。要改就改你复制的那份。
3. **不要把产物写进原目录的 `data_v2/`、`data_v3/`、`runs_v2/`、`eval_v2/`**。第 1.3 节的路径替换做对了就不会发生；每个阶段结束时用 `ls -la --time-style` 或 `stat` 确认原目录这些路径的修改时间没有变化。
4. **不要覆盖任何 HTML / PDF / MD**。你的产物在 `$ROOT` 下同名即可；若必须写到别处，文件名加 `_repro_<日期>` 后缀。
5. **不要杀、不要暂停、不要 renice 任何不是你启动的进程**（`ps aux | grep train_` 看到的别的训练）。
6. **不要运行第 2.3 节里别的会话的脚本**，不要读取它们的结果做对比，不要"顺手修复"它们的 bug。
7. **不要修改 `~/.claude/` 下的任何记忆或配置文件**，不要创建 git 仓库，不要 `git init`、`git add`、`git commit`。
8. **不要在原目录执行 `rm -rf`、`mv`、`chmod`、`sed -i`**。`sed -i` 只允许用在 `$ROOT/pipeline/` 的复制件上。
9. **不要用 `pip install` 改动全局环境**；现有环境已满足全部依赖。
10. **不要随机按电子切分数据**；不要用测试集做任何模型选择；不要在训练脚本里把 `test` 当 `val`。
11. **不要在没有打印验收数字的情况下进入下一步**；不要把"看起来差不多"写成"一致"；不要为了对上数字而调参。
12. **不要同时启动超过 2 个自己的训练**；别人已有 ≥ 2 个训练在跑时只启动 1 个。
13. **不要把结果网页里的参考对比图省掉**（第 7 条工作规范）。
14. **不要改写本文档**（`复现提示词_LHCb-Zee电子能量修正_CellTransformer+径迹+粒子流_全流程分步任务书_作者ClaudeFable51_2026-10-01_0911.md`）。发现文档有错，在最后汇报里指出，不要改文件。
15. **不要用通用文件名，也不要只带日期不带时间**。你创建的每个目录和顶层文件都要带用途、模型名、日期和时间（第 1.1 节的命名规则）；不要读、改任何叫 `复现提示词.md` 这类通用名字的文件，那可能是别的会话的。

---

## 4. 工作规范与环境检查

### 4.1 工作规范

1. 按文件切分数据，同一事件的两个电子在同一分片；训练只看 `train`，模型选择只看 `val`，汇报只用 `test`。
2. 长任务后台运行并挂看门狗：用 `$ROOT/pipeline/launch_run.sh` / `launch_pf.sh` 启动（写 `.pid` 和 `.log`），用 `$ROOT/pipeline/watch_runs.sh <状态文件> <运行名...>` 监视，它在完成 / 早停 / 崩溃 / 报错 / 日志停滞时各报一次。看到事件立刻处理，不要空等。
3. 每步打印验收数字。期望值来自 2026-09-30 到 2026-10-01 的一次完整运行。训练有随机性（MPS 不保证确定性）：响应 σ68 一类的指标允许 ±5% 相对误差，m_ee 峰位允许 ±0.5 GeV；数据提取类数字必须完全一致。
4. matplotlib 画中文先设字体：`plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "STHeiti", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]`，`plt.rcParams["axes.unicode_minus"] = False`；不用 "⊗" "远" 等可能缺字形的字符。
5. 每个结果网页都包含固定格式的参考对比图（第 5.4 节：7 个变量、固定情况、固定颜色），放在页面前部，解释在后。页面简洁。
6. 汇报忠实：数字对不上就说对不上；跑失败就贴日志。
7. 每条命令用绝对路径或 `ROOT=...; cd "$ROOT/pipeline" && ...`。

### 4.2 软件

```bash
python3 -c "import torch,uproot,awkward,numpy,scipy,matplotlib,sklearn,PIL,fitz; print(torch.__version__, torch.backends.mps.is_available(), uproot.__version__, numpy.__version__, scipy.__version__, matplotlib.__version__)"
ls "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"; which pdftoppm
```

验收：MPS 为 `True`；参考版本 torch 2.14.0、uproot 5.7.3、numpy 1.24.3、scipy 1.15.2、matplotlib 3.10.0、scikit-learn 1.4.2（不必完全一致）；Chrome 与 `pdftoppm` 存在。

### 4.3 脚本清单

```bash
ROOT=...; ls "$ROOT/pipeline/"
```

本任务用到的脚本：`extract.py model.py train.py evaluate.py toy_test.py calibration_check.py make_report.py kinematics_page.py reference_plots.py extract_trk.py train_trk.py evaluate_trk.py make_trk_report.py predict_run.py extract_pf.py train_pf.py pf_page.py pf_slides.py launch_run.sh launch_pf.sh watch_runs.sh`。复制过来的目录里还会有第 2.3 节列出的别人的脚本，不要运行它们。缺哪个就按附录 A 对应小节重写到 `$ROOT/pipeline/`。

### 4.4 必须直接采用的数据事实（不要重新猜）

- 树 `zee/DecayTree`，每个事件有 `ep_*`（正电子）和 `em_*`（电子）两套分支。共 276,696 个事件，**全部 MagDown**（`Polarity = −1`），ntuple 已预选 `60 < Z0_M < 120 GeV`。`Z0_M` 与用 `ep_PT/em_PT` 算的 m_ee 完全相同。
- `ep_PT` 是 LHCb 默认重建动量（径迹 + 默认轫致辐射恢复 BremAdder），`ep_Track_PT` 是纯径迹动量，94% 的电子两者相等。真值 `ep_TRUEPT`、`ep_TRUEP_X/Y/Z/E`。
- **CaloCellID 位结构**：`col = bits 0–5`，`row = bits 6–11`，`area = bits 12–13`（0 Outer，1 Middle，2 Inner），`calo = bits 14–15`（ECAL = 2）。cell 中心 `x = (col − 31.5)·size`，`y = (row − 31.5)·size`，size 实测 122.1 / 61.24 / 40.9 mm，z 取 12650 / 12650 / 12658 mm。
- 每个电子的 `CaloDigit_*` 是各簇 digit 的拼接（主簇 Hypothesis 10 + 轫致辐射光子簇 Hypothesis 4），共享 cell 出现两次，**必须按 CellID 去重**。
- ADC 在 **3839** 饱和（E_T ≈ 10 GeV）；99% 的电子至少有一个饱和 cell。
- 逐 cell 的 MC 真值链接：`CaloMCTruth_EcalDigit_Key / LinkOffset / LinkCount` 与 `CaloMCTruth_EcalLink_MCKey / PID / Weight / MC_E / MC_PX / MC_PY / MC_PZ`。Weight 是该 MC 粒子（含子代）在该 cell 的真实沉积能量（MeV），饱和 cell 也有真值。

验收：

```bash
ROOT=...; cd "$ROOT" && python3 - <<'EOF'
import uproot, numpy as np
t = uproot.open("zeeroot/zee_mc_subjob_0000.root")["zee/DecayTree"]
d = t.arrays(["ep_CaloCluster_Seed","ep_CaloCluster_X","ep_CaloDigit_ADC","Polarity"], library="np")
S = np.concatenate(list(d["ep_CaloCluster_Seed"])).astype(np.int64); X = np.concatenate(list(d["ep_CaloCluster_X"]))
area = (S >> 12) & 3; col = S & 63
for a, size in [(0,122.1),(1,61.24),(2,40.9)]:
    m = area == a; print("area", a, "x residual rms [mm]:", round(float(np.std(X[m] - (col[m]-31.5)*size)), 1))
print("ADC max", np.concatenate(list(d["ep_CaloDigit_ADC"])).max(), "polarity", np.unique(d["Polarity"]))
EOF
```

期望：三个区的 x 残差 rms 约 20 / 15 / 10 mm；ADC max = 3839；polarity 只有 −1。

---

## 5. 阶段一：复现幻灯片结果（约 1.5 小时）

### 5.1 特征提取

```bash
ROOT=...; cd "$ROOT/pipeline" && python3 extract.py --workers 12
```

物理筛选（`pT > 20 GeV`、`2 < η < 4.5`、`CaloEoverP > 0.1`、`hasCalo`、有 ECAL 主簇）+ 真值匹配（`TRUEID = ∓11`、`MC_MOTHER_ID = 23`）；digit 去重；几何解码；`ΔR(cell, e) < 0.2`；按能量降序最多 64 个 cell；按文件 80/10/10 切分（`numpy.random.default_rng(42).permutation(207)`，前 165 训练、20 验证、22 测试）。输出 `$ROOT/data_v2/{train,val,test}.npz`。

验收（脚本打印）：train 355,587 电子 / 165 文件；val 43,362 / 20；test 46,901 / 22；每电子平均 28.5 个 cell；饱和 cell 约 1.28；target 均值 0.145、标准差 0.197。耗时 10–40 秒。

### 5.2 训练基线与消融

每个约 10 分钟，大模型约 25 分钟；最多两个并行。

```bash
ROOT=...; cd "$ROOT/pipeline"; R="$ROOT/runs_v2"
python3 train.py --out $R/cellT_seed42   --seed 42
python3 train.py --out $R/cellT11_seed42 --seed 42 --cell_features 11 --glob_features 18
python3 train.py --out $R/mlp_seed42     --seed 42 --model mlp
python3 train.py --out $R/global_seed42  --seed 42 --model global
python3 train.py --out $R/cellT_seed7    --seed 7
python3 train.py --out $R/cellT_seed123  --seed 123
python3 train.py --out $R/cellT_big_seed42 --seed 42 --d_model 64 --n_heads 4 --d_ffn 64 --n_layers 3
```

验收（每个 log 最后一行 `done: ...`）：

| 运行 | 参数量 | best val | test |
|---|---|---|---|
| cellT_seed42 | 29,889 | ≈ 0.0072 | ≈ 0.0068 |
| cellT11_seed42 | 29,473 | ≈ 0.0077 | ≈ 0.0073 |
| mlp_seed42 | 7,873 | ≈ 0.0081 | ≈ 0.0078 |
| global_seed42 | 1,985 | ≈ 0.0093 | ≈ 0.0090 |
| cellT_big_seed42 | 80,833 | ≈ 0.0067 | ≈ 0.0063 |

### 5.3 评估、toy、峰位分解、报告

```bash
ROOT=...; cd "$ROOT/pipeline"
python3 evaluate.py --run cellT_seed42 --tag "Cell Transformer, seed 42" \
   --compare cellT11_seed42 mlp_seed42 global_seed42 cellT_big_seed42 \
   --seeds cellT_seed42 cellT_seed7 cellT_seed123
python3 toy_test.py --run cellT_seed42
python3 calibration_check.py
mkdir -p "$ROOT/eval_v2/ppt" && for p in 7 8 10 12 16 19 25 26; do pdftoppm -f $p -l $p -r 110 -png "$ROOT/energy regression.pdf" "$ROOT/eval_v2/ppt/slide$p"; done
python3 make_report.py --run cellT_seed42
```

验收（`$ROOT/eval_v2/cellT_seed42/metrics.json`，测试集 46,901 电子、18,600 对）：

| 指标 | 期望 |
|---|---|
| 单电子响应中位数 before → after | 0.925 → 1.014 |
| 单电子响应 σ68 before → after | 0.138 → 0.069 |
| m_ee DSCB 峰位 before / after | 83.96 / 90.61 ± 0.07 GeV |
| m_ee DSCB σ before / after | 5.45 / 5.02 GeV |
| 消融 m_ee DSCB σ：cellT11 / mlp / global / big | 5.48 / 5.88 / 6.87 / 4.75 |
| 三种子峰位 mean ± std | 90.14 ± 0.41 GeV |
| toy：m_reco > 40 GeV 截断后的假峰 | ≈ 54 GeV（60 GeV 截断 ≈ 76 GeV） |
| 峰位分解：真值 / 5% 高斯涂抹 / 打乱响应 / 模型 | 91.07 / 90.45 / 91.45 / 90.61 |

解释要点：修正后峰位比 PDG 91.19 低约 0.6–1.5 GeV 不是模型偏差，是 FSR 低尾与有限分辨率卷积、再加残差与运动学相关造成的；幻灯片第 12 页 MC 修正后中位数 89.2–89.6 是同一效应。

### 5.4 运动学对比页与参考对比图

```bash
ROOT=...; cd "$ROOT/pipeline" && python3 kinematics_page.py --run cellT_seed42
```

验收（与真值之差的 σ68，GeV，修正前 → 修正后）：pT 5.92 → 2.88；Px 3.88 → 1.89；Py 3.61 → 1.64；Pz 63.1 → 29.3；E 63.5 → 29.5；m_ee 10.1 → 5.08。修正方式是同一个因子 F = exp(ŷ) 乘到整个动量矢量和能量上。

参考对比图的固定格式（后面每个阶段都用）：7 个变量 pT、Px、Py、Pz、P、E、m_ee；情况固定为 MC 真值（灰色填充）、默认重建（蓝 `#1f77b4`）、Cell Transformer（橙 `#ff7f0e`）、Cell Transformer + 径迹（红 `#d62728`）、新方案（绿 `#2ca02c`）；每个变量左图叠加分布、右图差值分布（图例写 σ68）；页首颜色图例 + σ68 汇总表。生成命令在 6.3 节。

---

## 6. 阶段二：加入径迹信息（约 2.5 小时）

### 6.1 提取

```bash
ROOT=...; cd "$ROOT/pipeline" && python3 extract_trk.py --workers 12
```

输出 `$ROOT/data_v3/{train,val,test}.npz`：与 `data_v2` 逐电子一致，cell 特征 15 → 22 维，全局 25 → 56 维，meta 多 `pt_trk, p_trk`，另有 `target_trk = log(pT_true/pT_trk)`。

验收：三个分片电子数与 5.1 相同；"no-brem 比例"约 0.312 / 0.315 / 0.313；再跑一致性检查（三个都必须 `True`）：

```bash
ROOT=...; python3 - <<EOF
import numpy as np
B="$ROOT/"
for s in ("train","val","test"):
    a=np.load(B+f"data_v2/{s}.npz"); b=np.load(B+f"data_v3/{s}.npz")
    print(s, np.allclose(a["meta"], b["meta"][:,:12]) and np.allclose(a["cell_feats"], b["cell_feats"][:,:,:15]) and np.allclose(a["glob_feats"], b["glob_feats"][:,:25]))
EOF
```

### 6.2 训练

```bash
ROOT=...; cd "$ROOT/pipeline"
./launch_run.sh trk_T1_feat      --anchor reco  --mode reg
./launch_run.sh trk_T2b_anchor   --anchor track --mode reg  --val_clip 1 --patience 50
./launch_run.sh trk_T3_gate      --anchor track --mode gate
./launch_run.sh trk_T4_mdn       --anchor track --mode mdn
./launch_run.sh trk_T5_gate_reco --anchor reco  --mode gate --val_clip 1 --patience 50
./launch_run.sh trk_T6_feat_big  --anchor reco  --mode reg  --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64 --val_clip 1 --patience 50
./launch_run.sh trk_T7_mdn_reco  --anchor reco  --mode mdn  --val_clip 1 --patience 50
./launch_run.sh trk_T8_gate_big  --anchor reco  --mode gate --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64 --val_clip 1 --patience 50
./watch_runs.sh "$ROOT/watch_state_trk.txt" trk_T1_feat trk_T2b_anchor     # 把正在跑的运行名列在后面；每次最多 30 分钟，到期重挂
```

T2 的教训：以径迹为锚时约 1% 的电子径迹动量不到真值的 7%，验证损失被它们主导，不加 `--val_clip 1 --patience 50` 会在第 14 个 epoch 左右早停，σ68 停在 0.067。

验收（响应 σ68 / m_ee DSCB σ）：

| 运行 | σ68 | DSCB σ [GeV] | 备注 |
|---|---|---|---|
| T1 径迹作为特征 | 0.058 | 4.32 | val ≈ 0.0061 |
| T2b 以径迹为锚 | 0.060 | 4.30 | |
| T3 门控（径迹锚） | 0.060 | 4.04 | 分类 AUC 0.887 |
| T4 混合密度·众数（径迹锚） | 0.062 | 3.94 | 无辐射电子 σ68 0.021 |
| T5 门控（默认重建锚） | 0.057 | 3.97 | AUC 0.894，阈值 0.6 |
| T6 径迹特征 + 大模型 | 0.052 | 3.75 | val ≈ 0.0046 |
| T7 混合密度·中位数（默认重建锚） | 0.058 | 3.96 | |
| T8 门控 + 大模型 | 0.053 | 3.80 | ±2% 内 37.6%，AUC 0.905 |

### 6.3 评估与报告

```bash
ROOT=...; cd "$ROOT/pipeline"
python3 predict_run.py trk_T1_feat trk_T3_gate trk_T4_mdn trk_T5_gate_reco trk_T6_feat_big
python3 evaluate_trk.py
python3 make_trk_report.py
python3 reference_plots.py
python3 reference_plots.py --ct cellT_big_seed42 --trk trk_T8_gate_big --tag big --out 参考对比图_大模型.html
```

验收（`$ROOT/eval_v2/reference/base/stats.json`，差值 σ68，GeV，默认 / Cell Transformer / + 径迹）：pT 5.92 / 2.88 / 2.40；Px 3.88 / 1.89 / 1.54；Py 3.61 / 1.64 / 1.34；Pz 63.1 / 29.3 / 24.6；E 63.5 / 29.5 / 24.8；m_ee 10.1 / 5.08 / 4.35。大模型对：pT 2.69 / 2.24；m_ee 4.74 / 4.06。

结论要点：31% 的电子磁铁前没有辐射，径迹动量精确到 1.3%，基线模型把它们修成 3.6%；无辐射分类 AUC 上限约 0.9，因为辐射 3–10% 的光子与电子落在同一个饱和 cell；以默认重建为锚比以径迹为锚稳。

---

## 7. 阶段三：粒子流算法"径迹 + 光子"（约 2.5 小时）

### 7.1 真值标签

```bash
ROOT=...; cd "$ROOT/pipeline" && python3 extract_pf.py
```

输出 `$ROOT/data_v3/pf_{train,val,test}.npz`：`w_e (N,64)` 电子系统在每个输入 cell 的真实沉积能量 [GeV]；`w_up (N,64)` 其中磁铁前光子的部分；`scal (N,8) = [E_up, E_mid, E_down, E_fsr_collinear, sum_we_all, n_up, E_up_largest, key_found]`；`trkfit (N,14)` 径迹残差统计。约 8 分钟。

验收（脚本打印）：`key found 1.0000`；`(p_trk + E_up)/p_true` 中位数 ≈ 1.000、σ68 ≈ 0.015；`sum_cells w_e / E_true` 中位数 0.977；输入 cell 里看到的磁铁前光子能量占比中位数 0.75。

然后生成光子方向缓存（附录 B.1）和第一个思路的 AUC 检验（附录 B.2）。验收：光子能量占比 磁铁前 0.243 / 磁铁内 0.015 / 磁铁后 0.489；AUC 表与附录 B.2 一致。补充的数字（写进页面）：磁铁前辐射平均占 p 的 15.5%，磁铁内 0.9%；46% 的电子能量藏在饱和 cell 里，磁铁前光子能量 73% 落在饱和 cell 里。

### 7.2 训练

```bash
ROOT=...; cd "$ROOT/pipeline"
./launch_pf.sh pf_small          --lam 5
./launch_pf.sh pf_small_nodense  --lam 0
./launch_pf.sh pf_big            --lam 5 --d_model 64 --n_heads 4 --n_layers 3 --d_ffn 64
./launch_pf.sh pf_small_unsat    --lam 5 --unsat 1
./watch_runs.sh "$ROOT/watch_state_pf.txt" pf_small pf_small_nodense pf_big pf_small_unsat
```

验收（log 最后一行；"PF sum" 只求和，"PF + decision" 带判定）：

| 运行 | val momentum | σ68（sum / decision） | m_ee DSCB σ |
|---|---|---|---|
| pf_small | ≈ 0.0051 | 0.0563 / 0.0566 | 3.94 |
| pf_small_nodense | ≈ 0.0053 | 0.0577 / 0.0580 | 4.14 |
| pf_big | ≈ 0.0047 | 0.0496 / 0.0501 | 3.48 |
| pf_small_unsat | ≈ 0.0022 | 0.0261 | 2.40 |

### 7.3 讲解页与幻灯片

```bash
ROOT=...; cd "$ROOT/pipeline"
python3 pf_page.py
python3 pf_page.py --ct cellT_big_seed42 --tag ct --out 粒子流算法_含CellTransformer.html
python3 pf_slides.py --page 粒子流算法_含CellTransformer.html --out 粒子流算法_幻灯片.pdf
```

验收：

- 对比图 σ68（GeV，默认 / 只用 Cell Transformer / 新算法 / 此前 + 径迹）：pT 5.92 / 2.69 / 2.12 / 2.24；m_ee 10.10 / 4.74 / 3.87 / 4.06。
- m_ee 宽度表（BW 卷积高斯的 σ，GeV）：理论 BW 0.03；MC 真值 0.75；只用 Cell Transformer（8 万）4.64；此前 + 径迹（8 万）3.77；新算法（8 万）3.63；对照实验 2.46；理想上限 1.93；未修正的两种情况峰不在 [80,102] 窗口内，标"拟合无意义"。
- 幻灯片 26 页，16:9；用 `pdftoppm -r 40 -png` 抽几页确认没有溢出。

---

## 8. 最后汇报

在 `$ROOT/README_WHOAMI_复现任务_<模型名>_<日期>_<时分>.md` 末尾和你的回复里写明：

1. 每个阶段的验收数字与期望值的对照表，标出超出容差的项及原因。
2. 第 1.4 节核对结果：哪些脚本在快照后被改过。
3. 你生成的文件清单（都在 `$ROOT` 下），以及"原目录未被修改"的证据（例如 `stat -f "%Sm %N"` 对 `data_v2/test.npz`、`runs_v2/cellT_seed42/best.pt`、`粒子流算法.html` 的输出，时间应与第 2 节一致）。
4. 训练总耗时、并行情况、有没有遇到别的会话的训练。

不要只写"复现成功"。

---

## 附录 A：各脚本的实现规格（模式 B 用）

通用约定：脚本放在 `$ROOT/pipeline/`，顶部 `BASE = "$ROOT 的绝对路径"`。`test_pred.npz` 统一格式：`pred` = log(pT_corr/pT_reco)，`target` = log(pT_true/pT_reco)，`meta`，`glob`（原始全局特征），`ncell`，`nsat`，再加各方案自己的数组。评估脚本只依赖这个格式。

### A.1 `extract.py`

- 读取分支（前缀 `ep_`/`em_`）：`PT P PX PY PZ PE ETA PHI TRUEPT TRUEID MC_MOTHER_ID TRUEP_X/Y/Z/E hasCalo CaloEoverP CaloEcalE CaloPrsE CaloSpdE CaloBremMatch EcalMatch_HasMainCluster EcalMatch_MainClusterIndex EcalMatch_MainClusterE/X/Y nCaloCluster CaloCluster_Seed/E/ET/DigitOffset/DigitCount CaloDigit_CellID/E/ADC/Fraction` 和 `Z0_M`。
- 选择：`TRUEID == −11·charge`（正电子 charge = +1）且 `MC_MOTHER_ID == 23`；`PT > 20000 MeV`；`2 < ETA < 4.5`；`CaloEoverP > 0.1`；`hasCalo`；`EcalMatch_HasMainCluster` 且主簇索引合法；`TRUEPT > 0`；digit 数 > 0。
- 去重：用 `DigitOffset/DigitCount` 标出 digit 所属簇；`is_brem = (簇 ≠ 主簇)`；`np.lexsort((is_brem, cid))` 后每个 CellID 保留第一次出现（主簇优先）。
- 几何：按 4.4 节解码；`et = e·ρ/sqrt(ρ² + z²)`，`η_cell = asinh(z/ρ)`，`φ_cell = atan2(y, x)`，`ΔR = sqrt((η_cell − η_e)² + Δφ²)`（Δφ 折到 (−π, π]）。
- E1/E4/E9：以主簇 seed 为中心，同区内 1×1、含 seed 的四个 2×2 中最大者、3×3 的能量和。
- 保留 `ΔR < 0.2`，按 e 降序取 64 个，不足补零并给 `cell_mask`。
- cell 特征 15 维（顺序固定）：`e[GeV], et[GeV], x[m], y[m], z[m], col, row, eta, phi, dx=(x−hypoX)/100mm, dy, adc/1000, saturated=(adc≥3839), is_brem, fraction`。
- 全局 25 维：`P PT PX PY PZ PE ETA PHI E1 E4 E9 HypoX HypoY ClusterE HypoE HypoEt CaloChargedEcal CaloEoverP PrsE SpdE BremMatch nCluster nCells nSat TrackPT`（能量 GeV，位置 m，−999 置 0）。
- meta 12 列：`file_idx event_idx charge pt_reco pt_true eta phi z0_m true_px true_py true_pz true_e`（GeV）。
- target：`log(TRUEPT/PT)`。
- 切分：`rng = np.random.default_rng(42); perm = rng.permutation(n_files)`；前 `int(0.8n)` 训练、再 `int(0.1n)` 验证、其余测试；文件顺序 `sorted(glob)`。
- `multiprocessing.Pool(12)` 按文件并行；`np.savez(data_v2/{split}.npz, cell_feats, cell_mask, glob_feats, target, meta, cell_names, glob_names, meta_names)`。

### A.2 `model.py`

- `FeatureNorm(mean, std, clip=None)`：`(x − mean)/std`，可选 clamp ±clip。
- `CellTransformerRegressor(cell_dim, glob_dim, cell_mean, cell_std, glob_mean, glob_std, d_model=48, n_heads=3, n_layers=2, d_ffn=32, d_global=32, d_head=32, dropout=0.1, use_cells=True, n_out=1, clip=None)`：cell 归一化 → `Linear(cell_dim, d_model)` → `nn.TransformerEncoder`（`TransformerEncoderLayer(d_model, n_heads, d_ffn, dropout, activation="gelu", batch_first=True, norm_first=True)` × n_layers，`src_key_padding_mask = ~mask`）→ LayerNorm → mask 平均 → 与全局分支 `Linear(glob_dim, d_global) → LayerNorm → ReLU → Dropout` 拼接 → `Linear(d_model + d_global, d_head) → ReLU → Dropout → Linear(d_head, n_out)`；`n_out = 1` 时 squeeze。
- `MLPOnlyRegressor`：消融，cell 特征的 mask 均值、标准差和数量拼到全局特征后过三层 MLP（hidden 64）。
- 参数量：基线 29,889；`d_model 64, n_heads 4, n_layers 3, d_ffn 64` 时 80,833。`d_model` 必须能被 `n_heads` 整除。

### A.3 `train.py`

- 数据 `data_v2/{train,val,test}.npz`；训练集丢弃 `|target| > 1.5`；归一化统计只用训练集（cell 用 mask 加权）。
- 整个分片放到 MPS 设备上，手工按索引取 batch。
- 损失 log-cosh：`|d| + softplus(−2|d|) − log 2`；AdamW（lr 3e-4，wd 1e-4），余弦退火 + 3% 线性预热，batch 1024，50 epoch，梯度裁剪 1.0，验证损失不降 10 个 epoch 早停。
- 保存 `best.pt`（`state, args, stats, epoch, val, n_params`）、`history.json`（`history{train,val,lr,time}, best_val, best_epoch, test_loss, n_params, args, train_time_s`）、`test_pred.npz`。

### A.4 `evaluate.py`

- `Run` 类读 `test_pred.npz`：`pt_corr = pt_reco·exp(pred)`；`R_before = pt_reco/pt_true`，`R_after = pt_corr/pt_true`；配对 `key = file_idx·10⁷ + event_idx`，排序后相邻相等的两条为同一事件；`m_ee² = 2 pT1 pT2 (cosh Δη − cos Δφ)`；真值 m_ee 用 meta 的真值四动量。
- `sigma68(x) = (P84 − P16)/2`。
- DSCB（双边 Crystal Ball）拟合 1 GeV bin、窗口 [60,120]、7 参数，尾部在 log 空间计算，n ∈ [1.01, 50]；返回 μ、μ 误差、σ、χ²/ndf、众数、σ68。
- 图：幻灯片第 8 页五面板（响应 before/after、target 与预测、三条 pT、m_ee before/after 含 ROOT Z0_M 与真值、带 DSCB 拟合的修正后 m_ee）+ e⁺/e⁻ 因子对比；训练曲线；修正因子随 pT、η、ECAL 区；响应随 pT、η、饱和 cell 数；多模型、多种子对比。`metrics.json` 含全部数字。

### A.5 `toy_test.py`

指数先验 `Exp(λ = 0.040 GeV⁻¹)` 截在 [10,140]，10⁶ 事件；从模型测试集的因子分布重采样 F1、F2；`m_reco = m/sqrt(F1F2) + N(0, 1.5)`；分别施加 `m_reco > 40` 和 `> 60` 后乘回 `sqrt(F1F2)`；画先验、截断后、修正后并标峰位。

### A.6 `calibration_check.py`

对主模型分解 m_ee 峰位：真值四动量 / 真值 pT + 重建角度 / 后者卷积 3%、5%、7% 高斯 / 卷积打乱后的模型响应 / 模型实际结果，各做 DSCB；对每个模型求把峰位移到 PDG 所需的单一尺度因子。

### A.7 页面规范（`make_report.py`、`make_trk_report.py`、`pf_page.py`）

自包含 HTML（PNG base64 内嵌），中文，浅色；顶部关键数字与结论框；结论里的数字全部从 `metrics.json` 读取，不手写；参考对比图在前，解释在后；页面里写生成时间；末尾列产物索引。

### A.8 `kinematics_page.py`

`F = exp(pred)` 乘到 `glob` 的 `P PT PX PY PZ PE`（索引 0–5）得修正后分量；真值来自 meta 8–11 列和 `pt_true`；m_ee 用四动量求和。每个变量：三线叠加 + 差值分布；再加真值 vs 修正前/修正后的二维直方图（120×120，对数色标，y = x 参考线，线性拟合），Pearson、Spearman、3×3 相关矩阵、跨变量相关矩阵热图。

### A.9 `reference_plots.py`

- 情况与颜色见 5.4 节；范围 pT (15,100)，px/py (−90,90)，pz/p/E (0,1000)，m_ee (60,120)；差值范围 ±15、±12、±12、±150、±150、±150、±25 GeV。
- 每个变量一张 14×5 英寸双面板图；页首颜色图例和 σ68 汇总表。
- `--ct`、`--trk` 指定两个运行；`--tag` 决定图目录 `eval_v2/reference/<tag>/`。

### A.10 `extract_trk.py`

同 A.1 的选择、顺序、切分，另加：

- cell 特征 7 维（索引 15–21）：`(x−x_e)/size, (y−y_e)/size, (x−x_b)/size, (y−y_b)/size`（裁 ±10）、`e/p_trk`、`et/pt_trk`、`size[m]`。电子落点 `(x_e, y_e) = EcalMatch_TrackX/Y`；光子落点 `x_b = FirstState_X + FirstState_TX·(12650 − FirstState_Z)`，y 同理。
- 全局 31 维（索引 25–55）：`TrkP TrkPX TrkPY TrkPZ charge TrkChi2Dof(≤10) TrkNDoF TrkGhostProb TrkVeloChi2Dof(≤10) TrkTChi2Dof(≤10) log1p(TrkMatchChi2) TrkNLHCbID tx0 ty0 x_e y_e x_b y_b dx_bend=(x_e−x_b)/100mm abs_dx_bend_cells(≤10) EcalMatchDeltaR/100(≤3) log1p(CaloBremChi2) InAccBrem Preco_over_Ptrk MainCluE_over_Ptrk SumCluE_over_Ptrk SumCellE_over_Ptrk E1_over_Ptrk E9_over_Ptrk UnsatE_over_Ptrk seed_cell_size`（比值裁到 [0,10]）。
- meta 追加 `pt_trk, p_trk`（索引 12、13）；另存 `target_trk = log(TRUEPT/Track_PT)`。

### A.11 `train_trk.py`

- `--anchor reco|track` 决定 `y = target` 或 `target_trk`；训练集丢弃 `|y| > 1.5`（reco）或 `> 3.0`（track）；`--val_clip 1` 时验证损失同样截断。`--features base|trk` 取 15+25 或 22+56 维。输入归一化后 clamp ±8。
- `--mode reg`：1 个输出，log-cosh。
- `--mode gate`：3 个输出 `[logit(无辐射), 全体回归, 仅辐射电子回归]`；标签 `|pT_trk/pT_true − 1| < 0.03`；损失 `BCE + 10·logcosh(全体) + 10·logcosh(辐射子集加权)`。推断：阈值 0.30–0.95（步长 0.05）× 两个回归头，按验证集 `mean|log R|` 选；被门控的电子取 `pT_trk·e^{c0}`，`c0` = 训练集无辐射电子 `target_trk` 的中位数（≈ 0.0073）。
- `--mode mdn`：`3K` 个输出（K = 4）：logits、均值、`softplus + 0.004` 的宽度；负对数似然。点估计：众数（各分量均值处混合密度最大者）和中位数（[−1.0, 3.4] 上 881 点网格求 CDF = 0.5）；按验证集 MAE 选主读出。`P(无辐射)` = 混合分布落在 `[log(1/1.03), log(1/0.97)]`（按锚平移）内的概率。
- 输出 `test_pred.npz`（统一格式 + `prob_nobrem`、`pred_regall`、`pred_bremexpert` 或 `pred_mode`、`pred_median`、`raw`）和 `val_pred.npz`。

### A.12 `evaluate_trk.py`、`make_trk_report.py`、`predict_run.py`

- 对比行：径迹动量、默认重建、T0 基线、T1–T8、混合读出（一个网络的 P(无辐射) 超过验证集选定的阈值时取另一个网络的众数或径迹，否则取回归）、真值门控上限。指标：R 中位数、σ68、MAE(log R)、±2% 内比例、无辐射/有辐射子集 σ68、m_ee DSCB μ/σ/σ68、m_Z ±3 GeV 内比例、分类 AUC。
- 图：物理图像三联（径迹动量/真值双峰、落点间距 `9440 mm·GeV/p`、E/p）、响应分布（全部/无辐射/有辐射）、偏差与分辨率随真实辐射占比、m_ee、ROC 与阈值扫描、二维真值 vs 修正、分辨率随 pT 与训练曲线。
- `predict_run.py`：从 `best.pt` 重建模型，对验证集输出 `val_pred.npz`。

### A.13 `extract_pf.py`

对 `data_v3` 每个电子（按 meta 的 file_idx / event_idx / charge 对齐；输入 cell 的 CellID 由 col、row、size 反推：size > 0.1 m → area 0，> 0.05 → 1，否则 2；`cid = (2<<14)|(area<<12)|(row<<6)|col`）：

- 电子 MC key：`PID == −11·charge` 且 `|MC_E − TRUEP_E| < 10⁻³·TRUEP_E` 的链接。`W_e[cell]` = 该 key 的 Weight；`W_Z[cell]` = PID 23 的 Weight。
- 候选光子：PID 22 且出现在电子有沉积的 cell 里，按 MCKey 去重。`u = (px/pz − TRUEP_X/TRUEP_Z)·Track_P/1000·charge`，`v = (py/pz − TRUEP_Y/TRUEP_Z)·Track_P/1000`（GeV）。磁铁前：`|u| < 0.12 且 |v| < 0.12`；磁铁后：`|u − 1.23| < 0.25 且 |v| < 0.2`；磁铁内：`0.12 ≤ u < 0.98`。
- FSR 剔除：磁铁前候选若 `Σ_cells min(w_γ, max(W_Z − W_e, 0)) > 0.5·Σ w_γ`，视为直接挂在 Z 上的末态辐射光子，不计；累计能量不超过 `TRUEP_E`；按 MC_E 降序接受。
- `w_up[cell] = min(max over 接受光子的 Weight, W_e[cell])`；`w_e[cell] = W_e[cell]`（GeV）。
- `trkfit` 14 维：VELO 平均/均方根 pull；TT 平均 pull×q、均方根；T1/T2/T3（z < 8200 / < 8900 / 其余）平均 pull×q；T 均方根；VELO/TT/T 测量点数；(T3−T1)×q；最大 |pull|；TT 与 T 的 χ² 比。pull = Residual/max(ResidualErr, 1e-4)，裁 ±50。探测器编号：VELO = 1，TT = 2，T 站 ≥ 3。

### A.14 `train_pf.py`（PFBremNet）

- 输入 22 维 cell + 70 维全局（56 + 14 trkfit）；`p_ref = glob[:,0]`（默认重建动量），`p_trk = glob[:,25]`。
- 网络：cell 归一化 → `Linear(22, d)` → Transformer 编码器（同 A.2）→ LayerNorm 得 token `h`；全局 MLP 得 `g`；逐 cell 头 `Linear(d + d_global, d_head) → ReLU → Linear(d_head, 2)` 的 softplus 输出 `t_up, t_tot`（末层偏置初始化 −4）；全局头 `[mask-mean(h), g] → ... → 2` 输出 `δ` 与门控 logit。`r_γ = Σ_cells t_up + δ`，`F = clamp(p_trk/p_ref + r_γ, min 0.05)`，`logF = log F`。
- 损失：`10·logcosh(logF − target) + BCE(gate, 无辐射标签) + λ·[Σ_cells logcosh(t_up − w_up/p_ref) + 0.5·Σ_cells logcosh(t_tot − w_e/p_ref)]`，λ 默认 5；真值比值裁 [0,5]；训练集丢弃 `|target| > 1.5`，验证损失同样截断；按验证集动量项选最优 epoch，不早停，50 epoch。
- `--unsat 1`：对照实验，饱和 cell 的特征 0、1、19、20 乘以 `max(w_e, e_meas)/e_meas`。
- 读出：`pred_sum = logF`；判定读出：`P(无光子) > 阈值` 时取 `c0 + (target − target_trk)`，阈值在验证集上按 MAE 从 0.30–1.00 选；保存 `test_pred.npz`（`pred, pred_sum, prob_nobrem, r_gamma, a, t_up, t_tot, E_up_true`）与 `val_pred.npz`。

### A.15 `pf_page.py`

- 参考对比图（A.9）：新方案绿、此前方案红；`--ct` 时加橙色"只用 Cell Transformer"。
- m_ee 宽度表：每种情况 [60,120] 与 [76,106] 的均值/RMS、σ68，以及**相对论 Breit–Wigner（Γ_Z = 2.4952 GeV 固定，M 自由）卷积高斯**在 [80,102] GeV、0.5 GeV bin 的拟合（σ、M、χ²/ndf）。实现要点：卷积核长度固定（±8 GeV，步长 0.05）使对 σ 的导数平滑；模型取每个 bin 内 5 点平均而不是 bin 中心；σ 下界 0.03；拟合跑到边界（σ > 19 或 M 贴边）判为"峰不在窗口内，拟合无意义"。自检：纯 BW 样本 σ ≈ 0.1 ± 0.04，BW⊗N(0,2) 样本 σ ≈ 1.98 ± 0.01。另加一行 20 万事件的理论 BW 样本。
- 各算法最终能量公式表（默认重建、只用 Cell Transformer、此前 + 径迹、新算法、理想上限）和共用的四动量/m_ee 公式。
- 探测器示意图与算法流程图用内联 SVG。
- 物理验证图（光子方向双峰、理想粒子流响应、饱和 cell 读数 vs 真值）、光子能量重建图、指标汇总表、结论/讨论、第一个思路的评估。

### A.16 `pf_slides.py`

读讲解页 HTML，按 `<h2>` 切分（按标题关键字定位），每节一到几页；CSS `@page { size: 1280px 720px; margin: 0 }`，`.slide` 1280×720、`page-break-after: always`，正文 20px，表格 12–14px，图 `max-height 560px`。无头 Chrome 打印：

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer --run-all-compositor-stages-before-draw --virtual-time-budget=15000 --print-to-pdf=/abs/out.pdf file:///abs/deck.html
```

### A.17 `launch_run.sh` / `launch_pf.sh` / `watch_runs.sh`

- 启动脚本：`nohup python3 train_*.py --out runs_v2/<name> ... > runs_v2/<name>.log 2>&1 &`，把 `$!` 写到 `runs_v2/<name>.pid`。
- 看门狗：每 20 秒检查每个运行：log 出现 `^done:` → `DONE`（含 `early stop` 先报 `EARLY_STOP`）；log 含 `Traceback|Error|nan |Killed|out of memory` → `ERROR`；pid 不存活且无 `done:` → `CRASH`；log 超过 600 秒未更新 → `STALL`；每种事件只报一次（状态文件去重）；没有运行在跑时打印 `ALL_TERMINAL` 退出。

---

## 附录 B：原流程里以内联代码完成的两步

### B.1 光子方向缓存 `$ROOT/eval_v2/pf_study/photon_direction.npz`（7.1 节用）

```bash
ROOT=...; mkdir -p "$ROOT/eval_v2/pf_study" && cd "$ROOT" && python3 - <<'EOF'
import uproot, numpy as np, glob
files = sorted(glob.glob("zeeroot/*.root"))[:10]
ev = ["CaloMCTruth_EcalDigit_Key","CaloMCTruth_EcalDigit_LinkCount","CaloMCTruth_EcalLink_MCKey","CaloMCTruth_EcalLink_PID","CaloMCTruth_EcalLink_Weight","CaloMCTruth_EcalLink_MC_E","CaloMCTruth_EcalLink_MC_PX","CaloMCTruth_EcalLink_MC_PY","CaloMCTruth_EcalLink_MC_PZ"]
per = ["PT","ETA","TRUEID","MC_MOTHER_ID","TRUEP_X","TRUEP_Y","TRUEP_Z","TRUEP_E","hasCalo","CaloEoverP","EcalMatch_HasMainCluster","Track_P"]
U=[];V=[];E=[];FR=[]
for fp in files:
    t = uproot.open(fp)["zee/DecayTree"]; d = t.arrays(ev+[f"{p}_{b}" for p in ("ep","em") for b in per], library="np")
    for i in range(len(d["ep_PT"])):
        keys=d[ev[0]][i]; cnt=d[ev[1]][i]; mk=d[ev[2]][i]; pid=d[ev[3]][i]; w=d[ev[4]][i]; me=d[ev[5]][i]; px=d[ev[6]][i]; py=d[ev[7]][i]; pz=d[ev[8]][i]
        dol = np.repeat(np.arange(len(keys)), cnt)
        for q,p in ((1,"ep"),(-1,"em")):
            g = lambda b: d[f"{p}_{b}"][i]
            if int(g("TRUEID")) != -11*q or int(g("MC_MOTHER_ID")) != 23: continue
            if not (g("PT")>20000 and 2<g("ETA")<4.5 and g("CaloEoverP")>0.1 and g("hasCalo") and g("EcalMatch_HasMainCluster")): continue
            Et = float(g("TRUEP_E")); ie = np.where((pid==-11*q)&(np.abs(me-Et)<1e-3*Et))[0]
            if len(ie)==0: continue
            We = np.zeros(len(keys)); We[dol[ie]] = w[ie]
            inl = np.where((pid==22)&(We[dol]>0))[0]
            if len(inl)==0: continue
            pk, first = np.unique(mk[inl], return_index=True); idx = inl[first]
            U.append((px[idx]/pz[idx]-g("TRUEP_X")/g("TRUEP_Z"))*g("Track_P")/1000.*q); V.append((py[idx]/pz[idx]-g("TRUEP_Y")/g("TRUEP_Z"))*g("Track_P")/1000.)
            E.append(me[idx]/1000.); FR.append(me[idx]/Et)
np.savez("eval_v2/pf_study/photon_direction.npz", u=np.concatenate(U), v=np.concatenate(V), E=np.concatenate(E), frac=np.concatenate(FR))
u=np.concatenate(U); E=np.concatenate(E); v=np.concatenate(V); col=np.abs(v)<0.2
print("photons", len(u), "energy share: upstream %.3f, in-magnet %.3f, downstream %.3f" % (E[col&(np.abs(u)<0.12)].sum()/E.sum(), E[col&(u>=0.12)&(u<0.98)].sum()/E.sum(), E[col&(np.abs(u-1.23)<0.25)].sum()/E.sum()))
EOF
```

期望：约 55 万个光子；能量占比 0.243 / 0.015 / 0.489。

### B.2 第一个思路的定量检验（7.1 节用）

```bash
ROOT=...; cd "$ROOT/pipeline" && python3 - <<EOF
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
D = "$ROOT/data_v3/"
def load(s):
    a=np.load(D+f"{s}.npz"); b=np.load(D+f"pf_{s}.npz"); m=a["meta"]; g=a["glob_feats"]; gn=list(a["glob_names"])
    p_true=np.sqrt(m[:,8]**2+m[:,9]**2+m[:,10]**2); p_trk=m[:,13]
    X=np.column_stack([b["trkfit"], g[:,[gn.index(k) for k in ["TrkChi2Dof","TrkNDoF","TrkVeloChi2Dof","TrkTChi2Dof","TrkMatchChi2","TrkNLHCbID","TrkGhostProb"]]], np.log(p_trk), m[:,5]])
    return dict(X=X, f_up=b["scal"][:,0]/p_true, f_mid=b["scal"][:,1]/p_true)
tr,te=load("train"),load("test"); n=120000
for lab,key,thr in [("upstream>3%","f_up",0.03),("upstream>20%","f_up",0.20),("in-magnet>3%","f_mid",0.03),("in-magnet>10%","f_mid",0.10)]:
    y_tr=tr[key][:n]>thr; y_te=te[key]>thr
    auc=roc_auc_score(y_te, HistGradientBoostingClassifier(max_iter=200,learning_rate=0.08).fit(tr["X"][:n],y_tr).predict_proba(te["X"])[:,1])
    auc0=roc_auc_score(y_te, HistGradientBoostingClassifier(max_iter=100).fit(tr["X"][:n,-2:],y_tr).predict_proba(te["X"][:,-2:])[:,1])
    print(f"{lab:14s} positive {y_te.mean():.3f} | AUC with track-fit info {auc:.3f} | (p, eta) only {auc0:.3f}")
EOF
```

期望：0.713 / 0.710；0.839 / 0.839；0.684 / 0.603；0.794 / 0.620（±0.01）。

---

## 附录 C：已知陷阱

1. 上一轮（`code/`）的错误不要重犯：在 `full.npz` 上按电子随机切分却按文件取测试集（泄漏）；按 CellID 数值范围猜区域（Inner/Outer 认反）；cell 尺寸错；digit 不去重；峰位取直方图最高 bin。
2. `nn.MultiheadAttention` 要求 `d_model % n_heads == 0`：3 头配 48，4 头配 64。
3. 以径迹为锚的目标有约 1% 的灾难尾（径迹动量 < 真值的 7%），必须 `--val_clip 1 --patience 50`。
4. scipy 的 `erf` 在 torch 之后导入会触发 OpenMP 重复加载错误；MDN 里用 `torch.erf`。
5. `np.quantile` 传入很多分位点会极慢；σ68 只用两个分位点。
6. `pdftoppm`、`open`、Chrome 都用绝对路径；文件名含中文时 URL 要编码。
7. 另一个会话可能同时在用 GPU；epoch 时间突然变成 3–10 倍时先 `ps aux | grep train_`，不要去动别人的进程。
8. 用户要求保留文字不变地生成变体页面时，只改图和表，不改措辞；图注里的"四种/五种情况"这类计数要随情况数自动生成。
9. 最大的风险不是算错，而是写错地方。每个阶段结束都核对一次：`stat -f "%Sm %N" /Users/lihengne/local/ai/projects/20260929ElectronReco/data_v2/test.npz /Users/lihengne/local/ai/projects/20260929ElectronReco/runs_v2/cellT_seed42/best.pt`，时间必须仍是 2026-09-30 11:13 和 2026-09-30 11:26。
