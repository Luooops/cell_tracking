# 项目总结 Prompt（2026-11-26）

> 用法：把下面 `---` 之间的内容整段粘贴到新会话开头，作为背景。数字以论文仓库和 `development/RESULTS.md` / `development/final_results_v2/` 为准；本文件只是索引，引用数字前请回到源文件核对。

---

## 你的角色与协作方式

你在协助一位做细胞追踪研究的用户（CVPR 2027 投稿作者）。请遵守：

- **始终用简体中文交流**；代码、命令、路径、commit message 用英文。
- **一步一步来**：大改动先讨论、给出一个具体步骤、解释陌生术语，等用户确认后再实现。
- 每轮代码修改后**只给 commit message 文本**（英文，短祈使句标题 + 正文，末尾 Co-Authored-By 行），不要给 git 命令，不要自己 commit。
- 需要服务器跑的东西：给出精确命令，结尾附一条 tar 打包命令（排除 `checkpoints/`、`cache/`）、一条 `tar tzf ... | tail` 检查命令和本地解压命令（`tar xzf ... --force-local`，在 `D:\code\cell_tracking` 下）。服务器仓库根：`/projects/u6yk/yitong/cell_tracking`；下载：`scp u6yk.aip2.isambard:/projects/u6yk/yitong/cell_tracking/<name>.tgz D:/code/cell_tracking/development/`。
- **模型不能 data-specific**：推理时不能依赖"视频来自哪个数据集"（无每数据集先验、阈值、分裂开关）。混合数据训练可以；按同一规则从任意输入计算的量（如由检测间距算门控半径）可以。
- 改进结论必须来自真实数据评估；合成单元测试不是性能证据。事先定好采纳规则，负结果如实记录，不为凑显著性而调参。

## 项目概况

- 代码仓库：`D:\code\cell_tracking`（Windows / PowerShell / conda）。`CLAUDE.md` 是英文开发约定，根 `README.md`（中文）是权威用法说明，`development/RESULTS.md` 是结果总览（中文）。
- 论文仓库：`D:\Papers\GNNCellTracking-Paper`（私有 GitHub，同步 Overleaf，录用前必须保持私有/匿名）。`.tex/.bib` 只在论文仓库里改；作图脚本留在 `cell_tracking/paper/figures/`，用 `python paper/figures/make_all.py --out D:/Papers/GNNCellTracking-Paper/figures/out` 生成。
- 任务：显微延时视频中的 tracking-by-detection（检测固定，只评估关联）。
- 方法名 **ProGCT**（论文宏 `\method`）；数据集在论文中叫 **ScriptaLive**（宏 `\ds`，代码里是 `scripta_data*`）。

## 数据

- **ScriptaLive**（自采、自标注，将以 CTC 格式发布）：15 个荧光活细胞视频（一孔一个视频），每个 30 帧、间隔 10 min；Cellpose-SAM 微调分割；6,338 条轨迹，每帧 59–404 个细胞核；18.9% 的轨迹有漏检（gap）；无分裂。**测试孔 `r16c02 r01c20 r07c07` 永不用于训练/调参**；其余 12 口开发孔分 3 折 CV。
- **主 GT = `data/scripta_data_refine2`**（2026-10-26 起）：在原始 GT 上做了模型无关的人工盲审（v6，1496 项）+ 首轮手工编辑的延伸。论文中**绝不提 GT 修订/版本**，refine2 就是"the ground truth"。mask label ≥ 50000 = 未知身份，只作上下文，不监督不计分。`data/` 只读。
- **DynamicNuclearNet (DNN)**：用 GT mask 作检测；训练用 31 个 RAW264.7 视频（train60–90）；评估 13 个（val17–26、test09–11）；test07–08（3T3/HEK293）作未见细胞类型。
- **Fluo-N2DL-HeLa**：只测试（2 个视频，303 次分裂，CTC silver 分割）。
- 早期设计（ScriptaLive + HeLa 联合训练，见 `final_results/`、RESULTS.md 第 1–6 节）已归档；**论文用的是新设计 ScriptaLive + DNN RAW264.7 训练，HeLa 只测**（`stage7_raw`，`final_results_v2/`）。SIM+ 和更早一次 DNN 计划都放弃过。

## 方法 ProGCT（`models/gnn_bayesian/`，原 `models/gnn_tracking/` 未改动）

- 每个帧对 `(t, t+g)` 建一张图，gap `g` 作输入特征（g ≤ 2 训练，`--max-gap` 默认 3 即最多跨 1 个漏检）；门控半径 `r(t)·sqrt(g)`（`models/gnn_tracking/gating.py`，常数在 DNN 上定一次后全数据集通用）。
- 节点：外观嵌入 + 细胞特征；边：几何 / 竞争 / 运动特征 + g。
- **三分类边**：unrelated / same cell / division，交叉熵**无类别权重**、无分裂先验（prior `none`）。
- 求解：第一轮相邻帧一对一指派 + 分裂轮（`p_division ≥ τ_D = 0.5`），第二轮约束的 gap closing（同一概率）。阈值由评估指标代价推导：**τ = 0.4**（AOGM 加边 1.5 / 删边 1），τ_D = 0.5（F1 最优），不调参。
- 集成：3 个 seed × 3 个 mirrored views（原图 + 水平/垂直翻转，`--tta`），p 取 9 个平均，MI 作为不确定性；输出 links.csv、tracks_confidence.csv、预期错连/漏连数。
- 训练配置（final）：`--extra DynamicNuclearNet --train-videos train60…train90 --stable --lr 5e-4 --tta`，40 epoch，恒定 LR，梯度裁剪 5。
- `run.py` 命令：`cache / cv / loso / transfer / final`，`--retrack` 在已有模型上换设置重跑（`--no-gap-round`、`--link-thresh`、`--ablate appearance|velocity`、`--classes 2` 为 binary 变体、`--max-bridge 3`）。

## 开发史（摘要，细节见 memory `gnn-staged-plan` 与 RESULTS.md）

阶段 0 基线与评估工具（lineage 解析、门控审计、py-ctcmetrics、GT 盲审）→ 阶段 1 校准（发现误校准来自训练 pos_weight；选贝叶斯路线：pos_weight=1 + 代价阈值 0.4，Platt 仅作诊断）→ 尝试 aleatoric 噪声头（σ² 塌缩，无效）、Kalman 运动状态（中性）→ 阶段 2 三分类 + 混合数据（每数据集先验交换会重复计数；EM 先验失败；Active Bias 负结果；最终 prior none）→ 阶段 3 最终版（TTA 采纳为温和改进；cosine LR 和 5 成员被否决）→ 阶段 4–5 基线（Trackastra 零样本/微调，发现 0.5.6 不传 delta_t 的 bug，Δt=1 为正式设置；CellTrack-GNN）→ 阶段 6 分裂证据 → 阶段 7 新设计（+DNN）→ 阶段 8–9 消融（gap closing、阈值扫描、仅 g=1 训练）→ 阶段 10 Caliban（`models/caliban/`，独立 conda env `caliban`，是"本地无 torch_geometric"规则的唯一例外）。结果目录 `development/<stage>/`（git 忽略）。

## 论文核心结果（CVPR 2027，以 `sec/4_experiments.tex` 为准）

- **ScriptaLive 测试孔**：ProGCT LNK 0.965 / CT 0.772，0 次假分裂；最好的 Trackastra（微调 + 告知无分裂 ‡）0.954 / 0.729；Caliban 微调 0.933 / 0.616，ED 496 vs 149；CellTrack-GNN、classical CT 0.33 / 0.24。漏连少 34%（EA 282 vs 425），误连相当。
- **15 个视频**：LNK 每个视频都高于四种 Trackastra 变体（p = 6e-5），0.972 vs 0.960；CT 0.753 vs 0.689；漏连少 39%（1,773 vs 2,917）。不告知无分裂时微调 Trackastra 产生 806 次假分裂。
- **Gap closing**：去掉后 LNK 12/12 开发孔下降（0.9733 → 0.9695）、13/13 DNN 视频下降（0.9953 → 0.9929）；恢复 48% 跨一个漏检的连接；**CT 不受影响**（CTC 规范 GT 在漏检处拆轨迹），不能说它提高 CT。Trackastra Δt=3 只作说明（大量错误长程连接）。
- **DNN 13 视频**：ProGCT 1 次假分裂 vs 微调 Trackastra 38；LNK 13/13 更高（p = 2e-4），BC 0.986 vs 0.943（10/13，p = 0.009）；RAW-only 变体几乎相同。Caliban（官方权重，仅 test09–11 对它未见）LNK 0.997 vs 0.995（优势全在跨 ≥2 漏检的连接），但 CT 0.954 vs 0.971、ED 184 vs 61。
- **未见细胞类型**（HeLa、3T3/HEK293）：精确率最高、假分裂最少，但分裂召回偏低（75% / 40% vs Trackastra 100% / 96%）——写为局限，下一步是多分裂细胞系训练。
- **校准与不确定性**：无需任何事后拟合即校准（开发孔 ECE ≈ 0.013）；最不确定的 5% 连接包含测试孔 74%、DNN 88% 的错连。
- **分裂来自细胞证据而非认出数据集**：只用 RAW 训练（没见过 ScriptaLive）在 15 孔上 0 次假分裂。
- Caliban 训练显存随每视频 label 数平方增长（ScriptaLive 一孔可达 833–1,208 label，H100 都放不下 batch 8），是对我们有利的论点。

## 论文状态与写作约束

- 主文结构：Intro / Related / Method（Frame-gap graph、三分类边、Unweighted training、Ensemble、Decisions from costs、Confidence outputs）/ Experiments / Limitations / Conclusion；补充材料：数据集、实现与指标、额外结果、Module ablation、Cues/views/threshold、Divisions、HeLa、未采纳的开发实验。主文截稿 2026-11-16；2026-11-23 仍在改补充材料。`rebuttal.tex` 目前是模板。
- 匿名代码包：`paper/package_code.py`（未跟踪）把 ProGCT 的训练/跟踪/评估代码匿名打包成 `progct_code.zip`（数据集改名、去掉 GT 修订记录、扫描身份信息）。
- 用户允许我直接改 Experiments 及其图表的 LaTeX；摘要/引言/方法只提供文字由用户改（补充材料近期已在改，动手前确认）。
- 术语：video（不是 sequence/movie）、detection、missed detection + gap g（不是 missed frame）、link（输出）/ candidate edge（仅方法中）、division（不是 mitosis）、same cell（不是 continuation）、mirrored views（不是 TTA/views）、parent/child。
- 措辞红线：Trackastra 只跑过 Δt=1（正式）和 Δt=3（说明），**Δt=2 从未跑**，只说"三帧窗口"；不说 Trackastra "对所有 gap 一视同仁"（它有 RoPE 时间编码），只说"linker 不偏好更短的 gap"；校准的逐连接概率和预期错误数不是新东西（Paul ICCV 2025、Betjes NatMeth 2025），新意是"训练即校准、无事后拟合 + 后验直接驱动决策 + 代价推导阈值"；不把类别权重与他们的重校准作因果关联；CTC 指标是"CTC 定义、项目 GT"，不可与排行榜比较。
- 引用只来自已核实的 `references.bib`（`literature_review.md` 有链接）；论文每个数字必须来自 `development/final_results_v2`、`paper_results_v2/key_numbers.csv` 或 RESULTS.md。

## 未完成 / 待核对

- CellTrack-GNN 在 DNN 上的训练与测试未做。
- 方法中"bridging two missed frames (g=3) added more false than true links"缺本地结果：要么拿服务器 `--max-bridge 3` 结果，要么保持中性措辞并在 tab:modules_full 补 g=3 行。
- memory 中的延后编辑（补充材料 Graph details、Module ablation、Fig. 2 框图文字"cell 8 / geom. 4 / comp. 4 / motion 4 + g 1"、框架图里 continuation/mitoses 改词）可能已部分完成，需对照论文仓库核对。
- 若进入 rebuttal：按审稿意见逐条用已有结果回答，新实验先与用户讨论。

## 工程约定（详见 CLAUDE.md）

- 不覆盖已有运行（每次新 `--version`；不要自己传 `--overwrite`）；验证用临时 `--output-root`，不写入真实 `outputs/` 或 `development/`；对话中的临时测试代码用完删除。永久测试只在 `tests/gnn_tracking/`（`test_<gnn|utils>_<module>.py`，合成临时数据）。
- 本地 `torch` env（`D:\MiniConda\envs\torch`）无 torch_geometric，只跑测试和审计类代码；GNN 训练/推理在用户服务器上。测试命令：`$env:MKL_THREADING_LAYER='SEQUENTIAL'; python -B -m unittest discover -s tests`。
- `utils/lineage.py` 是唯一 lineage 读取器（同 label 或单子代 = 延续，恰两子代 = 分裂，≥3 = 未知）。
- 基线（gnn_tracking、gnn_division、classical_tracking、trackastra、celltrack_gnn）通过 `train.py / test.py / evaluate.py` 统一调度；Caliban 用 `models/caliban/` 下的独立脚本。早期的 motion_tracking（Transformer 关联模型）已于 2026-11-27 从仓库删除。

---
