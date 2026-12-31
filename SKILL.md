---
name: research-figures
description: Publication-quality matplotlib data-analysis figures, 2D/3D parameter-space loss landscapes (`figkit.landscape`), 2×2 shared-depth symlog diagnostics (`T60`), and deterministic vector method/manifold/subspace/protocol schematics for ML/scientific papers and technical blogs, in one clean lightweight `subplots` layout with 2 Style Families (`classic` 4-side editorial box | `modern` open-spine Brewing academic palette) × 3 Background Palettes (`warm` | `cool` | `white`) = 6 presets, Computer Modern default (`font="cm"`) or optional Times+STIX (`font="times"`), 9 exact ML & Nature/Science venue widths, 10-family Chart Type Atlas across 60 showcase templates (`T0`–`T60`, 61 runnable scripts, 109 `figkit` v0.8.0 exports with unified `python -m figkit` CLI & dict/JSON/NPZ/CSV/TSV data adapters), strict row alignment, and dual-engine Matplotlib+PyMuPDF/WCAG QA (including 3D rotated-label protection). Use when drawing any paper/blog data figure, 2D/3D loss landscape or Hessian slice, scaling law, statistical/diagnostic plot, benchmark heatmap/tracks, 3D oblique layered ridge waterfall, focus+context peak KDE, paired bar matrix/divergence, threshold swarm, component bars, directed change, symlog suboptimality gap, or deterministic method/manifold/subspace/timeline schematic, or when injecting real experimental data into templates or switching between `classic` and `modern` styles. 画论文 / 博客数据图、2D/3D 损失地形切片与曲面、导入真实实验数据（CSV/JSON/NPZ）出图、统计与诊断图、基准热力表/轨道条、三维斜投分层概率演化瀑布图、焦点凸显 KDE、对数-线性次优差距诊断、方法框图与子空间投影几何图，或切换 `classic`/`modern` 双风格与白底顶会配色时使用。
---

# research-figures（v0.8.0）：双风格 × 三底色、2D/3D 损失地形与原子化科研配图技能

## 何时启用 / 何时不启用（When to Load / When NOT to Load）

- **启用（Load when）**：用 Python/Matplotlib 绘制面向论文（ACL/ICML/NeurIPS/CVPR/AAAI/Nature/Science）或技术博客的**出版级静态数据图**、**2D/3D 参数空间损失地形切片与曲面**、**统计/诊断分析图**、**确定性纯矢量方法框图 / 流形概念图 / 子空间投影几何图 / 实验时间线**，或统一/迁移已有论文配图至 `classic` / `modern` × `warm` / `cool` / `white` 6 套预设。
- **不启用（Do NOT load when）**：
  - 交互式 Web 仪表盘（Plotly / Altair / Bokeh / ECharts）；
  - 仅用于探索性分析的临时草图（无出版或统一风格要求）；
  - 主导 3D GIS 地理制图或 Figma / Illustrator 优先的纯商业信息图。

数据图、损失地形与确定性示意图一律用 **Matplotlib + 本库 `figkit` v0.8.0**（`style` / `charts` / `schematics` / `landscape` / `qa` / `io` / `registry`），不用 seaborn 或 plotly，也不手调 rcParams。本文与通用 dataviz 建议冲突时，以本文为准。

**五大核心能力（v0.8.0）**：
1. **统一入口与真实数据注入（见 [`USAGE.md`](USAGE.md)）**：全部 61 个模板（`T0`–`T60`）与 2 个多面板组合范例均实现 `DATA_SCHEMA` / `default_data()` / `adapt_data()` / `draw(data=None)`，支持 **统一 CLI**（`python -m figkit list | schema | dump-data | render | gallery`）、**单脚本 CLI**（`--style` / `--theme` / `--schema` / `--dump-data` / `--data`）及 **一行 Python API**（`figkit.render_template("t60", data=..., style="modern", theme="white", audit=True)`），原生接入 `dict`（支持部分覆盖）、`.json`、`.npz`、`.csv`/`.tsv`（48/61 模板直读 CSV）。
2. **2 套风格家族 × 3 种底色 = 6 套对称预设（零布局臃肿）**：
   - **`classic`（默认）**：4 边封闭边框（`spines_top_right=True`）+ 经典饱和编辑色盘，含 `classic_warm`（默认 `#eee7dd`）、`classic_cool`（`#eaeaf2`）、`classic_white`（`#ffffff` + `#222222` 全框 + `#2466d6` 鲜蓝）。
   - **`modern`**：去除上/右脊线（`spines_top_right=False`）+ Brewing 低眩光学术色盘（`#172E45` 墨色 + 5 种低眩光色），含 **`modern_white`**（顶会白底首选 `#ffffff`）、`modern_warm`（`#f7f3ec` 温润纸感）、`modern_cool`（`#f1f5f9` 冷灰蓝）。
   - 6 套预设均内置专属单调 `landscape_stops` 与 `valley_fill`；默认 `font="cm"`（Computer Modern），按需传 `font="times"` 切 `Times New Roman + STIX`。
3. **10 大类 60 张展示模板（`T1`–`T60` 对称 30×2 画廊，完整保留上游 `T0`–`T22` 编号）**：`T1`–`T13` 经典编辑范式；**`T14`–`T22` 上游扩展与 2D/3D 损失地形**（增益/占比、更新权重阶梯、误差分解与界、缩放律、正交双切片、3D 相交双切片、损失高度曲面、河谷剖面示意、交叉峰值）；`T23`–`T50` 28 张纯原子单概念模板；`T51`–`T52` 顶会机制复刻图（三维斜投瀑布 + 焦点凸显 KDE/分组柱/小提琴）；`T53`–`T59` 7 张纯矢量几何与机制评估原子模板；**`T60` 2×2 共享深度诊断与 `symlog` 次优差距**（`charts.symlog_gap_panel()`，支持动态层数 `n >= 2` 与 CSV/JSON/NPZ 注入）。
4. **2D/3D 损失地形引擎（`figkit.landscape`）**：`loss_scale()` 自动按 6 预设切换单调色带、`check_slices()` 校验交线误差、`dual_slices()` 手控深度序、`style.save()` 自动保护 3D 旋转轴标签不被裁切。
5. **强制双引擎质检（含 3D 兼容）**：全部 60 张展示模板在 `classic/warm`（`templates/figs/gallery.png`）、`modern/white`（`templates/figs/gallery_white.png`）与 2×3 风格展示页（`templates/figs/gallery_styles.png`）下均通过 `0` 重叠、`0` 裁剪、`0` Type 3、`0` 光栅、`0` WCAG AA 违例的自动审计。

### 三步真实数据出图工作流（已有模板直接喂数据时优先走此路）

```bash
# Step 1: 查字段结构（schema）
python -m figkit schema t59
# Step 2: 导出默认 JSON 模板（或直接准备 .csv / .tsv / .npz / Python dict）
python -m figkit dump-data t59 -o my_data.json
# Step 3: 注入真实数据并带双引擎严格质检渲染（可选 --style classic|modern）
python -m figkit render t59 --data my_data.json --style modern --theme white --font times --venue acl --name fig3 --out-dir ./figs --audit --print-sim
```

Python 内可直接一行调用：`res = figkit.render_template("t59", data=my_dict_or_path, style="modern", theme="white", venue="acl", audit=True)`。多面板自定义拼图则按 §1–§5 调用 `figkit.charts` / `figkit.schematics` / `figkit.landscape`。

---

## 0. 渐进式阅读地图（按需打开，勿一次性预加载全部文档）

| 什么时候打开这个文件 | 路径 | 内容 |
|---|---|---|
| **查全部 CLI / Python 一行入口、2×3 预设与 CSV/JSON/NPZ 适配** | [`USAGE.md`](USAGE.md) | 3 大入口速查、2×3 `style × theme` 对照表、`figkit.io` 48/61 CSV 与 NPZ 规则 |
| **不确定选哪张图 / 查 10 大类 `T1`–`T60` 原子原语与组合** | [`references/chart_type_atlas.md`](references/chart_type_atlas.md) | 问题决策树、10 大类 `T1`–`T60` 全表、4 类多面板范式与全部辅助原语 |
| **画 2D/3D 参数空间损失地形、正交双切片或高度曲面** | [`references/landscapes.md`](references/landscapes.md) | 坐标系与交线检查规范、`figkit.landscape` API、6 预设 `landscape_stops` 与 `.npz` 接入 |
| **画架构图、ML 图标、流形/子空间几何图或实验时间线** | [`references/diagrams.md`](references/diagrams.md) | `figkit.schematics` 16 个原语（首选）+ `T40`/`T49`/`T50`/`T53`、TikZ、Mermaid 与提示词 |
| **查 `figures4papers` & `nature-figure` 方法论综合与许可边界** | [`references/external_skills_synthesis.md`](references/external_skills_synthesis.md) | 外部开源科研绘图技能方法论提炼、许可边界（零代码复制）与采纳台账 |
| **看多面板自由拼接范例（定量行 / 示意图主导复合图）** | [`examples/compose_atomic.py`](examples/compose_atomic.py) · [`examples/compose_schematic_composite.py`](examples/compose_schematic_composite.py) | 40–50 行即跑即改的数据驱动多面板组合示范 |
| **新项目脚手架 / 重建画廊 / 行为评测集** | [`templates/t0_skeleton.py`](templates/t0_skeleton.py) · [`templates/make_gallery.py`](templates/make_gallery.py) · [`evals/evals.json`](evals/evals.json) | 标准 CLI、60 图（30×2）画廊与 2×3 风格展示页生成、16 条 Agent 行为评测用例 |

---

## 1. 动笔前先填 Figure Contract + 统计底线（放在 `fig_*()` 开头注释）

```text
Core conclusion : <1 sentence with an active verb: "Method X reduces Y by Z while preserving W">
Archetype       : quantitative row | landscape slices | schematic-led composite | small-multiple grid | single atomic
Venue & preset  : venue="acl"|"nature"|..., col="full"|"single", style="classic"|"modern", theme="warm"|"cool"|"white", font="cm"|"times"
Panel map       : (a) <unique Q1> | (b) <unique Q2> | (c) <unique Q3>
Hero & ref (†)  : hero = style.BLUE/BLUES | baselines = style.REDS/GRAY | isolated ref (†) excluded from means
Stats minimum   : n=<count>, replicates=<seeds/folds/bio>, center/spread=<median+IQR | mean±95% CI>, test+correction=<...>
Source data     : <Table X / data_*.py / CSV / NPZ / synthetic toy>  (multi-figure papers: keep raw arrays in data_*.py!)
Reviewer risk   : <1 concrete objection this layout pre-empts>
```

### 4 行多面板反冗余自查（每格必须回答唯一问题）

| 常见冗余陷阱 | 典型误用 | 本库正确替代 |
|---|---|---|
| **绝对值 + 绝对值** | 堆叠百分比柱 + 同一张百分比热力图 | 保留 `T36` 堆叠柱，热力图改发散 Z-score 或 `% Gain`（`T13` / `T41`） |
| **父图子集重复** | 单类排行柱重复拆出左图的一列 | 改关系/发现图：`T43` 火山图、`T34` 帕累托或 `T13` 散点 |
| **双相关排行柱** | 两张柱状图排高度相关的两指标 | 合并为 `T41` 基准热力表、`T42` 二维气泡矩阵或 `T47` 双 Y 权衡曲线 |
| **同数据换壳** | 饼图 + 堆叠柱画同一份构成 | 严禁饼图；`T36` 搭配 `T44` 双向发散柱或 `T31` 雨云图 |

---

## 2. 选图路由表：科学问题 → 模板（`T1`–`T60`）

完整 10 大类决策树与额外轻量原语见 [`references/chart_type_atlas.md`](references/chart_type_atlas.md)。

### A. 22 张核心编辑与 2D/3D 损失地形模板（`T1`–`T22`，完整保留上游编号）

| 数据形状 / 科学问题 | 图型 | 模板 |
|---|---|---|
| 噪声训练曲线 + 滑动均值 / 最优点 / log-log 趋势 | 1×3 曲线行 | [`T1`](templates/t1_curve_row.py) |
| 两模型线性插值 loss（收益 vs barrier） | 弦线插值填充图 | [`T2`](templates/t2_interp.py) |
| 2D loss 地形 + 轨迹平均点 + 对齐折线 | 等比例地形图同行 | [`T3`](templates/t3_landscape_row.py) |
| 干预前后配对变化（密集端点排斥标签） | 配对斜率图 | [`T4`](templates/t4_slope.py) |
| 重画论文表（同族柱 + 检查点折线） | 柱状 + 基线折线 | [`T5`](templates/t5_paper_numbers.py) |
| 有序少量类别 + 远距离参考点 | 棒棒糖 + 断轴点图 | [`T6`](templates/t6_lollipop_broken.py) |
| 学习率调度、窗口与分支 | 共享 y 调度示意 | [`T7`](templates/t7_schedule.py) |
| 若干层假设/结论的证据状态 | 分层证据状态条 | [`T8`](templates/t8_layers.py) |
| 跨多数量级的正值类别（分区） | 对数类别点图 | [`T9`](templates/t9_category_log.py) |
| 闭式理论解与噪声模拟对照 | 理论虚线 + 误差棒 | [`T10`](templates/t10_theory_vs_sim.py) |
| 分段阶梯函数 + log-log 残差收敛 | 阶梯图 + 右 y 轴 | [`T11`](templates/t11_step_and_compare.py) |
| $N$ 方法 × $M$ 基准 + 单指标排名 | 分组柱 + 排行榜 | [`T12`](templates/t12_grouped_bars.py) |
| 矩阵（层×设置 / 差值）+ 二维相关 | 纯矢量热力图 + 散点 | [`T13`](templates/t13_heatmap_scatter.py) |
| 同一超参扫描下的反向收益与显式分母占比 | 反向趋势双面板（CSV） | [`T14`](templates/t14_gain_and_share.py) |
| 包含/参与矩阵 + 行均值更新权重阶梯 | 矩阵 + 阶梯图 | [`T15`](templates/t15_update_weights.py) |
| 正误差分解堆叠柱 + 独立重加权距离界 | 误差分解与界（CSV） | [`T16`](templates/t16_gap_and_bound.py) |
| 多组同轴趋势 + log-log 缩放律拟合 | 分组趋势 + 缩放律（CSV） | [`T17`](templates/t17_scaling_laws.py) |
| 两张正交参数空间损失切片并排等高线（同一色标） | 2D 正交双切片（NPZ） | [`T18`](templates/t18_orthogonal_slices.py) |
| 三维参数子空间两条相交损失切片 + 交线校验 | 3D 相交双切片（NPZ） | [`T19`](templates/t19_dual_slice_3d.py) |
| 单张损失网格同时给 2D 等高线俯视 + 3D 高度曲面 | 等高线 + 3D 曲面（NPZ） | [`T20`](templates/t20_loss_surface.py) |
| 对称 / 非对称河谷剖面与斜视机制概念图 | 无框河谷机制示意 | [`T21`](templates/t21_valley_schematic.py) |
| 因子交叉曲线 + 各方法采样峰值对照 | 因子交叉 + 峰值（CSV） | [`T22`](templates/t22_crossover_and_peaks.py) |

### B. 38 张原子、机理与诊断模板（`T23`–`T60`，核心原语均可单用或自由组合）

| 科学问题 / 图型 | 模板 | 核心 `figkit` 原语 |
|---|---|---|
| 多模型双段区间矩阵 + 分组底纹 + 汇总 + `†` 参照 | [`T23`](templates/t23_dumbbell_matrix.py) | `charts.dumbbell_matrix()` |
| 低秩/预算恢复曲线 + IQR + 平台期 + `traces`/`events` + `†` | [`T24`](templates/t24_lowrank_recovery.py) | `charts.recovery_curves()` |
| 左右占比重分配（纯矢量三次贝塞尔流带） | [`T25`](templates/t25_alluvial_ribbon.py) | `charts.alluvial_ribbon()` |
| 双竞争状态 X 型交叉反馈曲线 + 交点标注 | [`T26`](templates/t26_crossing_feedback.py) | `charts.crossing_curves()` |
| 跨零点正负极性翻转 CI 哑铃 + `†` 参照 | [`T27`](templates/t27_polarity_dumbbell.py) | `charts.polarity_dumbbell()` |
| 单位正方形概率乘积分解 $P = M \times q$ | [`T28`](templates/t28_area_product.py) | `charts.area_product_panel()` |
| 多轨迹离散状态占有矢量栅格（`broken_barh`） | [`T29`](templates/t29_trajectory_raster.py) | `charts.state_raster()` |
| 淡色个体配对轨迹 + 粗组均值斜率 | [`T30`](templates/t30_paired_group_slope.py) | `charts.group_slope()` |
| 分布雨云/小提琴/箱线图 + p 值显著性括号 | [`T31`](templates/t31_raincloud_sig.py) | `charts.raincloud(mode=)`, `sig_bracket()`, `p_stars()` |
| 子组效应量 95% CI 森林图（线性/对数 HR/OR + `†`） | [`T32`](templates/t32_forest_ci.py) | `charts.forest_plot(log_x=, show_values=)` |
| ≥5 异构基准多维能力雷达（可选逐轴刻度 + `†`） | [`T33`](templates/t33_radar_profile.py) | `charts.radar_axes(show_spoke_ticks=)`, `radar_plot()` |
| 效率-精度帕累托前沿 + 被支配区 + `†` 参照 | [`T34`](templates/t34_pareto_frontier.py) | `charts.pareto_frontier()` |
| 透明度递增组件消融柱 + `−Δ` 降幅箭（竖/横排） | [`T35`](templates/t35_ablation_deltas.py) | `charts.ablation_deltas(yerr=, orient=)` |
| 打印安全（色阶+底纹 `hatch`）100% 堆叠构成 | [`T36`](templates/t36_hatched_composition.py) | `charts.stacked_composition()`, `hatch_legend_handles()` |
| ROC / PR 判别曲线 + 95% CI + AUC + `†` 参照 | [`T37`](templates/t37_roc_pr_curves.py) | `charts.roc_panel()` |
| 置信度校准可靠性图 + ECE 误差阴影 | [`T38`](templates/t38_calibration_reliability.py) | `charts.calibration_panel()` |
| 纯矢量 `pcolormesh` 混淆矩阵 + 可选 `(n=...)` 边际合计 | [`T39`](templates/t39_confusion_matrix.py) | `charts.confusion_matrix(show_margins=)` |
| 确定性纯矢量 ML 方法管线 / 架构框图 | [`T40`](templates/t40_method_schematic.py) | `schematics.*`（含 `tensor_stack`, `trapezoid_box`, `mlp_icon` 等） |
| 按列独立归一化双极性（`↑`/`↓`）基准热力表 + `% Gain` 行 | [`T41`](templates/t41_benchmark_heatmap.py) | `charts.benchmark_heatmap()` |
| 二维气泡/点矩阵（面积=频次/显著性 + 颜色=效应量） | [`T42`](templates/t42_dot_matrix.py) | `charts.dot_matrix()` |
| 差异分析火山图（$\log_2$ FC vs $-\log_{10} p$ + 排斥 top-$k$） | [`T43`](templates/t43_volcano_plot.py) | `charts.volcano_plot()` |
| 双向发散差值柱（显式 `0` 轴左右/上下 `+/−` 柱） | [`T44`](templates/t44_diverging_bars.py) | `charts.diverging_bars()` |
| 山脊密度图（4–12 有序层/epoch/队列重叠 KDE） | [`T45`](templates/t45_ridgeline_density.py) | `charts.ridgeline()` |
| 里程碑事件堆叠面积时间线（底纹累计 / 100% / 流图） | [`T46`](templates/t46_event_area_timeline.py) | `charts.stacked_area()` |
| 双 Y 权衡曲线（WCAG 色锁 `twinx()` + 容差带/顶栏读数） | [`T47`](templates/t47_dual_y_tradeoff.py) | `charts.dual_y_curves()` |
| Kaplan-Meier 阶梯生存/留存曲线 + 95% CI + 删失 + $p$ | [`T48`](templates/t48_survival_km.py) | `charts.km_survival()` |
| 2D 纯 NumPy 双流形 KDE 等高线 + 目标路径 vs 捷径 | [`T49`](templates/t49_manifold_schematic.py) | `schematics.manifold_contour()` |
| 确定性矢量实验 / 训练协议时间线 + 阶段括号 | [`T50`](templates/t50_protocol_timeline.py) | `schematics.protocol_timeline()` |
| 三维斜投分层概率演化瀑布图（双序列矢量渐变 + `FPCL`/`FJC` + 阶段轨 + ✓/✗ 气泡） | [`T51`](templates/t51_perspective_ridge_waterfall.py) | `charts.ridge_waterfall_3d()` |
| 焦点凸显多族峰 KDE + 浅底分组趋势柱 + 浅底分组小提琴与范围带 | [`T52`](templates/t52_peak_kde_grouped_summary.py) | `charts.peak_kde_curves()`, `grouped_trend_bars()`, `grouped_violin_band()` |
| 斜投 3D 线性子空间平面 + 正交垂线投影 + 算子弧线 | [`T53`](templates/t53_subspace_projection.py) | `schematics.subspace_projection()` |
| 多模型 × 多任务双行成对水平条矩阵 + 阈值竖线 + `†` 参照行 | [`T54`](templates/t54_paired_bar_matrix.py) | `charts.paired_bar_matrix()` |
| 配对轨迹分叉曲线（阴影差值带 + 关键检查点 `Δ` 标注） | [`T55`](templates/t55_paired_divergence.py) | `charts.paired_divergence()` |
| 多组分分解堆叠水平柱（右端总计 + WCAG 自适应段内值） | [`T56`](templates/t56_component_bars.py) | `charts.component_bars()` |
| 阈值分区一维蜂群散点（背景门槛区 + 通过率统计） | [`T57`](templates/t57_threshold_swarm.py) | `charts.threshold_swarm()` |
| 细轨基准对比条（近零提示、随机基线竖标 + 多组横排） | [`T58`](templates/t58_benchmark_tracks.py) | `charts.benchmark_tracks()` |
| 干预前后有向变化图（空心起点 → 实心终点 + `±Δ` 端点标注） | [`T59`](templates/t59_directed_change.py) | `charts.directed_change()` |
| **2×2 共享深度多层诊断 + `symlog` 次优差距（含 `<->` 差距箭）** | **[`T60`](templates/t60_layer_diagnostics.py)** | `charts.symlog_gap_panel()` |

> **额外轻量直调原语**（已导出并单测，无需单独模板）：`charts.bar_strip()`（均值柱+原始重复点）、`charts.waterfall_bars()`（桥接/排序瀑布柱）、`charts.cluster_scatter()`（2D 聚类散点+质心直标+ROI 门控框）、`schematics.density_shift()`（1D 分布偏移与 `<->` 散度间距）。

---

## 3. `figkit` v0.8.0 完整 API 速查（109 个顶层导出 = `__version__` + 7 子模块 + 101 公开符号）

### 3.1 风格家族、底色主题、字体、栏宽与布局助手（`figkit.style` & `figkit.qa`，20 顶层符号）

- **双风格 × 三底色预设**：`style.apply(theme="warm", venue=None, font="cm", *, style=None)`
  - `style`: `"classic"`（默认，4 边封闭边框 + 饱和编辑色）或 `"modern"`（去除上/右脊线 + Brewing 低眩光学术色盘）；另导出 `style.STYLES = ("classic", "modern")` 与实时 `style.STYLE`。
  - `theme`: `"warm"` / `"cool"` / `"white"`，也支持简写 `"classic_warm"`..`"modern_white"`（冲突前缀抛 `ValueError`）；6 套预设均含专属 `landscape_stops` 与 `valley_fill`。
  - `font`: `"cm"`（默认 `cmr10` + `STIXGeneral`，不开 `usetex`）或 `"times"`（`Times New Roman` + `stix`）。
- **9 套精确栏宽 `VENUE_W`**（单栏, 通栏 in）：`neurips`/`iclr` `(5.5, 5.5)` · `icml` `(3.25, 6.75)` · `acl`/`emnlp` `(3.03, 6.3)` · `aaai` `(3.3, 6.975)` · `cvpr` `(3.25, 6.875)` · **`nature` `(3.50, 7.20)`**（89/183 mm）· **`science` `(3.35, 7.20)`**（85/183 mm）；博客默认 `FULL_W=7.0` / `HALF_W=3.4`。
- **核心与布局助手**：`STYLES`、`STYLE`、`THEMES`、`VENUE_W`、`apply()`、`palette()`、`venue_width()`、`figsize()`、`tint_cmap(color=None)`、`diverging_cmap()`、`contrast_text()`、`no_grid()`、`align_xlabels()`、`check_row()`、`break_marks()`、`bb()`、`infobox()`、`dot()`、`hollow_dot()`、`halo()`、`repel(vals, min_gap, bounds=None)`、`shade_interp()`、`r_half()`、`fmt_num()`、`fmt_pct()`、`label_values(..., yerr=None, align_y=None, log_mult=1.18)`、`outer_labels_only(axes, xlabel=None, ylabel=None)`、`bottom_legend(fig, handles=None, labels=None, *, ncol=None, y=-0.02)`、`add_ref_band(ax, lo, hi, *, orientation="h", label=None)`、`group_brackets(ax, groups, *, y=-0.16)`、`save(...)`（含 3D 旋转轴标签裁边保护）、`audit_figure(...)`、`wcag_contrast_ratio(...)`、`check_wcag_texts(...)`、`mpl_text_overlaps(...)`、`pdf_audit(...)`、`render_print_sim(...)`。

### 3.2 `figkit.charts`（44 个函数，全部顶层导出）
`dumbbell_matrix` · `recovery_curves`（+ `traces`, `events`）· `alluvial_ribbon` · `crossing_curves` · `polarity_dumbbell` · `area_product_panel` · `state_raster` · `group_slope` · `p_stars` · `sig_bracket` · `raincloud`（+ `mode="raincloud"|"violin"|"box"|"strip"`）· `forest_plot`（+ `log_x`, `show_values`, `fmt_nd`）· `radar_axes`（+ `show_spoke_ticks`）· `radar_plot` · `pareto_frontier` · `ablation_deltas`（+ `yerr`, `orient="v"|"h"`）· `stacked_composition` · `roc_panel` · `calibration_panel` · `confusion_matrix`（+ `show_margins`）· `legend_panel` · `hatch_legend_handles` · `benchmark_heatmap` · `dot_matrix` · `volcano_plot` · `diverging_bars` · `ridgeline` · `stacked_area` · `dual_y_curves` · `km_survival` · `bar_strip` · `waterfall_bars` · `cluster_scatter` · `ridge_waterfall_3d` · `peak_kde_curves` · `grouped_trend_bars` · `grouped_violin_band` · `paired_bar_matrix` · `paired_divergence` · `component_bars` · `threshold_swarm` · `benchmark_tracks` · `directed_change` · **`symlog_gap_panel`**。

### 3.3 `figkit.schematics`（16 个纯矢量原语，全部顶层导出）
`setup_canvas` · `stage_band` · `flow_box` · `flow_node` · `flow_arrow` · `tensor_stack` · `manifold_contour` · `protocol_timeline` · `density_shift` · `trapezoid_box` · `mlp_icon` · `feature_bar` · `matrix_icon` · `token_strip` · `roi_frame` · `subspace_projection`。

### 3.4 `figkit.landscape`（5 个 2D/3D 损失地形原语，全部顶层导出）
`loss_scale(*fields, bands=12)`（自动读当前 6 预设 `landscape_stops`）· `check_slices(x, y, z, xy, yz, cut, *, atol)`（交线一致性校验）· `contour_map(ax, x, y, values, scale)`（等比例俯视等高线）· `camera(ax, *, elev=29, azim=-138)`（正交相机）· `dual_slices(ax, x, y, z, xy, yz, cut, scale, *, atol)`（3D 相交双切片，手控深度序）。详见 [`references/landscapes.md`](references/landscapes.md)。

### 3.5 `figkit.io` & `figkit.registry`（16 个数据适配与统一渲染原语，全部顶层导出）
- **`figkit.io`（10 个）**：`json_ready` · `load_csv_columns` · `load_csv_groups` · `load_csv_matrix` · `load_data`（`.json`/`.npz`/`.csv`/`.tsv`）· `save_data` · `merge_data`（递归合并 + `"_replace": True`）· `validate_data` · `adapt_template_data` · `format_schema`。
- **`figkit.registry`（6 个）**：`list_templates(family=None)` · `get_template(name)` · `template_schema(name)` · `template_default_data(name)` · `dump_template_data(name, path=None)` · `render_template(name, *, data=None, style="classic", theme="warm", font="cm", venue=None, out_dir="figs", stem=None, svg=True, audit=False, print_sim=False, check_wcag=None, strict=None)`。

> **关键防撞提示**：
> - `dual_y_curves(..., top_readouts=...)`：务必传 `legend_loc="lower right"`（或 `"lower left"`）避开顶栏读数。
> - `dot_matrix(..., show_size_legend=True)`：气泡大小图例位于轴上方（`bbox_to_anchor=(0.5, 1.02)`），上方留白或省略面板标题以免相撞。
> - `group_brackets(...)`：与 `xlabel` 同时使用时将 `ax.xaxis.labelpad` 设为约 `22`。
> - `grouped_trend_bars` / `grouped_violin_band`：单格 ≥7 个 45° 旋转模型刻度且开启严格 bbox 质检时，每格留足 `2.4+` in 宽（参考 `T52` 上 1 下 2 布局）。
> - `modern` 风格下需要区分两条暖色系列时（如 `T16` 堆叠误差或 `T60` 面板 (d)）：因 `style.ORANGE == style.RED`（`#B64C20`），用 `style.GOLD` / `style.GOLD_DEEP` 与 `style.RED` / `style.ORANGE_DEEP` 区分（`charts.symlog_gap_panel()` 已自动内置该 6 预设安全色序）。

---

## 4. 颜色语义、双风格调色板与实时取色规范

> **实时取色铁律**：`style.apply(theme, ..., style=...)` 就地更新 `REDS` / `BLUES` / `CYCLE` / `THEME` 并刷新所有 `style.<COLOR>` 全局变量与 `style.STYLE`。**永远在 `style.apply()` 之后读取 `style.BLUE` / `style.RED` / `style.INK` / `style.palette()`**，严禁在文件顶部缓存静态标量！

| 语义角色 | `classic` 风格（`warm` / `cool` / `white`） | `modern` 风格（`white` / `warm` / `cool`，Brewing 色盘） | 用途 |
|---|---|---|---|
| Canvas / Grid / Spines | `#eee7dd` / `#eaeaf2` / `#ffffff`；全 4 边黑框（`white` 格线 `#dce4ee`、框 `#222222`） | `#ffffff` / `#f7f3ec` / `#f1f5f9`；开上/右脊线，柔和灰蓝/暖褐格线 | 面板底色、网格与轴框 |
| `INK` / `INK2` / `GRAY` | `#262626` / `#5a5650` / `#8c8780` | `#172E45` / `#52677C` / `#7490A9` | 主文字 / 次文字 / 弱化系列 |
| `BLUES`（`[0]/[1]/[2]`） | `#91b4ee` / `#3879e0`（`classic_white`: `#2466d6`）/ `#154084` | `#8BB4DC` / `#215D9C` / `#13365C` | 本文方法家族（小→中→大 / 浅→深）、收益、主路径 |
| `REDS`（`[0]/[1]/[2]`） | `#f5957f` / `#d83611` / `#711c09` | `#E69B79` / `#B64C20` / `#7A280A` | 基线家族、barrier、早期、反馈/降幅 |
| 多系列 `CYCLE` | `#3879e0`（`white`: `#2466d6`）/ `#d83611` / `#1f8a80` / `#7a5ca8` / `#c48a1d` / `#6f7782` | `#215D9C` / `#B64C20` / `#03776F` / `#7852A0` / `#C08A1E` / `#6D7F91` | ≥3 独立系列、流带、堆叠、点阵 |

- **同族色阶优先原则（Unified Method-Family Hue Ramp）**：比较同一系列的多个规模/变体（如 `Tiny / Base / Large` 对照 `Baseline-S / M / L`）时，优先用**同族明度梯度**（如 `style.BLUES[0..2]` vs `style.REDS[0..2]` / `style.SLATE`）而非 6 种互不相干的饱和彩虹色；把最饱和的红/绿留给有向 `Δ` 标记。
- **色盲与灰度冗余**：>2 条线叠加线型/marker；堆叠/消融叠加 `hatch`；带文字彩色箭头用 `[2]` 深阶色保 WCAG AA；禁用 jet/rainbow。

---

## 5. 对齐、数据分离与交付前 QA 门禁

1. **对齐硬规则**：同行上下边齐平（等比例轴同行时普通轴 `set_box_aspect(1)`，colorbar 用 `inset_axes` 或独立 `cax`）；保存前调 `style.align_xlabels(fig, axes)` 与 `style.check_row(fig, axes)`，要求 `0.0 pt`（容差 ≤ 1 pt）。
2. **数据与绘图分离**：多图论文工程建议把原始实验数组集中放在 `data_*.py` 或 `.json`/`.npz`/`.csv`（支持 `figkit.io` 统一加载），呈现数字写入 `STATS`，通过 `style.r_half()` / `fmt_num()` / `fmt_pct()`（`ROUND_HALF_UP` + 真减号 `−`，消 `-0.0`）确保与论文表格逐位一致。
3. **双引擎 QA 硬门禁（含 3D 保护）**：运行 `--audit`（或 `style.save(..., svg=True, audit=True, venue=..., check_wcag=True, strict=True)`），核查全部归零：`mpl_text_overlaps == 0`、`pdf_span_overlaps == 0`、`clipped_words == 0`、`type3_fonts == 0`、`raster_images == 0`（除非显式 `allow_raster=True`）、`wcag_violation_count == 0`（AA ≥ 4.5:1）、`min_printed_pt >= 6.3`、SVG 文本可编辑无转曲；3D 旋转轴标签由 `style.save()` 自动纳入 `bbox_extra_artists`。
4. **人工验图与图注**：逐张 Read 渲染 PNG（及 `*_print.png`）；图注首句交代“图内容 + 核心结论”，再逐面板 `(a)(b)(c)` 说明视觉编码、统计口径（$n$、重复、检验/校正）与数据来源，不写“图 X 展示了……”。

---

## Credits

- 视觉编辑体系参考 Hägele et al. 2024（arXiv 2405.18392）与 Song et al. 2025（arXiv 2507.09846）；`T60` 视觉结构参考 Guo et al., *IF-Merge*（arXiv 2612.32898）Fig. 2。
- `references/diagrams.md` 六段提示结构与部分选图/可访问性规则经由上游改编自 Orchestra Research 的 `academic-plotting`（MIT），见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- 图型图谱、原子原语与技能架构综合参考了 `lex8777/nature-skill`（`skills/nature-figure`，MIT）与 `ChenLiu-1996/figures4papers`（CC BY-NC 4.0，仅研究方法论、零代码复制），详见 [`references/external_skills_synthesis.md`](references/external_skills_synthesis.md)。
