# 架构图、方法流程图与概念示意图（v0.4）

[返回使用说明](../README.md) · [SKILL.md](../SKILL.md) · [图型图谱](chart_type_atlas.md) · [外部 Skill 综合分析](external_skills_synthesis.md)

先列节点、输入输出和箭头，再决定工具与布局。**凡是能用确定性矢量代码表达的管线、模块框图、张量堆叠、实验时间线、1D 分布偏移与 2D 流形概念图，一律优先用本库 `figkit.schematics` 在 Matplotlib 内直接生成**——天然继承 `warm` / `cool` / Brewing `white` 三套主题配色、Computer Modern（或可选 `--font times`）排版、精确 ML / Nature / Science 栏宽，并直接通过 `figkit/qa.py` 的重叠、裁剪与 WCAG AA 双引擎质检。

| 示意图类型 | 首选工具 | 本库模板 / 参考 |
|---|---|---|
| 训练进度、学习率调度、窗口分叉 | Matplotlib 数据坐标 | [`T7`](../templates/t7_schedule.py) |
| 分层结论、证据状态矩阵 | Matplotlib 状态条 | [`T8`](../templates/t8_layers.py) |
| **方法管线、编码器-解码器、MLP、张量堆叠、相似度矩阵块、反馈回路** | **`figkit.schematics`（确定性纯矢量 Matplotlib）** | **[`T40`](../templates/t40_method_schematic.py) + 本文 §2** |
| **2D 双流形 KDE 等高线 + 跨流形轨迹 vs 捷径概念图** | **`schematics.manifold_contour()`** | **[`T49`](../templates/t49_manifold_schematic.py) + 本文 §2.2** |
| **实验 / 临床 / 多阶段训练协议时间线（带阶段括号）** | **`schematics.protocol_timeline()`** | **[`T50`](../templates/t50_protocol_timeline.py) + 本文 §2.2** |
| **1D 分布偏移与 `<->` 散度/收益间距概念图** | **`schematics.density_shift()`** | **本文 §2.2** |
| **Schematic-Led Composite（上层示意图 + 下层定量验证）** | **`GridSpec` + `figkit.schematics` + `figkit.charts`** | **[`examples/compose_schematic_composite.py`](../examples/compose_schematic_composite.py) + 本文 §1** |
| 需要与 LaTeX 正文完全同字体、复杂数学公式嵌套的框图 | TikZ（可编译 `.tex`） | 本文 §3 |
| 动手前快速校验拓扑与环路 | Mermaid 草图 | 本文 §4 |
| 概念插画、三维机理草图或自由视觉探索 | 六段式 Gemini / 图像提示词 | 本文 §5 |
| Brewing 白底低眩光 5 色冷灰蓝映射（TikZ / 外部工具） | Brewing 白底色表 | 本文 §6 |

---

## 1. 先从正文定结构与 Schematic-Led Composite 层次

1. **节点表与边表**：把论文里的模块和阶段列成节点表，逐个核对大小写、符号与缩写。每条连线写清起点、终点、传递张量/语义和触发条件；主路径用实线（`style.BLUES[2]` 或 `style.INK`），反馈/重试/回退路径用虚线（`style.REDS[2]`），双向关系拆成两条清晰标注的箭头。
2. **Schematic-Led Composite（示意图主导复合图，见 [`examples/compose_schematic_composite.py`](../examples/compose_schematic_composite.py)）**：
   - 取自 `nature-figure` 2026 *Nature* 样本的核心规律：当方法流程或实验协议作为全图“主角”时，让上方/左侧示意图占据 **45%–60%** 的画布面积（如 `GridSpec(2, 2, height_ratios=[0.95, 1.0])`），下方放置 2–3 个较紧凑、低饱和度的原子定量面板（如 `volcano_plot` + `diverging_bars`）。
   - **跨面板同色锁定**：示意图中的模块/阶段色（`style.BLUE` 主方法、`style.RED` 基线/对照、`style.TEAL` 辅助通道）必须在下方所有数据面板中保持完全一致；局部放大区全图统一用 `schematics.roi_frame()` 虚线框。
3. **双栏概念图（取自 `figures4papers` 概念图规律）**：
   - 将 `schematics.density_shift()`（1D 分布偏移与 `<->` 收益间距）与 `schematics.manifold_contour()`（2D 流形等高线与跨流形轨迹）并排在 `plt.subplots(1, 2)` 中，零外部矢量编辑器即可产出顶会概念图。

---

## 2. 确定性矢量示意图完整原语：`figkit.schematics`（15 个原语，v0.4）

[`figkit/schematics.py`](../figkit/schematics.py) 的全部 15 个原语自动跟随 `style.apply(theme, venue, font)` 动态调色板，零光栅图像（`0` raster），且所有盒/块/图标均返回统一锚点字典 `{"left", "right", "top", "bottom", "center", "bounds", "patch"}`（`flow_node` 除 `bounds` 外相同）。

### 2.1 画布、容器、框图与 ML 架构图标原语（支撑 [`T40`](../templates/t40_method_schematic.py)）

| 原语函数 | 作用与核心参数 |
|---|---|
| `setup_canvas(ax, xlim=(0.0, 10.0), ylim=(0.0, 4.0), *, facecolor=None, frame=False, equal=True)` | 清空坐标轴刻度与网格，建立干净的矢量示意图坐标系 |
| `stage_band(ax, x, y, w, h, title=None, *, fc=None, ec=None, ls="--", lw=0.8, radius=0.14, title_fontsize=7.5, zorder=1) -> dict` | 虚线圆角阶段容器（自动用 `THEME["region_alt"]`，返回锚点字典） |
| `flow_box(ax, x, y, w, h, text, *, subtext=None, fc=None, ec=None, text_color=None, lw=0.95, radius=0.14, fontsize=8.0, sub_fontsize=6.8, fontweight="normal", zorder=3) -> dict` | 圆角模块框 + 可选副标题 + 自动 WCAG 文字色，返回锚点字典 |
| `flow_node(ax, x, y, text, *, radius=0.22, fc=None, ec=None, text_color=None, lw=0.9, fontsize=8.0, zorder=4) -> dict` | 圆形算子/汇总节点（`+`、`×`、路由点），返回锚点字典 |
| `tensor_stack(ax, x, y, w, h, *, n=3, dx=0.14, dy=0.11, fc=None, ec=None, label="", text_color=None, lw=0.85, radius=0.12, fontsize=7.5, fontweight="bold", zorder=3) -> dict` | 层叠张量 / 多头 / 多层卡片，返回锚点字典 |
| `trapezoid_box(ax, x, y, w, h, text, *, direction="narrow_right", taper=0.22, fc=None, ec=None, text_color=None, lw=0.95, fontsize=7.6, fontweight="normal", zorder=3) -> dict` | **梯形编码器 / 解码器 / 投影器块**（`direction`: `"narrow_right"` / `"widen_right"` / `"narrow_up"` / `"widen_up"`） |
| `mlp_icon(ax, x, y, w, h, layers=(3, 4, 3), *, fc=None, ec=None, edge_color=None, node_r=None, label=None, fontsize=6.8, zorder=3) -> dict` | **紧凑全连接 MLP 网络图标**（逐层连线 + 圆节点 + 可选底标） |
| `feature_bar(ax, x, y, w, h, segments=4, *, colors=None, orient="v", ec=None, label=None, fontsize=6.8, zorder=3) -> dict` | **多段彩色拼接特征向量条**（`orient="v"|"h"`） |
| `matrix_icon(ax, x, y, w, h, matrix=None, *, cmap=None, ec=None, label=None, fontsize=6.8, zorder=3) -> dict` | **纯矢量微型相似度 / 目标矩阵损失块**（矩形拼块，`0` 光栅） |
| `token_strip(ax, x, y, w, h, tokens, *, fc=None, ec=None, highlight_idx=None, fontsize=6.8, zorder=3) -> dict` | **水平 Token 序列条**（支持 `highlight_idx` 高亮关键 token） |
| `roi_frame(ax, x, y, w, h, *, label=None, ec=None, lw=1.0, ls="--", fontsize=6.8, zorder=5) -> dict` | **虚线 ROI 局部放大/重点高亮框** |
| `flow_arrow(ax, start, end, *, label=None, color=None, lw=1.0, ls="-", rad=0.0, arrowstyle="-|>", mutation_scale=10.0, label_offset=(0.0, 0.16), fontsize=7.0, zorder=4)` | 连接任意两个锚点；`rad != 0` 自动绘制弯曲残差/反馈箭弧与带底衬标签 |

### 2.2 概念流形、分布偏移与协议时间线原语（支撑 [`T49`](../templates/t49_manifold_schematic.py) 与 [`T50`](../templates/t50_protocol_timeline.py)）

| 原语函数 | 作用与核心参数 |
|---|---|
| `manifold_contour(ax, clouds, *, labels=None, colors=None, trajectory=None, shortcut=None, milestones=None, levels=4, grid_n=60, fontsize=7.0) -> dict` | **2D 纯 NumPy 双流形 KDE 等高线** + 淡色点云 + 实线目标轨迹 vs 虚线捷径 + 星标里程碑（[`T49`](../templates/t49_manifold_schematic.py)） |
| `protocol_timeline(ax, stages, *, arrows=True, brackets=None, fontsize=7.2) -> dict` | **水平实验 / 临床 / 多阶段训练协议时间线**，支持高亮阶段与下方分组括号（[`T50`](../templates/t50_protocol_timeline.py)） |
| `density_shift(ax, x, curves, *, labels=None, gap_pair=None, colors=None, fill_alpha=0.22, fontsize=7.0) -> dict` | **1D 分布偏移概念图**（先验 / 对照 / 目标曲线 + `gap_pair=(x_star, idx_a, idx_b, label)` 绘制竖直 `<->` 散度/收益间距） |

### 2.3 最小可运行示例（ML 架构图标 + 锚点连线 + 三主题与自动 QA）

```python
import matplotlib.pyplot as plt
from figkit import style, schematics as sch

style.apply("white", venue="acl", font="cm")  # 也可切换 "warm" / "cool" 或 font="times"
fig, ax = plt.subplots(figsize=style.figsize(2.4, col="full"))

sch.setup_canvas(ax, xlim=(0.0, 11.2), ylim=(0.0, 3.8))
sch.stage_band(ax, 0.2, 0.25, 10.8, 3.25, title="Multimodal Alignment Pipeline")

tok = sch.token_strip(ax, 0.55, 1.65, 1.8, 0.65, ["x1", "x2", "x3"], highlight_idx=[1])
enc = sch.trapezoid_box(ax, 2.95, 1.42, 1.75, 1.10, "Encoder", direction="narrow_right")
mlp = sch.mlp_icon(ax, 5.40, 1.45, 1.45, 1.05, layers=(3, 4, 3), label="Adapter")
fb  = sch.feature_bar(ax, 7.50, 1.45, 0.45, 1.05, segments=4, label="z")
mat = sch.matrix_icon(ax, 8.65, 1.45, 1.55, 1.05, label="Sim loss")

sch.flow_arrow(ax, tok["right"], enc["left"])
sch.flow_arrow(ax, enc["right"], mlp["left"], label="h")
sch.flow_arrow(ax, mlp["right"], fb["left"], color=style.BLUES[2])
sch.flow_arrow(ax, fb["right"], mat["left"], label="proj", color=style.BLUES[2])
sch.flow_arrow(ax, mat["bottom"], mlp["bottom"], label="grad", color=style.REDS[2],
               ls="--", rad=0.28, label_offset=(0.0, -0.78))

style.save(fig, "fig_pipeline_v4", outdir="figs", svg=True, audit=True,
           venue="acl", check_wcag=True, strict=True, close=True)
```

> **锚点连线与对比度原则**：始终在 `style.apply(...)` 之后读取 `style.BLUE` / `style.BLUES[2]` / `style.REDS[2]`，并从 `box["right"]` / `box["bottom"]` 等锚点出发连线。带文字标签的彩色箭头请用深阶色 `style.BLUES[2]` / `style.REDS[2]`（或默认 `style.INK`），即可在 `warm` / `cool` / Brewing `white` 三套主题下稳定通过 WCAG AA（≥ 4.5:1）与 `--audit` 质检。

---

## 3. 可编译的 TikZ 示例

当论文要求框图直接用 LaTeX 编译并嵌入复杂公式时使用 TikZ。下面三条边分别表示传递计划、返回结果和请求修改。将代码保存为 `flow.tex`，在独立预览目录中运行 `pdflatex -halt-on-error flow.tex`（需安装 `standalone`、`tikz`、`arrows.meta`）。嵌入已有论文时将宏包和库声明移入导言区，正文保留配色定义和 `tikzpicture`。

```latex
\documentclass[border=4pt]{standalone}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
\begin{document}
\definecolor{fBlue}{HTML}{3879E0}
\definecolor{fRed}{HTML}{D83611}
\definecolor{fInk}{HTML}{262626}
\definecolor{fEdge}{HTML}{5A5650}
\definecolor{fFace}{HTML}{EEE7DD}
\definecolor{fFocus}{HTML}{FFFFFF}
\begin{tikzpicture}[
    box/.style={draw=fEdge, fill=fFace, rounded corners=3pt,
                minimum width=2.3cm, minimum height=0.85cm,
                font=\small, line width=0.75pt, text=fInk},
    labeltext/.style={font=\scriptsize, text=fInk},
    flow/.style={-{Stealth[length=4.5pt]}, line width=0.8pt, color=fEdge}
]
  \node[box] (a) at (0,0) {Planner};
  \node[box] (b) at (4,0) {Executor};
  \node[box, draw=fBlue, fill=fFocus, line width=1pt] (c) at (8,0) {Verifier};
  \draw[flow] (a) -- node[midway, above, labeltext] {task plan} (b);
  \draw[flow] (b) -- node[midway, above, labeltext] {results} (c);
  \draw[flow, dashed, color=fRed] (c.south) -- ++(0,-0.55)
       -| node[pos=0.25, below, labeltext] {revise} (a.south);
\end{tikzpicture}
\end{document}
```

配套 `cool` 时将 `fFace` 改成 `EAEAF2`；配套本库 Brewing `white` 主题时请直接使用第 6.2 节的 6 行 `\definecolor`。

---

## 4. 用 Mermaid 核对拓扑

动手写 `figkit.schematics` 或 TikZ 前，可用 Mermaid 快速核对节点与环路方向：

```mermaid
flowchart LR
    A[Planner] -->|task plan| B[Executor]
    B -->|results| C[Verifier]
    C -.->|revise| A
```

核对回路是否从 Verifier 回到 Planner（避免误连到 Executor），确认只有需要修改的结果走反馈路径，再按正文补充终止条件或最终输出。

---

## 5. 可选的图像草图提示（Gemini / 外部生成工具）

### 5.1 六段结构

仅在需要概念草图或非矢量插画时使用；所有数据曲线与精确数值标注仍必须由源数据代码绘制。外部服务只接收获准提供的材料。

1. **用途**：读者、目标栏宽、图中一句话结论和必须原样保留的术语。
2. **视觉风格**：从下方选一个风格块，整篇保持一致。
3. **配色**：列出背景、主路径、反馈路径和文字色，注明同色对象。
4. **布局**：列出每个节点的准确文字、相对位置、分组、尺寸和回路留白。
5. **连线**：逐条写明实线数据流、虚线反馈与箭头方向：

```text
ARROW 3   Verifier → Planner
Style     dashed, #D83611, thin stroke
Routing   below the main row with two right-angle turns
Label     "revise", below the center of the horizontal segment
Arrowhead small filled triangle at Planner
```

6. **约束**：术语原样保留，去掉图号、图注、水印和无关装饰；声明灰度可读性与印刷尺寸要求。

### 5.2 风格块

**H · House（本库暖色示意图）**

```text
Flat diagram on a white page with rounded section backgrounds #EEE7DD.
Use white component boxes, dark labels #262626 and medium gray connectors #5A5650.
Highlight the main path in blue #3879E0 and draw retry paths in dashed red #D83611.
Use regular Computer Modern style serif text and small filled arrowheads.
Keep labels clear of edges. Omit shadows, gradients and decorative icons.
```

配套本库 `white`（Brewing 低眩光白底调色板）或独立白底库 `research-figures-academic` 时使用第 6 节的 **W · Academic White**。以下 A–D 保留自上游草图风格，选择后需核对其颜色是否与稿件语义一致。

**A · 简笔画（Hand-drawn sketch）**
```
VISUAL STYLE — HAND-DRAWN SKETCH:
- Slightly irregular hand-drawn lines, like a thick felt-tip marker; wobbly but legible
- Warm off-white background #FAFAF7; soft watercolor-like washes:
  blue #D6E4F0, wheat #F5DEB3, sage #D4E6D4, lavender #E6DFF0
- Charcoal #2C2C2C borders 2–3px, slightly uneven; open hand-drawn arrowheads
- Small line-art doodle icons inside boxes (gear, lightbulb, magnifier) — NOT emoji, NOT clip art
- Rounded sans-serif text; overall a carefully drawn whiteboard, publication quality
```

**B · Modern Minimal**
```
VISUAL STYLE — MODERN MINIMAL:
- Crisp geometric shapes; desaturated section fills: slate #E8EDF2, sand #F5F0E8, mint #E8F2EE
- Boxes: 12px rounded corners, no border, float with a barely visible shadow (1px, 4px blur, 6% black)
- One accent per section, used sparingly: #2563EB, #059669, #D97706, #E11D48
- Thin 1.5px gray #6B7280 arrows, small dot at source, clean chevron at target
- Sans-serif; labels inside boxes; at least 24px whitespace between elements; no icons
```

**C · Illustrated Technical**
```
VISUAL STYLE — ILLUSTRATED TECHNICAL:
- Each component has a small meaningful line-art icon (single colour, 2px stroke, ~24px)
- Rounded rectangles with a 4px coloured LEFT strip; faint group tints behind related parts
- Curved bezier connections coloured by their source; main flows 3px, secondary 1px dashed
- Small badges on arrows ("×N", "optional"); section titles in small caps above each group
```

**D · Classic Accent Bar**
```
VISUAL STYLE — CLASSIC ACCENT BAR:
- Horizontal section bands stacked vertically, pale gray #F7F7F5 fill, 8px coloured left bar
- Content boxes: white fill, thin #DDDDDD border, 4px corners
- Section palette: blue #4A90D9, teal #5BA58B, amber #D4A252, slate #7B8794
- Arrows coloured by their source section; flat, zero decoration; works in grayscale
```

### 5.3 从草图到成图

逐项对照节点表和边表。若文字拼错、缺节点、箭头反向或数值有误，先在可编辑源文件中修正，再核查风格、布局、配色和灰度效果。交付 SVG 前确认文字、节点、连线均可独立选中，避免整页只有一张嵌入位图。

---

## 6. Brewing 白底调色板映射（本库 `theme="white"` 与 `research-figures-academic` 通用）

本库 `style.apply("white")` 与同级 [`research-figures-academic`](../../research-figures-academic/README.md) 共享同一套 Brewing 低眩光白底学术色盘。使用 `figkit.schematics` 时调用 `style.apply("white")` 会自动切换以下全部色值；使用 TikZ 或 AI 提示词时可直接参照本表：

### 6.1 配色映射

| 角色 | Hex | 用途 |
|---|---|---|
| Pure Canvas (`face`) | `#FFFFFF` | 纯白背景（禁止米色/灰底块铺满画布） |
| Primary Ink / Navy (`INK` / `NAVY`) | `#172E45` / `#193657` | 主文字、节点标题、坐标轴文字 |
| Muted Ink / Structural Line (`INK2` / `GRAY`) | `#52677C` / `#7490A9` | 次要标注、边框、普通数据流箭头 |
| Light Rule / Grid (`LIGHT` / `GRID`) | `#BFCFDD` / `#E3EBF2` | 分组虚线、细分隔线、浅网格 |
| Primary Method (`BLUE`) | `#215D9C`（浅底 `#DCE8F5` / 深字 `#13365C`） | 本文核心方法、主路径、关键结论 |
| Baseline / Feedback (`ORANGE` / `RED`) | `#B64C20`（浅底 `#F7E3D8` / 深字 `#7A280A`） | 对照基线、失败/重试/回退路径（配虚线） |
| Auxiliary / Native (`TEAL`) | `#03776F`（浅底 `#D6EEEA` / 深字 `#02524C`） | 辅助通道、原生读出、正向收益 |
| Secondary / Tuned (`PURPLE`) | `#7852A0`（浅底 `#ECE5F5` / 深字 `#4E3170`） | 对比变体、调优模块 |
| Highlight / Candidate (`GOLD`) | `#C08A1E`（浅底 `#FBF3DF` / 深字 `#78530A`） | 关键节点高亮（避免做浅底细文字色） |

### 6.2 TikZ 换色（Brewing `white`）

把第 3 节的六行 `\definecolor` 整段替换为以下定义（沿用 `fRed` 变量名表示焦橙色反馈流）：

```latex
\definecolor{fBlue}{HTML}{215D9C}
\definecolor{fRed}{HTML}{B64C20}
\definecolor{fInk}{HTML}{172E45}
\definecolor{fEdge}{HTML}{7490A9}
\definecolor{fFace}{HTML}{FFFFFF}
\definecolor{fFocus}{HTML}{DCE8F5}
```

### 6.3 W · Academic White（Brewing 白底提示词块）

```text
White #FFFFFF canvas and deep slate-navy #172E45 text in Computer Modern or Times serif.
Use a #7490A9 border on white components. Mark the proposed module with a
#215D9C outline and #DCE8F5 fill. Use solid slate connectors for ordinary flow,
dashed burnt-orange #B64C20 arrows for feedback, and short horizontal labels.
Keep optional teal #03776F and purple #7852A0 accents consistent across panels.
Separate labels from arrowheads and check readability at the target column width.
```

---

六段提示结构、A–D 风格块和连线描述经由上游 `research-figures` 改编自 Orchestra Research 的 `academic-plotting`（MIT），见[第三方说明](../THIRD_PARTY_NOTICES.md)。示意图主导复合图、协议时间线、流形概念图与 ML 图标原语的设计方法论参考自 `nature-figure`（MIT）与 `figures4papers`（CC BY-NC 4.0，仅研究方法论、零代码复制），详见[外部 Skill 综合分析](external_skills_synthesis.md)。
