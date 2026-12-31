# 损失地形与 3D 绘图规范（`figkit.landscape` v0.8.0）

[返回 README](../README.md) · [USAGE.md](../USAGE.md) · [SKILL.md](../SKILL.md) · [Chart Type Atlas](chart_type_atlas.md) · [Diagrams](diagrams.md)

先写清楚读者要从图上量什么。读位置、距离和等高线时优先给俯视图。需要解释轨迹如何离开平面，或损失沿哪个方向升高时，再补 3D 视图。

| 手头的证据 | 读图方式 | 模板 | 数据接口 |
|---|---|---|---|
| 合成河谷与窗口轨迹 | 观察路径弯曲和均值偏移 | [T3](../templates/t3_landscape_row.py) | `JSON / NPZ / dict` |
| 两张相交的损失网格 | 把底面和竖面并排展开，用同一色条读数 | [T18](../templates/t18_orthogonal_slices.py) | `NPZ / JSON / dict` |
| 两张网格和轨迹的三个参数坐标 | 三个轴都表示参数方向，颜色表示损失 | [T19](../templates/t19_dual_slice_3d.py) | `NPZ / JSON / dict` |
| 一张损失网格 | 两个参数方向构成底面，高度和颜色都表示损失 | [T20](../templates/t20_loss_surface.py) | `NPZ / JSON / dict` |
| 机制假设或手绘草图 | 无框剖面与斜视示意，明确标注 schematic | [T21](../templates/t21_valley_schematic.py) | `JSON / dict` |

仅有一条插值曲线时用 [T2](../templates/t2_interp.py)。两个正交切片只覆盖两个平面，切片外的体积没有采样。不要从路径或剖面补出一张声称实测的曲面。

---

## 1. 定义坐标和点

以同一个分叉点 O 为原点。一个常用构造是取 O 到退火终点 D 的单位方向为 $x$，将 O 到平均点 M 的向量扣除 $x$ 分量后归一化为 $y$。再取恒定步长末点 C 相对 M 的面外分量为 $z$。若要展示整段轨迹的主要摆动，也可以取去掉 $x$、$y$ 分量后的轨迹第一主成分，注明取样窗口与正向。

- 记录使用的参数集合、内积、归一化和方向的正负号。先检查各基向量的长度和两两内积。正交化后残差接近零时，改选有依据的方向或降为二维。
- 对每个 checkpoint 先减 O 再投影。保留未被基向量解释的残差范数。投影后的位置重合，仍可能对应不同的模型。
- 区分三个量，分别是原模型的评测值、投影坐标处的网格值、插值得到的估计值。标签给出数字时要说明是哪一种。平均模型的损失应在平均参数上评测，直接平均损失会改变问题。
- 如 [T18](../templates/t18_orthogonal_slices.py) 所示，底面固定在 $z = 0$，竖面固定在 $x = x(M)$。M 落在交线上。C 即使在三维子空间内，也只有在 $x(C) = x(M)$ 时才落在竖面上。图中用空心点或下标标明投影，图注交代整条投影轨迹。

| Classic 暖底 (`classic / warm`) | Modern 学术白底 (`modern / white`) |
|---|---|
| ![两个等比例切片 classic/warm](../templates/figs/t18_orthogonal_slices.png) | ![两个等比例切片 modern/white](../templates/figs/white/t18_orthogonal_slices.png) |

---

## 2. 接入真实网格（`.npz` / `.json` / Python `dict`）

[T18–T20 的合成数据](../templates/_landscape_demo.py)给出可以直接替换的字段。使用 [`figkit/landscape.py`](../figkit/landscape.py) 时，横轴索引在最后一维：

| 对象 | 约定 |
|---|---|
| `x, y, z` | 有限、严格递增的一维坐标。两张网格使用相同的 `y` 采样点 |
| `xy[i, j]` | 在 `(x[j], y[i], 0)` 评测，形状为 `(ny, nx)` |
| `yz[k, i]` | 在 `(cut, y[i], z[k])` 评测，形状为 `(nz, ny)` |
| `cut` | 竖面所在的 `x` 坐标。两张网格内部都要覆盖交线 |
| `path, decay, tail` | 按时间排序的三列坐标 `(n, 3)`。保留每个点的原始步数与投影残差 |

先核对两张网格使用的验证样本、分词、掩码、损失归约方式与单位。核对两个 `y` 数组的实际值。方阵转置后形状不变，需另取一个不在对角线上的已评测点检查索引方向。不要通过选择损失更低的转置方式来猜方向。

### 2.1 一行 CLI 直接把 `.npz` / `.json` 灌进 T18 / T19 / T20

`T18`、`T19`、`T20` 均实现了标准 `DATA_SCHEMA` / `adapt_data()` 接口，可直接通过 `--data grid.npz`（或 `.json`）替换实测网格并自动完成 6 预设换色与双引擎质检：

```bash
# 查看所需字段（x, y, z, xy, yz, cut, path, tail, decay, ...）
python -m figkit schema t19

# 把实测 .npz（含 x, y, z, xy, yz, cut 及可选轨迹数组）直接渲染为白底顶会版并严格质检
python -m figkit render t19 --data my_slices.npz --style modern --theme white --venue icml --name fig_slices --out-dir ./figs --audit
python -m figkit render t18 --data my_slices.npz --style classic --theme warm --audit
python -m figkit render t20 --data my_surface.npz --theme modern_cool --audit
```

### 2.2 一行 Python API 或直调 `figkit.landscape`

在 Python 中既可以用 `figkit.render_template()` 一行出图，也可以直接调用 [`figkit.landscape`](../figkit/landscape.py) 组合自定义 3D 视图：

```python
import numpy as np
import figkit

# 方式 A：一行渲染 T19（支持部分字段覆盖或传入 grid.npz 路径）
res = figkit.render_template(
    "t19",
    data="my_slices.npz",            # 或传入 dict(x=..., y=..., z=..., xy=..., yz=..., cut=...)
    style="modern",
    theme="white",
    venue="icml",
    out_dir="figs",
    stem="fig_dual_slices",
    audit=True,
)
```

```python
# 方式 B：直调 figkit.landscape（从仓库根目录运行；替换为实测数组即可）
import matplotlib.pyplot as plt
from figkit import landscape, style
from templates._landscape_demo import x, y, z, xy, yz, cut

style.apply("white", style="modern")   # 6 套预设均自动加载对应单调 landscape_stops
scale = landscape.loss_scale(xy, yz)
fig = plt.figure(figsize=(6.5, 4.8))
ax = fig.add_subplot(projection="3d", computed_zorder=False)
error = landscape.dual_slices(ax, x, y, z, xy, yz, cut, scale, atol=1e-12)
ax.set(xlabel="Direction x", ylabel="Direction y", zlabel="Direction z")
fig.colorbar(scale, cax=fig.add_axes([0.88, 0.25, 0.02, 0.5]), label="Loss (nats)")
print("Seam max absolute difference:", error)
style.save(fig, "slices", outdir="figs", svg=True, audit=True, close=True)
```

**交线检查**：`check_slices(..., atol=...)` 沿所有 `y` 比较两张网格在 `(cut, y, 0)` 的损失，记录最大绝对差。优先在采样时显式加入 `cut` 和零点。交线位于格点之间时，`check_slices` 分别沿 `x` 和 `z` 线性插值。此时用独立评测点或更密网格估计插值误差，再按精度与损失单位设置 `atol`。超限时先查网格方向、切面位置和评测口径。缺失数据保留为空白或缩小到有效范围，当前双切片函数只接受完整有限网格。

---

## 3. 6 套预设单调色带、轨迹层次与视角

**全 6 预设自动适配 `landscape_stops`（v0.8.0）。** 同组视图只建一次 `landscape.loss_scale(*fields, bands=12)`，共享边界、归一化和色条。默认 12 个色带，浅色表示低损失，每隔一档画细等高线。`loss_scale()` 自动读取当前 `style.THEME["landscape_stops"]`，在所有 **2 风格家族 × 3 底色 = 6 套预设** 下都保持严格单调由浅到深，杜绝白底“塌成一片白”或暖底冷灰冲突：

| 预设 `(style, theme)` | 4 停点单调 `landscape_stops`（低损失 → 高损失） | `valley_fill`（[T21](../templates/t21_valley_schematic.py) 剖面填充） |
|---|---|---|
| `classic / warm` | `#f4f0ea` → `#eee7dd` → `#b3a58f` → `#8c8780` | `#f4f0ea` |
| `classic / cool` | `#f4f4f8` → `#eaeaf2` → `#a3a3b8` → `#8c8780` | `#f4f4f8` |
| `classic / white` | `#f7f9fc` → `#dde5ef` → `#9fb0c4` → `#6b7888` | `#eef3f8` |
| `modern / white` | `#f7fafc` → `#dce7f0` → `#95aec5` → `#4c6782` | `#edf3f8` |
| `modern / warm` | `#faf7f2` → `#eae1d2` → `#b3a38c` → `#6c6154` | `#f1ebe0` |
| `modern / cool` | `#f8fafc` → `#dfe8f2` → `#91aac2` → `#4b647d` | `#e7eef6` |

色条标出指标与单位。若必须裁剪极端值，标出截断端与阈值。[T3](../templates/t3_landscape_row.py) 逐面板减最小值再取对数只适合展示局部形状，跨图比较绝对损失时保留统一基准。

**视觉层次。** 地形使用上述主题中性单调色带，避免彩虹色和光照改色。恒定步长路径用灰实线，尾窗点用浅蓝圆，平均点用蓝菱形，退火路径与终点用红线和红圆。锚点描白边，`depthshade=False`。用蓝虚线连接末点和平均点，灰点线表示投影。连线表示位移时，不把它写成实际训练步骤。

**真实坐标的双切片（[T19](../templates/t19_dual_slice_3d.py)）。** 用 `set_aspect("equal")` 保留平面距离。在三维图里用各坐标跨度设置 `set_box_aspect`，用正交投影（`landscape.camera(ax, elev=29, azim=-138)`），固定相机和轴范围。它从 $x$、$y$ 的负侧俯视，将两平面沿交线各拆成两片，依次绘制远侧底面、下半竖面、近侧底面、上半竖面，再画白底灰虚线的交线。手工顺序适合该固定视角；换象限后要重新核对遮挡。

| Classic 暖底 (`classic / warm`) | Modern 学术白底 (`modern / white`) |
|---|---|
| ![双切片 3D classic/warm](../templates/figs/t19_dual_slice_3d.png) | ![双切片 3D modern/white](../templates/figs/white/t19_dual_slice_3d.png) |

T19 将轨迹叠在最上层（`zorder >= 12`）方便连续追踪，图注应注明这项处理。若读者需要判断前后关系，可把被遮挡的片段改为虚线，再附 [T18](../templates/t18_orthogonal_slices.py) 的两个正视图。

**损失高度曲面（[T20](../templates/t20_loss_surface.py)）。** 俯视图和曲面来自同一个二维数组。曲面用 `shade=False`，每个网格面的颜色按四个顶点的平均值计算，只保留稀疏细网格。路径高度来自同一张切片上的损失（若未提供逐点损失则自动双线性插值回退）。若只知道参数投影，路径放在俯视图或底部投影面。高度轴与参数轴单位不同，改变高度比例会影响视觉陡峭度；比较曲率时应保持视角与比例，并给出同单位的剖面或实测读数。

![同一张网格的等高线与损失高度曲面](../templates/figs/t20_loss_surface.png)

**概念示意（[T21](../templates/t21_valley_schematic.py)）。** 用同一条非对称剖面构造平面截面和斜视图，自动以 `style.THEME["valley_fill"]` 填充以保证在白底预设下仍清晰可见。去掉数字刻度和色条，保留样本点、平均点、谷底与移动方向。实测图和示意图并排时逐面板交代来源。

---

## 4. 导出、3D 质检和图注

- **对齐**：普通二维面板对齐框线和横轴标签，调用 `style.align_xlabels()` 与 `style.check_row()`。色条放独立轴或 inset。混排时检查外框上下边和标题，三维的旋转轴标签单独检查（[T19](../templates/t19_dual_slice_3d.py) 为 3D 轴标签设置 `labelpad=11` 以避免旋转外框相撞）。
- **3D 裁边保护与双引擎审计**：`style.save()` 自动检测 `ax.name == "3d"` 轴的非空 `xaxis`/`yaxis`/`zaxis` 标签并传入 `bbox_extra_artists` 与 `pad_inches=0.12`，同步保护 300 dpi PNG、可编辑 PDF 与可编辑 SVG 不裁切旋转 3D 标题。`figkit.qa` 也原生兼容 3D `zaxis`，开启 `--audit` 可同时校验重叠、裁切、Type 3 字体、光栅与 WCAG AA 对比度。密网格可仅栅格化曲面（并传 `allow_raster=True`），保留文字和轨迹为矢量。
- **图注规范**：先写三个轴和颜色各指什么，再交代交线、路径、投影、单位与来源。实测时补充网格尺寸、验证样本范围、是否插值和交线误差。

**T19 图注示例**

> 三个坐标轴表示参数空间中的正交方向，底面与竖面的颜色表示同一合成损失，单位为 nats。灰虚线标出经过平均点 M 的交线。灰、红轨迹分别表示恒定步长与退火，作为前景叠加。蓝虚线从末点 C 连到最近六个点的参数均值 M，灰点线标出底面投影。数据来自合成函数。
