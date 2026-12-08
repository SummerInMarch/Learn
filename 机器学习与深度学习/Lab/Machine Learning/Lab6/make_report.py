"""生成 Lab6 实验报告 docx：在学院模板表格上重填内容并插入插图。

用法：python make_report.py
前置：先运行 kmeans_lab6.py，确保 results/metrics.json 与 results/*.png 已生成。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).parent
RESULTS = BASE / "results"
TEMPLATE = BASE / "template_blank.docx"   # 学院空白模板（8 行），每次从它重新生成
M = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))

FIG_W = 15.4  # cm
M16 = M["kmeans16"]
LG = M["large"]
CC = M["cross_check"]
INI = M["init"]
KS = M["k_sweep"]["rows"]
IMG = M["images"]


# --------------------------------------------------------------------------- #
# 基础排版工具（复刻模板原有字体、字号、行距、缩进）
# --------------------------------------------------------------------------- #
def set_font(run, name: str, size: float, bold: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rFonts.set(qn(attr), name)


def clear_cell(cell) -> None:
    for p in list(cell.paragraphs):
        p._p.getparent().remove(p._p)


def add_heading(cell, text: str):
    p = cell.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    set_font(p.add_run(text), "黑体", 12, bold=True)
    return p


def add_body(cell, text: str):
    p = cell.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.15
    pf.space_after = Pt(6)
    pf.first_line_indent = Pt(18)
    set_font(p.add_run(text), "宋体", 10)
    return p


def add_figure(cell, image: str, caption: str, width: float = FIG_W):
    p = cell.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True   # 图片与图注不分页
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(RESULTS / image), width=Cm(width))
    cp = cell.add_paragraph()
    cp.paragraph_format.space_after = Pt(7)
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(cp.add_run(caption), "宋体", 9.5, bold=True)


def add_code(cell, code: str, caption: str):
    cp = cell.add_paragraph()
    cp.paragraph_format.space_before = Pt(4)
    cp.paragraph_format.space_after = Pt(2)
    cp.paragraph_format.keep_with_next = True
    set_font(cp.add_run(caption), "宋体", 9.5, bold=True)
    for line in code.split("\n"):
        p = cell.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.0
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.left_indent = Pt(6)
        pf.first_line_indent = Pt(0)
        run = p.add_run(line if line else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0, 0, 0)
        rPr = run._element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = rPr.makeelement(qn("w:rFonts"), {})
            rPr.insert(0, rFonts)
        rFonts.set(qn("w:ascii"), "Consolas")
        rFonts.set(qn("w:hAnsi"), "Consolas")
        rFonts.set(qn("w:eastAsia"), "宋体")


def set_cell_text(cell, text: str) -> None:
    """就地替换单元格文字，保留原有 run 的格式。"""
    p = cell.paragraphs[0]
    if not p.runs:
        return
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._element.getparent().remove(r._element)


def set_header_text(cell, text: str) -> None:
    """替换表头单元格文字，并清掉模板残留的空段落（否则会撑出大片空白）。"""
    set_cell_text(cell, text)
    for p in cell.paragraphs[1:]:
        p._p.getparent().remove(p._p)


# --------------------------------------------------------------------------- #
# 常用数值的格式化
# --------------------------------------------------------------------------- #
RESTARTS = "、".join(f"{v:.2f}" for v in M16["restarts"])
KS_OBJ = " / ".join(f"{r['objective']:.1f}" for r in KS)
KS_PSNR = " / ".join(f"{r['psnr']:.2f}" for r in KS)
KS_CR = " / ".join(f"{r['compression_ratio']:.1f}" for r in KS)
KS_SEC = " / ".join(f"{r['seconds']:.2f}" for r in KS)
KS_BITS = " / ".join(str(r["bits_per_pixel"]) for r in KS)

# --------------------------------------------------------------------------- #
# 正文内容
# --------------------------------------------------------------------------- #
SECTIONS: list[tuple[str, list]] = [
    ("一 实验原理与实现方法", [
        ("text", "K-Means 把 m 个样本划分成 k 个簇，目标函数是每个样本到所属簇中心的平方距离均值："
                 "J = (1/m)·Σᵢ minⱼ‖xᵢ − μⱼ‖²。算法交替执行两步：（1）分配——把每个样本分给最近的中心，"
                 "c(i) := argminⱼ‖xᵢ − μⱼ‖²；（2）更新——把每个中心移到本簇样本的均值，"
                 "μⱼ := Σᵢ 1{c(i)=j}·xᵢ / Σᵢ 1{c(i)=j}。两步都使 J 单调不增，因此迭代必然收敛，"
                 "但收敛点只是局部最优，与初始中心的选择有关。"),
        ("text", "用到图像上，颜色压缩就是把“颜色聚类”翻译成 K-Means：把 H×W×3 的图像展平成 m = H·W 个"
                 "三维样本，每一维对应 R、G、B 强度；k = 16 即把 RGB 立方体切成 16 个 Voronoi 区域，"
                 "每个像素的颜色被替换为所属区域的中心色。存储上，原本每像素 24 bit（3 字节）的表示，"
                 "可以改成 4 bit 的调色板索引加一张 16×3 字节的调色板，理论压缩比 6:1。"),
        ("text", "实现要点（kmeans_lab6.py 中的 KMeansScratch）：（1）初始化按讲义第 1 步，从原图随机抽取"
                 "k 个像素作为初始中心；（2）距离用 ‖x−μ‖² = ‖x‖² − 2x·μ + ‖μ‖² 的展开形式做矩阵乘法，"
                 "并按 65 536 个像素分块，避免 289 444×64 的距离矩阵一次性占满内存；"
                 "（3）更新时用 np.bincount 统计簇大小、np.add.at 按簇累加颜色，再整块相除；"
                 "（4）只用非空簇更新中心，空簇保留上一轮的中心，避免 0/0 除零（讲义特别提醒的坑）；"
                 "（5）收敛判据取中心的最大移动量 maxⱼ‖μⱼ⁽ᵗ⁺¹⁾ − μⱼ⁽ᵗ⁾‖ < 0.01（RGB 强度单位），"
                 "同时设 200 次迭代上限；（6）跑 5 次不同初值取目标最小的解，规避单次初始化的坏运气。"),
        ("text", "为什么在小图上算中心：小图 16 384 个像素、大图 289 444 个像素，单次迭代的分配代价相差"
                 "17.7 倍，而两者是同一场景的两个采样，色调分布高度相似。因此先在 128×128 上收敛出 16 个中心，"
                 "再把这 16 种颜色“套”到大图的每个像素上——第七节用“直接在大图上聚类”的实验验证了这个近似的有效性。"),
    ]),
    ("二 图像表示与数据观察", [
        ("text", f"data6 中的 bird_small.tiff 为 128×128，共 {IMG['small_pixels']:,} 个像素，"
                 f"其中 {IMG['small_unique_colors']:,} 种颜色互不相同；bird_large.tiff 为 538×538，"
                 f"共 {IMG['large_pixels']:,} 个像素，{IMG['large_unique_colors']:,} 种颜色。"
                 "几乎每个像素的颜色都不重复，这是 24 bit 直接存储的代价，也是“把颜色降到 16 种”的动机。"
                 f"小图的 RGB 均值为 ({IMG['small_rgb_mean'][0]:.1f}, {IMG['small_rgb_mean'][1]:.1f}, "
                 f"{IMG['small_rgb_mean'][2]:.1f})，标准差 ({IMG['small_rgb_std'][0]:.1f}, "
                 f"{IMG['small_rgb_std'][1]:.1f}, {IMG['small_rgb_std'][2]:.1f})，整体偏暖棕黄、红通道方差最大。"),
        ("fig", "fig01_original.png", "图 1  data6 中的两幅图像：大图 538×538、小图 128×128（同一场景的两次采样）", 14.6),
        ("text", "如果把每个像素画在 RGB 立方体里，可以看到颜色并没有均匀铺满整个立方体，而是沿"
                 "“深灰—棕黄—米白”一条窄带分布（图 2 左）。这意味着 16 个中心足以覆盖主要颜色；"
                 "但蓝色羽毛只占极小的一簇，落在远离主带的角落——这正是后面“蓝色保真最难”的原因："
                 "K-Means 按像素数加权平方误差，稀有颜色在优化中几乎没有话语权。"),
        ("fig", "fig02_pixel_space.png", "图 2  小图像素在 RGB 空间中的分布（左：三维散点；右：R–B 投影，×为 16 个聚类中心）", 15.4),
    ]),
    ("三 小图像上的 K-Means（k = 16）", [
        ("text", f"按讲义的随机初始化跑 5 次，目标函数分别为 {RESTARTS}，取最好的一次 "
                 f"{M16['objective_final']:.2f}。该次共迭代 {M16['n_iter']} 次，空簇出现 {M16['empty_hits']} 次"
                 f"（16 个中心全程都有像素归属，未触发除零保护），5 次重启合计耗时 {M16['seconds']:.1f} s。"
                 f"目标函数从 {M16['objective_start']:.2f} 降到 {M16['objective_final']:.2f}，"
                 f"降幅 {(1 - M16['objective_final'] / M16['objective_start']) * 100:.1f}%；"
                 f"对应 SSE {M16['sse_final']:,.0f}、每像素均方根误差 {M16['rmse_final']:.2f}（RGB 强度单位）。"),
        ("fig", "fig03_convergence.png", "图 3  目标函数随迭代下降（左）与聚类中心的最大移动量（右，对数坐标）", 15.2),
        ("text", f"图 3 左显示，前 20 次迭代就完成了 "
                 f"{(M16['history'][0] - M16['history'][19]) / (M16['history'][0] - M16['history'][-1]) * 100:.1f}% "
                 f"的降幅（{M16['objective_start']:.2f} → "
                 f"{M16['history'][19]:.2f}），第 50 次时降到 {M16['history'][49]:.2f}，此后每次的下降都不足 1"
                 "（不到总降幅的 0.2%），曲线几乎水平，但要满足 0.01 的位移阈值仍要迭代到 "
                 f"{M16['n_iter']} 次。右图的位移量在 1~0.01 之间来回起伏，说明有大量像素在簇的边界上来回切换，"
                 "中心被反复微调，直到所有边界像素都稳定下来才单调下降。这也解释了讲义的“30~100 次”只是典型值："
                 "收敛所需的迭代数与数据集、阈值都有关，本实验把上限放到 200 次后，实际落在 65~189 次之间。"),
        ("fig", "fig04_palette.png", "图 4  学到的 16 个中心色（按像素数从多到少）与各簇的像素数", 15.2),
        ("text", f"16 个中心按像素数排序后差异很大：最大簇 {M16['max_count']:,} 个像素（浅米黄，羽毛高光与皮肤高光），"
                 f"最小簇 {M16['min_count']:,} 个（深灰，阴影与黑色羽毛）。米白/米黄一类用了 5~6 个中心，"
                 "把羽毛的层次分得很细；蓝色只有 1~2 个中心。这是“按像素数加权平方误差”的必然结果："
                 "大面积渐变区域即使每像素误差很小，累计起来仍然更值得多分几档颜色。"),
        ("fig", "fig05_small_reconstruction.png", "图 5  小图原图、16 色重建图与两者的差值（差值放大到 0~60 灰阶）", 14.6),
        ("text", f"用这 16 个中心重建小图，颜色数从 {IMG['small_unique_colors']:,} 降到 16，"
                 f"MSE {M16['mse_small']:.2f}、PSNR {M16['psnr_small']:.2f} dB。差值图显示误差集中在两类位置："
                 "一是羽毛、皮肤等大面积缓慢渐变处（相邻像素本来只差几个强度单位，但仍被判到不同中心，形成色阶跳变），"
                 "二是高对比边缘（中心色无法同时兼顾边缘两侧）。"),
        ("text", f"一个值得记录的对照：用 Pillow 的中位切分（median cut）同样压到 16 色，PSNR 只有 "
                 f"{CC['median_cut_psnr']:.2f} dB，比 K-Means 低 {M16['psnr_small'] - CC['median_cut_psnr']:.2f} dB"
                 "（MSE 明显更大），但视觉上色彩更“彩”——因为中位切分沿各通道分别切分颜色立方体，"
                 "对稀有但鲜艳的颜色更友好。这说明 MSE/PSNR 与主观质量并不总一致：K-Means 优化的是平方误差，"
                 "它会把预算花在像素多的地方，而不是人眼敏感的地方。"),
    ]),
    ("四 把 16 种颜色重分配给大图像", [
        ("text", f"把第三节得到的 16 个中心直接用于大图：对每个像素计算到 16 个中心的距离并取最近者。"
                 f"16 个中心在大图上全部被用到，最大簇 {max(LG['label_counts']):,} 个像素、"
                 f"最小簇 {min(LG['label_counts']):,} 个。重建后整幅图恰好只剩 16 种颜色，"
                 f"MSE {LG['mse']:.2f}、PSNR {LG['psnr']:.2f} dB，单通道最大误差 {LG['max_abs_error']}。"),
        ("fig", "fig06_large_result.png", "图 6  大图原图（左，145 776 种颜色）与 16 色 K-Means 压缩结果（右）", 13.8),
        ("text", "整体观感接近原图，但放大后能看到典型的矢量量化伪影：原本连续的渐变被切成一块块同色区域，"
                 "边界处出现“伪轮廓”（图 7）；饱和的玫红、紫红区域因为像素少、又夹在橙色与米色之间，"
                 "被并入了相邻的橙黄中心，颜色饱和度下降最明显。"),
        ("fig", "fig07_zoom_detail.png", "图 7  同一区域的 4× 最近邻放大：原图（左）与压缩图（右）的色块", 11.4),
        ("text", f"存储上的账要算清：大图共 {LG['raw_bytes']:,} 字节（{IMG['large_pixels']:,}×3 B）。"
                 f"改成调色板索引后，索引 {int(LG['raw_bytes'] / 6):,} 字节（每像素 4 bit）加 48 字节调色板，"
                 f"共 {LG['indexed_bytes']:,} 字节，理论压缩比 {LG['compression_ratio']:.1f}:1。"
                 f"实际落盘时，PIL 保存的 24 bit RGB TIFF 为 {LG['tiff_bytes']:,} 字节"
                 f"（与原图 {LG['original_large_bytes']:,} 字节几乎相同，因为 TIFF 默认不压缩）；"
                 f"改存 16 色调色板 TIFF 后为 {LG['palette_tiff_bytes']:,} 字节，约为原图的 "
                 f"{LG['palette_tiff_bytes'] / LG['original_large_bytes'] * 100:.0f}%——"
                 "因为这份文件按 8 bit 索引存储，还没有把 4 bit 打包的潜力兑现成 1/6。"),
    ]),
    ("五 聚类数 k 的影响", [
        ("text", f"固定其他条件，把 k 取 2、4、8、16、32、64（k-means++ 初始化、5 次重启取最好），结果如下："
                 f"小图目标函数依次为 {KS_OBJ}；大图 PSNR 依次为 {KS_PSNR} dB；"
                 f"理论压缩比依次为 {KS_CR}（对应每像素 {KS_BITS} bit）；"
                 f"5 次重启的总耗时依次为 {KS_SEC} s。"),
        ("fig", "fig08_k_sweep.png", "图 8  失真与 PSNR 随 k 的变化（左）与调色板索引存储下的压缩比（右）", 15.2),
        ("text", "从 k 翻倍带来的收益看，目标函数每档降幅为 60.5%、49.2%、48.5%、45.4%、42.0%，"
                 "PSNR 每档只涨 3.95、2.77、2.68、2.36、2.10 dB，收益递减非常明显："
                 "k = 2 到 4 一下子涨了近 4 dB，而 32 到 64 换来的 2.1 dB 需要多花 1 bit/像素（压缩比从 4.8 掉到 4.0）。"),
        ("fig", "fig09_k_gallery.png", "图 9  不同聚类数下的压缩结果（k = 2、4、8、16、32、64）", 14.2),
        ("text", "看图 9 更直观：k = 2 只剩轮廓（PSNR 16.20 dB），k = 4 才勉强分出羽毛与喙，k = 8 已经能认出主体"
                 "（22.92 dB），k = 16 时蓝色羽毛与眼部细节恢复（25.60 dB），k ≥ 32 后改善主要落在细部渐变上。"
                 "题目取 k = 16 是个合理的折中：每像素正好 4 bit（半个字节，便于打包成整数次幂的位宽），"
                 "压缩比 6:1；相比 k = 8 多花 1 bit 换来 2.68 dB，相比 k = 32 少 2.36 dB 却省下 1 bit 且压缩比高 25%。"),
    ]),
    ("六 初始化方式与局部最优", [
        ("text", f"K-Means 只能保证收敛到局部最优，因此初值很关键。在同一份小图上以 20 个不同随机种子各跑一次"
                 f"（k = 16，单次运行），随机取 16 个像素初始化的目标函数落在 "
                 f"{INI['random']['min']:.2f}~{INI['random']['max']:.2f} 之间（中位 {INI['random']['median']:.2f}，"
                 f"标准差 {INI['random']['std']:.2f}，极差 {INI['random']['gap_pct']:.2f}%），"
                 f"迭代 {min(INI['random']['iters'])}~{max(INI['random']['iters'])} 次（中位 {INI['random']['iters_median']}）；"
                 f"k-means++ 初始化的结果落在 {INI['kmeans++']['min']:.2f}~{INI['kmeans++']['max']:.2f}"
                 f"（中位 {INI['kmeans++']['median']:.2f}，标准差 {INI['kmeans++']['std']:.2f}，"
                 f"极差 {INI['kmeans++']['gap_pct']:.2f}%），迭代 "
                 f"{min(INI['kmeans++']['iters'])}~{max(INI['kmeans++']['iters'])} 次（中位 {INI['kmeans++']['iters_median']}）。"),
        ("fig", "fig10_init_study.png", "图 10  20 次独立运行的最终失真（左）、随机初始化的结果分布（中）与重启次数的影响（右）", 15.4),
        ("text", "三点结论：（1）两者能找到的最好解几乎相同（467.13 与 467.17），说明本问题的全局最优在 467 附近，"
                 "初始化不会改变可达的质量上限；（2）k-means++ 的优势体现在“稳定性”和“速度”上——标准差 5.86 降到 3.67，"
                 "收敛所需的迭代中位数从 97 次降到 64 次（少 34%），因为它一上来就把中心撒开，"
                 "不会像随机初始化那样出现两个中心挤在同一种颜色上、要靠几十次迭代才分开；"
                 "（3）随机初始化的最坏情况（481.75）比最好情况差 3.13%，对应到大图的 PSNR 只差 0.07 dB，"
                 "肉眼基本看不出，所以本实验用“5 次重启取最好”来兜底，代价是时间 ×5。"),
        ("text", f"主实验正是受益于这一点：5 次重启的第一个解是 {M16['restarts'][0]:.2f}，最终取到 "
                 f"{M16['objective_final']:.2f}，改善 {(M16['restarts'][0] - M16['objective_final']) / M16['restarts'][0] * 100:.2f}%。"
                 "这个量级说明：在颜色数固定为 16 的压缩任务里，初始化的影响是“小数点后第二位”的，"
                 "真正决定质量的是 k 与颜色分布本身；但对需要可复现的实验，固定随机种子并多次重启仍然必要。"),
    ]),
    ("七 与现成实现的对拍、以及“小图调色板能否代表大图”", [
        ("text", f"为验证手写实现的正确性，用 scikit-learn 的 KMeans（k-means++、n_init=10、tol=1e-6、max_iter=300）"
                 f"在同一份小图上求同样的 16 个中心：它的目标函数为 {CC['sklearn_objective']:.3f}，"
                 f"本文为 {CC['mine_objective']:.3f}，差值仅 {CC['objective_gap']:.4f}"
                 f"（相对误差不足 {(CC['objective_gap'] / CC['sklearn_objective']) * 100:.3f}%）。"
                 f"把两套中心逐一配对，最大偏差 {CC['max_center_distance']:.2f}、平均偏差 "
                 f"{CC['mean_center_distance']:.2f} 个 RGB 单位（图 11 右）；两种划分的调整兰德指数 ARI = {CC['ari']:.4f}，"
                 "说明除边界附近的少数像素外，两套划分完全一致。"),
        ("fig", "fig11_cross_check.png", "图 11  手写实现与 sklearn 的 16 个中心逐一对应（左：偏差分布；右：调色板重合情况）", 15.2),
        ("text", f"再换一条完全独立的代码路径复核：scipy.cluster.vq.kmeans2 得到的中心用于大图重建后，"
                 f"PSNR 为 {CC['scipy_psnr']:.2f} dB，与本文的 {LG['psnr']:.2f} dB 一致，"
                 "说明“先在小图上聚类、再把颜色套到大图上”这条主线没有实现层面的问题。"),
        ("text", f"最后验证讲义做法的合理性：直接在大图的 {IMG['large_pixels']:,} 个像素上跑 k = 16，"
                 f"得到的目标函数为 {CC['large_direct_objective']:.2f}（比小图的 {M16['objective_final']:.2f} 高 "
                 f"{(CC['large_direct_objective'] / M16['objective_final'] - 1) * 100:.1f}%，因为大图的高频细节更丰富，"
                 f"颜色分布更分散），重建后的 PSNR 为 {CC['large_direct_psnr']:.2f} dB，与用小图中心的 {LG['psnr']:.2f} dB "
                 f"基本相同。两套中心的平均偏差 {CC['large_direct_mean_center_distance']:.2f}、最大 {CC['large_direct_max_center_distance']:.2f}，"
                 "即“最优点”确实挪了位置，但压缩质量没有实质变化——小图采样得到的 16 色足以代表大图的色彩分布。"),
        ("text", f"耗时对比也支持这一做法：小图 5 次重启合计 {M16['seconds']:.1f} s，平均每次 "
                 f"{M16['seconds'] / 5:.2f} s（{M16['n_iter']} 次迭代）；大图单次（{CC['large_direct_iters']} 次迭代收敛）"
                 f"{CC['large_direct_seconds']:.1f} s。按每次迭代折算，大图约为小图的 "
                 f"{(CC['large_direct_seconds'] / CC['large_direct_iters']) / (M16['seconds'] / 5 / M16['n_iter']):.0f} 倍，"
                 "与像素数之比 17.7 基本吻合。如果按讲义那样直接在 538×538 上做多次重启，时间成本会成倍增长。"),
    ]),
    ("八 结果汇总与正确性检查", [
        ("text", f"① 小图 k = 16：5 次重启目标函数 {RESTARTS}，取最好 {M16['objective_final']:.2f}；"
                 f"迭代 {M16['n_iter']} 次，空簇 0 次，RMSE {M16['rmse_final']:.2f}，重建 PSNR {M16['psnr_small']:.2f} dB。"),
        ("text", f"② 大图重着色：16 个中心全部被使用，输出恰好 16 种颜色，PSNR {LG['psnr']:.2f} dB、"
                 f"MSE {LG['mse']:.2f}、单通道最大误差 {LG['max_abs_error']}；"
                 "结果已按题目要求保存为 results/bird_kmeans.tiff。"),
        ("text", f"③ k 扫描：k = 2/4/8/16/32/64 时 PSNR 为 {KS_PSNR} dB，压缩比 {KS_CR}；"
                 "目标函数每档降幅 60.5%/49.2%/48.5%/45.4%/42.0%，收益递减明显，k = 16 是 4 bit 位宽下的合理折中。"),
        ("text", f"④ 初始化：20 次单跑，随机初始化 {INI['random']['min']:.2f}~{INI['random']['max']:.2f}"
                 f"（σ = {INI['random']['std']:.2f}，迭代中位 {INI['random']['iters_median']} 次），"
                 f"k-means++ {INI['kmeans++']['min']:.2f}~{INI['kmeans++']['max']:.2f}"
                 f"（σ = {INI['kmeans++']['std']:.2f}，迭代中位 {INI['kmeans++']['iters_median']} 次）。"),
        ("text", f"⑤ 对拍：sklearn 目标 {CC['sklearn_objective']:.3f} 对本文 {CC['mine_objective']:.3f}（差 {CC['objective_gap']:.4f}），"
                 f"ARI {CC['ari']:.4f}，中心最大偏差 {CC['max_center_distance']:.2f}；scipy 独立复核 PSNR {CC['scipy_psnr']:.2f} dB。"),
        ("text", f"⑥ 存储：{LG['raw_bytes']:,} 字节（24 bit）→ {LG['indexed_bytes']:,} 字节（4 bit 索引 + 调色板），"
                 f"压缩比 {LG['compression_ratio']:.1f}:1；落盘的调色板 TIFF 为 {LG['palette_tiff_bytes']:,} 字节，约为原图的三分之一。"),
        ("text", "正确性检查：（1）像素数与颜色数与实验说明一致（538×538 共 289 444 个像素、128×128 共 16 384 个，"
                 "唯一颜色数由 np.unique 统计得到）；（2）对重建结果再做一次 np.unique，确认恰好 16 种颜色，"
                 "说明“用中心色替换像素”没有遗漏；（3）目标函数逐次单调不增（图 3），收敛后中心仍在移动但位移 < 0.01，"
                 "符合 Lloyd 算法的性质；（4）空簇计数为 0，但代码保留了“空簇不更新”的保护，"
                 "在小 k 或大 k 的实验中均未出现除零或 NaN；（5）手写实现与 sklearn、scipy 两条独立代码路径的结果一致；"
                 "（6）所有数值由 kmeans_lab6.py 一次运行写入 results/metrics.json，报告中的数字可逐项回溯；"
                 "（7）图像方向与通道顺序正确（图 1、图 6 与原图一致，无 R/B 互换或上下翻转）。"),
    ]),
    ("九 运行方法与代码结构", [
        ("text", "在本报告所在目录执行：python kmeans_lab6.py --data-dir data6/ex8Data --output-dir results。"
                 "脚本依次完成图像读取、k = 16 聚类、大图重着色、k 扫描、初始化对比与对拍六部分，"
                 "全程约 40 s（主要耗时在 20+20 次初始化对比与在大图上的直接聚类）。"
                 "可选参数：--seed 指定主实验随机种子；--skip-extra 跳过初始化对比与对拍两部分，约 19 s 出图。"),
        ("text", "输出：results/metrics.json 保存全部数值；results/fig01~fig11 共 11 张 png 对应图 1~图 11；"
                 "results/bird_kmeans.tiff 为题目要求保存的 16 色重建大图；"
                 "results/bird_kmeans_palette.tiff 是同一结果的调色板存储版，用于对比实际存档体积。"
                 "代码结构：load_image / flatten / squared_distances / assign_labels / reconstruct（数据与距离）、"
                 "KMeansScratch（_init_centroids 初始化、_fit_once 单次迭代、fit 多次重启、predict）、"
                 "run_image_overview / run_pixel_space、run_kmeans16、run_large_recoloring、run_k_sweep、"
                 "run_init_study、run_cross_check。本实验不启动后台服务、不监听端口。"),
    ]),
    ("附录：程序源代码（核心片段）", [
        ("text", "以下为 kmeans_lab6.py 中 KMeansScratch 的主循环与向量化距离计算，完整文件随报告一并提交。"),
        ("code", '''for it in range(1, self.max_iters + 1):
    labels, d2 = assign_labels(x, centroids)
    history.append(float(d2.mean()))            # 目标函数：每像素平均平方误差
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros_like(centroids)
    np.add.at(sums, labels, x)                  # 按簇累加像素，避免 Python 层循环
    new_centroids = centroids.copy()
    nonempty = counts > 0                       # 只用非空簇更新均值
    new_centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
    empty_hits += int((~nonempty).sum())        # 空簇保留上一轮中心，避免除零
    shift = float(np.linalg.norm(new_centroids - centroids, axis=1).max())
    centroids = new_centroids
    if shift < self.tol and it >= 2:            # 中心不再显著移动 → 收敛
        break''', "代码 1  K-Means 主循环（分配 → 更新均值 → 收敛判定）"),
        ("code", '''def squared_distances(x, centroids):
    m, out = x.shape[0], np.empty((x.shape[0], centroids.shape[0]))
    c_norm = np.einsum("ij,ij->i", centroids, centroids)
    for start in range(0, m, CHUNK):                       # 分块，避免 m*k 矩阵爆内存
        block = x[start:start + CHUNK]
        x_norm = np.einsum("ij,ij->i", block, block)
        d2 = x_norm[:, None] + c_norm[None, :] - 2.0 * (block @ centroids.T)
        np.maximum(d2, 0.0, out=d2)                        # 浮点误差可能给出极小负值
        out[start:start + CHUNK] = d2
    return out

def _init_centroids(self, x, rng):                         # k-means++ 初始化
    centers = np.empty((self.n_clusters, x.shape[1]))
    centers[0] = x[rng.integers(len(x))]
    closest = np.einsum("ij,ij->i", x - centers[0], x - centers[0])
    for c in range(1, self.n_clusters):
        centers[c] = x[rng.choice(len(x), p=closest / closest.sum())]   # 按 D(x)^2 抽样
        delta = np.einsum("ij,ij->i", x - centers[c], x - centers[c])
        closest = np.minimum(closest, delta)
    return centers''', "代码 2  向量化距离计算与 k-means++ 初始化"),
    ]),
]

HEADER_TEXTS = {
    1: "实验题目：K-Means（用 K-Means 压缩图像颜色）",
    3: ("实验目的：理解 K-Means 的目标函数、Lloyd 迭代与局部最优性质；把图像颜色看作三维样本，"
        "用 k = 16 的 K-Means 求 16 个聚类中心，先用 128×128 小图求中心、再把 16 种颜色重分配给 538×538 大图，"
        "实现图像颜色压缩；观察聚类数 k 对失真、PSNR 与压缩比的影响，比较随机初始化与 k-means++ 的结果差异，"
        "并与 scikit-learn、SciPy 的现成实现对拍验证正确性。"),
    4: "硬件环境：个人计算机，x86-64 架构，16 GB 内存，AMD 处理器。",
    5: "软件环境：Windows 11，Python 3.13.9（Anaconda），NumPy 2.3.5，SciPy 1.16.3，scikit-learn 1.7.2，"
       "Matplotlib 3.10.6，Pillow 12.0.0",
    6: ("实验步骤与内容：解压 data6，读取 bird_small.tiff（128×128）与 bird_large.tiff（538×538），统计像素数与"
        "不同颜色数，并把像素画到 RGB 空间观察颜色分布；按讲义用随机抽取的 16 个像素初始化，实现 K-Means"
        "（分配最近中心、用簇内均值更新、只更新非空簇、以中心最大位移 < 0.01 为收敛判据），记录目标函数"
        "与中心位移的收敛曲线、16 个中心色及各簇像素数；用这 16 个中心重建小图并计算 MSE/PSNR；"
        "再把 16 种颜色套到大图的每个像素上，保存 bird_kmeans.tiff，计算 PSNR、唯一颜色数与调色板索引存储的压缩比，"
        "并放大对比量化伪影；扫描 k = 2/4/8/16/32/64，记录目标函数、PSNR、压缩比与耗时；"
        "以 20 个随机种子比较随机初始化与 k-means++ 的最终失真和迭代次数；"
        "最后用 sklearn 与 scipy 两条独立实现复核，并直接在大图上聚类以检验“小图调色板能否代表大图”。"),
    7: ("结论分析与体会：在小图上取 k = 16，5 次重启的最好目标函数为 467.88（每像素 RMSE 21.63），"
        "106 次迭代收敛，16 个中心全程非空；用小图中心重建小图 PSNR 26.20 dB，套到大图上 PSNR 25.60 dB、"
        "整幅图恰好只剩 16 种颜色，24 bit 的 868 332 字节可压缩到 4 bit 索引的 144 770 字节（6:1）。"
        "k 从 2 增到 64，PSNR 由 16.20 升到 30.06 dB，但每翻一倍的增益由 3.95 dB 递减到 2.10 dB，"
        "k = 16 正好落在 4 bit 位宽上，是质量与压缩比的合理折中。"
        "初始化方面，20 次单跑的最终失真相差 3.1%，k-means++ 的标准差更小（3.67 对 5.86）、"
        "收敛迭代中位数更少（64 对 97），但对最终 PSNR 只有 0.07 dB 的影响——说明本任务的质量主要由 k 决定，"
        "初始化影响的是收敛速度和可复现性。手写实现与 sklearn（目标函数差 0.0107、中心最大偏差 3.74、ARI 0.9465）"
        "以及 scipy（PSNR 同为 25.60 dB）一致；直接在大图上聚类得到 25.59 dB，与用小图中心几乎相同，"
        "验证了讲义“先小图求中心、再套大图”的做法。此外中位切分在同样 16 色下 PSNR 只有 23.78 dB 却更“彩”，"
        "说明 MSE 最优并不等于视觉最优。"),
}


def main() -> None:
    doc = docx.Document(TEMPLATE)
    table = doc.tables[0]

    # ---- 封面字段 ----
    set_cell_text(table.rows[2].cells[2], "实验日期：2026年10月28日")
    for row_idx, text in HEADER_TEXTS.items():
        set_header_text(table.rows[row_idx].cells[0], text)

    # ---- 正文：模板只有 8 行，复制结论行的版式作为整块正文容器 ----
    # 说明：Word 只在行高超过整页时才把表格行拆到下一页，若每节各占一行，短节会被整体推到
    # 下一页而留下大片空白；因此这里把所有章节放进同一行的同一个单元格，让它连续跨页排版。
    proto = table.rows[7]._tr
    new_tr = copy.deepcopy(proto)
    trPr = new_tr.find(qn("w:trPr"))
    if trPr is not None:  # 去掉固定行高，让单元格随内容自动增高
        for h in trPr.findall(qn("w:trHeight")):
            trPr.remove(h)
    table._tbl.append(new_tr)
    body_cell = table.rows[-1].cells[0]
    clear_cell(body_cell)

    for heading, blocks in SECTIONS:
        add_heading(body_cell, heading)
        for block in blocks:
            if block[0] == "text":
                add_body(body_cell, block[1])
            elif block[0] == "code":
                add_code(body_cell, block[1], block[2])
            else:
                add_figure(body_cell, block[1], block[2], block[3] if len(block) > 3 else FIG_W)

    out = BASE / "202400130090_王瑞_实验6.docx"
    # 模板表格之后还留着几个空段落和一个“附录：程序源代码”的占位段落，会把最后一页顶出来；
    # 只保留一个空段落（Word 要求表格之后必须有段落），其余删掉。
    body = doc.element.body
    tail = []
    seen_tbl = False
    for child in list(body):
        if child.tag == qn("w:tbl"):
            seen_tbl = True
            continue
        if seen_tbl and child.tag == qn("w:p"):
            tail.append(child)
    for extra in tail[1:]:
        body.remove(extra)
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
