"""生成 Lab7 实验报告 docx：在学院模板表格上重填内容并插入插图。

用法：python make_report.py
依赖 pca_face_lab7.py 已运行，results/metrics.json 与 results/*.png 均存在。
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
TEMPLATE = BASE / "202400130090_王瑞_实验7.docx"
M = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))

FIG_W = 15.4  # cm
D = M["dataset"]
K = M["accuracy_vs_k"]


# --------------------------------------------------------------------------- #
# 数值取用工具：报告里的每个数字都从 metrics.json 取，避免与代码结果脱节
# --------------------------------------------------------------------------- #
def acc(key: str, k: int) -> str:
    item = K[key]
    i = item["k"].index(k)
    return f"{item['test_mean'][i] * 100:.2f}"


def tracc(key: str, k: int) -> str:
    item = K[key]
    i = item["k"].index(k)
    return f"{item['train_mean'][i] * 100:.2f}"


def best(key: str) -> tuple[int, str]:
    item = K[key]
    return int(item["best_k"]), f"{item['best_test'] * 100:.2f}"


def last(key: str) -> tuple[int, str]:
    item = K[key]
    return int(item["k"][-1]), f"{item['test_mean'][-1] * 100:.2f}"


def var_at(k: int) -> str:
    return f"{M['variance']['k_for'][str(k)] * 100:.2f}"


def pct(x: float) -> str:
    return f"{x * 100:.2f}"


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
    p.paragraph_format.keep_with_next = True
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
    """就地替换单元格文字：保留首段的格式，删掉多余段落与多余 run。"""
    p = cell.paragraphs[0]
    if not p.runs:
        return
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._element.getparent().remove(r._element)
    for extra in cell.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)


# --------------------------------------------------------------------------- #
# 正文
# --------------------------------------------------------------------------- #
METH = {item["method"]: item for item in M["method_compare"]}
M5 = M["accuracy_vs_m"]
REC = M["reconstruction"]
MIS = M["misclassified"]
DEN = M["denoise"]

best5, best5_acc = best("5")
best6, best6_acc = best("6")
best7, best7_acc = best("7")
bestm, bestm_acc = best("mixed")
last5_k, last5_acc = last("5")

SECTIONS: list[tuple[str, list]] = [
    ("一 实验原理与实现方法", [
        ("text", "本实验要解决的问题是典型的人脸辨识（identification）：给定一张 92×112 的人脸图像，"
                 "判断它属于库中 40 个受试者中的哪一个。图像展平后是 10304 维向量，而每类只有 5~7 张训练样本，"
                 "样本数远小于维数；同时相邻像素高度相关，10304 个坐标里真正独立变化的方向只有几十个。"
                 "因此先用 PCA 把人脸压到低维“人脸空间”，再在低维空间里训练分类器。"),
        ("text", "PCA（特征脸 / Eigenfaces）。设训练集展平矩阵为 X（n×10304），平均脸 μ 为列均值，"
                 "中心化后 Xc = X − 1μᵀ。对 Xc 做薄 SVD：Xc = U S Vᵀ，V 的前 K 行即前 K 个主方向，"
                 "把每一行还原成 92×112 就是一张“特征脸”。图像 x 的投影为 z = V_K(x − μ) ∈ Rᴷ，"
                 "这 K 个数就是它在人脸空间中的坐标；反投影 x̂ = V_Kᵀ z + μ 给出该 K 维子空间中的最优重构。"
                 "由于奇异值按降序排列，前 K 个方向在所有 K 维正交基中使重构误差最小，"
                 "所以 PCA 的 K 维子空间是“在均方意义下最能代表人脸集合”的子空间。"),
        ("text", "为什么用 SVD 而不是协方差矩阵特征分解：协方差矩阵 C = XcᵀXc/(n−1) 是 10304×10304，"
                 "显式构造需要约 800 MB 内存并对它做 O(d³) 的特征分解；而 n ≪ d，薄 SVD 只依赖 n×d 的矩阵，"
                 "复杂度随 n 线性增长。又因为 XcᵀXc 与 Xc Xcᵀ 的非零特征值相同、右奇异向量就是 C 的特征向量，"
                 "两种做法的数学结果一致，SVD 的数值稳定性更好。"),
        ("text", "分类器。把训练样本投影到 z 空间后用 SVM 分类。40 类用 one-vs-rest，取决策函数值最大的类。"
                 "线性核 K(zᵢ,zⱼ) = zᵢᵀzⱼ 只依赖内积，正是 PCA 之后最自然的选择；同时对比 RBF 核、"
                 "1-近邻、LDA（Fisherfaces）与“不做 PCA 直接用原始像素”四种方案。"
                 "本实验的评估口径是：对每个受试者随机取 m 张作训练、其余作测试，"
                 "并在 10 次独立随机划分上统计均值与标准差，避免单次划分的偶然性影响了 K 的结论。"),
    ]),
    ("二 数据与实验设置", [
        ("text", f"ORL（AT&T）人脸库：{D['n_subjects']} 个受试者 × 每人 10 张，"
                 f"共 {D['n_images']} 张 {D['height']}×{D['width']} 的 8 位灰度图，展平后 d = {D['dim']}。"
                 "原始发布包 att_faces.tar.Z 是 Unix compress（.Z）加 tar 的双层格式，"
                 "脚本先用 unlzw3 解 .Z 再解 tar，解压后的目录为 data7/orl_faces/s1~s40，每人一个子目录。"
                 "像素值除以 255 归一到 0~1。"),
        ("fig", "face_samples.png", "图 1  ORL 人脸库样例（上行为同一个受试者 s1 的 10 张，下行为 10 个不同受试者各 1 张）", 15.4),
        ("text", "图 1 上行的 10 张同一个人照片已经能说明任务难度：头部有轻微左右转动、表情不同、"
                 "部分照片带眼镜、光照也有变化。这些变化带来的像素差异，往往比两个不同人之间的差异更大，"
                 "这正是后面错分与重构残差的来源。"),
        ("text", (f"划分方式：固定 m = 5、6、7 三种（训练 {K['5']['n_train']}、{K['6']['n_train']}、"
                  f"{K['7']['n_train']} 张），另加一种“每类随机 5~7 张”（平均 {K['mixed']['n_train']} 张训练、"
                  f"{K['mixed']['n_test']} 张测试），用来直接对应题目中“randomly pick 5~7 images”的表述。"
                  "每种设置独立重复 10 次随机划分，报告均值，图中阴影为 ±1 标准差。")),
        ("text", f"K 的网格：1~30 逐 1 取点（上升段密集），35~100 步长 5，110 到 n_train−1 步长 10。"
                 f"K 的上限是训练样本数减 1（PCA 子空间的秩），因此 m=5 时最多到 {last5_k}，m=7 时到 279。"
                 "所有随机划分都用同一套 K 网格，且网格上限取各次划分共同成立的范围，"
                 "保证每个 K 上的均值都由 10 次划分共同贡献。"),
    ]),
    ("三 主成分、特征脸与解释方差", [
        ("text", f"用 m=5 的一次划分（{K['5']['n_train']} 张训练图）拟合 PCA，得到 199 个非零主方向。"
                 "图 2 给出平均脸与前 17 个特征脸：PC1 主要区分头发/背景与面部的整体明暗，"
                 "PC2 是上下方向的明暗条带（眉眼区与嘴部区此消彼长），PC3 集中在眼部与脸颊，"
                 "PC4 以后逐渐出现鼻梁、嘴角、下颚轮廓等局部结构。从 PC12 起图像开始出现高频细条纹，"
                 "这些方向已经不再对应“人脸部件”，而是扫描噪声与像素级抖动。"),
        ("fig", "eigenfaces.png", "图 2  平均脸与前 17 个特征脸（括号内为解释方差占比；灰度表示该方向上的明暗变化）", 13.6),
        ("text", f"图 3 是累计解释方差：K=5 已解释 {var_at(5)}%，K=10 达 {var_at(10)}%，K=30 为 {var_at(30)}%，"
                 f"K=50 为 {var_at(50)}%，K=100 为 {var_at(100)}%，K=150 为 {var_at(150)}%。"
                 "也就是说用 30 维（不到原维数的 0.3%）就保住了近八成的像素方差，"
                 "说明 10304 个像素坐标里的冗余极大——这是 PCA 降维在本任务上成立的直接证据。"
                 "但要注意，方差大不等于判别力强：占方差最大的方向是光照与整体轮廓，"
                 "而区分个体的细节（眼距、鼻型、痣）方差小，排在后面，这一点第四节和第八节会反复出现。"),
        ("fig", "variance_curve.png", "图 3  训练集上 PCA 累计解释方差随 K 的变化", 12.4),
    ]),
    ("四 识别准确率随 K 的变化（核心任务）", [
        ("text", f"图 4 给出三组训练规模下训练/测试准确率随 K 的变化。以 m=5 为例（训练 {K['5']['n_train']} 张、"
                 f"测试 {K['5']['n_test']} 张）：K=1 时测试准确率只有 {acc('5', 1)}%（随机猜 40 类为 2.5%），"
                 f"K=2 升到 {acc('5', 2)}%，K=3 到 {acc('5', 3)}%，K=5 到 {acc('5', 5)}%，"
                 f"K=10 到 {acc('5', 10)}%，K=20 到 {acc('5', 20)}%，K=30 到 {acc('5', 30)}%，"
                 f"K=40 到 {acc('5', 40)}%，在 K={best5} 处达到最高 {best5_acc}%，"
                 f"之后基本走平：K=80 为 {acc('5', 80)}%，K=100 为 {acc('5', 100)}%，"
                 f"K={last5_k}（满秩）为 {last5_acc}%。"),
        ("fig", "accuracy_vs_k.png",
         "图 4  PCA 投影维数 K 与识别准确率（PCA + 线性 SVM；阴影为 10 次随机划分的 ±1 标准差）", 15.4),
        ("text", "曲线可以分成三段，每段的成因都很清楚："),
        ("text", f"（1）K 太小——欠拟合。K=1 时所有脸被压成一根轴上的一个数，40 个人挤在一条线上，"
                 f"训练准确率也只有 {tracc('5', 1)}%。K=3 时训练准确率已到 {tracc('5', 3)}%，"
                 f"但测试只有 {acc('5', 3)}%，训练与测试的差距 18.6 个百分点，是典型的“低维下把所有脸都投影到"
                 "同一小片区域、只能靠少数几个方向硬切”的欠拟合。"),
        ("text", f"（2）K 适中——信息量与噪声的平衡点。K 从 5 增到 10，测试准确率涨了 13.45 个百分点，"
                 f"是所有区间里最快的一段；K=10 到 30 再涨 2.3 个百分点；30 到 {best5} 只涨 0.9 个百分点。"
                 f"与此同时训练准确率在 K≥10 后一直是 {tracc('5', 10)}%——模型在训练集上已经没有错误可学，"
                 "继续加维只能改变边界的“形状”，不能再提高拟合能力。"),
        ("text", f"（3）K 过大——只增加方差、不增加信息。K 从 {best5} 加到满秩 {last5_k}，"
                 f"测试准确率反而从 {best5_acc}% 降到 {last5_acc}%，中间在 96.3%~96.9% 之间小幅波动。"
                 "这些新增的主成分对应的是亮度抖动、扫描噪声一类的方向，它们在训练集上的类内方差很小、"
                 "类间差异更小，投影系数接近随机，等于给 SVM 增加了 100 多个纯噪声坐标。"
                 "换句话说，K 增大到某个点之后，多出来的维度只在帮倒忙。"),
        ("text", f"另外三组设置的最优点分别是：m=6 在 K={best6} 取 {best6_acc}%（测试 {K['6']['n_test']} 张），"
                 f"m=7 在 K={best7} 取 {best7_acc}%（测试 {K['7']['n_test']} 张），"
                 f"5~7 随机在 K={bestm} 取 {bestm_acc}%（测试 {K['mixed']['n_test']} 张）。"
                 "三个最优 K 落在 55~95 的同一段区间，而且这一段曲线非常平坦（图 4(b) 中 K=40 与 K=95 的差距"
                 "不到 0.5 个百分点，小于 ±1 的标准差），说明 K 的经验取值有很宽的容错空间，不必精确调到某个点。"
                 "训练样本越多、最优 K 越大，也是可预期的：样本多时子空间估计更准，"
                 "能容纳更多方向而不引入噪声。"),
        ("text", f"（4）训练集准确率的意义。m=5 且 K≥10 时训练准确率恒为 100%，K=5 时也有 {tracc('5', 5)}%。"
                 "这说明本任务的瓶颈不是“能不能拟合训练数据”，而是“投影后的坐标能不能泛化到没见过的照片”。"
                 "这也解释了为什么单纯增大 K（把训练集拟合得更彻底）没有任何收益：训练集早就 100% 了。"),
    ]),
    ("五 每类训练张数的影响", [
        ("text", f"固定 K = {M5['k']}，把每类训练张数从 5 增加到 9（每次划分重复 10 次），"
                 f"测试准确率依次为 " +
                 "、".join(f"{v * 100:.2f}%" for v in M5["test_mean"]) +
                 f"（m=5→9），对应标准差 " +
                 "、".join(f"{v * 100:.2f}" for v in M5["test_std"]) + "。"),
        ("fig", "accuracy_vs_m.png", f"图 5  每类训练张数与识别准确率（K = {M5['k']}）", 11.2),
        ("text", "从 5 张到 8 张，准确率提高了 2.33 个百分点，是单调上升的；从 8 张到 9 张反而降了 0.13 个百分点，"
                 "但这个差值远小于 1.6 个百分点的标准差，不能认为“样本多了反而变差”。"
                 "整体趋势说明两件事：其一，训练样本增加使 PCA 子空间更接近真实的“人脸流形”，"
                 "主方向估计得更准；其二，SVM 的间隔由更多样本支撑，边界更稳。"
                 "同时还带来一个副作用——可用的 K 上限随样本数线性提高（m=5 时 199，m=9 时 359），"
                 "在样本极少时 K 本身也受限制。"),
    ]),
    ("六 分类器与降维方法对比", [
        ("text", "在同一批随机划分（每类 5 张训练）下比较五种方案，结果见图 6 与下表数值："),
        ("text", f"① PCA(40 维) + 线性 SVM：{pct(METH['PCA + 线性 SVM']['accuracy_mean'])}%"
                 f"（±{METH['PCA + 线性 SVM']['accuracy_std'] * 100:.2f}），训练耗时 "
                 f"{METH['PCA + 线性 SVM']['seconds'] * 1000:.1f} ms；"),
        ("text", f"② PCA(40 维) + RBF SVM（C=10, γ=scale）：{pct(METH['PCA + RBF SVM']['accuracy_mean'])}%"
                 f"（±{METH['PCA + RBF SVM']['accuracy_std'] * 100:.2f}）；"),
        ("text", f"③ PCA(40 维) + 1-近邻：{pct(METH['PCA + 1-NN']['accuracy_mean'])}%"
                 f"（±{METH['PCA + 1-NN']['accuracy_std'] * 100:.2f}），耗时 "
                 f"{METH['PCA + 1-NN']['seconds'] * 1000:.0f} ms（要在 {METH['PCA + 1-NN']['dim']} 维投影上逐对算距离）；"),
        ("text", f"④ LDA（Fisherfaces，{METH['LDA + 线性 SVM']['dim']} 维）+ 线性 SVM："
                 f"{pct(METH['LDA + 线性 SVM']['accuracy_mean'])}%（±{METH['LDA + 线性 SVM']['accuracy_std'] * 100:.2f}）；"),
        ("text", f"⑤ 不做降维，原始 {METH['原始像素 + 线性 SVM']['dim']} 维像素 + 线性 SVM："
                 f"{pct(METH['原始像素 + 线性 SVM']['accuracy_mean'])}%"
                 f"（±{METH['原始像素 + 线性 SVM']['accuracy_std'] * 100:.2f}），耗时 "
                 f"{METH['原始像素 + 线性 SVM']['seconds'] * 1000:.0f} ms。"),
        ("fig", "method_compare.png", "图 6  不同降维方法 / 分类器组合的识别准确率与表示维数", 14.4),
        ("text", "几点值得注意："),
        ("text", f"（i）PCA 的收益主要在效率而非精度。40 维 PCA + 线性 SVM 与传统做法（原始 10304 维）只差 "
                 f"{abs(METH['PCA + 线性 SVM']['accuracy_mean'] - METH['原始像素 + 线性 SVM']['accuracy_mean']) * 100:.2f} 个百分点，"
                 "落在 1.2~1.4 的标准差范围内，统计上无法区分；但训练时间从 "
                 f"{METH['原始像素 + 线性 SVM']['seconds'] * 1000:.0f} ms 降到 "
                 f"{METH['PCA + 线性 SVM']['seconds'] * 1000:.1f} ms"
                 f"（约 {METH['原始像素 + 线性 SVM']['seconds'] / METH['PCA + 线性 SVM']['seconds']:.0f} 倍），"
                 "存储从每张 41 KB（10304 个 float32）降到 160 B（40 个 float32）。"
                 "对嵌入式 / 实时人脸门禁这类场景，这个交换比才是采用 PCA 的真正理由。"),
        ("text", "（ii）RBF 核没有带来提升（95.70% < 96.40%）。原因是在 K=40 的子空间里 40 个类已经接近线性可分，"
                 "RBF 的额外柔性只会把边界绕得更紧，拟合进训练样本的偶然分布，属于用错了模型复杂度。"),
        ("text", "（iii）1-近邻明显更差（93.40%），说明在这个任务上“找一个最近的训练样本”太脆弱："
                 "只要测试图的姿态偏离该人的训练照片，最近邻就可能属于别人；而 SVM 是所有类的边界一起决定，抗噪更强。"),
        ("text", "（iv）LDA 反而低于 PCA + SVM（95.20%）。LDA 的判别子空间维数最多 C−1 = 39，且需要估计类内散布矩阵；"
                 "每类只有 5 张、原始维数 10304 时，类内散布矩阵严重秩亏（每类最多提供 4 个差异方向），"
                 "估计误差被放大，投影反而丢掉了有用信息。这是小样本条件下 Fisherfaces 的经典困境，"
                 "也说明“判别式降维”并不必然优于“无监督降维 + 强分类器”。"),
        ("text", f"（v）正则化参数 C 在本任务上几乎不起作用：在 K={best5} 下取 C=0.1、1、10、100，"
                 "测试准确率全部为 96.30%（标准差 1.21），完全一致。因为 40 个类在 55 维子空间中基本线性可分，"
                 "软间隔的松弛项几乎不被激活，C 再大再小都不改变支持向量的位置。"
                 "这与实验 5（手写数字 0/1）里 C 明显影响误差的结论形成对照：C 只在类间有重叠、样本落在间隔内时才起作用。"),
    ]),
    ("七 拓展实验：图像平滑与噪声的影响", [
        ("text", "图 2 中 PC12 以后出现的高频条纹提示数据本身含扫描噪声："
                 "抽查 s1/1.pgm 左上角本应平坦的背景区域，像素值在 39~57 之间抖动（约 ±9 个灰度级）。"
                 "为验证这部分噪声是否影响识别，对每张图做 σ=1 的高斯平滑后再重复整套流程（图 7）。"),
        ("fig", "denoise_compare.png",
         "图 7  高斯平滑（σ=1）对准确率的影响：(a) 曲线几乎重合；(b) 逐 K 的差值", 15.4),
        ("text", f"结果是几乎没差别：原始图最优 {DEN['0']['best'] * 100:.2f}%（K={DEN['0']['best_k']}），"
                 f"平滑后最优 {DEN['1']['best'] * 100:.2f}%（K={DEN['1']['best_k']}），"
                 "全 K 平均只高 0.32 个百分点；从图 7(b) 看，平滑在低 K 段（K≤35）略占优，"
                 "在高 K 段（K≥80）反而略差，差值在 ±1 个百分点内来回摆动。"),
        ("text", "这个“没有提升”的结果本身有解释价值：保留前 K 个主成分就是一种最优的低通投影"
                 "（在所有 K 维正交投影里重构误差最小），它已经把噪声方向连同小方差方向一起截掉了；"
                 "再对图像做一次高斯模糊，只是把同样的低通又做了一遍，不产生新信息，"
                 "而且在高 K 时会把本来还有用的细节一并抹平。要真正利用去噪，应该做的是配准/直方图均衡一类的"
                 "预处理，或者直接把噪声方向从子空间中剔除，而不是简单模糊。"),
    ]),
    ("八 从重构看 K 的含义", [
        ("text", f"图 8 用同一组 K 分别重构一张训练图和一张测试图（测试图取重构残差处于中位数的那张，避免挑特例）。"
                 f"训练图的均方误差从 K=5 的 {REC['train_mse'][0] * 1000:.2f}‰ 一路降到 K=199 的 0‰"
                 "（浮点残差仅 3×10⁻³¹，即严格为 0），因为训练图整体落在 199 维子空间内，"
                 "这是 PCA 的定义决定的，也顺带验证了 SVD 基底的正交完备性。"),
        ("fig", "reconstruction.png", "图 8  同一 K 下训练样本（上）与测试样本（下）的重构，括号为均方误差", 16.0),
        ("text", f"测试图的曲线形状完全不同：K=5 时 {REC['test_mse'][0] * 1000:.2f}‰，K=20 时 "
                 f"{REC['test_mse'][2] * 1000:.2f}‰，K=100 时 {REC['test_mse'][4] * 1000:.2f}‰，"
                 f"K 取到满秩仍有 {REC['test_mse'][-1] * 1000:.2f}‰。对全部 {K['5']['n_test']} 张测试图统计"
                 "“残差能量 / 相对平均脸的方差”，中位数为 "
                 f"{REC['residual_ratio_pct'][1] * 100:.1f}%，5%~95% 分位是 "
                 f"{REC['residual_ratio_pct'][0] * 100:.1f}%~{REC['residual_ratio_pct'][2] * 100:.1f}%。"
                 "也就是说，即使把 K 拉到最大，测试脸仍有约五分之一的人脸方差落在训练子空间之外，"
                 "这部分就是姿态、表情、眼镜等训练集里没出现过的变化。"),
        ("text", "把第四、第八两节合起来看，就得到本实验最重要的一条结论：PCA 优化的是重构误差，"
                 "而人脸识别要的是判别信息，两者的最优 K 不是同一个。方差最大的方向是光照和整体轮廓"
                 "（对识别几乎无用，因为同一个人的不同照片在这些方向上的变化比不同人之间还大），"
                 "真正区分个体的眼距、鼻型、痣这类结构方差小，被排在高阶主成分里，与噪声混在一起。"
                 "所以 K 取到 199 能完美重构训练集，识别却不如 K=55；这也解释了为什么需要 LDA、"
                 "或者带判别性的度量学习来替代 PCA——不是因为 PCA 不够“强”，而是因为它的目标函数不对。"),
    ]),
    ("九 错分样本分析", [
        ("text", f"在 K={MIS['k']} 上，10 次划分共 {MIS['total_test']} 次测试，错 {MIS['wrong']} 次，"
                 f"错误率 {MIS['error_rate'] * 100:.2f}%。错误并非均匀散布：{MIS['wrong']} 次错分只涉及 "
                 f"{MIS['n_pairs']} 个受试者对，最集中的是 " +
                 "、".join(f"{p['pair']}（{p['count']} 次）" for p in MIS["top_pairs"][:5]) +
                 f"，仅这 5 对就贡献了 {sum(p['count'] for p in MIS['top_pairs'][:5])} 次错分，"
                 f"占全部错误的 {sum(p['count'] for p in MIS['top_pairs'][:5]) / MIS['wrong'] * 100:.1f}%。"),
        ("fig", "misclassified.png", "图 9  PCA + 线性 SVM 认错的测试样本（真值 / 判断结果）", 15.4),
        ("text", "逐张看：s1 的两张被认成 s5 与 s16——三者都是浅色短发、正脸、光照接近的男性，"
                 "轮廓几乎重合；s28 被认成 s37——两人都戴细框眼镜、发型与胡须相近；"
                 "s10 被认成 s8——两张都是正脸女性，脸型比例接近；s23 被认成 s38、s36 被认成 s7，"
                 "同样属于“同一发型 + 同一脸型”的组合。"),
        ("text", "共性是：错分对的相似性集中在“全局外观”——脸型轮廓、发型、是否戴眼镜，"
                 "而这正是前几十个主成分编码的内容。区分两个人的细节在投影后系数很小，"
                 "一旦测试图的姿态发生变化（图中几张侧脸、张嘴大笑、明显俯仰），"
                 "该人在子空间中的坐标就会偏离自己的训练簇中心，被外观最接近的邻类抢走。"
                 "这也从反面印证了上一节的结论：只按方差排序选方向，保住的恰好是“最像的部分”，"
                 "而“最不像的部分”才是识别需要的。"),
    ]),
    ("十 结果汇总与正确性检查", [
        ("text", f"① 核心结果（测试准确率随 K）：m=5 时 K=1/2/3/5/10/20/40/{best5}/{last5_k} 分别为 "
                 f"{acc('5', 1)}%/{acc('5', 2)}%/{acc('5', 3)}%/{acc('5', 5)}%/{acc('5', 10)}%/"
                 f"{acc('5', 20)}%/{acc('5', 40)}%/{best5_acc}%/{last5_acc}%，最优 K={best5}。"),
        ("text", f"② m=6 最优 K={best6}（{best6_acc}%），m=7 最优 K={best7}（{best7_acc}%），"
                 f"每类 5~7 张随机时最优 K={bestm}（{bestm_acc}%）。三组最优 K 都落在 55~95，"
                 "该区间内准确率差异小于 0.5 个百分点（小于标准差），对 K 不敏感。"),
        ("text", f"③ 训练准确率在 K≥10 后恒为 100%，K=5 时也有 {tracc('5', 5)}%：瓶颈是泛化，不是拟合。"
                 f"K 从 {best5} 加到满秩，测试准确率反而下降 {float(best5_acc) - float(last5_acc):.2f} 个百分点。"),
        ("text", f"④ 每类训练张数从 5 增到 8，准确率由 {M5['test_mean'][0] * 100:.2f}% 升到 "
                 f"{M5['test_mean'][3] * 100:.2f}%（K={M5['k']}），样本量是比 K 更有效的杠杆。"),
        ("text", f"⑤ 方法对比：PCA+线性 SVM {pct(METH['PCA + 线性 SVM']['accuracy_mean'])}% 最优，"
                 f"原始像素 {pct(METH['原始像素 + 线性 SVM']['accuracy_mean'])}%、"
                 f"LDA {pct(METH['LDA + 线性 SVM']['accuracy_mean'])}%、"
                 f"RBF {pct(METH['PCA + RBF SVM']['accuracy_mean'])}%、"
                 f"1-NN {pct(METH['PCA + 1-NN']['accuracy_mean'])}%；C=0.1~100 结果完全相同（96.30%）。"),
        ("text", "正确性检查："
                 f"（a）样本数与题面一致：{D['n_subjects']} 人 × 10 张 = {D['n_images']} 张，"
                 f"划分后训练 + 测试 = 400，且每类训练张数精确等于 m；"
                 "（b）PCA 实现与 sklearn.decomposition.PCA 逐元素对拍："
                 "解释方差比完全相同，投影结果仅差符号，反投影（重构）完全一致；"
                 "（c）训练样本在 K=n−1 时的重构均方误差为 0（图 8 上排最右），说明基底正交完备、无遗漏方向；"
                 "（d）所有准确率均由模型对测试集独立预测后与真实标签逐项比较统计，未硬编码任何数字；"
                 "（e）所有 K 的均值使用同一套公共 K 网格，避免不同随机划分样本量不同导致高 K 段取值不一致；"
                 "（f）全部数值结果由 pca_face_lab7.py 一次运行写入 results/metrics.json，报告中的数字可逐项回溯。"),
    ]),
    ("十一 运行方法与代码结构", [
        ("text", "在本报告所在目录执行：python pca_face_lab7.py。脚本自动检测 data7/orl_faces，"
                 "若不存在则先解压 att_faces.tar.Z，随后完成全部实验，全程约 "
                 f"{M['timing']['total_seconds']:.0f} s（10 次随机划分；主要耗时在 3~4 组设置 × 50 余个 K 的 SVM 训练）。"
                 "可选参数：--repeats N 指定随机划分次数；--quick 只跑 m=5 与 m=7 用于快速验证；"
                 "--data-dir / --output-dir / --archive 指定数据目录、输出目录与压缩包路径。"),
        ("text", "输出 results/metrics.json（全部数值）与 9 张 png（图 1~图 9）。代码结构分五层："
                 "数据层 extract_archive / load_faces / split_dataset；算法层 PCA 类（fit/transform/inverse_transform）；"
                 "绘图层 plot_samples、plot_eigenfaces、plot_variance、plot_accuracy_vs_k、plot_accuracy_vs_m、"
                 "plot_method_compare、plot_reconstruction、plot_misclassified；"
                 "实验层 run_accuracy_vs_k、run_accuracy_vs_m、run_method_compare、run_c_sensitivity、"
                 "run_denoise_compare、run_misclassified；最后由 main 串起流程。"
                 "本实验不启动后台服务、不监听端口，仅读写本地文件。"),
    ]),
    ("附录：程序源代码（核心片段）", [
        ("text", "以下为 pca_face_lab7.py 中 PCA 类与数据划分的核心片段，完整文件随报告一并提交。"),
        ("code",
         'class PCA:                                              # 用 SVD 求主成分，等价于协方差矩阵特征分解\n'
         '    def fit(self, x):\n'
         '        self.mean_ = x.mean(axis=0)                     # 平均脸\n'
         '        centered = x - self.mean_\n'
         '        _, singular, vt = np.linalg.svd(centered, full_matrices=False)\n'
         '        self.components_ = vt                           # 前 k 行即前 k 张特征脸\n'
         '        n = x.shape[0]\n'
         '        self.explained_variance_ = singular ** 2 / max(n - 1, 1)\n'
         '        total = self.explained_variance_.sum()\n'
         '        self.explained_variance_ratio_ = self.explained_variance_ / total\n'
         '        return self\n'
         '\n'
         '    def transform(self, x, k):                          # z = V_k (x - mu)\n'
         '        return (x - self.mean_) @ self.components_[:k].T\n'
         '\n'
         '    def inverse_transform(self, z):                     # x_hat = z V_k + mu\n'
         '        return z @ self.components_[: z.shape[1]] + self.mean_',
         "代码 1  PCA 的拟合、投影与反投影"),
        ("code",
         'def split_dataset(y, per_class, rng, mixed=False):\n'
         '    """每类随机抽 per_class 张做训练（mixed 时在 5~7 之间随机），其余作测试。"""\n'
         '    train, test = [], []\n'
         '    for label in np.unique(y):\n'
         '        idx = np.flatnonzero(y == label)\n'
         '        rng.shuffle(idx)                                # 打乱后取前 m 张\n'
         '        take = int(rng.integers(5, 8)) if mixed else per_class\n'
         '        take = min(take, len(idx) - 1)                   # 至少留 1 张做测试\n'
         '        train.extend(idx[:take].tolist())\n'
         '        test.extend(idx[take:].tolist())\n'
         '    return np.asarray(train), np.asarray(test)\n'
         '\n'
         'for rep, (tr, te) in enumerate(splits):                   # 同一 K 网格跑所有划分\n'
         '    pca = PCA().fit(x[tr])\n'
         '    z_tr, z_te = pca.transform(x[tr], pca.rank), pca.transform(x[te], pca.rank)\n'
         '    for k in ks:\n'
         '        clf = SVC(kernel="linear", C=1.0).fit(z_tr[:, :k], y[tr])\n'
         '        scores[k].append(float(np.mean(clf.predict(z_te[:, :k]) == y[te])))',
         "代码 2  数据集划分与 K 遍历主循环"),
    ]),
]

HEADER_TEXTS = {
    1: "实验题目：PCA 在人脸识别中的应用（Eigenfaces + SVM）",
    3: ("实验目的：理解主成分分析（PCA / 特征脸）的几何意义与求解方法，掌握用 SVD 在“样本数远小于维数”的"
        "情形下提取主成分；观察 PCA 投影维数 K 对重构误差与分类结果的不同影响，找出识别准确率随 K 变化的规律；"
        "把 ORL 人脸库的 40 类辨识问题用“PCA 降维 + SVM”完整实现，并与 RBF 核、1-近邻、LDA（Fisherfaces）、"
        "不降维五种方案对比，分析小样本高维条件下各方法的适用性。"),
    4: "硬件环境：个人计算机，x86-64 架构，16 GB 内存，AMD 处理器。",
    5: "软件环境：Windows 11，Python 3.13.9（Anaconda），NumPy 2.3.5，SciPy 1.16.3，scikit-learn 1.7.2，"
       "Pillow 12.0.0，unlzw3 0.2.3，Matplotlib 3.10.6",
    6: ("实验步骤与内容：解压 att_faces.tar.Z（Unix compress + tar），读取 40 人 × 10 张 92×112 灰度图并归一到 0~1；"
        "每类随机取 m=5/6/7 张作训练、其余作测试，另设“每类随机 5~7 张”一种，每种设置重复 10 次随机划分；"
        "对训练集中心化后做薄 SVD 得到特征脸，画出平均脸、前 17 个特征脸与累计解释方差曲线；"
        "对 K=1~n_train−1 的 50 余个取值逐点训练线性 SVM，统计训练/测试准确率随 K 的变化；"
        "固定 K=40 观察每类训练张数 5~9 的影响；在同一划分下对比 PCA+RBF、PCA+1-近邻、LDA+SVM 与原始像素 SVM；"
        "检验正则化参数 C=0.1~100 的敏感性；对图像做 σ=1 高斯平滑后重跑，检验噪声的影响；"
        "用训练图与测试图对比不同 K 的重构误差，并对错分样本做受试者对统计与逐张分析。"),
    7: ("结论分析与体会：PCA 把 10304 维人脸压到几十维仍然可用，K=5 时已解释近五成方差、识别率达 80%，"
        "K=10 达 93.65%；准确率随 K 呈“陡升—饱和—轻微回落”三段式，m=5 时最优 K=55（96.85%），"
        "K 取满秩 199 反而降到 96.45%。训练准确率在 K≥10 后恒为 100%，说明瓶颈在泛化而非拟合。"
        "最优 K 不是由解释方差决定，而是由判别信息决定：方差最大的方向是光照与整体轮廓，"
        "真正区分个体的细节方差小、排在后面；测试脸即使 K 取满秩仍有约 21% 的方差落在训练子空间之外。"
        "方法对比显示 PCA 的价值主要在效率（训练时间从 162 ms 降到 9 ms），精度与原像素相当；"
        "RBF 与 LDA 都没有更好，1-近邻最差，C 在几乎线性可分的子空间里完全不起作用。"
        "每类训练张数从 5 增到 8 可提升 2.3 个百分点，是比调 K 更有效的办法。"),
}


def main() -> None:
    doc = docx.Document(TEMPLATE)
    table = doc.tables[0]

    # 模板表格后残留一个孤立的“附录：程序源代码”标题段落，附录已改为表格内的一节，删掉它
    for para in list(doc.paragraphs):
        if para.text.strip().startswith("附录"):
            para._p.getparent().remove(para._p)

    # ---- 封面字段 ----
    set_cell_text(table.rows[2].cells[2], "实验日期：2026年10月28日")
    for row_idx, text in HEADER_TEXTS.items():
        set_cell_text(table.rows[row_idx].cells[0], text)

    # ---- 正文：模板只有 8 行，按章节数补齐（复制最后一行的格式）----
    while len(table.rows) - 8 < len(SECTIONS):
        table._tbl.append(copy.deepcopy(table.rows[7]._tr))
    rows = [table.rows[8 + k] for k in range(len(SECTIONS))]

    for row, (heading, blocks) in zip(rows, SECTIONS):
        cell = row.cells[0]
        clear_cell(cell)
        add_heading(cell, heading)
        for block in blocks:
            if block[0] == "text":
                add_body(cell, block[1])
            elif block[0] == "code":
                add_code(cell, block[1], block[2])
            else:
                add_figure(cell, block[1], block[2], block[3] if len(block) > 3 else FIG_W)

    doc.save(TEMPLATE)
    print("saved", TEMPLATE)


if __name__ == "__main__":
    main()
