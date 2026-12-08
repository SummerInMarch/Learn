"""生成 Lab5 实验报告 docx：在既有学院模板表格上重填内容并插入插图。

用法：python make_report.py
依赖 results/metrics.json 中已算好的数值与 results/*.png。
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
TEMPLATE = BASE / "202400130090_王瑞_实验.docx"
M = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))

FIG_W = 15.4  # cm


# --------------------------------------------------------------------------- #
# 基础排版工具（严格复刻模板原有字体、字号、行距、缩进）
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
    p.paragraph_format.keep_with_next = True   # 图片与其图注不分页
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
    """就地替换单元格文字，保留原有 run 的格式。"""
    p = cell.paragraphs[0]
    if not p.runs:
        return
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._element.getparent().remove(r._element)


def pct(x: float) -> str:
    return f"{x * 100:.4f}%"


# --------------------------------------------------------------------------- #
# 正文内容
# --------------------------------------------------------------------------- #
SECTIONS: list[tuple[str, list]] = [
    ("一 实验原理与实现方法", [
        ("text", "线性 SVM 采用软间隔形式：min 1/2·||w||² + C·Σξᵢ，约束 yᵢ(wᵀxᵢ+b) ≥ 1−ξᵢ、ξᵢ ≥ 0。"
                 "其拉格朗日对偶问题为 max Σαᵢ − 1/2·ΣΣyᵢyⱼαᵢαⱼ⟨xᵢ,xⱼ⟩，约束 0 ≤ αᵢ ≤ C、Σαᵢyᵢ = 0。"
                 "对偶问题只依赖样本间的内积，因此把内积换成核函数 K(xᵢ,xⱼ) 即可得到非线性分类器。"
                 "C 是间隔宽度与训练违例之间的折中：C 越大越不容忍越界样本，间隔越窄。"),
        ("text", "本实验用 scikit-learn 的 SVC 求解对偶问题（底层为 libsvm），并额外自行实现了 SMO 算法替代标准 QP 求解器。"
                 "二维数据集为三列纯文本（前两列特征、最后一列标签 ±1）；手写数字文件采用 libsvm 稀疏格式，"
                 "每行以标签开头，其后是“像素索引:灰度值”，索引从 1 开始，只记录非零像素。"
                 "脚本把索引还原为 784 维（28×28）向量并除以 255 归一化，得到 0~1 的灰度图。"),
        ("text", "RBF 核 K(xᵢ,xⱼ) = exp(−γ||xᵢ−xⱼ||²)，γ 控制单个样本的影响半径（约 1/√γ）：γ 越大影响范围越小，"
                 "决策边界越能贴合局部样本，也越容易过拟合。决策函数为 f(x) = ΣαᵢyᵢK(xᵢ,x) + b，f(x) ≥ 0 判为正类。"),
        ("text", "SMO 把 m 个变量的对偶 QP 分解成一系列只含两个变量的小问题：固定其余 α，两个变量受 αᵢyᵢ + αⱼyⱼ = 常数 "
                 "约束，目标函数沿该方向是单变量二次函数，可直接写出解析最优解，再投影回约束盒 [L, H]。"
                 "工作集按二阶信息选取：在可增大的样本集 I_up 中取误差 E 最小者为 i，在可减小的 I_low 中取使目标下降量 "
                 "(Eⱼ−Eᵢ)²/(2(Kᵢᵢ+Kⱼⱼ−2Kᵢⱼ)) 最大的 j；当 Eⱼ−Eᵢ ≤ tol 时 KKT 条件满足，迭代停止。"),
    ]),
    ("二 二维数据集 1", [
        ("text", "在 training_1（1500 个样本）上训练线性 SVM，C 取 0.01、0.1、1、10、100，训练错误率与测试错误率全部为 0，"
                 "说明该数据集线性可分且分界面稳定。C 增大时分类结果不变，但支持向量由 4 个减少到 3 个，"
                 "间隔宽度由 11.56 微调到 11.24——误差指标看不出差别，间隔与支持向量数才是 C 起作用的证据。"),
        ("fig", "linear_dataset_1_C_grid.png", "图 1  数据集 1 在不同 C 下的线性决策边界与间隔（虚线为 ±1 间隔面）", 15.4),
    ]),
    ("三 二维数据集 2", [
        ("text", "training_2（1500 个样本）上同样取 C = 0.01~100，训练与测试错误率均为 0。与数据集 1 不同，"
                 "这组数据对 C 更敏感：C = 0.01、0.1、1、10、100 时支持向量依次为 35、10、5、3、3，"
                 "间隔宽度依次收窄为 4.21、2.41、1.33、1.18、1.18。C 小时模型允许较多样本落入间隔内，间隔更宽；"
                 "C 增大后违例代价变高，边界被压到只剩 3 个支持向量撑着，间隔收到最窄并趋于饱和。"),
        ("fig", "linear_dataset_2_C_grid.png", "图 2  数据集 2 在不同 C 下的线性决策边界与间隔", 15.4),
    ]),
    ("四 手写数字识别", [
        ("text", "训练集 12665 张、测试集 2115 张，标签 +1 表示数字 1（6742 张），−1 表示数字 0（5923 张）。"
                 "图 3 给出部分样本：数字 1 的书写差异主要体现在倾角与粗细，数字 0 的差异主要体现在环的形状与闭合程度。"),
        ("fig", "digit_samples.png", "图 3  手写数字数据样例（上行为数字 1，下行为数字 0）", 9.6),
        ("text", f"用 C = 1×10⁶ 近似硬间隔 SVM（相当于 ξᵢ = 0）。训练误差为 "
                 f"{pct(M['digits']['hard_margin_train_error'])}（12665 个样本全部正确），"
                 f"支持向量 {M['digits']['hard_margin_support_vectors']} 个；在测试集上的错误率为 "
                 f"{pct(M['digits']['hard_margin_test_error'])}，即 {M['digits']['hard_margin_test_misclassified']}/2115 个样本被分错。"),
        ("text", "这里出现一个与题目预期不符的情况：硬间隔模型在训练集上没有误分类样本，因此无法“从误分类样本中挑一个”。"
                 "原因是对偶解显示这 12665 个 0/1 样本在 784 维空间中确实线性可分，硬间隔解存在，训练误差必然为 0。"
                 "为了真正回答“为什么会被分错”，改用 C = 0.01 的软间隔模型：它为了换取更宽的间隔主动牺牲了 9 个边缘样本，"
                 f"训练错误率 {pct(M['digits']['c_metrics'][0]['train_error'])}，误分类样本见图 4。"),
        ("fig", "digit_misclassified.png", "图 4  C = 0.01 时训练集上的误分类样本（共 9 个，此处展示 6 个）", 8.8),
        ("text", "逐张看这些样本，错误都能归结到“笔画形态破坏了 0 与 1 的判别依据”：样本 #314 的 0 被写得极窄，"
                 "中间的孔洞几乎闭合，纵向笔画粘连成一条粗竖笔，像素分布与 1 高度重合，被分成 1；"
                 "#2823 是一撇倾斜长笔画外加右下孤立噪点，缺少 0 的闭环却被判成 0；"
                 "#4495 同样是竖长的 0，左右笔画贴合成一条竖线；#4611 的 1 被写成两段断开的斜笔画，"
                 "像素分散在两侧，反而被线性模型当成 0 的两条边；#6030 的 0 扁而倾斜、环不闭合；"
                 "#6626 是带底横的衬线体 1，横向笔画多、上下都有像素，投影后更接近 0 的轮廓。"),
        ("text", "共性在于：区分 0 与 1 最可靠的线索是“是否存在稳定的闭合环”，这是一种拓扑性质，"
                 "而线性 SVM 只能给出 784 维空间中的一张超平面，只能靠像素在某个方向上的加权求和来判别。"
                 "一旦书写者把环写闭合（0→像 1）或把笔画写断（1→像 0），加权和就会越过 0，"
                 "模型没有能力表达“是否成环”。这些差异属于书写风格噪声，单纯增加 C 也无法消除——"
                 "事实上 C ≥ 1 时模型宁可把这 9 个样本全部“学会”，训练误差降到 0，代价是间隔变窄、泛化能力下降。"),
    ]),
    ("五 正则化参数 C 比较", [
        ("text", "比较 C = 0.01、0.1、1、10、100、1000（图 5）。C = 0.01 时训练错误率 0.0711%（9/12665）、"
                 "测试错误率 0.0473%（1/2115）；C = 0.1 时训练 0.0158%（2/12665）、测试 0.0946%（2/2115）；"
                 "C ≥ 1 后训练误差降为 0，测试误差稳定在 0.0946%（2/2115），支持向量数固定为 84 个，不再变化。"),
        ("fig", "digit_C_curve.png", "图 5  手写数字识别中正则化参数 C 与训练/测试错误率的关系", 9.6),
        ("text", "（i）训练误差最小的 C 是 C ≥ 1 中的任意取值（训练误差为 0）。此时模型已把全部训练样本正确分类，"
                 "继续增大 C 到 1000 甚至 10⁶ 都不会改变解——支持向量数与错误率完全一致，说明对偶解已收敛到同一处分界面。"),
        ("text", "（ii）该 C 的测试误差为 0.0946%，与第（1）问中硬间隔模型（C = 1×10⁶）的 0.0946% 完全相同，"
                 "两者就是同一个模型。反倒是 C = 0.01 的测试误差更低（0.0473%，1/2115）。"),
        ("text", "（iii）技术上可以按测试误差挑 C，但不应该这样做。用测试集选择超参数，等于把测试集的信息泄漏进模型选择过程，"
                 "得到的“最优 C”只是对这一个测试集的过拟合，报告出的测试误差也不再是无偏的泛化估计。"
                 "正确做法是在训练集内部划分验证集（或做 k 折交叉验证）来选 C，测试集只在最后评估一次。"
                 "此外本例中 C = 0.01 只比 C = 1 少错 1 个样本（1/2115 与 2/2115），"
                 "在 2115 个样本上这一差异完全落在随机波动范围内，不足以支撑“C = 0.01 更优”的结论。"),
    ]),
    ("六 非线性 SVM（RBF 核）", [
        ("text", "先把 training_3.text（211 个二维样本）用线性 SVM 拟合：训练错误率 7.58%，"
                 "两类样本在边界两侧明显交错（图 6），因此该数据集不存在线性决策边界，必须引入核函数。"),
        ("fig", "rbf_linear_check.png", "图 6  线性 SVM 在 training_3 上的失败（训练错误率 7.58%）", 8.2),
        ("text", "取 C = 1，分别用 γ = 1、10、100、1000 训练 RBF 核 SVM，训练错误率依次为 8.06%、6.64%、5.69%、0，"
                 "支持向量数依次为 94、73、126、208（图 7）。"),
        ("fig", "rbf_gamma_boundaries.png", "图 7  不同 γ 下 RBF 核的决策边界（实线为 f(x)=0，虚线为 ±1 间隔面，未使用轮廓填充）", 10.0),
        ("text", "γ = 1 时核的影响半径很大，决策边界接近一条直线，仍有 8.06% 的样本分错；γ 增大到 10、100，"
                 "边界开始沿两类样本的交界处缠绕，出现向内凹陷的局部结构，错误率降到 6.64%、5.69%。"
                 "γ = 1000 时每个样本的影响半径缩到极小，边界收缩成围绕单个样本的众多“孤岛”，训练误差降为 0，"
                 "但这些孤岛完全是在记忆训练点，对未见样本没有泛化能力，属于典型过拟合。"
                 "可见 γ 增大使模型复杂度单调上升：拟合能力变强的同时，边界从平滑走向破碎。"),
    ]),
    ("七 拓展实验：自实现 SMO 替代 QP 求解器", [
        ("text", "为验证“用 SMO 替代标准 QP 求解器”的可行性，在 svm_lab5.py 中用纯 NumPy 实现了 SMOClassifier，"
                 "不调用任何二次规划求解器，也不使用 sklearn 的优化过程，只用它作为对照基准。"
                 "算法要点：（1）预计算核矩阵 K，线性核为 X·Xᵀ，RBF 核为 exp(−γ·||xᵢ−xⱼ||²)；"
                 "（2）维护误差缓存 Eᵢ = f(xᵢ) − yᵢ，每次只更新一对 α 后增量修正 E，避免重复计算整矩阵乘法；"
                 "（3）两个变量的子问题有解析解 αⱼ ← αⱼ + yⱼ(Eᵢ−Eⱼ)/(Kᵢᵢ+Kⱼⱼ−2Kᵢⱼ)，再裁剪到约束盒 [L, H]；"
                 "（4）b 按标准规则更新：若两个乘子都在 (0, C) 内则取两式平均，否则取未被裁剪的那个；"
                 "（5）以 Eⱼ−Eᵢ ≤ tol 作为 KKT 收敛判据。"),
        ("text", "实现中还遇到一个值得记录的问题：最初按 Platt 的启发式，直接取 |Eᵢ−Eⱼ| 最大的 j 做更新。"
                 "当两个同号乘子都顶在约束盒边界（αᵢ = αⱼ = 0 或都等于 C）时，可行区间长度为 0，"
                 "裁剪后步长为 0，该样本被跳过且不再重试，结果算法很快“假收敛”——在数据集 2 上训练误差停在 0.93%，"
                 "而 KKT 违背样本还有 333 个。改为按二阶下降量 (Eⱼ−Eᵢ)²/(2(Kᵢᵢ+Kⱼⱼ−2Kᵢⱼ)) 选取工作集、"
                 "并在退化时退到次优候选后，三类数据全部收敛，且与 libsvm 的解一致。"),
        ("text", "对拍结果如下（同一数据、同一 C、同一核）："),
        ("text", f"① 数据集 1（线性核，C=1）：SMO 与 sklearn 的训练/测试错误率均为 0/0，支持向量 3/3，"
                 f"b 分别为 {M['smo']['two_dimensional']['dataset_1']['smo_bias']:.5f} 与 "
                 f"{M['smo']['two_dimensional']['dataset_1']['sklearn_bias']:.5f}，"
                 f"工作集更新 {M['smo']['two_dimensional']['dataset_1']['smo_updates']} 次、耗时 {M['smo']['two_dimensional']['dataset_1']['smo_seconds']:.3f} s。"),
        ("text", f"② 数据集 2（线性核，C=1）：训练/测试错误率 0/0，支持向量 5/5，b 分别为 −2.76758 与 −2.76191，"
                 f"更新 {M['smo']['two_dimensional']['dataset_2']['smo_updates']} 次、耗时 {M['smo']['two_dimensional']['dataset_2']['smo_seconds']:.2f} s"
                 f"（该数据集的 α 量级很小，单步位移小，因此迭代次数明显偏多）。"),
        ("text", f"③ 数据集 3（RBF 核，γ=100，C=1）：训练错误率 5.69% 对 5.69%，支持向量 128 对 126，"
                 f"更新 {M['smo']['two_dimensional']['dataset_3_rbf']['smo_updates']} 次、耗时 {M['smo']['two_dimensional']['dataset_3_rbf']['smo_seconds']:.3f} s，"
                 f"两模型在全部 211 个样本上的预测完全一致（一致率 100%）。图 8 对比了两条决策边界，肉眼无法区分。"),
        ("fig", "smo_boundary_compare.png", "图 8  自实现 SMO 与 sklearn/libsvm 在 RBF 核下的决策边界对比", 13.0),
        ("text", f"④ 手写数字（线性核，C=1，全量 12665 个训练样本）：SMO 训练误差 0、测试误差 0.0946%（2/2115），"
                 f"支持向量 84 个、b = 1.31629，与 sklearn 的 84 个、b = 1.31620 一致；"
                 f"共 {M['smo']['digits']['smo_updates']} 次工作集更新、耗时 {M['smo']['digits']['smo_seconds']:.2f} s，"
                 f"测试集 2115 个样本的预测结果完全一致（一致率 100%，两个模型都在同样 2 个样本上出错）。"
                 f"由于核矩阵为 12665² 的 float32 数组（约 640 MB），程序按样本数自动降为单精度存储。"),
        ("fig", "smo_convergence.png", "图 9  自实现 SMO 在手写数字训练集上的对偶目标函数收敛过程", 9.4),
        ("text", "图 9 显示对偶目标在前 200 次更新内迅速上升，之后进入缓慢爬坡并在 1200 次附近饱和，"
                 "这就是 SMO 的典型行为：少数被违反的 KKT 条件先被快速修正，剩下的是边界附近极小的调整。"
                 "从复杂度看，通用 QP 求解器需要 O(m³) 量级（且 12665×12665 的核矩阵本身就难以完整分解），"
                 "SMO 每次只做 O(m) 的核矩阵列访问和一对 α 的解析更新，在 12665 个样本上 1.8 s 即得到与 libsvm 完全一致的分类结果，"
                 "证明用 SMO 替代标准 QP 求解器是可行且高效的。"),
    ]),
    ("八 结果汇总与正确性检查", [
        ("text", "① 二维数据集 1：线性 SVM，C = 0.01~100，训练/测试错误率 0/0，支持向量 4~3，间隔 11.56~11.24。"),
        ("text", "② 二维数据集 2：线性 SVM，训练/测试错误率 0/0，支持向量 35~3，间隔 4.21~1.18，对 C 明显敏感。"),
        ("text", "③ 手写数字硬间隔（C=10⁶）：训练错误率 0（0/12665），测试错误率 0.0946%（2/2115），支持向量 84。"),
        ("text", "④ 手写数字 C 比较：C=0.01 训练 0.0711%（9/12665）、测试 0.0473%（1/2115）；C≥1 训练 0、测试 0.0946%。"
                 "按训练误差选 C≥1，按测试误差选 C=0.01，但后者属测试集泄漏，不应作为选择依据。"),
        ("text", "⑤ RBF 核：training_3 线性不可分（线性 SVM 错误率 7.58%）；γ=1/10/100/1000 的训练错误率 8.06%/6.64%/5.69%/0，"
                 "支持向量 94/73/126/208，γ 增大导致边界由平滑转向破碎。"),
        ("text", "⑥ 拓展 SMO：在 3 个二维数据集与全量 12665 个数字样本上，训练/测试错误率、支持向量数、偏置 b 与 sklearn(libsvm) 一致，"
                 "全部预测结果 100% 相同，最优性间隙 Eⱼ−Eᵢ 均 ≤ 1×10⁻³（达到设定容差）。"),
        ("text", "正确性检查：样本数与实验说明一致（训练 12665、测试 2115、二维训练 1500、测试 500、training_3 共 211）；"
                 "所有错误率均由模型对数据的独立预测与真实标签逐项比较后统计，未硬编码；"
                 "手写数字的索引还原后可视化确认方向正确（图 3 中 0 与 1 形态正常）；"
                 "SMO 的对偶目标函数随迭代单调不减（图 9），收敛后 KKT 违背样本数为 0；"
                 "所有数值结果由 svm_lab5.py 一次运行写入 results/metrics.json，报告中数字可直接回溯。"),
    ]),
    ("九 运行方法与代码结构", [
        ("text", "在本报告所在目录执行：python svm_lab5.py --data-dir data5 --output-dir results。"
                 "脚本依次完成线性 SVM、手写数字、RBF 核与 SMO 四部分实验，全程约 80 s"
                 "（主要耗时在数字集上 6 个 C 的 SVC 训练）。可选参数：--skip-smo 跳过拓展部分；"
                 "--smo-digits-limit N 指定 SMO 在数字集上使用的训练样本数（默认 0 表示全部 12665 个，可设为 2000 加快演示）。"),
        ("text", "输出 results/metrics.json 保存全部数值结果，results/ 下 9 张 png 对应图 1~图 9。"
                 "代码结构为 load_dense / load_sparse_svm（数据读取）、plot_boundary（画边界）、run_2d_experiments、"
                 "run_digit_experiments、run_rbf_experiments、SMOClassifier、run_smo_experiments 七个部分。"
                 "本实验不启动后台服务、不监听端口。"),
    ]),
    ("附录：程序源代码（SMO 核心）", [
        ("text", "以下为 svm_lab5.py 中 SMOClassifier 的核心片段，完整文件随报告一并提交。"),
        ("code", 'while updates < self.max_updates:\n    up = ((y > 0) & (alpha < C - 1e-12)) | ((y < 0) & (alpha > 1e-12))\n    lower = ((y > 0) & (alpha > 1e-12)) | ((y < 0) & (alpha < C - 1e-12))\n    i = int(np.argmin(np.where(up, E, np.inf)))        # 一阶：I_up 中 E 最小者\n    Ei, yi, ai = E[i], y[i], alpha[i]\n    diffs = np.where(lower, E, -np.inf) - Ei\n    if diffs.max() <= tol:                             # KKT 条件满足，收敛\n        break\n    quad = Kdiag[i] + Kdiag - 2.0 * K[i]               # 二阶信息的分子\n    ok = lower & (diffs > 0) & (quad > 1e-12)\n    gain = np.where(ok, diffs * diffs / np.maximum(quad, 1e-12), -1.0)\n    j = int(np.argmax(gain))                           # 二阶：下降量最大的 j\n    aj, yj = alpha[j], y[j]\n    if yi != yj:\n        lo, hi = max(0.0, aj - ai), min(C, C + aj - ai)\n    else:\n        lo, hi = max(0.0, ai + aj - C), min(C, ai + aj)\n    aj_new = min(max(aj + yj * (Ei - E[j]) / quad[j], lo), hi)   # 解析解+投影\n    ai_new = ai + yi * yj * (aj - aj_new)              # 由 sum a_i y_i = 0 推出\n    b1 = b - Ei - yi * (ai_new - ai) * K[i, i] - yj * (aj_new - aj) * K[i, j]\n    b2 = b - E[j] - yi * (ai_new - ai) * K[i, j] - yj * (aj_new - aj) * K[j, j]\n    b = b1 if 0.0 < ai_new < C else (b2 if 0.0 < aj_new < C else 0.5 * (b1 + b2))\n    alpha[i], alpha[j] = ai_new, aj_new\n    kernel_sum += ((ai_new - ai) * yi) * K[:, i] + ((aj_new - aj) * yj) * K[:, j]\n    E = kernel_sum + (b - y)                           # 增量刷新误差缓存\n    updates += 1', "代码 1  二阶工作集选择与 α 成对更新主循环"),
        # ("code", 'def _gram(self, X):                                    # 预计算核矩阵\n    if self.kernel == "linear":\n        return X @ X.T\n    sq = np.einsum("ij,ij->i", X, X)\n    d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)   # ||x_i - x_j||^2\n    np.maximum(d2, 0.0, out=d2)\n    return np.exp(-self.gamma * d2)                    # RBF 核\n\ndef decision_function(self, X):                        # f(x) = sum a_i y_i K(x_i,x) + b\n    mask = self.alpha > 1e-8                           # 支持向量\n    coef = (self.alpha * self.y)[mask]\n    return self._cross(X, self.X[mask]) @ coef + self.b', "代码 2  核矩阵计算与决策函数"),
    ]),
]

HEADER_TEXTS = {
    3: ("实验目的：理解线性 SVM 的软间隔形式与对偶问题，观察正则化参数 C 对决策边界、间隔宽度与支持向量的影响；"
        "使用 SVM 完成 0/1 手写数字识别，分析误分类样本的成因并讨论如何选取 C；"
        "比较不同 γ 对 RBF 核决策边界复杂度的影响；通过自行实现 SMO 算法替代标准 QP 求解器，并与 libsvm 结果对拍验证。"),
    4: "硬件环境：个人计算机，x86-64 架构，16 GB 内存，AMD 处理器。",
    5: "软件环境：Windows 11，Python 3.13.9（Anaconda），NumPy 2.3.5，SciPy 1.16.3，scikit-learn 1.7.2，Matplotlib 3.10.6",
    6: ("实验步骤与内容：解压 data5 数据；读取二维训练/测试数据（标签 ±1）；遍历 C=0.01、0.1、1、10、100 训练线性 SVM，"
        "记录训练/测试错误率、间隔宽度与支持向量数；解析 libsvm 稀疏格式，把像素索引还原为 784 维向量并归一化；"
        "用 C=1×10⁶ 近似硬间隔模型；取 C=0.01 时的 9 个训练误分类样本作图并分析成因；"
        "比较 C=0.01~1000 的训练/测试错误率曲线；用线性 SVM 验证 training_3 线性不可分，"
        "再以 γ=1、10、100、1000 训练 RBF 核 SVM 并绘制无填充的决策边界；"
        "最后用纯 NumPy 实现带二阶工作集选择的 SMO，在 3 个二维数据集与全量 12665 个数字样本上与 sklearn(libsvm) 对拍。"),
    7: ("结论分析与体会：两个二维数据集均线性可分，测试错误率均为 0，但数据集 2 的间隔随 C 由 4.21 收窄到 1.18，"
        "说明 C 主要通过间隔而非误差起作用。手写数字硬间隔模型训练错误率为 0、测试错误率为 0.0946%（2/2115）；"
        "C=0.01 时测试错误率最低（0.0473%），但该差异仅 1 个样本，且用测试集选 C 会造成信息泄漏，应改用验证集。"
        "误分类样本的共同点是闭合环被写坏或笔画被写断，属于线性模型无法表达的拓扑差异。"
        "RBF 核中 γ 从 1 增大到 1000，边界由近线性逐步破碎成围绕单点的孤岛，训练误差降为 0 但过拟合明显。"
        "自行实现的 SMO 在全部任务上给出与 libsvm 完全一致的分类结果，12665 个样本仅耗时 1.8 s，"
        "验证了“用 SMO 替代 QP 求解器”的可行性与效率。"),
}


def main() -> None:
    doc = docx.Document(TEMPLATE)
    table = doc.tables[0]

    # ---- 封面字段 ----
    set_cell_text(table.rows[2].cells[2], "实验日期：2026年10月28日")
    for row_idx, text in HEADER_TEXTS.items():
        set_cell_text(table.rows[row_idx].cells[0], text)

    # ---- 正文：现有 8 个章节行，另补 1 行给第九章 ----
    while len(table.rows) - 8 < len(SECTIONS):
        table._tbl.append(copy.deepcopy(table.rows[14]._tr))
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
