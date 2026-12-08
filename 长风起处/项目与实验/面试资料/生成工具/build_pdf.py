"""读取手册内容.json，生成 A4 两题一页、带书签和目录的打印版 PDF。"""
import json
import re
import hashlib
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT.parent
DATA=json.loads((ROOT/'手册内容.json').read_text())
PDF=ROOT/'大模型推理加速面试手册_80题_A4打印版.pdf'
for weight in [400,500]:
    path=ROOT/'字体'/f'NotoSansSC-{weight}.ttf'
    pdfmetrics.registerFont(TTFont('CN'+str(weight),str(path)))
pdfmetrics.registerFontFamily('CN400',normal='CN400',bold='CN500',italic='CN400',boldItalic='CN500')
corpus=json.dumps(DATA,ensure_ascii=False)+Path(__file__).read_text()
available=set(pdfmetrics.getFont('CN400').face.charToGlyph)
missing={ch for ch in corpus if ord(ch)>31 and ord(ch) not in available}
if missing:
    raise RuntimeError('中文字体缺少字符：'+''.join(sorted(missing)))
W,H=A4
LEFT=53
RIGHT=W-53
WIDTH=RIGHT-LEFT-12
BOTTOM=51
styles={}
for name,size,leading,font in [('body',11.2,16.8,'CN400'),('title',12.6,18.4,'CN500'),('chapter',16,23,'CN500'),('small',9.4,14,'CN400'),('toc',10.4,15,'CN400'),('intro',10.5,15.5,'CN400'),('cover',27,39,'CN500')]:
    styles[name]=ParagraphStyle(name,fontName=font,fontSize=size,leading=leading,wordWrap='CJK',splitLongWords=True,textColor='#111111',spaceAfter=0,allowWidows=0,allowOrphans=0)

def para(text,style='body',markup=False):
    return Paragraph(text if markup else escape(text),styles[style])

page_meta=[]
q_pages={}
chapter_pages={}
c=None
pno=0
current_chapter=''
y=0
used=0

def draw_p(text,style='body',gap=5,markup=False):
    global y
    p=para(text,style,markup)
    _,h=p.wrap(WIDTH,1000)
    if y-h < BOTTOM-1:
        raise RuntimeError(('Page overflow',pno,text[:80],y,h))
    p.drawOn(c,LEFT,y-h)
    y-=h+gap
    return h

def new_page(label='',body=False):
    global pno,y,used,current_chapter
    if pno:
        c.showPage()
    pno+=1
    used=0
    current_chapter=label
    page_meta.append(dict(page=pno,label=label,body=body))
    c.setFillColorRGB(0,0,0)
    c.setFont('CN400',8.6)
    c.drawString(LEFT,H-30,'推理加速面试手册 · v1.1')
    c.drawRightString(RIGHT,H-30,label)
    c.setStrokeColorRGB(.65,.65,.65)
    c.setLineWidth(.35)
    c.line(LEFT,H-38,RIGHT,H-38)
    c.setFont('CN400',9)
    c.drawString(LEFT,29,'2026-12-05｜A4 · 黑白打印友好')
    c.drawRightString(RIGHT,29,str(pno))
    y=H-57

def bookmark(key,title,level=0):
    c.bookmarkPage(key)
    c.addOutlineEntry(title,key,level=level,closed=False)

def qparts(q):
    return [
        (f"Q{q['id']:02d}  {q['title']} 〔{q['level']}〕",'title',6),
        ('<b>背诵版｜</b>'+escape(q['answer']),'body',6),
        ('<b>理解补充｜</b>'+escape(q['explain']),'body',5),
        ('<b>追问 1｜</b>'+escape(q['followups'][0]),'body',4),
        ('<b>追问 2｜</b>'+escape(q['followups'][1]),'body',5),
        ('<b>记忆线索｜</b>'+escape(q['cue']),'body',7),
        ('自检：□ 需看答案  □ 能独立讲  □ 能回答追问     复习日期：____________','small',9),
    ]

def question(q):
    global y,used
    parts=qparts(q)
    height=sum(para(t,s,True).wrap(WIDTH,1000)[1]+gap for t,s,gap in parts)
    if used>=2 or y-height<BOTTOM:
        new_page(current_chapter,True)
    q_pages[q['id']]=pno
    bookmark('q'+str(q['id']),f"Q{q['id']:02d} {q['title']}",1)
    for text,style,gap in parts:
        draw_p(text,style,gap,True)
    used+=1
    if used==1:
        c.setStrokeColorRGB(.72,.72,.72)
        c.line(LEFT,y+1,RIGHT,y+1)
        y-=11

refs=[
('P1A','项目一：README.md','01_单卡LLM推理引擎/README.md'),
('P1B','项目一：架构与实现.md、engine.py、serve.py','01_单卡LLM推理引擎/架构与实现.md'),
('P1C','项目一：实验报告.md；full_evaluation.json','01_单卡LLM推理引擎/实验报告.md'),
('P2A','项目二：README.md、架构与实现.md','02_成本感知投机解码/架构与实现.md'),
('P2B','项目二：性能优化报告.md','02_成本感知投机解码/性能优化报告.md'),
('P2C','项目二：fast_policy.py、fast_runtime.py','02_成本感知投机解码/fast_policy.py'),
('P2D','项目二：实验报告.md；optimized_evaluation.json','02_成本感知投机解码/实验报告.md'),
('R1','Python 3.12：类与数据结构','https://docs.python.org/3.12/tutorial/classes.html'),
('R2','Python 3.12：浅拷贝与深拷贝','https://docs.python.org/3.12/library/copy.html'),
('R3','Python 3.12：线程与 GIL','https://docs.python.org/3.12/library/threading.html'),
('R4','C++ Core Guidelines：资源、生命周期与所有权','https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines'),
('R5','Linux man-pages：pthreads','https://man7.org/linux/man-pages/man7/pthreads.7.html'),
('R6','Linux man-pages：mmap','https://man7.org/linux/man-pages/man2/mmap.2.html'),
('R7','PyTorch 2.14：CUDA semantics、分配器、计时与图','https://docs.pytorch.org/docs/2.14/notes/cuda.html'),
('R8','NVIDIA：CUDA Programming Guide','https://docs.nvidia.com/cuda/cuda-programming-guide/index.html'),
('R9','PyTorch：Accelerating PyTorch with CUDA Graphs','https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/'),
('R10','PyTorch 2.14：Profiler','https://docs.pytorch.org/docs/2.14/profiler.html'),
('R11','PyTorch 2.14：Autograd mechanics','https://docs.pytorch.org/docs/2.14/notes/autograd.html'),
('R12','PyTorch 2.14：Tensor Views','https://docs.pytorch.org/docs/2.14/tensor_view.html'),
('R13','PyTorch 2.14：nn.Module','https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html'),
('R14','PyTorch 2.14：scaled_dot_product_attention','https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html'),
('R15','Transformers：How caching works','https://huggingface.co/docs/transformers/cache_explanation'),
('R16','GQA 原始论文（2023）','https://arxiv.org/abs/2305.13245'),
('R17','Transformers：Qwen2 模型说明','https://huggingface.co/docs/transformers/model_doc/qwen2'),
('R18','Transformers：量化概览','https://huggingface.co/docs/transformers/quantization/overview'),
('R19','RoFormer / RoPE 原始论文（2021）','https://arxiv.org/abs/2104.09864'),
('R20','vLLM：Paged Attention 与前缀缓存','https://docs.vllm.ai/en/latest/design/paged_attention/'),
('R21','Fast Inference from Transformers via Speculative Decoding','https://arxiv.org/abs/2211.17192'),
('R22','Hugging Face：动态投机解码','https://huggingface.co/blog/dynamic_speculation_lookahead'),
('R23','vLLM：Automatic Prefix Caching','https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/'),
('R24','Microsoft：WSL 中启用 NVIDIA CUDA','https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl'),
('R25','vLLM：推理引擎官方文档','https://docs.vllm.ai/en/latest/'),
('R26','Python 3.12：http.server 与使用边界','https://docs.python.org/3.12/library/http.server.html'),
('R27','FastAPI：并发与 async/await','https://fastapi.tiangolo.com/async/'),
('R28','NVIDIA TensorRT-LLM：官方文档','https://nvidia.github.io/TensorRT-LLM/'),
('R29','PyTorch 2.14：Tensor Attributes 与精度类型','https://docs.pytorch.org/docs/2.14/tensor_attributes.html'),
]

# 两遍构建：第一遍获得真实页码，第二遍写入可点击目录。
for pass_index in range(2):
    known_q=q_pages.copy()
    known_ch=chapter_pages.copy()
    q_pages={};chapter_pages={};page_meta=[];pno=0
    c=canvas.Canvas(str(PDF),pagesize=A4,pageCompression=1)
    c.setTitle(DATA['meta']['title']+'｜80题核心版')
    c.setAuthor('项目学习资料 · 结合仓库实现整理')
    c.setSubject('AI Infra / 推理系统 / 投机解码 / 岗位基础')
    c.setViewerPreference('Duplex','DuplexFlipLongEdge')
    new_page('封面')
    bookmark('cover','封面')
    y=H-160
    draw_p('大模型推理加速','cover',4)
    draw_p('面试手册','cover',25)
    draw_p('项目一 · 项目二 · 岗位基础','chapter',15)
    draw_p('80 题核心版｜口述背诵＋理解补充＋追问短答','body',27)
    draw_p('适用：本科实习面试准备，推理系统与推理优化方向。','body',10)
    draw_p('版本：v1.1　　整理日期：2026-12-05','body',28)
    draw_p('使用原则','title',8)
    draw_p('先练 30–60 秒讲清主线，再用追问检查理解。数据要连同条件一起记，尚不能独立解释的实现不要冒称已掌握。','body',10)
    draw_p('版式：A4、黑白友好、正文 11.2 磅，每页最多两题。建议原尺寸、双面长边翻页打印；电子版支持目录和题目书签。','body',12)
    draw_p('本版不含现场代码修改题，也不是完整计算机课程。进阶题单独标注，可在核心口述稳定后再补。','body',12)

    new_page('如何使用')
    bookmark('guide','如何使用与速记数据')
    draw_p('如何使用这本手册','chapter',12)
    for text in [
        '每题顺序：看题口述 → 核对背诵版 → 理解补充 → 盖住答案回答两条追问 → 勾选自检状态。无需逐字照抄，只要机制、条件和结论准确。',
        '建议每轮学习 4–6 题；次日、数日后和一周后再次闭卷回忆。复习间隔按实际遗忘情况调整，不以看完页数代替能讲清楚。',
        '先读项目一、二介绍题与 Q61–Q69；再围绕具体缺口查基础章节。核心原理完整解释放基础章，项目题重点讲当前实现、证据与边界。',
        '项目题是一种技术口述范本，不是个人经历证明。使用“我”之前，先确认能解释相关模块、指出源码并复现实验；AI 辅助、框架复用和本人改动应如实说明。',
        '本版数据截至 2026-12-05，来自仓库既有报告，本次编册未重跑 GPU 实验。源码与报告可能后续变化，复习前核对版本。框架 API 细节以项目锁定环境为准。',
    ]:
        draw_p(text,'body',10)
    draw_p('必须连条件记住的数据','title',10)
    for text in [
        '项目一：FP32、0.5B、小批量、每负载 6 请求；burst 连续 76.02 token/s，串行 36.60，静态 59.45。仅三轮中位数，固定策略顺序。',
        '项目二：FP16、目标 1.5B＋草稿 0.5B、batch 1、模型与图已准备；整体 1.831×，同图后端增量 1.186×；16 配置中 11 个有增量。',
        '项目二首版整体 0.882×；暂停消融没有稳定独立增益。性能配置是合成样本，多个配置共享提示词，不当成独立生产任务。',
    ]:
        draw_p(text,'body',10)

    new_page('技术栈速览')
    bookmark('stack','技术栈速览：职责与替代方案')
    draw_p('技术栈速览｜先讲职责，再讲取舍','chapter',10)
    draw_p('阅读 Q73–Q80 前先建立这张地图。项目一的服务基线、项目二的图执行与项目三的算子成果分开陈述；使用过某工具不等于已比较所有替代方案。','body',12)
    for title,text in [
        ('运行环境', 'Windows＋WSL2 Ubuntu＋独立 Python 环境：保留桌面并使用 Linux 实验环境；原生 Windows/Linux 与容器是其他可评估路径。'),
        ('语言分工', 'Python 控制生成、调度和实验，PyTorch 原生后端执行计算；有证据的热点才考虑下沉 C++/CUDA。'),
        ('模型与框架', 'PyTorch＋Transformers，Qwen2.5-0.5B/1.5B：复用可靠 forward，显式实现控制逻辑；成熟引擎适合部署和独立对照。'),
        ('注意力与精度', 'SDPA；项目一完整服务 FP32，项目二 FP16：先区分正确性基线与容量需求；BF16、量化、自定义 Attention 另测。'),
        ('缓存与图执行', '项目一请求独占连续 KV，项目二固定 KV＋CUDA Graph：分别侧重请求状态与重复执行；分页 KV 是另一个管理方案。'),
        ('服务接口', 'ThreadingHTTPServer＋条件变量＋单 GPU 工作线程：本地 JSON 原型；FastAPI/ASGI 可用于后续接口与流式层，不自动替代调度。'),
        ('实验工具', '同步墙钟、CUDA 诊断、JSON 原始记录、固定权重 revision 和源码哈希；每项工具都服务于正确性、归因或复现。'),
    ]:
        draw_p('<b>'+escape(title)+'｜</b>'+escape(text),'body',11,True)
    draw_p('选型回答模板：当前目标与资源约束 → 所选方案解决什么 → 代价是什么 → 哪些条件变化后会换方案。未经实测，不做绝对速度或优劣排名。','body',10)

    # 每个目录页三个章节，80题全部索引。
    for chunk in range(0,len(DATA['chapters']),3):
        new_page('目录')
        if chunk==0:bookmark('contents','目录')
        draw_p('目录｜点击题目可跳转','chapter',10)
        for ci in range(chunk,min(chunk+3,len(DATA['chapters']))):
            ch=DATA['chapters'][ci]
            pg=known_ch.get(ci,'—')
            draw_p(f"{ci+1}. {ch['title']}　/　{pg}",'title',5)
            for q in ch['items']:
                label=f"Q{q['id']:02d}  {q['title']}"
                if q['level']=='进阶':label+='〔进阶〕'
                label+='　'+str(known_q.get(q['id'],'—'))
                draw_p(f'<link href="#q{q["id"]}">{escape(label)}</link>','toc',2,True)
            y-=9

    for ci,ch in enumerate(DATA['chapters']):
        new_page(ch['title'],True)
        chapter_pages[ci]=pno
        bookmark('chapter'+str(ci),f"{ci+1}. {ch['title']}")
        draw_p(ch['title'],'chapter',7)
        draw_p(ch['intro'],'intro',12)
        for q in ch['items']:
            question(q)

    new_page('资料来源与核对')
    bookmark('sources','资料来源与项目证据')
    draw_p('资料来源与项目证据','chapter',10)
    draw_p('本地路径均相对“项目与实验/”。项目事实按已交付代码与报告核对，性能数字保留原报告口径；外部资料为原理与接口参考，答案为独立概括。网页核对日期：2026-12-05。','body',12)
    for code,title,url in refs:
        content=f'<b>[{code}] {escape(title)}</b><br/>'
        if url.startswith('https://'):
            content+=f'<link href="{escape(url)}">{escape(url)}</link>'
        else: content+=escape(url)
        pp=para(content,'small',True)
        _,hh=pp.wrap(WIDTH,1000)
        if y-hh<BOTTOM:
            new_page('资料来源与核对')
        draw_p(content,'small',10,True)
    if pass_index==1 and (known_q!=q_pages or known_ch!=chapter_pages):
        raise RuntimeError('目录页码第二遍发生变化')
    c.save()

(ROOT/'生成清单.json').write_text(json.dumps(dict(pages=pno,questions=q_pages,chapters=chapter_pages,page_meta=page_meta),ensure_ascii=False,indent=2),encoding='utf-8')
sources=[
    '01_单卡LLM推理引擎/README.md','01_单卡LLM推理引擎/架构与实现.md','01_单卡LLM推理引擎/实验报告.md','01_单卡LLM推理引擎/engine.py','01_单卡LLM推理引擎/serve.py','01_单卡LLM推理引擎/本地GPU环境.md',
    '02_成本感知投机解码/README.md','02_成本感知投机解码/架构与实现.md','02_成本感知投机解码/实验报告.md','02_成本感知投机解码/性能优化报告.md','02_成本感知投机解码/fast_policy.py','02_成本感知投机解码/fast_runtime.py',
    '01_单卡LLM推理引擎/results/full_evaluation.json','02_成本感知投机解码/results/optimized_evaluation.json',
]
manifest={name:hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() for name in sources}
(ROOT/'来源快照.json').write_text(json.dumps(dict(date='2026-12-05',files=manifest,external_references=refs),ensure_ascii=False,indent=2),encoding='utf-8')
print(str(PDF));print('pages',pno,'questions',len(q_pages))
