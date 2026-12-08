import json,re
from pathlib import Path
import pymupdf
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parent.parent
preview=Path('/tmp/interview-pdf-preview')
preview.mkdir(exist_ok=True)
doc=pymupdf.open(root/'大模型推理加速面试手册_80题_A4打印版.pdf')
manifest=json.loads((root/'生成清单.json').read_text())
alltext=''.join(p.get_text() for p in doc)
assert '\ufffd' not in alltext
for n in range(1,81):
    p=doc[manifest['questions'][str(n)]-1]
    assert f'Q{n:02d}' in p.get_text(),n
body_counts=[]
for m in manifest['page_meta']:
    if m['body']:
        t=doc[m['page']-1].get_text()
        body_counts.append(len(re.findall(r'Q\d{2}',t)))
assert body_counts==[2]*40,body_counts
bad=[]
for i,p in enumerate(doc):
    for block in p.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:
                x0,y0,x1,y1=span['bbox']
                if x0<45 or x1>p.rect.width-48 or y0<14 or y1>p.rect.height-14:
                    bad.append((i+1,span['text'],span['bbox']))
assert not bad,bad[:10]
links=sum(len(p.get_links()) for p in doc)
assert links>=80,links
# 目录目标与实际题目页一致。
internal=[]
for p in doc:
    internal.extend(l for l in p.get_links() if l.get('kind')==pymupdf.LINK_GOTO)
assert len(internal)>=80,len(internal)
assert all(0<=l['page']<len(doc) for l in internal)
qoutline=[r for r in doc.get_toc() if re.match(r'Q\d{2} ',r[1])]
assert len(qoutline)==80
for level,title,page in qoutline:
    n=int(title[1:3]);assert manifest['questions'][str(n)]==page
selected=sorted({0,1,2,4,5,6,11,12,17,25,35,len(doc)-2,len(doc)-1})
for index in selected:
    doc[index].get_pixmap(matrix=pymupdf.Matrix(1.25,1.25),alpha=False).save(preview/f'page_{index+1:02d}.png')
thumbs=[]
for index in [0,1,2,5,11,17,25,35,len(doc)-2,len(doc)-1]:
    im=Image.open(preview/f'page_{index+1:02d}.png').convert('RGB')
    im.thumbnail((430,610))
    panel=Image.new('RGB',(450,645),'#dddddd');panel.paste(im,((450-im.width)//2,20))
    ImageDraw.Draw(panel).text((10,625),f'PAGE {index+1}',fill='black')
    thumbs.append(panel)
contact=Image.new('RGB',(900,3225),'white')
for j,panel in enumerate(thumbs):contact.paste(panel,((j%2)*450,(j//2)*645))
contact.save(preview/'contact.png')
report=dict(pages=len(doc),questions=80,body_pages=40,two_questions_per_body_page=True,outline_entries=len(doc.get_toc()),links=links,text_bounds_checked=True,replacement_characters=0,outline_targets_checked=True,visual_review='pending')
(root/'PDF检查.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False))
