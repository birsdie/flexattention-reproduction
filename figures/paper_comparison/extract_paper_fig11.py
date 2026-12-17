"""Reads the one-GPU half of Figure 11 (Llama 3.1-8B) from the paper PDF (arXiv 2412.05496v1, page 10).
AI-generated (Claude). Usage: python extract_paper_fig11.py flex.pdf   (needs PyMuPDF; writes paper_fig11.csv)"""
import pymupdf, csv, sys
p=pymupdf.open(sys.argv[1])[9]
COL={(.03,.56,.6):'sdpa',(.86,.22,.47):'flex'}; BASE,TOP=544.52,461.76   # y of 0 and of 150 tokens/s
bars={'sdpa':[],'flex':[]}
for d in p.get_drawings():
    f=tuple(round(x,2) for x in d['fill']) if d['fill'] else None
    for it in d['items']:
        if f in COL and it[0]=='re' and abs(it[1].y1-BASE)<.1 and 84.9<it[1].x0<174: bars[COL[f]].append(it[1])
out=[]
for b,r in bars.items():
    assert len(r)==4
    for c,q in zip((2048,4096,8192,16384),sorted(r,key=lambda q:q.x0)): out.append([c,b,round(q.height/(BASE-TOP)*150,1)])
csv.writer(open('paper_fig11.csv','w')).writerows([['context','impl','tok_s']]+out)
