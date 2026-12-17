"""Reads the bar heights of Figures 7 and 8 from the paper PDF (arXiv 2412.05496v1, page 9). AI-generated (Claude).
Usage: python extract_paper_bars.py flex.pdf   (needs PyMuPDF; writes paper_bars.csv)"""
import pymupdf, csv, collections, sys
p=pymupdf.open(sys.argv[1])[8]
COL={(.02,.32,.46):'math',(.03,.56,.6):'efficient',(.49,.8,.63):'cudnn',(.99,.87,.61):'fav2',(.94,.46,.43):'fav3',(.86,.22,.47):'flex'}
bars=[];grid=[]
for d in p.get_drawings():
    f=tuple(round(x,2) for x in d['fill']) if d['fill'] else None
    for it in d['items']:
        if f in COL and it[0]=='re': bars.append((COL[f],it[1]))
        if it[0]=='l' and abs(it[1].y-it[2].y)<.01 and it[2].x-it[1].x>150: grid.append((round(it[1].y,2),round(it[1].x,1),round(it[2].x,1)))
print('grid',sorted(set(grid)))
print('kinds',collections.Counter(b for b,_ in bars))
charts={'fig7_top':(210,315,600),'fig7_bottom':(345,450,500),'fig8':(550,640,2)}
for n,(a,b,m) in charts.items():
    r=[(k,q) for k,q in bars if a<q.y1<b and q.y1-q.y0>0]
    print(n,len(r),'bottoms',collections.Counter(round(q.y1,1) for _,q in r).most_common(3),'x',min(q.x0 for _,q in r),max(q.x1 for _,q in r),'legend/other heights',sorted(round(q.height,1) for _,q in r)[:6])
L=['1k','4k','16k','64k']; V=['noop','causal','alibi','sliding_window','prefix_lm','softcap','document_mask']
P=[('MHA','fwd'),('GQA','fwd'),('MHA','bwd'),('GQA','bwd')]
D=['noop','causal','alibi','softcap']
spec=[('fig7_top',111.2,514.7,210,312.01,101.8/600,[(h,d,l) for h,d in P for l in L]),
('fig7_bottom',87.3,538.8,345,448.52,(448.51-363.3)/500,[(h,d,v) for h,d in P for v in V]),
('fig8_left',81.4,290.0,570,624.57,(624.56-576.64)/2,[('MHA','dec',l) for l in L]+[('GQA','dec',l) for l in L+['128k']]),
('fig8_right',324.4,536.8,570,630.56,(630.55-579.52)/2,[(h,'dec',v) for h in('MHA','GQA') for v in D])]
out=[]
for n,x0,x1,y0,yb,s,cats in spec:
    w=(x1-x0)/len(cats)
    for k,q in bars:
        if y0<q.y1 and abs(q.y1-yb)<.15 and x0<q.x0<x1:
            c=cats[int(((q.x0+q.x1)/2-x0)/w)]
            out.append([n,*c,'fakv' if n.startswith('fig8') and k=='fav2' else k,round(q.height/s,3 if 'fig8' in n else 1)])
csv.writer(open('paper_bars.csv','w')).writerows([['section','heads','dir','cat','backend','value']]+out)
T={tuple(r[:5]):r[5] for r in out}; assert len(T)==len(out),(len(T),len(out))
for n in('fig7_top','fig7_bottom'):
  for d in('fwd','bwd'):
    for b in('fav2','fav3'):
        r={k[1]+' '+k[3]:round(T[(n,k[1],d,k[3],'flex')]/v,2) for k,v in T.items() if k[0]==n and k[2]==d and k[4]==b}
        print(n,d,b,min(r.values()),max(r.values()),r)
r={k:round(T[(k[0],k[1],'dec',k[3],'flex')]/v,2) for k,v in T.items() if k[4]=='fakv'}; print(r)
for h,d in P: print(h,d,[(l,{b:T.get(('fig7_top',h,d,l,b)) for b in('math','efficient','cudnn','fav2','fav3','flex')}) for l in L])
