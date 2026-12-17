"""Figures 7 and 8 of the FlexAttention paper next to this reproduction, same style and scale.
AI-generated (Claude). paper_bars.csv: bar heights read from the paper's vector graphics (extract_paper_bars.py)."""
import csv, statistics as st, collections, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES, PAPER, OUT = sys.argv[1:4]
plt.rcParams.update({"font.family":"Arial"})
HK={"16":"MHA","2":"GQA"}; LN={"1024":"1k","4096":"4k","16384":"16k","65536":"64k","131072":"128k"}
paper={}
for r in csv.DictReader(open(PAPER)): paper[r["section"],r["heads"],r["dir"],r["cat"],r["backend"]]=float(r["value"])
def med(path,fields):
    d=collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        s=r["section"]; n=LN[r["N"]]; cat=n if s.startswith(("fig7_top","fig8_left")) else r["attn_type"]
        for f,k in fields:
            v=float(r[f] or "nan")
            if v==v: d[s,HK[r["Hkv"]],k,cat,r["backend"]].append(v)
    return {k:st.median(v) for k,v in d.items()}
kern=[("fwd_tflops","fwd"),("bwd_tflops","bwd")]
old=med(RES+"/raw.csv",kern); new=med(RES+"/fa3/raw.csv",kern)
ours={k:v for k,v in old.items() if k[4] in("math","efficient") and k[0].startswith("fig7")}
for k,v in new.items():
    if k[0].endswith("_fa3"):
        if k[4]=="fav3": ours[(k[0][:-4],)+k[1:]]=v
    else: ours[k]=v
for r in csv.DictReader(open(RES+"/medians.csv")):   # corrected decoding throughput
    if r["section"].startswith("fig8") and r["mem_bw_tbs"]:
        cat=LN[r["N"]] if r["section"]=="fig8_left" else r["attn_type"]
        ours[r["section"],HK[r["Hkv"]],"dec",cat,r["backend"]]=float(r["mem_bw_tbs"])
S={"math":("math","#055175"),"efficient":("mem-efficient","#088F99"),"cudnn":("cuDNN","#7DCCA1"),"fav2":("FlashAttention-2","#FCDE9C"),
   "fakv":("FlashDecoding","#FCDE9C"),"fav3":("FlashAttention-3","#EF756D"),"flex":("FlexAttention","#DB3777")}
INK,GREY,BG="#111A2B","#4A5468","#FBFBF9"
px=.72; W=1664
L=["1k","4k","16k","64k"]; V=["noop","causal","alibi","sliding_window","prefix_lm","softcap","document_mask"]
NAMES={"noop":"no mask","alibi":"ALiBi","sliding_window":"sliding win.","prefix_lm":"prefix LM","document_mask":"doc. mask"}
X0,X1=112,808   # left and right edge of a panel
def figure(name,section,d,cats,backends,ymax,step,yname,xname,H,note="",oom=True):
    rot=any(len(c)>7 for c in cats["MHA"])
    fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor=BG)
    for side,(title,data) in enumerate((("Paper",paper),("My reproduction",ours))):
        bottom=184 if rot else 130
        ax=fig.add_axes([(side*850+X0)/W,bottom/H,(X1-X0)/W,(H-bottom-104)/H],facecolor=BG)
        groups=[(h,c) for h in("MHA","GQA") for c in cats[h]]; n=len(groups); w=.86/len(backends)
        for i,(h,c) in enumerate(groups):
            for j,b in enumerate(backends):
                x=i+.07+(j+.5)*w; v=data.get((section,h,d,c,b))
                if v is None:
                    if b=="math" and oom: ax.text(x,ymax*.012,"OOM",rotation=90,ha="center",va="bottom",fontsize=15*px,color=S[b][1])
                    else: ax.text(x,ymax*.004,"x",ha="center",va="bottom",fontsize=19*px,color="#B8860B" if b in("fav2","fakv") else S[b][1],weight="bold")
                else: ax.bar(x,v,w*.94,color=S[b][1],zorder=3)
        ax.set_xlim(0,n); ax.set_ylim(0,ymax); ax.set_yticks([step*k for k in range(int(ymax/step+1e-9)+1)])
        ax.yaxis.grid(True,color="#DDE2EA",lw=1,zorder=0); ax.set_axisbelow(True)
        for s in ax.spines.values(): s.set_color("#9AA3B2"); s.set_linewidth(1.2)
        ax.tick_params(length=0,labelsize=24*px,labelcolor=GREY,pad=4)
        ax.set_xticks([i+.5 for i in range(n)])
        if rot: ax.set_xticklabels([NAMES.get(c,c) for _,c in groups],rotation=42,ha="right",rotation_mode="anchor",fontsize=20*px)
        else: ax.set_xticklabels([NAMES.get(c,c) for _,c in groups],fontsize=(19 if "noop" in cats["MHA"] else 24)*px)
        k=len(cats["MHA"]); ax.axvline(k,color="#9AA3B2",lw=1.2)
        for a,b_,t in((0,k,"16 key/value heads"),(k,n,"2 key/value heads (GQA)")):
            fig.text((side*850+X0+(a+b_)/2/n*(X1-X0))/W,54/H,t,ha="center",va="bottom",fontsize=25*px,color=INK)
        fig.text((side*850+X0)/W,(H-92)/H,title,ha="left",va="bottom",fontsize=32*px,color=INK,weight="bold")
        fig.text((side*850+(X0+X1)/2)/W,12/H,xname,ha="center",va="bottom",fontsize=26*px,color=INK,weight="bold")
        fig.text((side*850+26)/W,(bottom+(H-bottom-104)/2)/H,yname,ha="center",va="center",rotation=90,fontsize=(22 if rot else 25)*px,color=INK,weight="bold")
        fig.text((side*850+X1)/W,(H-90)/H,note,ha="right",va="bottom",fontsize=24*px,color=GREY)
    hs=[plt.Rectangle((0,0),1,1,color=S[b][1]) for b in backends]
    fig.legend(hs,[S[b][0] for b in backends],loc="upper center",bbox_to_anchor=(.5,1.0),ncol=len(backends),frameon=False,fontsize=25*px,handlelength=.9,handleheight=.9,columnspacing=1.5,handletextpad=.45,borderaxespad=.1)
    fig.savefig(f"{OUT}/{name}.png",dpi=200,facecolor=BG); plt.close(fig)
FL,TB="Speed in TFLOPS (higher is better)","Speed in TB/s (higher is better)"; SL,AR="Sequence length (tokens)","Attention rule"
b6=["math","efficient","cudnn","fav2","fav3","flex"]; b5=b6[1:]
for d in("fwd","bwd"):
    figure("compare_causal_"+d,"fig7_top",d,{"MHA":L,"GQA":L},b6,620,100,FL,SL,640)
    figure("compare_variants_"+d,"fig7_bottom",d,{"MHA":V,"GQA":V},b5,620,100,FL,AR,664,"16k tokens")
D=["noop","causal","alibi","softcap"]
figure("compare_decoding_length","fig8_left","dec",{"MHA":L,"GQA":L+["128k"]},["math","fakv","flex"],2.75,.5,TB,"Cached tokens",640)
figure("compare_decoding_variants","fig8_right","dec",{"MHA":D,"GQA":D},["math","efficient","cudnn","fakv","flex"],2.75,.5,TB,AR,640,"16k cached tokens",oom=False)
w=csv.writer(open(OUT+"/compare_values.csv","w")); w.writerow(["section","heads","dir","category","backend","paper","reproduction"])
for k in sorted(set(paper)|{q for q in ours if q[0] in("fig7_top","fig7_bottom","fig8_left","fig8_right")}): w.writerow([*k,paper.get(k,""),round(ours[k],3) if k in ours else ""])
g=lambda s,d,b,D_:(min(x:=[D_[k[:4]+("flex",)]/v for k,v in D_.items() if k[0]==s and k[2]==d and k[4]==b]),max(x))
for s in("fig7_top","fig7_bottom"):
    for d in("fwd","bwd"):
        for b in("fav2","fav3","cudnn"): print(s,d,b,"paper %.2f-%.2f"%g(s,d,b,paper),"ours %.2f-%.2f"%g(s,d,b,ours))
