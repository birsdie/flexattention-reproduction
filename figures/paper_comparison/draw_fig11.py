"""One-GPU half of the paper's Figure 11 next to this reproduction, same style and scale. AI-generated (Claude).
Usage: python draw_fig11.py results/llama31/e2e_medians.csv paper_fig11.csv compare_inference.png"""
import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
MED,PAPER,OUT=sys.argv[1:4]
plt.rcParams.update({"font.family":"Arial"})
paper={(int(r["context"]),r["impl"]):float(r["tok_s"]) for r in csv.DictReader(open(PAPER))}
ours={(int(r["context"]),r["impl"]):float(r["total_tok_s"]) for r in csv.DictReader(open(MED))}  # includes prefill
STATED={("Paper",16384):"2.04×"}   # the paper's text says 2.04; its bars give 2.047
C=[2048,4096,8192,16384]; S={"sdpa":("SDPA","#088F99"),"flex":("FlexAttention","#DB3777")}
INK,GREY,BG="#111A2B","#4A5468","#FBFBF9"; px=.72; W,H=1664,600; X0,X1=112,808; bottom=96; top=104; ymax=200
fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor=BG)
for side,(title,data) in enumerate((("Paper",paper),("My reproduction",ours))):
    ax=fig.add_axes([(side*850+X0)/W,bottom/H,(X1-X0)/W,(H-bottom-top)/H],facecolor=BG)
    for i,c in enumerate(C):
        for j,b in enumerate(("sdpa","flex")):
            x=i+.5+(j-.5)*.36; v=data[c,b]
            ax.bar(x,v,.34,color=S[b][1],zorder=3)
            ax.text(x,v-4,f"{v:.0f}",ha="center",va="top",fontsize=26*px,color="white",weight="bold",zorder=4)
        r=data[c,"flex"]/data[c,"sdpa"]; print(title,c,data[c,"sdpa"],data[c,"flex"],round(r,3))
        ax.text(i+.5,max(data[c,"sdpa"],data[c,"flex"])+5,STATED.get((title,c),f"{r:.2f}×"),ha="center",va="bottom",fontsize=32*px,color=INK,weight="bold",zorder=4)
    ax.set_xlim(0,4); ax.set_ylim(0,ymax); ax.set_yticks([0,50,100,150,200])
    ax.yaxis.grid(True,color="#DDE2EA",lw=1,zorder=0); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_color("#9AA3B2"); s.set_linewidth(1.2)
    ax.tick_params(length=0,labelsize=26*px,labelcolor=GREY,pad=5)
    ax.set_xticks([i+.5 for i in range(4)]); ax.set_xticklabels([f"{c//1024}k" for c in C])
    fig.text((side*850+X0)/W,(H-92)/H,title,ha="left",va="bottom",fontsize=32*px,color=INK,weight="bold")
    fig.text((side*850+X1)/W,(H-90)/H,"1 × H100",ha="right",va="bottom",fontsize=26*px,color=GREY)
    fig.text((side*850+(X0+X1)/2)/W,12/H,"Context length (tokens)",ha="center",va="bottom",fontsize=26*px,color=INK,weight="bold")
    fig.text((side*850+26)/W,(bottom+(H-bottom-top)/2)/H,"Speed in tokens/s (higher is better)",ha="center",va="center",rotation=90,fontsize=24*px,color=INK,weight="bold")
fig.legend([plt.Rectangle((0,0),1,1,color=S[b][1]) for b in S],[S[b][0] for b in S],loc="upper center",bbox_to_anchor=(.5,1.0),ncol=2,frameon=False,fontsize=27*px,handlelength=.9,handleheight=.9,columnspacing=1.8,handletextpad=.45,borderaxespad=.1)
fig.savefig(OUT,dpi=200,facecolor=BG)
