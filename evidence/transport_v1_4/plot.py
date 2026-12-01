"""Draw the descriptive pooled 32-way comparison from the sealed analysis."""
import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
STAGES = ("first","bank1","bank2","bank3","bank4","bank5","inj1","res1","inj3","res3","inj5","res5","native")
LABELS = ("First deposit","Bank after write 1","Bank after write 2","Bank after write 3","Bank after write 4",
          "Bank after write 5","Query injection 1","Post-read residual 1","Query injection 3","Post-read residual 3",
          "Query injection 5","Post-read residual 5","Native head")

def draw(summary, output):
    metrics = summary["families"]["writer"]["pooled"]["metrics"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"iwt-v14"})
    fig,axes = plt.subplots(1,2,figsize=(9,5.6),sharey=True)
    fig.subplots_adjust(left=.23,right=.98,bottom=.16,top=.83,wspace=.11)
    fig.suptitle("Cue identity across five writes and the reset query",x=.04,y=.98,ha="left",weight="bold",fontsize=16)
    fig.text(.04,.91,"32-way exact accuracy on the same streams. Whiskers show paired-context bootstrap 95% intervals.",fontsize=10)
    y=list(range(len(STAGES)))
    for ax,domain in zip(axes,("familiar","unseen")):
        ax.axhspan(-.5,5.5,color="#EAF2F4",zorder=-3)
        ax.axhline(11.5,color="#acb5b9",lw=.8)
        ax.axvline(100/32,color="#879296",lw=1,ls=":",zorder=-1)
        for arm,color,offset,shape in (("own","#0b6471",-.14,"o"),("swapped","#aa5b2c",.14,"s")):
            for row,stage in enumerate(STAGES):
                m=metrics[f"{domain}/{stage}/{arm}/c"]
                point=m["mean"]*100
                lo,hi=(v*100 for v in m["ci95"])
                ax.errorbar(point,row+offset,xerr=[[max(0,point-lo)],[max(0,hi-point)]],fmt=shape,
                            color=color,elinewidth=1.1,capsize=2,markersize=4,clip_on=False)
        ax.set(title=domain.capitalize()+" cues",xticks=[0,25,50,75,100],xlim=(-3,104),ylim=(12.5,-.5))
        ax.set_xlabel("Exact accuracy (%)")
        ax.tick_params(axis="both",length=0,pad=4)
        ax.grid(axis="x",alpha=.13)
        for side in ("left","right","top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#a9b4b5")
    axes[0].set_yticks(y,LABELS)
    handles=[Line2D([],[],color=c,marker=m,linestyle="",label=l) for c,m,l in
             (("#0b6471","o","Correct bank"),("#aa5b2c","s","Swapped bank"))]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.22,.006),ncol=2,frameon=False)
    fig.text(.60,.038,"Dotted line marks 32-way chance",fontsize=9,color="#45575c")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None, "Title": "Cue identity across five writes and the reset query"})
    lines = (line.rstrip() for line in buffer.getvalue().splitlines())
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists(): parser.error("Supply a fresh output path")
    draw(json.loads((HERE/"summary.json").read_bytes()),args.out)
