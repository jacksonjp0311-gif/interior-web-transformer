"""Regenerate the descriptive first-read measurements from the public numerical archive."""
import argparse
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STAGES = ("pre","post","mix","projected","injected","residual")
LABELS = ("Committed bank","After query write","Attention mixture","After projection","Injected vector","Post-addition residual")
COLORS = ("#0B6471","#A75032")
HERE = Path(__file__).resolve().parent

def plot(summary, dest):
    estimates = summary["families"]["writer"]["pooled"]["metrics"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"svg.fonttype":"none","svg.hashsalt":"iwt-read-v15"})
    fig,axes = plt.subplots(1,2,figsize=(9,4.7),sharey=True)
    fig.subplots_adjust(left=.23,right=.98,top=.79,bottom=.22,wspace=.17)
    fig.suptitle("Reading the cue at the first query splice",x=.035,y=.98,ha="left",fontsize=16,weight="bold")
    fig.text(.035,.885,"Correct incoming bank, fixed query token, 64 streams per domain. Whiskers show paired-context 95% intervals.")
    for ax, (stat, title, chance) in zip(axes, (("two","Balanced two-choice accuracy",50),("c","Exact 32-way accuracy",100/32)), strict=True):
        ax.axvline(chance,color="#69767A",alpha=.8,lw=.95,ls=":",zorder=-1)
        ax.axhspan(-.5,1.5,color="#EAF2F4",zorder=-2)
        for i,(domain,color) in enumerate(zip(("familiar","unseen"),COLORS,strict=True)):
            offset=(i-.5)*.25
            for y,stage in enumerate(STAGES):
                record=estimates[f"{domain}/stages/{stage}/own/{stat}"]
                mean=100*record["mean"]
                low,high=(100*v for v in record["ci95"])
                ax.errorbar(mean,y+offset,xerr=[[max(0,mean-low)],[max(0,high-mean)]],fmt=("o","s")[i],
                            color=color,ms=4.5,capsize=2,elinewidth=1.1,clip_on=False)
        ax.set(xlim=(-3,103),ylim=(5.6,-.6),xticks=[0,25,50,75,100],title=title,xlabel="Accuracy (%)")
        ax.grid(axis="x",alpha=.14)
        ax.tick_params(length=0)
        for side in ("top","left","right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#adb7b9")
    axes[0].set_yticks(range(len(LABELS)),LABELS)
    handles=[Line2D([],[],lw=0,marker=m,color=c,label=t) for c,m,t in zip(COLORS,("o","s"),("Familiar","Enrolled unseen"),strict=True)]
    handles.append(Line2D([],[],ls=":",color="#69767A",label="Uniform chance"))
    fig.legend(handles=handles,frameon=False,ncol=3,loc="lower left",bbox_to_anchor=(.22,.01))
    buffer=io.StringIO()
    fig.savefig(buffer,format="svg",metadata={"Date":None,"Title":"First-read cue discrimination"})
    plt.close(fig)
    text="\n".join(line.rstrip() for line in buffer.getvalue().splitlines())+"\n"
    with dest.open("x",encoding="utf-8",newline="\n") as out:
        out.write(text)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary",type=Path,default=HERE/"summary.json")
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    plot(json.loads(opts.summary.read_bytes()),opts.out)
