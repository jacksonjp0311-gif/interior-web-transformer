"""Plot archived unrestricted crossed-fact accuracy without loading any model."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

def plot(archive, dest):
    summary=json.loads((archive/"summary.json").read_bytes())
    fig,axes=plt.subplots(2,2,figsize=(8.4,6.3),sharex=True,sharey=True)
    for i,split in enumerate(("A","B")):
        cells=summary["panels"][split]["cells"]
        for j,noise in enumerate(("unrelated","competing")):
            ax=axes[i][j]
            ax.set_title(f"Panel {split} · {noise} writes",fontsize=11,loc="left",fontweight="semibold")
            for seed,color in ((201,"#155d85"),(202,"#a9470b")):
                for role in ("v20","selected"):
                    keys=[f"2/{d}/{noise if d else 'immediate'}" for d in (0,2,8,32)]
                    xx=[];yy=[]
                    for k,ident in enumerate(keys):
                        cell=cells.get(ident,{}).get(f"{role}.{seed}")
                        if cell is not None:
                            xx.append(k);yy.append(cell["own_full"]["mean"])
                    ax.plot(xx,yy,color=color,lw=2.0 if role=="selected" else 1.35,
                            marker="o" if role=="selected" else "s",ms=4,
                            markerfacecolor=color if role=="selected" else "white",
                            ls="-" if role=="selected" else "--",alpha=1 if role=="selected" else .72)
            ax.hlines(.65,.86,3.12,color="#777777",ls=":",lw=1)
            ax.set(ylim=(-.035,1.04),xlim=(-.12,3.12),xticks=range(4),xticklabels=["0","2","8","32"])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
            ax.grid(axis="y",alpha=.18)
            for side in ("top","right"):ax.spines[side].set_visible(False)
            if j==0:ax.set_ylabel("Exact native recall")
            if i==1:ax.set_xlabel("Intervening chunks")
    fig.suptitle("Crossed-fact recall after a context reset",fontsize=16,fontweight="bold",x=.075,ha="left",y=.985)
    handles=[Line2D([0],[0],color="#155d85",lw=2,label="Seed 201"),
             Line2D([0],[0],color="#a9470b",lw=2,label="Seed 202"),
             Line2D([0],[0],color="#414141",marker="o",lw=2,label="Selected v2.1"),
             Line2D([0],[0],color="#414141",marker="s",markerfacecolor="white",ls="--",label="Frozen v2.0"),
             Line2D([0],[0],color="#777",ls=":",label="65% delayed floor")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.06,.941),ncol=5,fontsize=8,frameon=False,
               columnspacing=1.2,handlelength=1.7)
    fig.subplots_adjust(left=.105,right=.98,top=.80,bottom=.10,hspace=.39,wspace=.12)
    if dest.exists():raise FileExistsError("Use a fresh figure destination")
    fig.savefig(dest,dpi=170,facecolor="white",metadata={"Software":"Matplotlib"})
    plt.close(fig)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();plot(a.archive,a.out)
