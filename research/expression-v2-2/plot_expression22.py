"""Visualize the sealed native and restricted crossed-fact decisions from the same logits."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def plot(src,dest):
    data=json.loads(src.read_bytes())
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(9.2,4.8),constrained_layout=True)
    for ax,ident,title,threshold in zip(axes,("2/0/immediate","2/32/competing"),("Immediately after storage","After 32 competing writes"),(.8,.65)):
        for dx,role,metric,color,label in ((-.24,"v21","own_full","#929799","Frozen v2.1 · native"),
                                            (0,"selected","own_full","#21648b","Selected v2.2 · native"),
                                            (.24,"selected","own_restricted","#d2a04a","Selected v2.2 · 32-way")):
            cells=[data["panels"][p]["cells"][ident][f"{role}.{s}"][metric] for p in ("A","B") for s in (201,202)]
            heights=[x["mean"] for x in cells]
            err=[[x["mean"]-x["ci95"][0] for x in cells],[x["ci95"][1]-x["mean"] for x in cells]]
            ax.bar([i+dx for i in range(4)],heights,.21,label=label,color=color)
            ax.errorbar([i+dx for i in range(4)],heights,yerr=err,fmt="none",ecolor="#272727",capsize=2,lw=.9)
        ax.axhline(threshold,color="#434343",lw=.9,ls="--")
        ax.set_xticks(range(4),["A\n201","A\n202","B\n201","B\n202"])
        ax.set_xlabel("Panel and training seed");ax.set_title(title,fontsize=12)
        ax.set_axisbelow(True);ax.grid(axis="y",alpha=.16);ax.set_ylim(0,1.10)
        ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=0));axes[0].set_ylabel("Individual crossed answers correct")
    fig.suptitle("Can the stored word win over the full vocabulary?",fontsize=15,fontweight="bold")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,fontsize=9,frameon=False)
    if dest.exists():raise FileExistsError(dest.name)
    fig.savefig(dest,dpi=165,metadata={"Software":"Matplotlib"},facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--summary",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();plot(a.summary,a.out)
