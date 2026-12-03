"""Plot the closed qualification from the independently recounted cells."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(results,output):
    evidence = json.loads((results/"primary.json").read_bytes())
    if evidence["native_rows"]!=27648:
        raise ValueError("Incomplete grid")
    arms = evidence["arms"]
    colors = {"shared":"#006f6b","partitioned":"#b65328","v24":"#425a79"}
    names = ["Shared addresses","Partitioned addresses","Frozen v2.4"]
    ink = "#172b3b"
    plt.rcParams.update({"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                         "font.size":10,"font.family":"DejaVu Sans"})
    fig = plt.figure(figsize=(13.5,7.5),facecolor="white")
    fig.text(.06,.923,"Ordered recall after a context reset",weight="bold",fontsize=21)
    fig.text(.06,.865,"Two facts per bank   /   Exact free-running answers   /   Each dot averages the eight matched formats within one panel and seed.",fontsize=11)
    legend = [Line2D([],[],lw=2.6,color=c,label=label) for label,c in zip(names,colors.values())]
    legend.append(Line2D([],[],lw=1.3,ls="--",color=ink,label="Registered floor"))
    fig.legend(handles=legend,ncol=4,loc="upper left",bbox_to_anchor=(.05,.83),frameon=False,fontsize=10.5)
    for col,(metric,title) in enumerate((("exact","Individual sequences"),("joint","Both keys in one assignment"))):
        ax = fig.add_axes([.095+col*.475,.265,.38,.405])
        ax.set_title(title,loc="left",fontsize=14,pad=16,weight="bold")
        x = np.arange(4)
        ax.set_xlim(-.28,3.28)
        ax.set_ylim(-.05,1.06)
        ax.set_yticks([0,.25,.50,.75,1],["0%","25%","50%","75%","100%"])
        ax.set_xticks(x,["0","2","8","32"])
        ax.set_xlabel("Competing chunks presented",labelpad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",color="#d5dfe3",linewidth=.8)
        ax.step([-.25,.5,1.5,2.5,3.25],[.8]+[.65 if col==0 else .8]*4,where="post",color=ink,lw=1.1,ls="--")
        for j,(arm,c) in enumerate(colors.items()):
            cases = [v for k,v in arms.items() if k.endswith("/"+arm)]
            data = np.array([[np.mean([m["cells"][f"2/{d}/{v}"][metric]["mean"] for v in range(8)])
                              for d in (0,2,8,32)] for m in cases])
            xx = x+(j-1)*.11
            ax.plot(xx,data.mean(0),c=c,lw=2.4)
            for i,row in enumerate(data):
                ax.scatter(xx+(i-1.5)*.02,row,color=c,alpha=.78,s=25,zorder=4,edgecolors="white",linewidth=.5)
    fig.text(.06,.117,"Lines average both panels and both fits. The same 24 twin groups recur across formats, seeds and delays. Dots can coincide.",fontsize=10.2)
    fig.text(.06,.070,"The four-token cap penalizes v2.4 on shorter sequences because it has no stop signal. See the separate prefix-content comparison.",fontsize=10.2)
    with output.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=135,metadata={"Software":"Matplotlib"})
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]),Path(sys.argv[2]))
