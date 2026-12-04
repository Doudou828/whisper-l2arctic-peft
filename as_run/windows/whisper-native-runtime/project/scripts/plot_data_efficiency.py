"""Plot the matched data-efficiency measurements from the completed ranking table."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/data_efficiency_18781"
COLORS = {"Full fine-tuning":"#874CA4","Joint LoRA":"#1468A0",
          "Encoder bottleneck":"#CD671E","Decoder soft prompt":"#207D63"}
MARKERS = {"Full fine-tuning":"D","Joint LoRA":"o","Encoder bottleneck":"s","Decoder soft prompt":"^"}


def main():
    with (OUT/"data_efficiency.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    if len(cases)!=12:
        raise ValueError("Expected twelve completed measurements")
    fig, axes = plt.subplots(2,3,figsize=(11,6.5),sharex=True,sharey="col")
    fig.subplots_adjust(left=.083,right=.985,top=.82,bottom=.14,wspace=.27,hspace=.18)
    fig.suptitle("Whisper-small adaptation as target training data increases",x=.08,y=.966,ha="left",fontsize=17,weight="bold")
    for i,(portion,sets) in enumerate((
        ("Development", ("l2_val_dual","libri_dev_clean","libri_dev_other")),
        ("Held-out", ("l2_test_dual","libri_test_clean","libri_test_other")))):
        for j,dataset in enumerate(sets):
            ax=axes[i,j]
            for method, color in COLORS.items():
                rows=sorted((r for r in cases if r["method"]==method),key=lambda r:int(r["fraction_percent"]))
                xs=[int(r["fraction_percent"]) for r in rows]
                ys=[float(r[f"{dataset}_delta_pp"])*(-1 if j==0 else 1) for r in rows]
                ax.plot(xs,ys,color=color,marker=MARKERS[method],markersize=5,linewidth=1.6,label=method,zorder=3)
            ax.axhline(0,color="#66717D",linewidth=.9)
            if j: ax.axhline(.25,color="#374453",linestyle="--",linewidth=1.0)
            ax.set_xticks([10,30,100],["10%","30%","100%"])
            ax.set_xlim(4,106)
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#A7AEB6")
            ax.grid(axis="y",color="#E8EAED",linewidth=.7)
            if not i:
                ax.set_title(("L2-ARCTIC gain","LibriSpeech clean change","LibriSpeech other change")[j],loc="left",fontsize=11,weight="bold")
            else:
                ax.set_xlabel("Target training data")
            if j==0: ax.set_ylabel(portion+" difference (pp)",weight="bold")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.073,.922),frameon=False,ncol=4,fontsize=10,columnspacing=1.7)
    fig.text(.083,.035,"Changes are relative to matched Whisper-small. Positive target gain is better. Dashed lines mark the +0.25 pp source-retention budget.",fontsize=9,color="#38434F")
    fig.savefig(OUT/"data_efficiency.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()

