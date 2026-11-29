"""Opening profiles by the structure of the confirmed reversal and by elapsed time."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    base=Path(__file__).resolve().parents[2]/"research_results/renko_passage_atlas"
    profiles=pd.read_csv(base/"map_profiles.csv").set_index(["group","kind"])
    cases=[("earlier_bricks","one","1 кирпич"),("earlier_bricks","two_three","2–3 кирпича"),
           ("earlier_bricks","four_plus","4 и более"),("earlier_duration","shorter","Короткий по времени"),
           ("earlier_duration","longer","Долгий по времени")]
    rows=profiles.loc[[c[:2] for c in cases]]
    y=np.array([0,1,2,3.6,4.6])
    fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4.1),sharey=True,gridspec_kw={"width_ratios":[1.3,1]})
    left.barh(y-.16,100*rows.either,height=.28,color="#116c68",label="Цель достигнута любой стороной")
    left.barh(y+.16,100*rows.first_in_turn,height=.28,color="#d78b45",label="В направлении разворота¹")
    right.barh(y,rows.winner_seconds/60,height=.4,color="#66839c")
    left.set_yticks(y,[c[2] for c in cases])
    left.invert_yaxis()
    left.set_xlim(0,100)
    left.set_title("Цель +8 за 15 минут",loc="left")
    right.set_title("Время до первой стороны",loc="left")
    left.set_xlabel("Доля, %")
    right.set_xlabel("Медиана, минуты¹")
    for ax in (left,right):
        ax.grid(axis="x",alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(*left.get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
    fig.text(.015,.025,"¹ Среди входов с известной первой стороной. Короткий и долгий ход разделены по медиане октября для каждой механики.",fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.9])
    fig.savefig(base/"reversal_types.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
