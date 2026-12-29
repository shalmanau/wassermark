"""Reproducible plots for the Russian report. Source numbers are taken from study artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

RES=Path(__file__).resolve().parents[2]
DEST=Path(sys.argv[1]) if len(sys.argv)>1 else RES.parent/"tmp/pdfs/wassermark/figures"
DEST.mkdir(parents=True,exist_ok=True)
DARK,TEAL,PLUM,LIGHT,GRAY="#192e45","#007568","#a63e1c","#d7e4ea","#556577"
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":9,"axes.labelsize":9,
    "xtick.labelsize":8.4,"ytick.labelsize":8.6,"text.color":DARK,
    "axes.labelcolor":DARK,"axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":GRAY,"axes.linewidth":.6,
    "xtick.color":GRAY,"ytick.color":DARK,"ytick.major.size":0,
    "legend.frameon":False,"legend.fontsize":8.5,"axes.axisbelow":True,
    "pdf.fonttype":42,"savefig.dpi":320,"savefig.pad_inches":.025})


def data(name):
    return json.loads((RES/name).read_bytes())


def save(fig,key):
    link=DEST/("fig_"+key)
    fig.savefig(link.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(link.with_suffix(".png"),dpi=320)
    plt.close(fig)


def edits():
    obs=data("edited_orders/results.json")["summary"]
    rows=[obs[k] for k in ("append","rewrite","privacy","ru","en")]
    names=["Новый заказ","Пересказ","Без городов","EN → RU","RU → EN"]
    panels=[("Всё сообщение",72,[r["states"]["correct"] for r in rows],TEAL),
            ("Сообщение и качество",12,[r["joint_quality"] for r in rows],PLUM)]
    fig,axes=plt.subplots(1,2,figsize=(6.83,2.38),sharey=True)
    fig.subplots_adjust(left=.195,right=.99,top=.81,bottom=.165,wspace=.10)
    for ax,(title,n,hits,color) in zip(axes,panels,strict=True):
        ax.set_title(title,loc="left",color=color,size=10,fontweight='bold',pad=10)
        ax.set_xlim(-2,134)
        for i,k in enumerate(hits):
            low,high=binomtest(k,n).proportion_ci()
            ax.plot([low*100,high*100],[i,i],color=color,lw=2,solid_capstyle='round')
            ax.scatter([100*k/n],[i],s=35,color=color,edgecolor="white",linewidth=.75,zorder=3)
            ax.text(108,i,f"{k}/{n}",ha='left',va='center',color=DARK,fontsize=8.5)
        ax.set_xticks([0,25,50,75,100],["0","25","50","75","100 %"])
        ax.set_yticks(list(range(5)),names)
        ax.tick_params(axis="x",length=0,pad=5)
        ax.set_ylim(4.5,-.5)
        ax.grid(axis='x',color=LIGHT,linewidth=.7)
        ax.spines["bottom"].set_visible(False)
    save(fig,"edits")


def price():
    # The minimal alphabet bound follows from compulsory disjoint regions,
    # including *all* two-byte and the extra three-byte messages.
    q=np.arange(172,203,dtype=np.float64)
    lower=100*(2*65793*(5*q-8)+6*256**3)/(q*(q*(q-1))**2)
    fig,ax=plt.subplots(figsize=(6.83,2.08))
    fig.subplots_adjust(left=.108,bottom=.228,top=.94,right=.974)
    ax.grid(axis="y",color=LIGHT,lw=.6)
    ax.axhline(.1,ls=(0,(4,2)),lw=1,c=PLUM)
    ax.plot(q,lower,lw=1.5,c=DARK)
    ax.scatter(q,lower,s=12,linewidth=0,color=DARK)
    ax.set_ylim(.061,.155)
    ax.set_xlim(171,203)
    ax.set_yticks([.07,.1,.13,.15],["0,07 %","0,10 %","0,13 %","0,15 %"])
    ax.set_xticks([172,178,184,190,196,202])
    ax.set_xlabel("Число доступных значений в каждой роли",labelpad=2)
    ax.annotate("Порог ложного чтения",xy=(201.5,.105),ha="right",color=PLUM,size=8.3)
    for z,label,x,y,col in [(186,"186  •  ещё нельзя",173,.077,PLUM),(187,"187  •  достижимо",189,.136,TEAL)]:
        k=np.where(q==z)[0][0]
        ax.scatter([z],[lower[k]],color=col,s=42,edgecolor='white',lw=.8,zorder=5)
        ax.annotate(label,(z,lower[k]),(x,y),color=col,fontweight='bold',size=8.8,
                    arrowprops=dict(arrowstyle='-',lw=.85,color=col,shrinkB=4))
    save(fig,"price")


def matched():
    arms=['kgw','clockmark','rim1']
    tasks=[("Русский · AR 4B","word_boundary/results.json",None),
           ("Английский · AR 7B","word_boundary_en/results.json","ar"),
           ("Английский · Fast 7B","word_boundary_en/results.json","fast")]
    if not all((RES/k).exists() for _,k,_ in tasks):
        return
    fig,axes=plt.subplots(1,3,figsize=(6.87,2.5),sharey=True)
    fig.subplots_adjust(left=.057,right=.996,bottom=.30,top=.82,wspace=.18)
    for ax,(caption,source,model) in zip(axes,tasks,strict=True):
        x=data(source)["summary"]
        if model:
            x=x[model]
        s=x["0.01"]
        assert all(0<=s[k]["quality_all"]<=s[k]["all"]<=12 for k in arms)
        a=np.arange(3)
        ax.bar(a,[s[k]["all"] for k in arms],.68,color=LIGHT,label='Все три правки и исходник')
        ax.bar(a,[s[k]["quality_all"] for k in arms],.68,color=TEAL,label='Также пройдено качество')
        for i,k in enumerate(arms):
            ax.text(i,s[k]["all"]+.35,f"{s[k]['quality_all']} / {s[k]['all']}",ha='center',fontsize=8)
        ax.set_xticks(a,["KGW","Clock","Граница"],fontsize=8)
        ax.set_yticks([0,3,6,9,12])
        ax.set_ylim(0,14.2)
        ax.set_title(caption,size=9,fontweight='bold',pad=7,color=DARK)
        ax.set_xlim(-.58,2.58)
        ax.grid(axis="y",color=LIGHT,lw=.65)
        ax.tick_params(axis="x",length=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,bbox_to_anchor=(.5,.005))
    save(fig,"matched")


if __name__=="__main__":
    price()
    edits()
    matched()
