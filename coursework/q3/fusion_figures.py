"""Generate 16:9 presentation figures from the saved results. Optional Matplotlib."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager

out=Path(__file__).resolve().parent/"results"/"fusion"
fonts={x.name for x in font_manager.fontManager.ttflist}
font=next(n for n in ["Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei"] if n in fonts)
navy="#142F46"; teal="#00766B"; red="#C65321"; gray="#50697D"; light="#D5E2E9"
plt.rcParams.update({"font.family":font,"text.color":navy,"axes.labelcolor":navy,
                     "xtick.color":gray,"ytick.color":gray,"font.size":12,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":light,"axes.unicode_minus":False})


def header(title,subtitle):
    fig=plt.figure(figsize=(12,6.75),dpi=160)
    fig.text(.055,.885,title,size=22,weight="bold")
    fig.text(.056,.82,subtitle,size=12.4,color=gray)
    return fig


def save(fig,foot,name):
    fig.text(.055,.05,foot,fontsize=10.5,color=gray)
    fig.savefig(out/(name+".png"),facecolor="white")
    plt.close(fig)


def axes_style(ax):
    ax.tick_params(length=0,pad=9)
    ax.grid(axis="y",color=light,linewidth=.7)
    ax.set_axisbelow(True)


def contrast():
    pts=pd.read_csv(out/"example_points.csv",parse_dates=["time"])
    days=pd.read_csv(out/"example_days.csv")
    fig=header("同一座场站，昨天的状态何时会误导预测？",
        "C 站连续两天的功率曲线。两种方法使用相同的次日预报，只改变天气状态的先验概率。")
    for j,r in enumerate(days.itertuples()):
        a=fig.add_axes([.088+.47*j,.22,.382,.42])
        sub=pts[pts.case_id==r.case_id]
        hours=sub.time.dt.hour+sub.time.dt.minute/60
        for key,title,c,ls in [("truth_mw","实测",navy,"-"),("Markov","昨日状态",teal,"-"),
                              ("NoHistory","长期频率",red,"--")]:
            a.plot(hours,sub[key],lw=2.6,ls=ls,label=title,color=c)
        axes_style(a)
        a.set(ylim=(0,18),xlim=(5,21),xticks=np.arange(6,21,2),yticks=np.arange(0,19,3))
        if j==0:
            a.set_ylabel("功率（MW）")
            fig.legend(*a.get_legend_handles_labels(),loc="upper right",frameon=False,
                        bbox_to_anchor=(.946,.797),ncol=3,fontsize=11.5)
        a.set_xlabel("当地时间（时）")
        condition="强光转弱光" if j==0 else "弱光持续"
        a.text(0,1.16, f"4 月 {j+6} 日    {condition}",transform=a.transAxes,size=14,weight="bold")
        a.text(0,1.042, f"nMAE    {r.NoHistory:.2f}%  →  {r.Markov:.2f}%   （{r.delta_pp:+.2f} 个百分点）",
               transform=a.transAxes,fontsize=11.5,color=red if j==0 else teal)
    save(fig,"选例规则为加入昨日状态后损失增加最大的场站日及该站次日。状态按事后实测辐照度划分，仅供解释。","case")


def folds():
    a=pd.read_csv(out/"summary.csv",dtype={"subset":str}).pivot(index="subset",columns="model",values="nmae_pct")
    fig=header("四个时间段内，状态模型的误差均低于树模型组合",
               "按起报日期扩展训练集，逐日预测未来 96 点。纵轴为三站平均 nMAE，越低越好。")
    ax=fig.add_axes([.095,.19,.59,.50])
    axes_style(ax)
    ax.set(ylim=(1.9,4.36),xlim=(-.18,3.18),xticks=range(4),yticks=np.arange(2,4.4,.5))
    ax.set_xticklabels(["4–5 月","6–7 月","8–9 月","10–11 月"])
    ax.set_ylabel("nMAE（%）")
    series=[("Ridge","原版岭回归","#78909E","s"),("S1","GRU","#8760A5","^"),
            ("Pair","树模型组合",red,"D"),("Markov","状态模型",teal,"o")]
    for i,(model,label,c,marker) in enumerate(series):
        v=a.loc[["0401","0601","0801","1001"],model].values
        ax.plot(range(4),v,lw=2.9 if i==3 else 1.9,label=label,color=c,marker=marker,markersize=7)
        fig.text(.735,.586-.095*i,label,color=c,weight="bold" if i==3 else "normal")
        fig.text(.946,.586-.095*i,f'{a.loc["rolling",model]:.4f}%',ha="right",color=c,weight="bold")
        if model=="Markov":
            for j,val in enumerate(v):
                ax.annotate(f"{val:.2f}",(j,val),xytext=(0,-17),textcoords="offset points",
                            color=c,ha="center",fontsize=10.5,weight="bold")
    fig.text(.735,.675,"四折汇总",size=14,weight="bold")
    fig.text(.735,.19,"相对原版岭回归降低 20.03%",size=11.5,color=teal)
    save(fig,"2025 年 4 月 1 日至 11 月 29 日，243 天、729 个场站日、69,984 个预测点。汇总按全部时点计算，包含夜间。","folds")


def matrices():
    tr=pd.read_csv(out/"transitions.csv",dtype={"fold":str})
    fig=header("昨日状态如何改变次日的预期？",
               "行表示昨日状态，列表示次日状态。对角线给出同类辐照度曲线延续到次日的估计概率。")
    cmap=LinearSegmentedColormap.from_list("green",["#EEF6F6","#84C3B7","#00544C"])
    for j,s in enumerate("ABC"):
        ax=fig.add_axes([.115+.298*j,.225,.235,.415])
        matrix=tr[(tr.fold=="public")&(tr.site==s)].sort_values("prev")[["low","variable","high"]].to_numpy()
        ax.imshow(matrix,cmap=cmap,vmin=0,vmax=.82)
        ax.set_xticks(range(3),["弱光","波动","强光"])
        if j==0:
            ax.set_yticks(range(3),["弱光","波动","强光"])
            ax.set_ylabel("昨日状态",labelpad=8)
        else:
            ax.set_yticks([])
        ax.tick_params(length=0,pad=7)
        ax.set_title(s+" 站",size=15,weight="bold",pad=15)
        ax.spines["bottom"].set_visible(False)
        for row,col in np.ndindex(3,3):
            v=matrix[row,col]
            ax.text(col,row,f"{v:.1%}",ha="center",va="center",
                    color="white" if v>.49 else navy,size=13,weight="bold" if col==row else "normal")
    fig.text(.53,.115,"次日状态",ha="center")
    save(fig,"使用 2025 年 1 月 1 日至 11 月 29 日训练数据，按站计数并向三站总体转移频率收缩。三类是观测代理，未使用教师隐状态。","transitions")


if __name__=="__main__":
    contrast()
    folds()
    matrices()
