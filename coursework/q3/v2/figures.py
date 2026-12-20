"""Optional. Run python -m v2.figures. Requires Matplotlib and a CJK font."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out = Path(__file__).resolve().parent/"results"
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(f for f in ["Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei"] if f in fonts)
ink, green, rust, blue, gray, line = "#162F45","#007870","#BC4D20","#3563A4","#516B7F","#D8E3E9"
plt.rcParams.update({"font.family":font,"text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":gray,"ytick.color":gray,"font.size":12,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":line,"axes.unicode_minus":False})


def start(title, subtitle):
    fig=plt.figure(figsize=(12,6.75),dpi=160)
    fig.text(.06,.88,title,fontsize=22,weight="bold")
    fig.text(.06,.812,subtitle,fontsize=12.4,color=gray)
    return fig


def panel(fig,bounds,title):
    ax=fig.add_axes(bounds)
    ax.set_title(title,loc="left",pad=19,size=14,weight="bold")
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=line,linewidth=.8)
    return ax


def save(fig, note, name):
    fig.text(.06,.05,note,fontsize=10.6,color=gray)
    fig.savefig(out/(name+".png"),facecolor="white")
    plt.close(fig)


def continuity():
    df=pd.read_csv(out/"lag.csv").groupby("lag").mean(numeric_only=True)
    s=pd.read_csv(out/"summary.csv",index_col=0)["rolling"]
    fig=start("天气有记忆，预报偏差的记忆很弱",
              "左图比较三站各自的自相关系数再取均值。右图只改变历史信息的用法，保留相同的次日天气预报。")
    ax=panel(fig,[.107,.23,.37,.425],"相隔 1 至 7 天的相关系数")
    for col,label,color in [("intensity","归一化日强度",green),("bias","预报偏差",rust),
                            ("within_state","扣除状态均值后",blue)]:
        ax.plot(df.index,df[col],".-",ms=11,lw=2,label=label,color=color)
    ax.set(ylim=(-.1,.72),xlim=(.8,7.2),xticks=range(1,8),xlabel="间隔天数")
    ax.axhline(0,color=gray,lw=.7)
    ax.text(1.2,.59,f'{df.intensity.iloc[0]:.3f}',color=green,weight="bold")
    ax.legend(frameon=False,loc="upper right",fontsize=10.5)
    ax=panel(fig,[.644,.23,.285,.425],"滚动 nMAE（%）")
    ax.grid(False)
    names=["Static","WeekVote","Lag2","WeekDecay","V2","Order2"]
    labs=["不用近期状态","七天等权","只用前天","七天转移外推","只用昨天","前天和昨天"]
    for i,k in enumerate(names):
        color=green if k=="V2" else gray
        ax.plot([2.56,s[k]],[i,i],color=line,lw=2)
        ax.plot(s[k],i,"o",color=color,ms=9)
        ax.text(s[k]+.008,i,f"{s[k]:.4f}",va="center",color=color,weight="bold" if k=="V2" else "normal",fontsize=11)
    ax.set(xlim=(2.56,2.76),xticks=[2.56,2.62,2.68,2.74],yticks=range(6),yticklabels=labs,ylim=(5.5,-.5))
    ax.tick_params(axis="y", labelsize=11)
    save(fig,"左图取 1 月 1 日至 11 月 29 日，代理状态只作事后分解。右图取 4 个窗口共 729 个站日，越低越好。","continuity")


def cases():
    p=pd.read_csv(out/"points.csv.gz",dtype={"fold":str})
    d=pd.read_csv(out/"days.csv")
    r=d[d.fold!="public"].copy()
    r["benefit"]=r.Static-r.V2
    fig=start("同一个场站，昨日状态何时会误导预测",
              "在 729 个站日中，选取引入昨日状态后误差下降最多和上升最多的两天。两天的日辐照预报强度都在 0.60 至 0.65 之间。")
    for i,idx in enumerate([r.benefit.idxmax(),r.benefit.idxmin()]):
        row=r.loc[idx]
        x=p[p.case_id==row.case_id]
        label=["强光延续","弱光转强光"][i]
        left=[.102,.566][i]
        ax=panel(fig,[left,.29,.365,.365],f"{row.site} 站  {row.date[5:]}   ·   {label}")
        for k,text,c,ls in [("truth_mw","实际功率",ink,"-"),("Static","不用近期状态",rust,"--"),("V2","使用昨天",green,"-")]:
            ax.plot(np.arange(96)/4,x[k],ls,color=c,lw=2,label=text)
        ax.set(xlim=(4,20),ylim=(0,26),xticks=[4,8,12,16,20],yticks=[0,5,10,15,20,25])
        if not i:
            ax.set_ylabel("功率（MW）")
            ax.legend(loc="upper left",frameon=False,fontsize=9.5,handlelength=1.5)
        fig.text(left,.18,f"切换概率 {row.p_switch:.1%}     nMAE  {row.Static:.2f}% → {row.V2:.2f}%",
                 color=[green,rust][i],size=12.2,weight="bold")
    save(fig,"横轴为当地时刻，图中显示 04–20 时。日误差按全部 96 点计算。两例均按结果事后挑选，整体表现见滚动对照表。","cases")


def fusion():
    tab=pd.read_csv(out/"correlation.csv").iloc[[0,1,2,3,4]]
    fig=start("等权融合能抵消多少误差",
              "相对左侧模型，等权融合的误差变化等于精度差带来的成本，减去方向相反时的抵消量。各项单位均为百分点。")
    ax=panel(fig,[.257,.182,.45,.475],"")
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=line,linewidth=.7)
    ax.set(ylim=(4.5,-.7),xlim=(0,.35),xticks=[0,.1,.2,.3],yticks=range(5),
           yticklabels=["树模型 + GRU","V1 + 树模型","V2 + V1","V2 + 树模型","V2 + GRU"])
    ax.tick_params(axis="y",pad=78)
    ax.barh(np.arange(5)-.145,tab.gap_cost_pp,height=.23,color=rust,label="精度差成本")
    ax.barh(np.arange(5)+.145,tab.cancel_pp,height=.23,color=green,label="抵消量")
    ax.legend(loc="lower left",bbox_to_anchor=(-.025,.97),frameon=False,ncol=2,fontsize=11)
    for x,txt in [(-.14,"相关系数"),(1.19,"净变化")]:
        ax.text(x,1.04,txt,ha="center",transform=ax.transAxes,fontsize=11,weight="bold")
    for i,(_,row) in enumerate(tab.iterrows()):
        ax.text(-.14,i,f"{row.positive_r:.3f}",transform=ax.get_yaxis_transform(),ha="center",va="center")
        ax.text(1.19,i,f"+{row.net_pp:.4f}",transform=ax.get_yaxis_transform(),ha="center",va="center",color=rust,weight="bold")
    save(fig,"相关系数取实测功率为正的 36,952 点，误差按容量归一化。成本和抵消量按全部 69,984 点计算。正值表示融合后误差增加。","fusion")


if __name__=="__main__":
    continuity()
    cases()
    fusion()

