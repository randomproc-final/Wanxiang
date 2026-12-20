"""Optional. Run python -m v3.figures. Requires Matplotlib and a CJK font."""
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


def evidence():
    b=pd.read_csv(out/"credibility.csv")
    x=np.arange(len(b))
    f=start("预报与昨天冲突时，哪些预报更可信？",
            "在 271 个意见不一致的站日中，按相似日提供的支持程度分组。命中指预报首选类别与事后观测的代理类别一致。")
    ax=panel(f,[.105,.235,.365,.405],"首选天气命中率")
    cols=[gray]+[green]*4
    ax.bar(x,100*b.correct,width=.58,color=cols,zorder=3)
    for i,row in b.iterrows():
        ax.text(i,row.correct*100+3,f"{row.correct:.1%}",ha="center",fontsize=10.5,weight="bold")
    ax.set(ylim=(0,116),yticks=[0,25,50,75,100],yticklabels=["0","25%","50%","75%","100%"])
    bx=panel(f,[.577,.235,.357,.405],"平均保留的历史权重")
    bx.bar(x,b.alpha,width=.58,color=cols,zorder=3)
    for i,row in b.iterrows():
        bx.text(i,row.alpha+.035,f"{row.alpha:.2f}",ha="center",fontsize=11,weight="bold")
    bx.set(ylim=(0,1.16),yticks=[0,.25,.5,.75,1.])
    for a in (ax,bx):
        labels=[n+"\n"+str(int(k))+" 天" for n,k in zip(["零","低","较低","较高","高"],b.n)]
        a.set_xticks(x,labels,fontsize=11)
    save(f,"可信度为零时保留原先验。正值按 0.25 为间隔分组。权重作用于状态先验的对数比，不能理解为直接平均昨天与今天的功率。","credibility")


def changes():
    tab=pd.read_csv(out/"summary.csv").pivot(index="method",columns="group",values="delta_pp")
    f=start("减少天气切换日的误差，要付出多大代价？",
            "相对 V2 的 nMAE 变化，单位为百分点。负值代表误差下降，正值代表误差增加。")
    m=["V3","Trust","Conflict","SelfConfidence","SwitchCost","Static"]
    labs=["冲突与可信度  V3","只用可信度","只用冲突","只看预报自身置信度与冲突","切换损失加倍","不用昨日状态"]
    a=panel(f,[.303,.18,.444,.48],"")
    y=np.arange(len(m))
    a.grid(False)
    a.grid(axis="x",color=line,linewidth=.7)
    a.set(ylim=(5.5,-.5),yticks=y,yticklabels=labs,xlim=(-.155,.23),xticks=[-.15,-.1,-.05,0,.05,.1,.15,.2])
    a.tick_params(axis="x",labelsize=10)
    a.barh(y-.15,tab.loc[m,"switch"],.26,color=green,label="226 个切换日")
    a.barh(y+.15,tab.loc[m,"stay"],.26,color=rust,label="503 个延续日")
    a.axvline(0,color=ink,lw=1)
    a.legend(frameon=False,loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,fontsize=11)
    a.text(1.23,1.065,"整体变化",ha="center",transform=a.transAxes,fontsize=12,weight="bold")
    for i,k in enumerate(m):
        val=tab.loc[k,"rolling"]
        a.text(1.23,i,f"{val:+.4f}",ha="center",va="center",transform=a.get_yaxis_transform(),weight="bold",color=green if val<0 else rust)
    save(f,"V3 在切换日平均降低 0.0425 个百分点，在延续日增加 0.0025 个百分点。整体指标按两组的站日数加权。","ablation")


def examples():
    d=pd.read_csv(out/"days.csv",dtype={"fold":str}).set_index("case_id")
    p=pd.read_csv(out/"points.csv.gz",dtype={"fold":str})
    f=start("同样出现天气冲突，三种结果",
            "左图展示可靠预报如何改变预测。中、右图均保留昨天的影响，一个避开误报，一个漏掉真实突变。")
    for i,key in enumerate(["A0627","C0609","C0902"]):
        x=p[p.case_id==key]
        row=d.loc[key]
        x0=[.083,.395,.707][i]
        title=["A 站  06-27   弱光转波动","C 站  06-09   强光延续","C 站  09-02   弱光转强光"][i]
        ax=panel(f,[x0,.31,.235,.32],title)
        for k,ls,col in [("truth_mw","-",ink),("Static","--",rust),("V2",":",blue),("V3","-",green)]:
            if k=="V2" and i>0: continue
            ax.plot(np.arange(len(x))/4,100*x[k]/x.capacity_mw,ls,color=col,lw=1.65 if k=="truth_mw" else 2.1,label={"truth_mw":"实测","Static":"不用昨日","V2":"V2","V3":"V3"}[k])
        ax.set(xlim=(4,20),ylim=(0,90),xticks=[4,8,12,16,20],yticks=[0,20,40,60,80])
        ax.tick_params(labelsize=10)
        if not i:
            ax.set_ylabel("功率占装机比例（%）",fontsize=11)
            handles,labels=ax.get_legend_handles_labels()
        f.text(x0,.209,f"冲突 {row.conflict:.2f}   可信度 {row.reliability:.2f}   历史权重 {row.alpha:.2f}",size=10.15,color=gray)
        f.text(x0,.147,f"V2  {row.V2:.2f}%    →    V3  {row.V3:.2f}%",size=12,weight="bold",color=(green if i<2 else rust))
    f.legend(handles,labels,loc="center",bbox_to_anchor=(.50,.754),ncol=4,frameon=False,fontsize=11)
    save(f,"横轴为当地时刻。三例按效果事后选择，误差以全天 96 点计算。中、右图 V3 与 V2 重合，只显示 V3 曲线。","examples")


if __name__=="__main__":
    evidence()
    changes()
    examples()

