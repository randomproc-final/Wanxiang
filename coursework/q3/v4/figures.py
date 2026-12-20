"""Optional. Run python -m v4.figures. Requires Matplotlib and a CJK font."""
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


def daily():
    return pd.read_csv(out/"days.csv",dtype={"fold":str,"previous_pattern":str})


def jumps():
    d=daily()
    r=d[d.fold.isin(["0401","0601","0801","1001"]) & d.jump.eq(1)].copy()
    r["gain"]=r.V3-r.V4
    r=r.sort_values("gain",ascending=False)
    g=r.gain.to_numpy()
    pct=100*g[0]/g.sum()
    f=start("30 次强弱光互跳，平均改善由哪几天贡献？",
            f"14 个站日误差下降，16 个站日上升。C 站 9 月 2 日贡献了净改善的 {pct:.1f}%，单独列在右侧。")
    a=panel(f,[.09,.25,.505,.42],"其余 29 天的误差变化（百分点）")
    a.bar(np.arange(29),g[1:],width=.76,color=np.where(g[1:]>0,green,rust))
    a.axhline(0,color=ink,lw=.85)
    a.set(ylim=(-1.25,1.28),xlim=(-1,29),xticks=[0,7,14,21,28],xticklabels=[1,8,15,22,29],
          xlabel="站日按改善幅度排序")
    a.text(1.6,1.02,"改善",size=11,color=green)
    a.text(22,-1.12,"变差",size=11,color=rust)
    f.text(.65,.71,"C 站 09-02  ·  弱光转强光",weight="bold",size=14)
    f.text(.65,.592,f"{r.V3.iloc[0]:.2f}%  →  {r.V4.iloc[0]:.2f}%",color=green,size=19,weight="bold")
    f.text(.65,.512,f"nMAE 降低 {g[0]:.2f} 个百分点",size=11.8,color=gray)
    f.text(.65,.366,"剔除该日后的互跳均值",weight="bold",size=13.5)
    f.text(.65,.267,f"{r.V3.iloc[1:].mean():.4f}% → {r.V4.iloc[1:].mean():.4f}%",size=15.5,weight="bold")
    save(f,"改善量按 V3 减 V4 计算。30 个站日整体差异的 95% 配对分块区间跨零，无法确认跨样本的稳定收益。","jumps")


def examples():
    d=daily().set_index("case_id")
    p=pd.read_csv(out/"points.csv.gz",dtype={"fold":str})
    f=start("同样出现强弱光冲突，七天记录能告诉我们什么？",
            "方格从左至右表示过去七个实测代理状态。折线是次日实际功率和两版预测，纵轴为功率占装机容量的比例。")
    for i,(cid,title) in enumerate([("C0902","C 站 09-02   弱光转强光"),
                                    ("C0609","C 站 06-09   强光延续"),("A0906","A 站 09-06   强光延续")]):
        left=[.079,.39,.70][i]
        row=d.loc[cid]
        f.text(left,.725,title,size=13,weight="bold")
        for j,label in enumerate(row.previous_pattern):
            xx=left+j*.034
            f.add_artist(plt.Rectangle((xx,.629),.03,.059,transform=f.transFigure,
                         color=[blue,"#87723E",green][int(label)]))
            f.text(xx+.015,.658,"弱波强"[int(label)],color="white",ha="center",va="center",fontsize=11)
        a=panel(f,[left,.291,.233,.252],"")
        x=p[p.case_id==cid]
        for key,col,style,lab in [("truth_mw",ink,"-","实测"),("V3",rust,"--","V3"),("V4",green,"-","V4")]:
            a.plot(np.arange(96)/4,100*x[key]/x.capacity_mw,lw=1.8,ls=style,color=col,label=lab)
        a.set(ylim=(0,85),xlim=(4,20),xticks=[4,8,12,16,20],yticks=[0,40,80])
        a.tick_params(labelsize=9.5)
        if not i:
            handles,labels=a.get_legend_handles_labels()
        f.text(left,.192,f"历史权重   {row.alpha3:.2f} → {row.alpha4:.2f}",fontsize=11.4,color=gray)
        f.text(left,.126,f"误差   {row.V3:.2f}% → {row.V4:.2f}%",fontsize=12.2,weight="bold",color=green if row.V3>row.V4 else rust)
    f.legend(handles,labels,loc="center",bbox_to_anchor=(.50,.581),frameon=False,ncol=3,fontsize=10.8)
    save(f,"波表示波动型。横轴为当地时刻。三个案例按结果事后选择，包含一次成功转向、一次保留历史和一次误判。","cases")


def ablation():
    s=pd.read_csv(out/"summary.csv")
    p=s.pivot(index="method",columns="group",values="nmae")
    f=start("V4 的整体改善主要来自次日曲线",
            "同样的四折、729 个站日。每行只改动指定环节，横线为 7 天分块重采样的 95% 区间。")
    d=pd.read_csv(out/"intervals.csv")
    d=d[(d.block==7)&(d.group=="rolling")].set_index("right")
    a=panel(f,[.33,.19,.46,.49],"")
    names=["V3","NoLogit","NoClass","NoRestore","OneDay","ThreeDays","NoWeek","NoTurns"]
    labels=["旧版 V3","波动分类去掉对数变换","去掉波动概率修正","去掉日内曲线回归","只参考昨天","只参考最近三天","关闭七天偏离修正","去掉近期切换次数"]
    a.grid(False)
    a.grid(axis="x",color=line,linewidth=.8)
    a.axvline(0,color=gray,lw=1)
    a.set(xlim=(-.026,.225),ylim=(7.6,-.6),yticks=range(len(names)),yticklabels=labels,
          xlabel="对照方案误差减去 V4 误差（百分点）")
    a.tick_params(axis="y",pad=12, labelsize=11.5)
    a.text(1.17,1.04,"对照 nMAE",transform=a.transAxes,ha="center",fontsize=11.4,weight="bold")
    for i,name in enumerate(names):
        row=d.loc[name]
        color=green if row.hi<0 else gray
        a.plot([-row.hi,-row.lo],[i,i],color=color,lw=2.)
        a.plot(-row.delta,i,"o",ms=7,color=color)
        a.text(1.17,i,f"{p.loc[name,'rolling']:.4f}%",transform=a.get_yaxis_transform(),ha="center",va="center",fontsize=11.5)
    save(f,"完整 V4 的 nMAE 为 2.4261%。正值表示 V4 较好。灰色区间跨零。各行有交互作用，改善值不能相加。","ablation")


if __name__=="__main__":
    jumps()
    examples()
    ablation()
