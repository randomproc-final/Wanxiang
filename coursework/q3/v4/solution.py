"""Joint NWP curve model with a history-aware direct transition check.

Place v3/solution.py and v3/__init__.py next to this file in the v3 subdirectory.
All weather-curve fits at inference use only the current case's NWP.
"""
import numpy as np
from v3 import solution as base


def _curve(g,t):
    # Batched, constrained Gauss-Newton for the joint daylight curve.
    slot = np.arange(96)[None,:]
    sun = g > 0.
    left = sun.argmax(1)
    right = 95-sun[:,::-1].argmax(1)
    center = (left+right)*.5
    length = (right-left+1.).clip(8.)
    mask = (slot>=left[:,None]+3)&(slot<=right[:,None]-3)
    # Only daytime samples enter the regression.
    hour = 2*np.pi*slot/96.
    harmonic = np.vstack((np.ones((1,96)),np.cos(hour),np.sin(hour)))
    p = 1.18
    theta = np.column_stack((t.mean(1),np.full(len(g),-4.),np.full(len(g),-2.),
                             np.full(len(g),3.5),center,length))
    for _ in range(10):
        phase = np.pi*(slot-theta[:,4:5])/theta[:,5:6]
        cosine = np.cos(phase).clip(.01)
        ratio = g / (800.*cosine**p)
        factor = -theta[:,3:4]*ratio*p*np.tan(phase.clip(-1.56,1.56))/theta[:,5:6]
        deriv = np.stack((*np.broadcast_to(harmonic,(len(g),3,96)).transpose(1,0,2),
                          ratio, factor*np.pi, factor*phase),axis=2)
        error = t-theta[:,:3]@harmonic-theta[:,3:4]*ratio
        jac = deriv*mask[:,:,None]
        lhs = np.swapaxes(jac,1,2)
        delta = np.linalg.solve(lhs@jac+np.eye(6)*1.e-10,lhs@error[:,:,None])[:,:,0]
        theta += delta
        theta[:,4] = np.clip(theta[:,4],center-.55,center+.55)
        theta[:,5] = np.clip(theta[:,5],length-1.1,length+1.1)
    return theta



def _features(g, t):
    """Joint temperature/irradiance fit. Fall back on unsupported curves."""
    pars = _curve(g,t)
    noon, length = pars[:,4:5], pars[:,5:6]
    phase = np.pi*(np.arange(96)-noon)/length
    solar = np.cos(phase).clip(0.)**1.18
    envelope = (800.+20.*(length-48.)).clip(100.)*solar*(g>0)
    thermal = t - pars[:,:3] @ base._H.T
    # Residual fit error is a safeguard for the simulated shared signal.
    ok = (solar>.25) & (g>0)
    err = thermal - pars[:,3:4]*g/(800.*solar.clip(.01))
    rmse = np.sqrt((ok*err**2).sum(1)/ok.sum(1).clip(1))
    valid = (ok.sum(1)>=12) & (rmse<.03) & np.isfinite(pars).all(1) & (pars[:,3]>0)
    frac = np.clip((thermal-.57)/3.,.002,.998)
    index = np.log(frac/(1.-frac))
    mu = index.mean(1)
    sigma = np.diff(index,axis=1).std(axis=1)
    offset = t.mean(1)-13.-1.6*(length[:,0]-48.)
    day = (index*envelope).sum(1)/envelope.sum(1).clip(1.)
    # Keep day-integrated level, daylight contrast and pointwise deviations separate.
    hourly = np.stack([np.broadcast_to(mu[:,None],g.shape),
                       np.broadcast_to(5.*(day-mu)[:,None],g.shape),
                       3.*(index-day[:,None])],axis=2)
    features = np.column_stack((mu,50.*sigma,offset/5.))
    return dict(x=features,env=envelope,features=hourly,valid=valid,rmse=rmse,
                noon=noon[:,0],length=length[:,0],index=index)


def fit(train):
    """Fit V3, three curve densities and three regularized regressions."""
    prior = base.fit(train)
    d = train.sort_values(["site","time"])
    g,t,r,u = [base._array(d,col) for col in ["nwp_ghi","nwp_temp","lmd_ghi","lmd_temp"]]
    labels = base._summary(r,u)[1]
    feat = _features(g,t)
    ok = feat["valid"]
    if any((ok & (labels==j)).sum()<5 for j in range(3)):
        return {"base":prior,"curve":None}
    classifiers,regressions = [],[]
    for j in range(3):
        m = ok & (labels==j)
        x = feat["x"][m]
        center = x.mean(0)
        xc = x-center
        cov = xc.T@xc/len(x)+.05*np.eye(3)
        classifiers.append((center,np.linalg.inv(cov),np.linalg.slogdet(cov)[1]))
        # Weighted regression on relative irradiance is equivalent to fitting
        # irradiance in physical units, with the envelope as a multiplier.
        e = feat["env"][m]
        f = feat["features"][m]
        weights = e**2/np.sum(e**2)
        y = r[m]/e.clip(1.)
        avg = (weights[:,:,None]*f).sum((0,1))
        intercept = (y*weights).sum()
        design = (f-avg).reshape(-1,3)
        w = weights.ravel()
        lhs = design.T@(w[:,None]*design)+.1*np.eye(3)
        slope = np.linalg.solve(lhs,design.T@(w*(y.ravel()-intercept)))
        regressions.append((avg,intercept,slope))
    means = np.array([c[0][0] for c in classifiers])
    noise = (feat["x"][ok,0]-means[labels[ok]]).std()
    return dict(base=prior,curve=classifiers,reg=regressions,
                means=means,noise=max(noise,.01),valid=int(ok.sum()),size=len(ok))


def _case(model,history,forecast):
    c = base._case(model["base"],history,forecast)
    evidence = base._evidence(model["base"],c)
    c["evidence"] = evidence
    c["old"] = base._adaptive(c,evidence["alpha"])
    if model["curve"] is None:
        return c
    g = np.vstack([base._array(history,"nwp_ghi"),c["g"]])
    t = np.vstack([base._array(history,"nwp_temp"),c["t"]])
    feat = _features(g,t)
    if not feat["valid"].all():
        return c
    labels = base._summary(base._array(history,"lmd_ghi"),base._array(history,"lmd_temp"))[1]
    x = feat["x"][-1]
    scores,loc = [],[]
    for center,precision,logdet in model["curve"]:
        dx = x-center
        scores.append(-.5*(logdet+dx@precision@dx))
    for avg,intercept,slope in model["reg"]:
        k = intercept+(feat["features"][-1]-avg)@slope
        loc.append(feat["env"][-1]*k)
    logprior = np.log(c["static"])+evidence["alpha"]*np.log(c["prior"]/c["static"])
    logp = logprior+.8*np.array(scores)
    p = np.exp(logp-logp.max())
    c.update(feat=feat,labels=labels,mu=x[0],sigma=x[1]/50.,loc=np.stack(loc),
             variable=float(p[1]/p.sum()),means=model["means"],noise=model["noise"],
             opposite=abs(int(c["prev"])-evidence["top"])==2)
    return c


def _departure(c,days=7,history_mix=.5,turn_penalty=.5,decay=1.,dispersion=True):
    """Compare next-day level to the earlier NWP track and realized regimes."""
    obs = c["labels"][-days:]
    levels = c["feat"]["x"][-days-1:-1,0]
    ref = (1.-history_mix)*levels + history_mix*c["means"][obs]
    w = decay**np.arange(days-1,-1,-1)
    w /= w.sum()
    mean = w@ref
    variation = w@(ref-mean)**2 if dispersion else 0.
    turn = (obs[1:]!=obs[:-1]).mean() if days>1 else 0.
    contrast = c["means"][2]-c["means"][0]
    spread = np.sqrt(c["noise"]**2 + variation + turn_penalty*turn*contrast**2)
    direction = 1.-float(c["prev"])
    distance = max(0.,direction*(c["mu"]-mean)/spread)
    return dict(ref=mean,within=variation,turn=turn,spread=spread,distance=distance,
                shock=1.-np.exp(-.5*distance**2))


def _weights(c,shock,blend=.8,protect=True,curve_filter=True):
    """Separate direct extreme odds from evidence for variable irradiance."""
    opposite = float(c["opposite"])
    v = c["variable"]
    discount = opposite*shock*(1.-v if curve_filter else 1.)
    alpha = c["evidence"]["alpha"]*(1.-discount)
    p = base._adaptive(c,alpha)
    mix = blend*(1.-opposite*v if protect else 1.)
    # Update variable vs nonvariable only. Conditional low/high odds are unchanged.
    new_variable = (1.-mix)*p[1]+mix*v
    denom = p[0]+p[2]
    if denom < 1.e-14:
        return p,alpha
    p[[0,2]] *= (1.-new_variable)/denom
    p[1] = new_variable
    return p,alpha


def _power(c,p,restore=True):
    if not restore:
        return base._forecast(c,p)
    # Preserve V3's spread scale so the location ablation changes one thing.
    loc = c["loc"]
    scale = np.maximum(c["scale"][:,None]*c["e"],1.)/1.7
    lo,hi = loc.min(0),loc.max(0)
    for _ in range(20):
        mid = (lo+hi)*.5
        below = p @ (1./(1.+np.exp(np.clip((loc-mid)/scale,-60.,60.)))) < .5
        lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
    return base._convert(c,(lo+hi)*.5)


def predict(models,history,forecast):
    c = _case(models,history,forecast)
    if "feat" not in c:
        return base._forecast(c,c["old"])
    p,_ = _weights(c,_departure(c)["shock"])
    return _power(c,p)
