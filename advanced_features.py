"""Causal GARCH/EGARCH, Kalman, Markov regime and PCA features."""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

def _fit_vol(x, egarch=False):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)] * 100.0
    if len(x) < 250 or np.std(x) < 1e-8:
        raise ValueError("At least 250 varying calibration returns are required.")
    v = max(float(np.var(x)), 1e-8)
    if not egarch:
        def path(p):
            h = np.empty(len(x)); h[0] = v
            for i in range(1, len(x)):
                h[i] = p[0] + p[1]*x[i-1]**2 + p[2]*h[i-1]
            return np.maximum(h, 1e-8)
        def loss(p):
            h = path(p); return .5*np.sum(np.log(h)+x*x/h)
        fit = minimize(loss, [v*.04,.06,.88], method="L-BFGS-B",
                       bounds=[(1e-8,v), (1e-6,.35), (1e-6,.995)])
        if not fit.success or fit.x[1]+fit.x[2] >= .999:
            raise ValueError("GARCH estimation failed stationarity/convergence checks.")
        return dict(omega=float(fit.x[0]), alpha=float(fit.x[1]), beta=float(fit.x[2]))
    def path(p):
        h = np.empty(len(x)); h[0] = np.log(v)
        for i in range(1,len(x)):
            z=x[i-1]/np.sqrt(max(np.exp(np.clip(h[i-1],-18,18)),1e-8))
            h[i]=np.clip(p[0]+p[1]*(abs(z)-np.sqrt(2/np.pi))+p[2]*z+p[3]*h[i-1],-18,18)
        return np.clip(np.exp(h),1e-8,1e8)
    def loss(p):
        h=path(p); return .5*np.sum(np.log(h)+x*x/h)
    fit=minimize(loss,[np.log(v)*.02,.08,-.04,.90],method="L-BFGS-B",
                 bounds=[(-5,5),(1e-5,1),(-1,1),(.01,.995)])
    if not fit.success or abs(fit.x[3]) >= .999:
        raise ValueError("EGARCH estimation failed stationarity/convergence checks.")
    return dict(omega=float(fit.x[0]),alpha=float(fit.x[1]),gamma=float(fit.x[2]),beta=float(fit.x[3]))

def _vol_path(r, p, egarch=False):
    x=np.asarray(r,float)*100.; out=np.full(len(x),np.nan)
    valid=np.flatnonzero(np.isfinite(x))
    if not len(valid): return out
    h=max(float(np.nanvar(x[:max(2,int(valid[0])+1)])),1e-8)
    logh=np.log(h)
    for t in range(len(x)):
        if not np.isfinite(x[t]): continue
        if egarch:
            z=x[t]/np.sqrt(max(np.exp(np.clip(logh,-18,18)),1e-8))
            logh=np.clip(p["omega"]+p["alpha"]*(abs(z)-np.sqrt(2/np.pi))+p["gamma"]*z+p["beta"]*logh,-18,18)
            # At candle close t, return[t] is known; emit the one-step-ahead
            # conditional variance forecast for the next candle.
            out[t]=np.exp(np.clip(logh,-18,18))/10000.
        else:
            h=max(p["omega"]+p["alpha"]*x[t]**2+p["beta"]*h,1e-8)
            out[t]=h/10000.
    return out

def _ewma_volatility_fallback(returns, asymmetric=False, decay=0.94):
    """Causal volatility proxy used only when likelihood fitting fails."""
    x=np.asarray(returns,float)*100.0
    valid=np.flatnonzero(np.isfinite(x))
    out=np.full(len(x),np.nan)
    if not len(valid):
        raise ValueError("No finite returns for volatility fallback.")
    start=int(valid[0])
    variance=max(float(x[start]**2),1e-8)
    for t in range(start,len(x)):
        if not np.isfinite(x[t]):
            continue
        shock=x[t]**2
        if asymmetric and x[t]<0:
            shock*=1.25
        variance=decay*variance+(1.0-decay)*shock
        out[t]=variance/10000.0
    return np.sqrt(np.maximum(out,1e-12))


def _fit_kalman_noise(calibration):
    """Estimate local-level process/measurement noise by Gaussian innovation likelihood."""
    x=np.asarray(calibration,float)
    x=x[np.isfinite(x)]
    if len(x)<100:
        raise ValueError("Kalman noise estimation needs at least 100 returns.")
    variance=max(float(np.var(x)),1e-10)
    def objective(log_params):
        q,r=np.exp(log_params)
        # Initialise from the first observed return, then score only later
        # innovations. Starting at the full-sample mean and replaying the same
        # calibration observations double-counts the calibration window.
        state=float(x[0])
        covariance=r
        total=0.0
        for observation in x[1:]:
            covariance+=q
            innovation=observation-state
            innovation_variance=max(covariance+r,1e-12)
            total+=0.5*(np.log(2*np.pi*innovation_variance)+innovation**2/innovation_variance)
            gain=covariance/innovation_variance
            state+=gain*innovation
            covariance*=1.0-gain
        return float(total)
    initial=np.log([variance*0.015,variance])
    fit=minimize(objective,initial,method="L-BFGS-B",
                 bounds=[(np.log(variance*1e-7),np.log(variance*2.0)),
                         (np.log(variance*1e-4),np.log(variance*10.0))])
    if not fit.success or not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise ValueError("Kalman noise likelihood optimisation failed.")
    q,r=np.exp(fit.x)
    return float(q),float(r)


def _markov_parameter_fallback(x):
    """Stable two-state Gaussian Markov parameters from low/high volatility quantiles."""
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<100:
        raise ValueError("Not enough observations for Markov parameter fallback.")
    center=float(np.median(x))
    abs_returns=np.abs(x-center)
    threshold=float(np.quantile(abs_returns,0.65))
    low=x[abs_returns<=threshold]
    high=x[abs_returns>threshold]
    overall=max(float(np.var(x)),1e-10)
    variances=np.array([
        max(float(np.var(low)) if len(low)>5 else overall*0.5,1e-10),
        max(float(np.var(high)) if len(high)>5 else overall*1.5,1e-10),
    ])
    means=np.array([
        float(np.mean(low)) if len(low)>5 else center,
        float(np.mean(high)) if len(high)>5 else center,
    ])
    return means,variances,np.array([[0.97,0.03],[0.03,0.97]],dtype=float)


def _fit_markov(x, iterations=80):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<250 or np.std(x)<1e-8: raise ValueError("Markov model needs 250 varying returns.")
    means=np.quantile(x,[.3,.7]); variances=np.array([max(np.var(x)*.5,1e-10),max(np.var(x)*1.5,1e-10)])
    trans=np.array([[.96,.04],[.04,.96]])
    for _ in range(iterations):
        emit=np.column_stack([np.exp(-.5*(x-m)**2/v)/np.sqrt(2*np.pi*v) for m,v in zip(means,variances)])
        filt=np.zeros((len(x),2)); a=np.array([.5,.5])
        for t in range(len(x)):
            a=(a@trans)*np.maximum(emit[t],1e-300); a/=max(a.sum(),1e-300); filt[t]=a
        back=np.ones((len(x),2))
        for t in range(len(x)-2,-1,-1):
            back[t]=trans@(emit[t+1]*back[t+1]); back[t]/=max(back[t].sum(),1e-300)
        g=filt*back; g/=np.maximum(g.sum(axis=1,keepdims=True),1e-300)
        w=g.sum(axis=0)+1e-8; nm=(g*x[:,None]).sum(axis=0)/w
        nv=np.maximum((g*(x[:,None]-nm)**2).sum(axis=0)/w,1e-10)
        xi=np.zeros((2,2))
        for t in range(len(x)-1):
            z=filt[t][:,None]*trans*(emit[t+1]*back[t+1])[None,:]; xi+=z/max(z.sum(),1e-300)
        nt=xi/np.maximum(xi.sum(axis=1,keepdims=True),1e-8)
        if np.max(abs(nm-means))<1e-8: means,variances,trans=nm,nv,nt; break
        means,variances,trans=nm,nv,nt
    if (not np.isfinite(means).all() or not np.isfinite(variances).all()
            or not np.isfinite(trans).all() or np.any(variances <= 0)):
        raise ValueError("Markov EM produced non-finite state parameters.")
    row_sums=trans.sum(axis=1,keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("Markov EM produced an invalid transition matrix.")
    trans=trans/row_sums
    order=np.argsort(variances)
    return means[order],variances[order],trans[np.ix_(order,order)]

def _markov_filter(r, params):
    means,vars_,trans=params
    state=np.array([.5,.5],dtype=float)
    out=np.full((len(r),2),np.nan)
    for t,x in enumerate(r):
        predicted=state@trans
        if np.isfinite(x):
            log_e=-.5*(x-means)**2/vars_-.5*np.log(2*np.pi*vars_)
            log_e-=np.max(log_e)
            likelihood=np.exp(np.clip(log_e,-700,0))
            updated=predicted*likelihood
            total=float(updated.sum())
            state=updated/total if np.isfinite(total) and total>1e-300 else predicted
            state=state/max(float(state.sum()),1e-300)
            out[t]=state
        else:
            state=predicted/max(float(predicted.sum()),1e-300)
    return out

def build_advanced_feature_frame(frame, calibration_size=500):
    """Estimate on an initial past-only window, then update all filters recursively."""
    if "Close" not in frame: raise ValueError("Close is required.")
    r=np.log(pd.to_numeric(frame["Close"],errors="coerce")).diff().to_numpy(float)
    n=len(r); warm=max(250,int(calibration_size))
    if n<=warm+50: raise ValueError(f"Need more than {warm+50} candles for advanced model calibration.")
    cal=r[1:warm+1]; out=pd.DataFrame(index=frame.index); meta={"calibration_rows":int(warm),"models":{}}
    for key,eg in (("garch",False),("egarch",True)):
        try:
            p=_fit_vol(cal,eg)
            out[key+"_conditional_vol"]=np.sqrt(_vol_path(r,p,eg))
            meta["models"][key]={"status":"fitted","parameters":p}
        except Exception as exc:
            log.exception("%s fit failed; using causal EWMA volatility proxy",key.upper())
            out[key+"_conditional_vol"]=_ewma_volatility_fallback(r,asymmetric=eg)
            meta["models"][key]={"status":"ewma_fallback","reason":str(exc),
                                 "decay":0.94,"asymmetric_negative_shock_multiplier":1.25 if eg else 1.0}
    # Estimate Kalman process/measurement noise on the calibration window.
    try:
        Q,R=_fit_kalman_noise(cal)
        kalman_status="likelihood_fitted"
        kalman_reason=None
    except Exception as exc:
        log.exception("Kalman noise fit failed; using calibration variance ratio")
        R=max(float(np.var(cal)),1e-10)
        Q=max(R*.015,1e-12)
        kalman_status="variance_ratio_fallback"
        kalman_reason=str(exc)
    # cal[0] is the initial observed level; do not initialise from the
    # full calibration mean and then replay those same observations.
    state=float(cal[0]); P=R
    drift=np.full(n,np.nan); innov=np.full(n,np.nan)
    drift[1]=state
    for i in range(2,n):
        z=r[i]
        P+=Q
        if np.isfinite(z):
            err=z-state; innovation_var=P+R; K=P/innovation_var; state+=K*err; P*=1-K
            drift[i]=state; innov[i]=err/np.sqrt(max(innovation_var,1e-12))
        else:
            drift[i]=state
    out["kalman_drift"]=drift; out["kalman_innovation_z"]=innov
    meta["models"]["kalman"]={"status":kalman_status,"reason":kalman_reason,
                              "measurement_variance":R,"process_variance":Q}
    try:
        regime=_fit_markov(cal)
        regime_status="fitted"
        regime_reason=None
    except Exception as exc:
        log.exception("Markov switching fit failed; using quantile-initialized two-state filter")
        regime=_markov_parameter_fallback(cal)
        regime_status="quantile_initialized_fallback"
        regime_reason=str(exc)
    probs=_markov_filter(r,regime)
    out["markov_low_vol_probability"]=probs[:,0]; out["markov_high_vol_probability"]=probs[:,1]
    meta["models"]["markov_regime_switching"]={"status":regime_status,"reason":regime_reason,"state_means":regime[0].tolist(),"state_variances":regime[1].tolist(),"transition_matrix":regime[2].tolist()}
    cand=pd.DataFrame({"r1":r,"r24":pd.Series(r,index=frame.index).rolling(24).sum(),
       "rv24":pd.Series(r,index=frame.index).rolling(24).std(),
       "garch":out["garch_conditional_vol"],"egarch":out["egarch_conditional_vol"],"kalman":drift},index=frame.index)
    fit=cand.iloc[:warm].replace([np.inf,-np.inf],np.nan).dropna()
    if len(fit)<150: raise ValueError("PCA requires at least 150 complete calibration rows.")
    scaler=StandardScaler().fit(fit); pca=PCA(n_components=3,svd_solver="full").fit(scaler.transform(fit))
    valid=cand.notna().all(axis=1); scores=np.full((n,3),np.nan); scores[valid]=pca.transform(scaler.transform(cand.loc[valid]))
    for j in range(3): out[f"pca_factor_{j+1}"]=scores[:,j]
    meta["models"]["pca"]={"status":"fitted","fit_rows":int(len(fit)),"explained_variance_ratio":pca.explained_variance_ratio_.tolist()}
    out.iloc[:warm,:]=np.nan
    return out,meta
