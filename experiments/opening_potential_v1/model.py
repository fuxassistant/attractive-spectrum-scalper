"""Small action-conditioned models with proper path scores and mean values.

The regression target is each fixed action's realized reward. No future max,
MFE reward, positive-only target, or equity-dependent sample selection is used.
Path probabilities and expected action consequences have separate parameters.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

EVENT = np.array([0, 0, 0, 1, 1, 1, 2])
TIME = np.array([0, 1, 2, 0, 1, 2, 3])
K = 7


class Transform:
    def fit(self, frame, columns):
        self.columns = list(columns)
        a = frame[self.columns].to_numpy(float)
        self.median = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in a.T])
        v = np.where(np.isfinite(a), a, self.median)
        self.mean = v.mean(0)
        self.std = v.std(0)
        self.std[self.std < 1e-6] = 1.
        return self

    def transform(self, frame):
        a = frame[self.columns].to_numpy(float)
        missing = ~np.isfinite(a)
        v = np.where(missing, self.median, a)
        return np.c_[np.clip((v-self.mean)/self.std, -8, 8), missing.astype(float)]

    def receipt(self):
        return {k: getattr(self, k) for k in ('columns', 'median', 'mean', 'std')}


def row_scores(p, y):
    p = np.asarray(p, float); y = np.asarray(y, int)
    event = np.column_stack([p[:, EVENT == k].sum(1) for k in range(3)])
    cdf = np.column_stack([p[:, TIME <= k].sum(1) for k in range(3)])
    joint = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15))
    event_nll = -np.log(np.maximum(event[np.arange(len(y)), EVENT[y]], 1e-15))
    rps = ((cdf-(TIME[y, None] <= np.arange(3)))**2).mean(1)
    hit = EVENT[y] < 2
    conditional = np.full(len(y), np.nan)
    conditional[hit] = -np.log(np.maximum(event[np.arange(len(y))[hit], EVENT[y[hit]]] /
        np.maximum(event[hit, :2].sum(1), 1e-15), 1e-15))
    return dict(path_score=.5*joint+.5*event_nll+.25*rps, joint_nll=joint,
                event_nll=event_nll, time_rps=rps, conditional_take_stop_nll=conditional)


def path_loss_grad(z, y):
    """Positive joint NLL + event NLL + ordinal first-time RPS, all proper."""
    z = np.asarray(z, float); y = np.asarray(y, int)
    n = len(y); p = softmax(z, axis=1); idx = np.arange(n)
    joint = logsumexp(z, axis=1)-z[idx, y]
    grad = .5*p
    grad[idx, y] -= .5
    event_nll = np.empty(n)
    for e in range(3):
        rows = EVENT[y] == e; cols = EVENT == e
        mass = p[rows][:, cols].sum(1)
        event_nll[rows] = -np.log(np.maximum(mass, 1e-300))
        contribution = p[rows].copy()
        contribution[:, cols] -= p[rows][:, cols]/np.maximum(mass[:, None], 1e-300)
        grad[rows] += .5*contribution
    cdf = np.column_stack([p[:, TIME <= k].sum(1) for k in range(3)])
    delta = cdf-(TIME[y, None] <= np.arange(3))
    dp = np.zeros_like(p)
    for k in range(3):
        dp[:, TIME <= k] += (.25*2/3)*delta[:, k, None]
    grad += p*(dp-(p*dp).sum(1, keepdims=True))
    return float((.5*joint+.5*event_nll+.25*(delta**2).mean(1)).mean()), grad/n


def fit_path(x, y, l2=.03, max_iter=220, intercept_l2=1e-4):
    n, d = x.shape
    freq = (np.bincount(y, minlength=K)+1/K)/(n+1)
    prior = np.log(freq); prior -= prior.mean()
    init = np.zeros((d+1, K)); init[-1] = prior
    def objective(flat):
        a = flat.reshape(d+1, K)
        score, dz = path_loss_grad(x@a[:-1]+a[-1], y)
        diff = a[-1]-prior
        loss = score+.5*l2*(a[:-1]**2).sum()+.5*intercept_l2*(diff**2).sum()
        g = np.vstack([x.T@dz+l2*a[:-1], dz.sum(0)+intercept_l2*diff])
        return loss, g.ravel()
    result = minimize(objective, init.ravel(), jac=True, method='L-BFGS-B',
        options=dict(maxiter=max_iter, ftol=1e-10, gtol=2e-6, maxls=40, maxcor=20))
    theta = result.x.reshape(d+1, K)
    if not np.isfinite(theta).all():
        raise ValueError('Nonfinite path fit')
    return theta, dict(converged=bool(result.success), message=str(result.message),
        iterations=int(result.nit), max_gradient=float(abs(result.jac).max()),
        objective=float(result.fun), observations=n, features=d)


def fit_mean(x, y, l2=.03):
    """Conditional-mean squared loss with coefficient-only ridge penalty."""
    a = np.c_[x, np.ones(len(x))]
    penalty = np.eye(a.shape[1])*l2
    penalty[-1, -1] = 0.
    theta = np.linalg.solve(a.T@a/len(a)+penalty, a.T@y/len(a))
    residual = a@theta-y
    return theta, dict(observations=len(y), mse=float(np.mean(residual**2)),
                       objective=float(.5*np.mean(residual**2)+.5*l2*np.sum(theta[:-1]**2)))


def predict_path(x, theta):
    return softmax(x@theta[:-1]+theta[-1], axis=1)


def predict_mean(x, theta):
    return np.c_[x, np.ones(len(x))]@theta


def fit_categorical(x,y,k=5,l2=.03,max_iter=220,intercept_l2=1e-4):
    """Coherent gain/return/retention probabilities from one categorical head."""
    n,d=x.shape
    freq=(np.bincount(y,minlength=k)+1/k)/(n+1)
    prior=np.log(freq); prior-=prior.mean()
    init=np.zeros((d+1,k)); init[-1]=prior
    def objective(flat):
        a=flat.reshape(d+1,k); z=x@a[:-1]+a[-1]
        p=softmax(z,axis=1); dz=p.copy(); dz[np.arange(n),y]-=1; dz/=n
        diff=a[-1]-prior
        loss=(logsumexp(z,axis=1)-z[np.arange(n),y]).mean()+.5*l2*(a[:-1]**2).sum()+.5*intercept_l2*(diff**2).sum()
        grad=np.vstack([x.T@dz+l2*a[:-1],dz.sum(0)+intercept_l2*diff])
        return float(loss),grad.ravel()
    result=minimize(objective,init.ravel(),jac=True,method='L-BFGS-B',
        options=dict(maxiter=max_iter,ftol=1e-10,gtol=2e-6,maxls=40,maxcor=20))
    return result.x.reshape(d+1,k),dict(converged=bool(result.success),
        objective=float(result.fun),max_gradient=float(abs(result.jac).max()),iterations=int(result.nit))
