import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative

from experiments.opening_potential_v1.model import (
    Transform, path_loss_grad, row_scores, fit_mean, predict_mean, fit_path, predict_path)


def test_path_gradient_and_score_agree():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(9,7)); y = np.arange(9)%7
    loss, grad = path_loss_grad(z,y)
    numeric = approx_derivative(lambda v: path_loss_grad(v.reshape(9,7),y)[0],z.ravel())
    np.testing.assert_allclose(grad.ravel(), numeric.ravel(), atol=1e-7)
    from scipy.special import softmax
    np.testing.assert_allclose(loss,row_scores(softmax(z,axis=1),y)['path_score'].mean())


def test_expected_proper_score_minimized_by_truth():
    from scipy.special import softmax
    truth = np.array([.2,.1,.05,.3,.1,.05,.2])
    p = np.tile(truth,(7,1))
    correct = truth@row_scores(p,np.arange(7))['path_score']
    for seed in range(10):
        other = softmax(np.random.default_rng(seed).normal(size=7))
        assert truth@row_scores(np.tile(other,(7,1)),np.arange(7))['path_score'] > correct


def test_mean_is_action_conditional_not_future_oracle():
    x = np.zeros((4,1)); y = np.array([2.,-2.,2.,-2.])
    theta,_ = fit_mean(x,y)
    np.testing.assert_allclose(predict_mean(x,theta),0,atol=1e-12)
    assert np.maximum(y,-y).mean()==2  # oracle availability differs from usable mean


def test_transform_only_uses_training_and_preserves_missing():
    tr = Transform().fit(pd.DataFrame({'x':[1.,2.,np.nan]}),['x'])
    past = tr.transform(pd.DataFrame({'x':[1.,np.nan]}))
    extended = tr.transform(pd.DataFrame({'x':[1.,np.nan,1e12]}))
    np.testing.assert_array_equal(past,extended[:2])
    assert past[1,1]==1


def test_finite_path_distribution_with_unseen_states():
    x=np.zeros((30,2)); y=np.array([0,3,6]*10)
    theta,receipt=fit_path(x,y,max_iter=300)
    p=predict_path(x,theta)
    assert np.isfinite(p).all() and (p>0).all()
    np.testing.assert_allclose(p.sum(1),1)
    assert receipt['converged']
