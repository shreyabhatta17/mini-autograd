import pytest
torch = pytest.importorskip("torch")
import numpy as np
from nanograd.tensor import Tensor


def test_small_mlp_gradients_match_torch():
    x=np.array([[.2,-.4],[.7,.3]])
    w1=np.array([[.1,.2],[-.3,.4]])
    w2=np.array([[.5],[-.2]])
    ours_x,ours_w1,ours_w2=Tensor(x),Tensor(w1),Tensor(w2)
    loss=((ours_x@ours_w1).tanh()@ours_w2)**2
    loss=loss.mean(); loss.backward()
    tx=torch.tensor(x,dtype=torch.double,requires_grad=True)
    tw1=torch.tensor(w1,dtype=torch.double,requires_grad=True)
    tw2=torch.tensor(w2,dtype=torch.double,requires_grad=True)
    tloss=(((tx@tw1).tanh()@tw2)**2).mean(); tloss.backward()
    np.testing.assert_allclose(ours_x.grad,tx.grad.numpy(),rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(ours_w1.grad,tw1.grad.numpy(),rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(ours_w2.grad,tw2.grad.numpy(),rtol=1e-7,atol=1e-8)
