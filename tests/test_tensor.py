import numpy as np
import pytest
from nanograd.tensor import Tensor


def check(fn, arrays, atol=2e-5):
    ts=[Tensor(a.copy()) for a in arrays]
    out=fn(*ts)
    if out.data.size != 1: out=out.sum()
    out.backward()
    for i,a in enumerate(arrays):
        numeric=np.zeros_like(a,dtype=float); h=1e-6
        for idx in np.ndindex(a.shape):
            plus=[x.copy() for x in arrays]; minus=[x.copy() for x in arrays]
            plus[i][idx]+=h; minus[i][idx]-=h
            numeric[idx]=(np.sum(fn(*[Tensor(x) for x in plus]).data)-np.sum(fn(*[Tensor(x) for x in minus]).data))/(2*h)
        np.testing.assert_allclose(ts[i].grad,numeric,atol=atol,rtol=atol)


@pytest.mark.parametrize("op", [lambda a,b:a+b,lambda a,b:a-b,lambda a,b:a*b,lambda a,b:a/b])
def test_elementwise(op): check(op,[np.array([1.2,2.3]),np.array([2.1,1.7])])
def test_broadcast_add(): check(lambda a,b:a+b,[np.arange(12.).reshape(3,4)+1,np.array([1.,2.,3.,4.])])
def test_broadcast_mul(): check(lambda a,b:a*b,[np.array([[1.],[2.],[3.]]),np.array([[2.,3.,4.,5.]])])
def test_power(): check(lambda a:a**2.3,[np.array([1.2,2.])])
def test_matmul(): check(lambda a,b:a@b,[np.arange(6.).reshape(2,3)/3+1,np.arange(12.).reshape(3,4)/5+1])
@pytest.mark.parametrize("fn,arr",[(lambda x:x.sum(axis=0),np.arange(6.).reshape(2,3)),(lambda x:x.mean(axis=1,keepdims=True),np.arange(6.).reshape(2,3)),(lambda x:x.reshape(3,2),np.arange(6.).reshape(2,3)),(lambda x:x.transpose(),np.arange(6.).reshape(2,3)),(lambda x:x.relu(),np.array([-2.,.5,2.])),(lambda x:x.tanh(),np.array([-.5,.7])),(lambda x:x.exp(),np.array([-.5,.7])),(lambda x:x.log(),np.array([.5,1.7]))])
def test_unary_and_shape_ops(fn,arr): check(fn,[arr])
