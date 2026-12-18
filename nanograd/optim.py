"""Optimizers for :class:`nanograd.tensor.Tensor` parameters."""
class SGD:
    def __init__(self, parameters, lr=0.01, momentum=0.0):
        self.parameters=list(parameters); self.lr=lr; self.momentum=momentum
        self.velocity=[0*p.data for p in self.parameters]
    def step(self):
        for i,p in enumerate(self.parameters):
            self.velocity[i]=self.momentum*self.velocity[i]+p.grad
            p.data -= self.lr*self.velocity[i]
    def zero_grad(self):
        for p in self.parameters: p.grad.fill(0)


class Adam:
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.parameters=list(parameters); self.lr=lr; self.b1=beta1; self.b2=beta2; self.eps=eps; self.t=0
        self.m=[0*p.data for p in self.parameters]; self.v=[0*p.data for p in self.parameters]
    def step(self):
        self.t+=1
        for i,p in enumerate(self.parameters):
            self.m[i]=self.b1*self.m[i]+(1-self.b1)*p.grad
            self.v[i]=self.b2*self.v[i]+(1-self.b2)*p.grad**2
            mh=self.m[i]/(1-self.b1**self.t); vh=self.v[i]/(1-self.b2**self.t)
            p.data -= self.lr*mh/(vh**0.5+self.eps)
    def zero_grad(self):
        for p in self.parameters: p.grad.fill(0)
