"""Train 784-128-10 models on the compact sklearn digits fallback dataset."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from nanograd.layers import Linear, ReLU, Sequential, softmax_cross_entropy
from nanograd.tensor import Tensor
from nanograd.optim import SGD, Adam


def train(kind, seed):
    data=load_digits()
    small=data.data.astype(float)/16.0
    x=np.zeros((len(small),784)); x[:,:64]=small
    y=data.target.astype(int)
    xt,xv,yt,yv=train_test_split(x,y,test_size=.25,random_state=seed,stratify=y)
    rng=np.random.default_rng(seed)
    model=Sequential(Linear(784,128,rng),ReLU(),Linear(128,10,rng))
    opt=SGD(model.parameters(),lr=.08,momentum=.8) if kind=="SGD" else Adam(model.parameters(),lr=.003)
    losses=[]
    for epoch in range(5):
        order=rng.permutation(len(xt)); running=[]
        for start in range(0,len(order),64):
            ix=order[start:start+64]; logits=model(Tensor(xt[ix])); loss=softmax_cross_entropy(logits,yt[ix])
            opt.zero_grad(); loss.backward(); opt.step(); running.append(loss.data.item())
        losses.append(float(np.mean(running)))
        print(f"{kind} epoch={epoch+1} loss={losses[-1]:.4f}")
    pred=model(Tensor(xv)).data.argmax(axis=1)
    accuracy=float(np.mean(pred==yv)); print(f"{kind} test_accuracy={accuracy:.4f}")
    return losses,accuracy


def main():
    os.makedirs("results",exist_ok=True)
    s,sa=train("SGD",11); a,aa=train("Adam",11)
    plt.plot(range(1,len(s)+1),s,label="SGD"); plt.plot(range(1,len(a)+1),a,label="Adam")
    plt.xlabel("epoch"); plt.ylabel("training cross-entropy"); plt.legend(); plt.tight_layout()
    plt.savefig("results/mnist_loss.png",dpi=130); plt.close()
    plt.bar(["SGD","Adam"],[sa,aa]); plt.ylim(0,1); plt.ylabel("test accuracy"); plt.tight_layout()
    plt.savefig("results/optimizer_comparison.png",dpi=130); plt.close()

if __name__=="__main__": main()
