import torch
import torch.nn as nn
from HiPPO import HiPPO,train
from torch_LSTM import LSTM
import matplotlib.pyplot as plt

t = torch.linspace(0,50,1000)
Y = torch.sin(t) + 0.5*torch.sin(3*t)
X = Y.clone()
X[200:] = 0

model = HiPPO(1,128,1)
#output = train(1000,0.008,X.unsqueeze(0).unsqueeze(-1),Y,model) 
model.load_state_dict(torch.load("HiPPO.pth","cpu"))
output = model(X.unsqueeze(0).unsqueeze(-1))
plt.plot(t,Y,label="Base Curve")
plt.plot(t,torch.flatten(output).detach().numpy(),label="HiPPO Output")
plt.scatter(t[:200:5],X[:200:5],marker='o',linestyle='-',color="red",label="Datapoints")
plt.scatter(t[200::100],X[200::100],marker='o',linestyle='-',color="red")
plt.title("HiPPO")
plt.legend(loc="upper right")
plt.xlabel("time_step")
plt.ylabel("prediction")
plt.savefig('HiPPO_plot.png')