import torch
import torch.nn as nn
from HiPPO import train

class LSTM(nn.Module):
    def __init__(self,input_dim,Hidden_dim,Output_dim):
        super().__init__()
        self.Lstm = nn.LSTM(input_dim,Hidden_dim,batch_first=True)
        self.out_ll = nn.Linear(Hidden_dim,Output_dim)

    def forward(self,X):
        return self.out_ll(self.Lstm(X)[0])

if __name__ == "__main__":
    t = torch.linspace(0,50,1000)
    Y = torch.sin(t) + 0.5*torch.sin(3*t)
    X = Y.clone()
    X[200:] = 0

    model = LSTM(1,128,1)
    train(1000,0.008,X.unsqueeze(0).unsqueeze(-1),Y,model,"LSTM.pth")
