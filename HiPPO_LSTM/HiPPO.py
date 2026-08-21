"""
This python file will be my honest attempt at implementing HiPPO , i will try to break down and document every function and crucial step, 
and all of this information will be sourced from 
HiPPO paper,
Theodore Chihara's Introduction to Orthogonal Polynomials,
Auxler Sheldon's Linear Algebra Done Right.
"""

import torch
import torch.nn as nn
import math

class HiPPO(nn.Module):
    def __init__(self,input_dim,hidden_dim,output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.A,self.B = self.LegT()
        self.I =  torch.eye(hidden_dim)
        # delta t is parameterized for this implementation with the intital value of delta_t = 0.001 .
        self.delta_t = nn.Parameter(torch.log(torch.tensor(0.001)))

        self.C = nn.Parameter(torch.randn(output_dim,hidden_dim))
        self.D = nn.Parameter(torch.randn(output_dim,input_dim)/math.sqrt(self.hidden_dim))

    def LegS(self):
        """
        Implementation of LegS from the D3 section of the HiPPO paper.
        """
        A_ = torch.ones((self.hidden_dim,self.hidden_dim))
        B_ = torch.ones((self.hidden_dim,1))
        for i in range(self.hidden_dim):
            for j in range(self.hidden_dim):
                if i>j:
                    A_[i][j] = math.sqrt((2*i+1)*(2*j+1))
                elif i==j:
                    A_[i][j] = i+1
                else:
                    A_[i][j] = 0

        for i in range(self.hidden_dim):
            B_[i] = math.sqrt(2*i+1)

        return (-1)*A_,B_

    def LegT(self):
            """
            This is the implementation of LegT from D1 section of HiPPO paper assuming lambda(n) is 1.
            """
            A_ = torch.ones((self.hidden_dim,self.hidden_dim))
            B_ = torch.ones((self.hidden_dim,1))
            for i in range(self.hidden_dim):
                for j in range(self.hidden_dim):
                    if j<=i:
                        A_[i][j] = math.sqrt((2*i+1)*(2*j+1))
                    else:
                        A_[i][j] = math.sqrt((2*i+1)*(2*j+1))*(-1)**(i-j)
    
            for i in range(self.hidden_dim):
                B_[i] = math.sqrt(2*i+1)
    
            return (-1)*A_,(1)*B_
    
    def forward(self,X):
        Batch,S,dim = X.shape
        output = []
        delta_t = torch.exp(self.delta_t)

        # Implementation of Bilinear Transform.
        A_bar = torch.linalg.inv(self.I - (1/2)*delta_t*self.A)@(self.I+(1/2)*delta_t*self.A)
        B_bar = delta_t*(torch.linalg.inv(self.I - (1/2)*delta_t*self.A)@self.B)

        H_prev = torch.zeros((Batch,self.hidden_dim))
        
        for i in range(S):
            H_t = H_prev @ A_bar.T + X[:,i,:]@B_bar.T
            output.append(H_t @ self.C.T )
            H_prev = H_t
        return torch.stack(output,dim=1)

def train(epoch,lr,X,Y,model,fname):
    optimizer = torch.optim.Adam(params=model.parameters(),lr=lr)
    loss_fn = torch.nn.MSELoss()
    for epoch in range(epoch):
        Y_pred = model(X)
        loss = loss_fn(torch.flatten(Y_pred),torch.flatten(Y))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"{epoch}-{loss}")
    torch.save(model.state_dict(),fname)
    return Y_pred
