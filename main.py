import pandas as pd
df=pd.read_excel("fraud_dataset.xlsx")
X=df.drop("target",axis=1).values
y=df["target"].values


# X - 13
# y - 1


from sklearn.preprocessing import StandardScaler


scaler=StandardScaler()
X=scaler.fit_transform(X)


import torch


X=torch.tensor(X,dtype=torch.float)
y=torch.tensor(y,dtype=torch.float).view(-1,1)


import torch.nn as nn


class FraudNet(nn.Module):
   def __init__(self):
       super().__init__()
       self.fc1=nn.Linear(5,16)
       self.fc2=nn.Linear(16,8)
       self.fc3=nn.Linear(8,1)


   def forward(self, x):
       x=torch.relu(self.fc1(x)) # gizli layer 1
       x=torch.relu(self.fc2(x)) # gizli layer 2
       x=torch.sigmoid(self.fc3(x)) #chixish ehtimal 0-1
       return x


model=FraudNet()
criterion=nn.BCELoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)


epochs=3000


for epoch in range(epochs):
   y_pred=model(X)
   loss=criterion(y_pred,y)


   optimizer.zero_grad()
   loss.backward()
   optimizer.step()


   if (epoch+0)%400==0:
       print(f"Epoch {epoch} Loss: {loss.item():.4f}")




test_fraud=torch.tensor([[447,0,41,1,5]],dtype=torch.float32)
test_fraud=torch.tensor(scaler.transform(test_fraud.numpy()),dtype=torch.float32)


with torch.no_grad():
   prob=model(test_fraud).item()
   print("Fraud probability is:",prob)