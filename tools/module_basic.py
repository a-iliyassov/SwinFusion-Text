import torch
import torch.nn as nn





class Line(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(1.0))   # Parameter = tensor with requires_grad, that nodel "knows"
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return self.w * x + self.b

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
y = 3 * x + 2                                      # just the answers 

model = Line()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(50):
    pred = model(x)                                # forward
    loss = ((pred - y) ** 2).mean()                # avg mistake for 5 points
    optimizer.zero_grad()
    loss.backward() 
    optimizer.step()  # w -= lr * w.grad 
    if step % 10 == 0:
        print(f"step {step}: w = {model.w.item():.3f}, b = {model.b.item():.3f}, loss = {loss.item():.4f}")

print("Result:", model.w.item(), model.b.item())
print(list(model.parameters()))