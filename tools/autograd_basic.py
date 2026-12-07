import torch

# x = torch.tensor(2.0)
# y = torch.tensor(6.0)
# w = torch.tensor(1.0, requires_grad=True)   # parameter, that learns

# loss = (w * x - y) ** 2
# print("loss:", loss.item())

# loss.backward()
# print("w.grad после 1-го backward:", w.grad.item())

# loss = (w * x - y) ** 2       # counted loss one ,one time (w  didnt change)
# loss.backward()
# print("w.grad после 2-го backward:", w.grad.item())







x = torch.tensor(2.0)
y = torch.tensor(6.0)
w = torch.tensor(1.0, requires_grad=True)
lr = 0.1

for step in range(10):
    loss = (w * x - y) ** 2          # forward
    loss.backward()                  # w.grad = d(loss)/dw

    with torch.no_grad():            
        w -= lr * w.grad             # step vs gradient

    print(f"step {step}: w = {w.item():.4f}, loss = {loss.item():.4f}, grad = {w.grad.item():.2f}")
    w.grad.zero_()                   # zero grad untill next step (= zero_grad)