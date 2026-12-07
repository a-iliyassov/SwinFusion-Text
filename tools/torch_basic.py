import torch, numpy as np, cv2

a = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(a.shape, a.dtype)

b = a.float() / 10
print(b, b.dtype)

img = cv2.imread("Dataset/testsets/MSRS/IR/00004N.png", 0)   # твой путь
t = torch.from_numpy(img)
print(type(img), img.shape, img.dtype)
print(type(t), t.shape, t.dtype)
print()

t = t.float() / 255
t = t.unsqueeze(0).unsqueeze(0)
print(t.shape, t.min().item(), t.max().item())


