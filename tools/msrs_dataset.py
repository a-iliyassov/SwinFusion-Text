import os, cv2, torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class MSRSPairs(Dataset):
    def __init__(self, root):                 # root = "../MSRS/test"
        self.ir_dir = os.path.join(root, "IR")
        self.vi_dir = os.path.join(root, "VI_Y")
        self.names = sorted(n for n in os.listdir(self.ir_dir) if n.lower().endswith(".png"))
        for name in self.names:
            vi_path = os.path.join(self.vi_dir, name)
            assert os.path.exists(vi_path), f"нет пары для {name}"
        

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        ir_path = os.path.join(self.ir_dir, name)
        vi_path = os.path.join(self.vi_dir, name)

        ir = cv2.imread(ir_path, 0)
        vi = cv2.imread(vi_path, 0)

        assert ir is not None, ir_path              # wrong rote → shows which
        assert vi is not None, vi_path

        ir_torch = torch.from_numpy(ir).float() / 255
        vi_torch = torch.from_numpy(vi).float() / 255

        
        ir_torch = ir_torch.unsqueeze(0)
        vi_torch = vi_torch.unsqueeze(0)
        
        return ir_torch, vi_torch

if __name__ == "__main__":
    ds = MSRSPairs("Dataset/testsets/MSRS")
    print(len(ds))
    ir, vi = ds[0]
    print(ir.shape, ir.dtype, ir.min().item(), ir.max().item())
    print(vi.shape, vi.dtype)

    loader = DataLoader(ds, batch_size=4, shuffle=True)
    print("batches:", len(loader))

    ir_b, vi_b = next(iter(loader))     # take one batch
    print(ir_b.shape, vi_b.shape)