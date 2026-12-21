import os, sys
sys.path.insert(0, os.getcwd())       # so 'data' and 'utils' import from repo root

import torch
from torch.utils.data import DataLoader
from data.select_dataset import define_Dataset
from utils.utils_option import NoneDict

# same dict that utils_option.parse would build from the config
opt = NoneDict(name='check', dataset_type='vif_text', phase='train',
               n_channels=1, H_size=128,
               dataroot_A='Dataset/trainsets/MSRS/IR',
               dataroot_B='Dataset/trainsets/MSRS/VI_Y')

ds = define_Dataset(opt)
print('pairs:', len(ds))

loader = DataLoader(ds, batch_size=12, shuffle=True)
batch = next(iter(loader))            # one batch of 12
print('A', batch['A'].shape, 'B', batch['B'].shape, 'T', batch['T'].shape)

# check: T of each sample == cat(vi, ir) of the SAME file name in the .pt
emb = torch.load('captions/msrs_clip_vitb32.pt', map_location='cpu')['train']
for a_path, t in zip(batch['A_path'], batch['T']):
    name = os.path.basename(a_path)
    i = emb['names'].index(name)
    ref = torch.cat([emb['vi'][i], emb['ir'][i]])
    assert torch.equal(t, ref.float()), 'T mismatch: ' + name
print('OK: every T matches its own image')

# test phase: whole images, test split of the .pt
opt_test = NoneDict(name='check_test', dataset_type='vif_text', phase='test',
                    n_channels=1,
                    dataroot_A='Dataset/testsets/MSRS/IR',
                    dataroot_B='Dataset/testsets/MSRS/VI_Y')
                    
ds_test = define_Dataset(opt_test)
s = ds_test[0]
print('test pairs:', len(ds_test), 'A', s['A'].shape, 'T', s['T'].shape)