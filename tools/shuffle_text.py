import torch

# control experiment: every image gets the text vector of ANOTHER image
SRC = 'captions/msrs_clip_vitb32.pt'
OUT = 'captions/msrs_clip_vitb32_shuffled.pt'

torch.manual_seed(0)
emb = torch.load(SRC, map_location='cpu')

for split in ['train', 'test']:
    part = emb[split]
    n = len(part['names'])
    order = torch.randperm(n)              
    source = torch.empty(n, dtype=torch.long)
    source[order] = order.roll(1)          # each image takes the vector of its neighbour in this order
    assert (source != torch.arange(n)).all()   # nobody keeps its own vector
    part['vi'] = part['vi'][source]
    part['ir'] = part['ir'][source]
    print(split, n, 'vectors shuffled')

torch.save(emb, OUT)
print('saved', OUT)