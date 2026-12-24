import os, sys, tempfile
sys.path.insert(0, os.getcwd())

import torch
from torch.utils.data import DataLoader
from utils import utils_option as option
from data.select_dataset import define_Dataset
from models.select_model import define_Model

STEPS = 10

# same config as the real training, only small changes for a laptop
config = sys.argv[1] if len(sys.argv) > 1 else 'options/swinir/train_swinfusion_vif_text.json'
opt = option.parse(config)
opt['dist'] = False                                  # one process
opt['path']['root'] = tempfile.mkdtemp()             # do not write into Model/
opt = option.dict_to_nonedict(opt)
torch.manual_seed(opt['train']['manual_seed'])

# one real batch: 2 IR/VI pairs + text
train_set = define_Dataset(opt['datasets']['train'])
batch = next(iter(DataLoader(train_set, batch_size=2, shuffle=True)))
print('A', tuple(batch['A'].shape), 'B', tuple(batch['B'].shape), 'T', tuple(batch['T'].shape))

model = define_Model(opt)
model.init_train()
film = model.get_bare_model(model.netG).film
print('device:', model.device)

# real training steps on the same batch
for step in range(1, STEPS + 1):
    model.update_learning_rate(step)
    model.feed_data(batch)
    model.optimize_parameters(step)
    film_sum = film.mlp[2].weight.abs().sum().item() if film is not None else 0.0
    print('step {:2d} | loss {:.4f} | FiLM last layer {:.6f}'.format(
        step, model.current_log()['G_loss'], film_sum))

# does the text change the output? same images, swapped captions
model.netG.eval()
with torch.no_grad():
    out = model.netG(model.A, model.B, model.T)
    out_swapped = model.netG(model.A, model.B, model.T.flip(0))
print('output', tuple(out.shape), '| max diff with swapped text:', (out - out_swapped).abs().max().item())