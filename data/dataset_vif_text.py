import os.path
import random
import torch
import torch.utils.data as data
import utils.utils_image as util

class DatasetVIFText(data.Dataset):

    def __init__(self, opt):
        super(DatasetVIFText, self).__init__()
        self.opt = opt
        self.n_channels = opt['n_channels'] if opt['n_channels'] else 3
        self.patch_size = opt['H_size'] if opt['H_size'] else 64

        # ---- image paths ----
        paths_A = util.get_image_paths(opt['dataroot_A'])   # IR
        paths_B = util.get_image_paths(opt['dataroot_B'])   # VI

        # VI path by file name: '00001D.png' -> '.../VI_Y/00001D.png'
        b_by_name = {}
        for p in paths_B:
            b_by_name[os.path.basename(p)] = p

        # every IR image must have a VI image with the same name
        missing_B = []
        for p in paths_A:
            name = os.path.basename(p)
            if name not in b_by_name:
                missing_B.append(name)
        if missing_B:
            raise ValueError('{} IR images have no VI pair, e.g. {}'
                             .format(len(missing_B), missing_B[:5]))

        # text embeddings 
        # file: {'train': {'names', 'vi', 'ir'}, 'test': {...}}
        emb = torch.load(opt['text_emb'] or 'captions/msrs_clip_vitb32.pt', map_location='cpu')
        part = emb[opt['phase']]          # 'train' or 'test'

        # VI first, then IR: [N, 512] + [N, 512] -> [N, 1024]
        self.T = torch.cat([part['vi'], part['ir']], dim=1).float()

        # row in self.T by file name
        row_by_name = {}
        for i, name in enumerate(part['names']):
            row_by_name[name] = i

        # every IR image must have a text vector
        missing_T = []
        for p in paths_A:
            name = os.path.basename(p)
            if name not in row_by_name:
                missing_T.append(name)
        if missing_T:
            raise ValueError('{} images have no text embedding, e.g. {}'
                             .format(len(missing_T), missing_T[:5]))

        # final list of samples: (IR path, VI path, row in self.T) 
        self.samples = []
        for p in paths_A:
            name = os.path.basename(p)
            self.samples.append((p, b_by_name[name], row_by_name[name]))

    def __getitem__(self, index):
        # one pair: IR path, VI path, row of its text vector in self.T
        A_path, B_path, row = self.samples[index]

        img_A = util.imread_uint(A_path, self.n_channels)   # IR, HWC uint8
        img_B = util.imread_uint(B_path, self.n_channels)   # VI, HWC uint8
        T = self.T[row].clone()                              # text vector [1024]

        if self.opt['phase'] == 'train':
            # random crop: same position for IR and VI
            H, W, _ = img_A.shape
            rnd_h = random.randint(0, max(0, H - self.patch_size))
            rnd_w = random.randint(0, max(0, W - self.patch_size))
            patch_A = img_A[rnd_h:rnd_h + self.patch_size, rnd_w:rnd_w + self.patch_size, :]
            patch_B = img_B[rnd_h:rnd_h + self.patch_size, rnd_w:rnd_w + self.patch_size, :]

            # augmentation: same flip/rotation (8 modes) for IR and VI;
            # T stays the same: the caption describes the whole scene
            mode = random.randint(0, 7)
            patch_A = util.augment_img(patch_A, mode=mode)
            patch_B = util.augment_img(patch_B, mode=mode)

            # HWC uint8 -> CHW float tensor in [0, 1]
            img_A = util.uint2tensor3(patch_A)
            img_B = util.uint2tensor3(patch_B)

        else:
            # test: whole image, no crop, no augmentation
            img_A = util.single2tensor3(util.uint2single(img_A))
            img_B = util.single2tensor3(util.uint2single(img_B))

        return {'A': img_A, 'B': img_B, 'T': T, 'A_path': A_path, 'B_path': B_path}

    def __len__(self):
        return len(self.samples)
