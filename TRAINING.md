# SwinFusion with text conditioning: how to train

This branch (`text-film`) adds an image description as an extra input to SwinFusion for
infrared-visible fusion. BLIP-2 captions of both images are encoded with CLIP and injected
through one FiLM layer after the fusion stage. The loss is the original SwinFusion loss.

BLIP-2 and CLIP are **not** needed for training: the text embeddings are already in `captions/`.

## 1. Code and environment

Branch: `text-film`. Tested with Python 3.11 and the versions in `requirements.txt`.

## 2. Dataset (MSRS)

Run from the `SwinFusion-Text` folder:

```bash
git clone https://github.com/Linfeng-Tang/MSRS.git ../MSRS
mkdir -p Dataset/trainsets/MSRS Dataset/testsets/MSRS
ln -s "$(realpath ../MSRS/train/ir)" Dataset/trainsets/MSRS/IR
ln -s "$(realpath ../MSRS/train/vi)" Dataset/trainsets/MSRS/VI_Y
ln -s "$(realpath ../MSRS/test/ir)"  Dataset/testsets/MSRS/IR
ln -s "$(realpath ../MSRS/test/vi)"  Dataset/testsets/MSRS/VI_Y
```

Expected: 1083 training pairs and 361 test pairs. Visible images are read as grayscale by the code.

## 3. Quick check (10 steps, nothing is written to `Model/`)

```bash
python tools/smoke_train.py
```

The loss should go down and the line `device:` should say `cuda`.

## 4. Training

Three runs with the same data pipeline, seed and number of steps:

| Run | Config | Purpose |
|---|---|---|
| Baseline | `train_swinfusion_vif_baseline.json` | SwinFusion without text |
| Text | `train_swinfusion_vif_text.json` | SwinFusion + matching text |
| Shuffled text | `train_swinfusion_vif_text_shuffled.json` | same network, but each image gets the text of another image |

```bash
python main_train_swinfusion.py --opt options/swinir/train_swinfusion_vif_baseline.json
python main_train_swinfusion.py --opt options/swinir/train_swinfusion_vif_text.json
python main_train_swinfusion.py --opt options/swinir/train_swinfusion_vif_text_shuffled.json
```

Training stops by itself at 10,000 steps. If GPU time is limited, please start with the first two runs.

- Set `gpu_ids` to match your machine. If you change the batch size, please change it in all three configs.
- This code has not been run on a GPU yet, so please check that the first run passes step 1,000 (first checkpoint and test).

## 5. What to send back

For each run, from `Model/<run>/Infrared_Visible_Fusion/`:

- `models/10000_G.pth` and `models/10000_E.pth`
- `train.log`
- the `options/` folder

where `<run>` is `Infrared_Visible_Fusion_Baseline`, `Infrared_Visible_Fusion_Text` or
`Infrared_Visible_Fusion_Text_Shuffled`.
