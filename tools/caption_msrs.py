import os, json, time, torch, transformers
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration

MODEL = "Salesforce/blip2-opt-2.7b"
SPLITS = {"test": "Dataset/testsets/MSRS", "train": "Dataset/trainsets/MSRS"}   # test первым: он меньше
OUT = "captions/msrs_blip2.json"
MAX_NEW_TOKENS = 30
SAVE_EVERY = 20                     # save file every 20 pairs

device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16

def load_results():
    if os.path.exists(OUT):         # there is an part of result - continue 
        with open(OUT) as f:
            return json.load(f)
    return {"meta": {"model": MODEL, "transformers": transformers.__version__,
                     "torch": torch.__version__, "dtype": str(dtype),
                     "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy"},
            "test": {}, "train": {}}

def save_results(res):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    os.replace(tmp, OUT)            

processor = Blip2Processor.from_pretrained(MODEL)
model = Blip2ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=dtype).to(device)
model.eval()

def caption(path):
    img = Image.open(path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(device, dtype)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
    return processor.decode(out[0], skip_special_tokens=True).strip()

res = load_results()
for split, root in SPLITS.items():
    ir_dir, vi_dir = os.path.join(root, "IR"), os.path.join(root, "VI_Y")
    names = sorted(n for n in os.listdir(ir_dir) if n.lower().endswith(".png"))   # without .DS_Store and other trash
    todo = [n for n in names if n not in res[split]]
    print(f"{split}: total {len(names)}, ready {len(names) - len(todo)}, left {len(todo)}")

    t0 = time.time()
    for k, name in enumerate(todo, 1):
        vi_path = os.path.join(vi_dir, name)
        assert os.path.exists(vi_path), f"no pair for {name}"
        res[split][name] = {"vi": caption(vi_path), "ir": caption(os.path.join(ir_dir, name))}

        if k % SAVE_EVERY == 0 or k == len(todo):
            save_results(res)
            per = (time.time() - t0) / k
            print(f"  {split} {k}/{len(todo)}  {per:.1f} w/pair  ~{per * (len(todo) - k) / 60:.0f} minutes left")

print("Finished:", OUT)