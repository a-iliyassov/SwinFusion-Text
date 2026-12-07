import os, torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration

ROOT = "Dataset/testsets/MSRS"
MODEL = "Salesforce/blip2-opt-2.7b"
device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16                       

processor = Blip2Processor.from_pretrained(MODEL)       # fisrt download  15 gb avg 
model = Blip2ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=dtype).to(device)
model.eval()

names = sorted(n for n in os.listdir(os.path.join(ROOT, "IR")) if n.lower().endswith(".png"))
day   = [n for n in names if os.path.splitext(n)[0].endswith("D")][:5]
night = [n for n in names if os.path.splitext(n)[0].endswith("N")][:5]

def caption(path):
    img = Image.open(path).convert("RGB")              # IR gray → 3 channels, BLIP-2 waiting for  RGB
    inputs = processor(images=img, return_tensors="pt").to(device, dtype)
    with torch.no_grad():                               # inference: only forward
        out = model.generate(**inputs, max_new_tokens=30)
    return processor.decode(out[0], skip_special_tokens=True).strip()

for name in day + night:
    vi = caption(os.path.join(ROOT, "VI_Y", name))
    ir = caption(os.path.join(ROOT, "IR", name))
    print(f"{name}\n  VI: {vi}\n  IR: {ir}")