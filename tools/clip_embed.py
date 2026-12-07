import json, torch, transformers
from transformers import CLIPModel, CLIPTokenizer

MODEL = "openai/clip-vit-base-patch32"       
CAPS = "captions/msrs_blip2.json"
OUT = "captions/msrs_clip_vitb32.pt"
BATCH = 64

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CLIPTokenizer.from_pretrained(MODEL)
model = CLIPModel.from_pretrained(MODEL).to(device).eval()    # ~600 МБ

@torch.no_grad()                             
def encode(texts):
    feats = []
    for i in range(0, len(texts), BATCH):
        t = tok(texts[i:i + BATCH], padding=True, truncation=True, return_tensors="pt").to(device)
        pooled = model.text_model(**t).pooler_output          
        feats.append(model.text_projection(pooled).cpu())    
    return torch.cat(feats)

caps = json.load(open(CAPS))
out = {"meta": {"clip": MODEL, "transformers": transformers.__version__,
                "source": CAPS, "normalized": False}}
for split in ["test", "train"]:
    names = sorted(caps[split])
    out[split] = {"names": names,
                  "vi": encode([caps[split][n]["vi"] for n in names]),
                  "ir": encode([caps[split][n]["ir"] for n in names])}
    print(split, out[split]["vi"].shape, out[split]["ir"].shape)

torch.save(out, OUT)

# sanity check: the signatures of a single pair should be closer together than the signatures of random pairs
v, r = out["test"]["vi"], out["test"]["ir"]
cos = torch.nn.functional.cosine_similarity
print("VI vs IR of one pair:", cos(v, r).mean().item())
print("VI vs IR foreign pair :", cos(v, r.roll(1, dims=0)).mean().item())