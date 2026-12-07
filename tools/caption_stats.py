import json, collections, torch

caps = json.load(open("captions/msrs_blip2.json"))
for s in ["train", "test"]:
    for m in ["vi", "ir"]:
        c = collections.Counter(caps[s][n][m] for n in caps[s])
        print(f"{s} {m}: uniqe captions {len(c)} from {len(caps[s])}; TOP-3: {c.most_common(3)}")

e = torch.load("captions/msrs_clip_vitb32.pt")
v, r = e["test"]["vi"], e["test"]["ir"]
cos = torch.nn.functional.cosine_similarity
vc, rc = v - v.mean(0), r - r.mean(0)          # remove the part common to everyone
print("after centr  — own pair :", cos(vc, rc).mean().item(),
      " foreign :", cos(vc, rc.roll(1, dims=0)).mean().item())