import sys, json, dataclasses, torch
from pathlib import Path
sys.path.insert(0, "src")

from Config import Config                      # check the class name in src/Config.py
from MaskedDiffusion.model import MaskedDiffusion
from safetensors.torch import load_file

hf_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "models/rl_v2") / "model"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "src/runs/rl/hf/rl_v2.pt")

# Config: copy every matching field from the HF config.json
cfg_json = json.loads((hf_dir / "config.json").read_text())
config = Config()
names = {f.name for f in dataclasses.fields(Config)}
for k, v in cfg_json.items():
    if k in names:
        setattr(config, k, tuple(v) if isinstance(v, list) else v)
#config.__post_init__() added later
print("ignored HF config keys:", [k for k in cfg_json if k not in names and not k.startswith("_")])
print("use_context =", config.use_context, "| predict_moves =", config.predict_moves)

# Weights
sd = {}
for f in sorted(hf_dir.glob("*.safetensors")):
    sd.update(load_file(str(f)))

model = MaskedDiffusion(config)
own = set(model.state_dict())
for p in ("model.", "module.", "_orig_mod."):          # strip wrapper prefixes if needed
    if not (set(sd) & own) and all(k.startswith(p) for k in sd):
        sd = {k[len(p):]: v for k, v in sd.items()}

missing, unexpected = model.load_state_dict(sd, strict=False)
print("missing:", missing)
print("unexpected:", unexpected)
if missing or unexpected:
    sys.exit("Key mismatch - paste model/config.json and these lists")

out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"config": config, "model": model.state_dict()}, out)
print("saved", out)