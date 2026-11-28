# tests generating a puzzle with the downloaded hugging face model
import torch
from diffusers import DiffusionPipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
pipeline = DiffusionPipeline.from_pretrained(
    "./models/rl_v2",
    dtype=torch.float32, device_map=device,
    trust_remote_code=True
)

# above is equivalent to doing the following:
# pipeline = DiffusionPipeline.from_pretrained(
#     "naapeli/chess-puzzle-generator", 
#     trust_remote_code=True, dtype=torch.float32, device_map=device)

pipeline.to(device)

print("RL v2 loaded successfully!")
print("Device:", device)

themes = pipeline.Theme

results = pipeline(
    themes=[themes.mateIn2, themes.middlegame],
    rating=1800,
    batch_size=1,
    steps=64,
)

for position in results:
    print("FEN:", position.fen)
    print("Best move:", position.move)