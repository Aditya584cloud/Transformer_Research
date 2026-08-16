import torch


from src.model import GPT
from src.data import CharDataset

device = 'cuda' if torch.cuda.is_available() else "cpu"
checkpoint = torch.load("checkpoints/final.pt", map_location = device)

config = checkpoint["config"]

dataset = CharDataset(path = "input.txt", block_size = config["block_size"], batch_size = 64, device = device)
model = GPT(
            vocab_size = config["vocab_size"],
            n_embd = config["n_embd"],
            n_head = config["n_head"],
            n_block = config["n_block"],
            block_size = config["block_size"],
            dropout = config["dropout"]
        ).to(device)
saved = checkpoint["model_state_dict"]

current = model.state_dict()

model.load_state_dict(saved)

model.eval()

with torch.no_grad():
    losses = 0
    for i in range(100):
        x, y = dataset.get_batch("val")
        logits, loss = model(x, y)
        losses += loss.item()
    mean = losses/100
    

print(mean)




