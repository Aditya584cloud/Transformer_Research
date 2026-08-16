import os
import torch
from src.data import CharDataset
from src.model import GPT

torch.manual_seed(1337)

device = 'cuda' if torch.cuda.is_available() else "cpu"

batch_size =64
block_size = 256
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
eval_interval = 500
max_iters = 2000
learning_rate = 1e-36
n_block = 6

dataset = CharDataset(path = "input.txt", block_size = block_size, batch_size = batch_size, device = device)

vocab_size = dataset.vocab_size

print(f"Vocabulary size: {vocab_size}")
print(f"Device: {device}")

model = GPT(vocab_size = vocab_size,
            n_embd = n_embd,
            n_head = n_head,
            n_block = n_block,
            block_size = block_size,
            dropout = dropout).to(device)

num_params = sum(p.numel() for p in model.parameters())

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = dataset.get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(max_iters):
    if step % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {step:4d} | "
            f"train {losses['train']:.4f} | "
            f"val {losses['val']:.4f}"
        )
        checkpoint = {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": {
                "vocab_size": vocab_size,
                "n_embd": n_embd,
                "n_head": n_head,
                "n_block": n_block,
                "block_size": block_size,
                "dropout": dropout,
            },
            "train_loss": losses["train"],
            "val_loss": losses["val"],
        }
        torch.save(
            checkpoint,
            f"{checkpoint_dir}/step_{step:04d}.pt"
        )
    
    x, y = dataset.get_batch('train')
    logits, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

losses = estimate_loss()

torch.save(
    {
        "step": max_iters,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        "config": {
            "vocab_size": vocab_size,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_block": n_block,
            "block_size": block_size,
            "dropout": dropout,
        },

        "train_loss": losses["train"],
        "val_loss": losses["val"],
    },
    f"{checkpoint_dir}/final.pt"
)

print(
    f"final | "
    f"train {losses['train']:.4f} | "
    f"val {losses['val']:.4f}"
)

