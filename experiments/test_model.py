import torch

from src.model import GPT


device = "cuda" if torch.cuda.is_available() else "cpu"

vocab_size = 65
n_embd = 384
n_head = 6
n_block = 6
block_size = 256
dropout = 0.2


model = GPT(
    vocab_size=vocab_size,
    n_embd=n_embd,
    n_head=n_head,
    n_block=n_block,
    block_size=block_size,
    dropout=dropout
).to(device)


num_params = sum(
    p.numel()
    for p in model.parameters()
)


print(f"Parameters: {num_params:,}")
print(f"Parameters: {num_params / 1e6:.3f}M")


x = torch.randint(
    0,
    vocab_size,
    (2, block_size),
    device=device
)

y = torch.randint(
    0,
    vocab_size,
    (2, block_size),
    device=device
)


logits, loss = model(x, y)

print("Input shape:", x.shape)
print("Logits shape:", logits.shape)
print("Loss:", loss.item())
print("Device:", device)
