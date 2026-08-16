import os
import torch

from src.data import CharDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = CharDataset(
            path = "input.txt",
            block_size = 256,
            batch_size = 64,
            device = device
        )

torch.manual_seed(1234)

xs = []
ys = []

for i in range(32):
    x, y = dataset.get_batch("val")
    xs.append(x)
    ys.append(y)

x_probe = torch.stack(xs)
y_probe = torch.stack(ys)

probe = {
    "x": x_probe,
    "y": y_probe
    }



os.makedirs("probes", exist_ok = True)
torch.save(probe, "probes/fixed_val_probe.pt")

