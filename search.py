import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

step = 350
device = "cuda:0"

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=device)
df = pd.read_csv('hash.csv', dtype="float32") # 1024 * 4 байта = 4КБ
all_vectors = torch.tensor(np.stack(df.values), device=device)

with open('Преступление и наказание.txt', 'r', encoding="cp1251") as file:
    content1 = file.read()
with open('Alice in wonderland.txt', 'r', encoding="utf8") as file:
    content2 = file.read()
content = content1 + content2

req = " "
while req != "q":
    req = input("Что хотите найти?: ")
    req_vec = model.encode(req)
    # Переносим запросный вектор на GPU
    req_tensor = torch.tensor(req_vec, device=device).unsqueeze(1)
    cosine_similarities = torch.mm(all_vectors, req_tensor).squeeze()
    max_sim, max_idx = torch.max(cosine_similarities, dim=0)
    # Ложим в оперативную память
    maximum = max_sim.item()
    max_ind = max_idx.item()
    print(maximum, max_ind*step)
    print(" ".join(content.split()[max_ind*step:(max_ind+1)*step]))