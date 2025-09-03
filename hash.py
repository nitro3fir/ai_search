from sentence_transformers import SentenceTransformer
import pandas as pd

"""
В процессе анализа поисковой выдачи после записи видео
стало понятно, что модель далеко не всегда хорошо работает с русским языком,
однако с английским языком она работает отлично
"""

with open('Преступление и наказание.txt', 'r', encoding="cp1251") as file:
    content1 = file.read()

with open('Alice in wonderland.txt', 'r', encoding="utf8") as file:
    content2 = file.read()

content = content1 + content2
content = content.split()

#"Здесь живет Раскольников" -> ["Здесь", "живет", "Раскольников"]

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda:0")
embs = []
step = 350

for i in range(0, len(content), step): # 0, 350, 700, 1050...
    embedding = model.encode(" ".join(content[i: i+step]))
    embs.append(embedding)
    print(f"Обработано {i} из {len(content)}")

your_df = pd.DataFrame(embs) 
your_df.to_csv('hash.csv', index=False, header=False)