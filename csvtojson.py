import pandas as pd
import ast

print("CSV dosyası okunuyor...")
# CSV dosyanı okuyoruz
df = pd.read_csv("data/hazir_veri.csv")

# CSV'nin düz yazıya (string) çevirdiği listeleri, gerçek Python listelerine dönüştürüyoruz
df['tokens'] = df['tokens'].apply(ast.literal_eval)
df['ner_tags'] = df['ner_tags'].apply(ast.literal_eval)

# Modeli eğiteceğimiz JSONL formatında kaydediyoruz
cikis_yolu = "data/hazir_veri.jsonl"
df.to_json(cikis_yolu, orient="records", lines=True, force_ascii=False)

print(f"Dosya başarıyla {cikis_yolu} olarak kaydedildi.")