import pandas as pd


# 1. FUNCTION TO READ TXT FILES (For E-Commerce and Movies)
def read_txt_to_df(file_path, domain, polarity, aspect_keywords):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [line.strip() for line in f.readlines() if len(line.strip()) > 10]

    data = []
    for text in lines:
        tokens = text.split()
        labels = []
        for token in tokens:
            clean_token = token.lower().strip(".,!?();:'\"")

            # CRITICAL FIX: To catch suffixes (e.g. kargosu -> kargo)
            if any(clean_token.startswith(kw) for kw in aspect_keywords):
                labels.append(f"B-{polarity}")
            else:
                labels.append("O")

        data.append({"tokens": tokens, "ner_tags": labels, "domain": domain})

    return pd.DataFrame(data)


# 2. DEFINE ASPECT KEYWORDS (Must be Turkish since the text files contain Turkish reviews)
ecommerce_aspects = ["kargo", "şarj", "batarya", "ekran", "kamera", "servis", "fiyat", "malzeme", "ses", "ısınma",
                     "kasa", "tuş", "kurulum", "hız", "kalite"]
movie_aspects = ["senaryo", "oyunculuk", "yönetmen", "kurgu", "efekt", "müzik"]

# 3. EXTRACT TXT DATA
df_ecom_pos = read_txt_to_df('data/Positive_eticaret.txt', 'E-Commerce', 'POS', ecommerce_aspects)
df_ecom_neg = read_txt_to_df('data/Negative_eticaret.txt', 'E-Commerce', 'NEG', ecommerce_aspects)
df_movie_pos = read_txt_to_df('data/Positive_film.txt', 'Movie', 'POS', movie_aspects)
df_movie_neg = read_txt_to_df('data/Negative_film.txt', 'Movie', 'NEG', movie_aspects)


# 4. FUNCTION TO READ CSV FILE (For Restaurants)
def process_restaurant_csv(file_path):
    df = pd.read_csv(file_path)
    polarity_map = {0: "NEG", 1: "NEU", 2: "POS"}

    data = []
    for _, row in df.iterrows():
        tokens = str(row['Sentence']).split()
        aspect_tokens = str(row['Aspect']).split()
        sentiment = polarity_map.get(row['Polarity'], "NEU")
        labels = ["O"] * len(tokens)

        # Find the Aspect in the sentence and tag it
        for i in range(len(tokens) - len(aspect_tokens) + 1):
            match = True
            for j in range(len(aspect_tokens)):
                if tokens[i + j].lower().strip(".,!?();:'\"") != aspect_tokens[j].lower().strip(".,!?();:'\""):
                    match = False
                    break
            if match:
                labels[i] = f"B-{sentiment}"
                for j in range(1, len(aspect_tokens)):
                    labels[i + j] = f"I-{sentiment}"
                break
        data.append({"tokens": tokens, "ner_tags": labels, "domain": "Restaurant"})

    # Increased to 800 to balance with other domains
    return pd.DataFrame(data).sample(n=800, random_state=42).reset_index(drop=True)


df_rest = process_restaurant_csv('data/restoran.csv')

# 5. MERGE AND SAVE ALL DATA
df_all = pd.concat([df_ecom_pos, df_ecom_neg, df_movie_pos, df_movie_neg, df_rest], ignore_index=True)

# Filter out sentences that don't have any aspect tags (keep only meaningful sentences)
df_all = df_all[df_all['ner_tags'].apply(lambda tags: any(t != 'O' for t in tags))].reset_index(drop=True)

# Shuffle data
df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)

# Save as JSONL (BERT prefers JSONL over CSV to keep lists intact)
output_path = "data/ready_data.jsonl"
df_all.to_json(output_path, orient="records", lines=True, force_ascii=False)

print(f"Process completed! Total training data: {len(df_all)}")