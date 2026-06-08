import pandas as pd
from sklearn.metrics import classification_report
from transformers import pipeline

# 1. Eğitilmiş Modeli Yükleme
model_path = "my_absa_model"  # Kendi klasör adını yaz
nlp_pipeline = pipeline("ner", model=model_path, tokenizer=model_path, aggregation_strategy="simple")

# 2. Dosyayı Yükleme (Tam Yol)
dosya_adi = "/Users/aleynatat/anaconda_projects/Bitirme Projesi/project_nlp/data/ready_data.jsonl"  # Gerekirse buraya tam yolu yaz
print(f" '{dosya_adi}' okunuyor ve JSON formatı çözümleniyor...")

# JSONL dosyasını okuma (Kelimeler ve BIO etiketleri)
df = pd.read_json(dosya_adi, lines=True)

y_true = []
y_pred = []

print(f" Toplam {len(df)} adet yorum işleniyor. Lütfen bekleyin...")

# 3. Model Tahminlerini ve Gerçek Etiketleri Toplama
for index, row in df.iterrows():
    tokens = row['tokens']
    ner_tags = row['ner_tags']

    # Modele verebilmek için kelime listesini tek bir cümleye dönüştürüyoruz
    sentence = " ".join(tokens)

    # Dosyadaki gerçek hedefleri (B-POS, I-POS vb.) toplayıp kelime haline getiriyoruz
    true_entities = {}
    current_word = []
    current_label = None

    for token, tag in zip(tokens, ner_tags):
        if tag.startswith("B-"):
            if current_word:
                true_entities[" ".join(current_word).lower()] = current_label
            current_word = [token]
            current_label = tag.split("-")[1]  # POS, NEG veya NEU'yu alır
        elif tag.startswith("I-") and current_label == tag.split("-")[1]:
            current_word.append(token)
        else:
            if current_word:
                true_entities[" ".join(current_word).lower()] = current_label
                current_word = []
                current_label = None
    if current_word:
        true_entities[" ".join(current_word).lower()] = current_label

    # Modeli bu cümle üzerinde çalıştırıyoruz
    results = nlp_pipeline(sentence)

    # Modelin bulduğu hedefler ile JSON'daki gerçek hedefleri karşılaştırıyoruz
    for res in results:
        pred_tag = res['entity_group']
        word = res['word'].lower().replace("##", "").strip()

        for true_word, true_tag in true_entities.items():
            if true_word in word or word in true_word:
                y_true.append(true_tag)
                y_pred.append(pred_tag)
                break

# 4. Akademik Başarı Tablosunu Bastırma
print("\n" + "=" * 60)
print("     MODELİN GENEL (GLOBAL) PERFORMANS METRİKLERİ")
print("=" * 60)

if y_true and y_pred:
    labels = ["POS", "NEU", "NEG"]
    target_names = ["OLUMLU (POS)", "NÖTR (NEU)", "OLUMSUZ (NEG)"]

    global_report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        digits=3  # Virgülden sonra 3 basamak
    )
    print(global_report)
    print("=" * 60)
else:
    print("Hata: Eşleşme bulunamadı. Lütfen dosya formatını kontrol edin.")