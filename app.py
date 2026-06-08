import streamlit as st
from transformers import pipeline

# 1. Modeli Yükleme
model_path = "my_absa_model"


@st.cache_resource
def load_pipeline():
    return pipeline(
        "ner",
        model=model_path,
        tokenizer=model_path,
        aggregation_strategy="simple"
    )


nlp_pipeline = load_pipeline()


# 2. Analiz Fonksiyonu
def analyze_review(text):
    if not text.strip():
        st.warning("Lütfen analiz için bir cümle girin.")
        return

    results = nlp_pipeline(text)

    if not results:
        st.info("Bu cümlede herhangi bir özellik veya duygu tespit edilemedi.")
        return

    # Kelime parçalarını (##) birleştirme mantığı
    merged_results = []
    for res in results:
        # BERT'in parçaladığı kelimeyi temizle
        current_word = res['word'].replace("##", "")

        # Eğer bu parça, bir önceki kelimenin hemen devamıysa (indeks kontrolü)
        if merged_results and res['start'] == merged_results[-1]['end']:
            merged_results[-1]['word'] += current_word
            merged_results[-1]['end'] = res['end']
            merged_results[-1]['score'] = max(merged_results[-1]['score'], res['score'])
        else:
            # Yeni bir özellik olarak listeye ekle
            merged_results.append({
                "word": current_word,
                "label": res['entity_group'],
                "score": res['score'],
                "end": res['end']
            })

    # 3. Sonuçları Ekranda Göster
    st.subheader("Analiz Sonuçları:")
    for res in merged_results:
        tag = res['label']
        # Duygu etiketlerini eşleştirme ve renk ayarlama
        if tag == "POS":
            sentiment = "🟢 OLUMLU"
            color = "rgba(0, 255, 0, 0.1)"
        elif tag == "NEG":
            sentiment = "🔴 OLUMSUZ"
            color = "rgba(255, 0, 0, 0.1)"
        else:
            sentiment = "⚪ NÖTR"
            color = "rgba(255, 255, 255, 0.1)"

            # Hatalı parametre silindi, şık kutucuk tasarımı
        st.markdown(
            f"""
            <div style="background-color:{color}; padding:15px; border-radius:10px; border-left: 5px solid {('green' if tag == 'POS' else 'red' if tag == 'NEG' else 'gray')}; margin-bottom:10px;">
                <span style="font-size:18px;"><b>Özellik:</b> {res['word'].upper()}</span><br>
                <span style="font-size:16px;"><b>Duygu:</b> {sentiment}</span><br>
                <span style="font-size:14px; color:gray;"><b>Güven Oranı:</b> %{res['score'] * 100:.1f}</span>
            </div>
            """,
            unsafe_allow_html=True
        )


# 4. Streamlit Arayüz Tasarımı
st.set_page_config(page_title="ABSA Analiz Paneli", page_icon="🚀")

st.title("🤖 Özellik Tabanlı Duygu Analizi")
st.markdown("Cümledeki ürün özelliklerini ve onlara karşı beslenen duyguları tespit eder.")

user_input = st.text_area("Analiz edilecek yorumu buraya yazın:",
                          placeholder="Örn: Beklentimi hiç karşılamadı o meşhur iskender...")

if st.button("Analiz Et"):
    with st.spinner('Analiz ediliyor...'):
        analyze_review(user_input)



#"/Users/aleynatat/anaconda_projects/Bitirme Projesi/project_nlp/.venv/bin/python" -m streamlit run app.py