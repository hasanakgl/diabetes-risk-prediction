from pathlib import Path
import joblib
import pandas as pd
import gradio as gr

# 1. Eğitilmiş modeli yükle (Windows ve macOS uyumlu dosya yolu)
MODEL_YOLU = Path(__file__).resolve().parent / "diyabet_model.joblib"
model = joblib.load(MODEL_YOLU)

YAS_SECENEKLERI = {
    "18 - 24": 1.0, "25 - 29": 2.0, "30 - 34": 3.0, "35 - 39": 4.0,
    "40 - 44": 5.0, "45 - 49": 6.0, "50 - 54": 7.0, "55 - 59": 8.0,
    "60 - 64": 9.0, "65 - 69": 10.0, "70 - 74": 11.0, "75 - 79": 12.0,
    "80 ve üzeri": 13.0,
}

SAGLIK_SECENEKLERI = {
    "1 - Mükemmel": 1.0,
    "2 - Çok İyi": 2.0,
    "3 - İyi": 3.0,
    "4 - Orta": 4.0,
    "5 - Kötü": 5.0,
}


def risk_ve_oneri_hesapla(
    yas, cinsiyet, boy, kilo, genel_saglik,
    high_bp, high_chol, chol_check, heart_disease, stroke, diff_walk,
    phys_activity, smoker, fruits, veggies, hvy_alcohol,
    phys_hlth, ment_hlth
):
    # Boy ve kilodan otomatik BMI hesapla
    boy_m = max(boy, 50) / 100.0
    bmi = round(kilo / (boy_m ** 2), 1)

    # Kullanıcı girdilerini modelin beklediği sayısal tabloya çevir
    veriler = {
        "Age": YAS_SECENEKLERI[yas],
        "Sex": 1.0 if cinsiyet == "Erkek" else 0.0,
        "HighChol": 1.0 if high_chol else 0.0,
        "CholCheck": 1.0 if chol_check else 0.0,
        "BMI": float(bmi),
        "Smoker": 1.0 if smoker else 0.0,
        "HeartDiseaseorAttack": 1.0 if heart_disease else 0.0,
        "PhysActivity": 1.0 if phys_activity else 0.0,
        "Fruits": 1.0 if fruits else 0.0,
        "Veggies": 1.0 if veggies else 0.0,
        "HvyAlcoholConsump": 1.0 if hvy_alcohol else 0.0,
        "GenHlth": SAGLIK_SECENEKLERI[genel_saglik],
        "MentHlth": float(ment_hlth),
        "PhysHlth": float(phys_hlth),
        "DiffWalk": 1.0 if diff_walk else 0.0,
        "Stroke": 1.0 if stroke else 0.0,
        "HighBP": 1.0 if high_bp else 0.0,
    }

    # Sütun sırasını modelin eğitildiği sırayla birebir eşleştir
    sutun_sirasi = list(getattr(model, "feature_names_in_", veriler.keys()))
    hasta_df = pd.DataFrame([veriler])[sutun_sirasi]

    # Model tahmini (Diyabet=1 olasılığı)
    risk = float(model.predict_proba(hasta_df)[0, 1])
    risk_yuzde = risk * 100

    if risk_yuzde >= 65:
        seviye = "🔴 Yüksek Risk — Hekim kontrolü ve kan tahlili önerilir."
    elif risk_yuzde >= 45:
        seviye = "🟠 Orta Risk — Ön tarama ve yaşam tarzı düzenlemesi önerilir."
    else:
        seviye = "🟢 Düşük Risk — Mevcut sağlıklı alışkanlıklarınızı koruyabilirsiniz."

    # Kişiselleştirilmiş önleme simülasyonu (yalnızca değiştirilebilir faktörler)
    # Not: Yaş, cinsiyet, inme gibi sabit faktörler ile ters nedensellik içeren
    # ağır alkol ve kolesterol ölçümü değişkenleri öneri motorunda değiştirilmez.
    senaryolar = []
    if bmi > 25.0:
        hedef_bmi = round(max(24.5, bmi - 3.5), 1)
        senaryolar.append((f"BMI değerini **{bmi} → {hedef_bmi}** seviyesine düşürmek", {"BMI": hedef_bmi}))
    if high_bp:
        senaryolar.append(("Yüksek tansiyonu hekim kontrolünde dengelemek", {"HighBP": 0.0}))
    if high_chol:
        senaryolar.append(("Yüksek kolesterolü hekim kontrolünde dengelemek", {"HighChol": 0.0}))
    if SAGLIK_SECENEKLERI[genel_saglik] >= 3.0:
        yeni_saglik = SAGLIK_SECENEKLERI[genel_saglik] - 1.0
        senaryolar.append(("Genel sağlık durumunu 1 kademe iyileştirmek", {"GenHlth": yeni_saglik}))
    if not phys_activity:
        senaryolar.append(("Haftalık düzenli fiziksel aktiviteye başlamak", {"PhysActivity": 1.0}))
    if smoker:
        senaryolar.append(("Sigarayı bırakmak", {"Smoker": 0.0}))
    if not fruits or not veggies:
        senaryolar.append(("Günlük sebze ve meyve tüketimini düzenli hale getirmek", {"Fruits": 1.0, "Veggies": 1.0}))

    oneriler = []
    for metin, degisiklik in senaryolar:
        deneme_df = hasta_df.copy()
        for k, v in degisiklik.items():
            deneme_df[k] = v
        yeni_risk = float(model.predict_proba(deneme_df)[0, 1]) * 100
        dusus = risk_yuzde - yeni_risk
        if dusus > 0.3:
            oneriler.append((dusus, metin, yeni_risk))

    oneriler.sort(reverse=True, key=lambda x: x[0])

    # Çıktı raporunu oluştur
    rapor = f"""## Tahmini Diyabet Risk Skoru: **%{risk_yuzde:.1f}**

**Değerlendirme:** {seviye}  
**Hesaplanan BMI:** `{bmi}`

---
### Profilinize Özel En Etkili Önleme Adımları
"""
    if oneriler:
        for idx, (dusus, metin, yeni_risk) in enumerate(oneriler[:3], start=1):
            rapor += f"{idx}. {metin} → Tahmini risk **%{yeni_risk:.1f}** (**-{dusus:.1f} puan**)\n"
    else:
        rapor += "Değiştirilebilir yaşam tarzı risk faktörleriniz mevcut profilde dengeli görünüyor.\n"

    rapor += (
        "\n---\n"
        "> **Bilimsel Uyarı:** Bu panel gözlemsel anket verisiyle eğitilmiş bir *ön tarama* "
        "aracıdır; tıbbi tanı koymaz. Kesin değerlendirme için hekime danışınız."
    )
    return rapor


# 2. Gradio Arayüz Tasarımı
with gr.Blocks(title="Diyabet Risk Tahmini ve Önleme Paneli") as demo:
    gr.Markdown(
        "# 🩺 Diyabet Risk Tahmini ve Kişisel Önleme Paneli\n"
        "Bilgilerinizi girip **Riski Hesapla** butonuna tıklayarak tahmini risk skorunuzu "
        "ve profilinize özel önleme adımlarını görebilirsiniz."
    )

    with gr.Row():
        # Sol Sütun: Kullanıcı Girdileri
        with gr.Column(scale=1):
            gr.Markdown("### 1. Temel Bilgiler")
            with gr.Row():
                yas = gr.Dropdown(list(YAS_SECENEKLERI.keys()), value="50 - 54", label="Yaş Aralığı")
                cinsiyet = gr.Radio(["Kadın", "Erkek"], value="Erkek", label="Cinsiyet")
            with gr.Row():
                boy = gr.Number(value=172, minimum=120, maximum=230, label="Boy (cm)")
                kilo = gr.Number(value=88, minimum=35, maximum=220, label="Kilo (kg)")
            genel_saglik = gr.Dropdown(
                list(SAGLIK_SECENEKLERI.keys()), value="3 - İyi", label="Genel Sağlık Algısı"
            )

            gr.Markdown("### 2. Klinik Geçmiş")
            with gr.Row():
                high_bp = gr.Checkbox(label="Yüksek Tansiyon", value=True)
                high_chol = gr.Checkbox(label="Yüksek Kolesterol", value=False)
                chol_check = gr.Checkbox(label="Son 5 Yılda Kolesterol Ölçümü", value=True)
            with gr.Row():
                heart_disease = gr.Checkbox(label="Kalp Hastalığı / Krizi", value=False)
                stroke = gr.Checkbox(label="İnme (Felç) Öyküsü", value=False)
                diff_walk = gr.Checkbox(label="Yürüme Güçlüğü", value=False)

            with gr.Accordion("3. Yaşam Tarzı ve Son 30 Gün", open=False):
                with gr.Row():
                    phys_activity = gr.Checkbox(label="Düzenli Fiziksel Aktivite", value=False)
                    smoker = gr.Checkbox(label="Sigara (Yaşam Boyu 100+)", value=False)
                with gr.Row():
                    fruits = gr.Checkbox(label="Günlük Meyve", value=True)
                    veggies = gr.Checkbox(label="Günlük Sebze", value=True)
                    hvy_alcohol = gr.Checkbox(label="Ağır Alkol Tüketimi", value=False)
                phys_hlth = gr.Slider(0, 30, value=3, step=1, label="Fiziksel Kötü Gün (Son 30 Gün)")
                ment_hlth = gr.Slider(0, 30, value=2, step=1, label="Zihinsel Kötü Gün (Son 30 Gün)")

            hesapla_btn = gr.Button("Riski Hesapla", variant="primary")

        # Sağ Sütun: Tahmin ve Öneriler
        with gr.Column(scale=1):
            sonuc_alani = gr.Markdown(
                "### Sonuç Paneli\nSoldaki bilgileri doldurup **Riski Hesapla** butonuna basın."
            )

    hesapla_btn.click(
        fn=risk_ve_oneri_hesapla,
        inputs=[
            yas, cinsiyet, boy, kilo, genel_saglik,
            high_bp, high_chol, chol_check, heart_disease, stroke, diff_walk,
            phys_activity, smoker, fruits, veggies, hvy_alcohol,
            phys_hlth, ment_hlth,
        ],
        outputs=sonuc_alani,
    )

if __name__ == "__main__":
    # Sunumda 72 saatlik canlı herkese açık link almak için share=True yapabilirsin
    demo.launch(share=False)