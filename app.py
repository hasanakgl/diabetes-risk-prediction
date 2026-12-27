from pathlib import Path
import joblib
import pandas as pd
import gradio as gr

# 1. Eğitilmiş modeli yükle (Windows ve macOS uyumlu)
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

BASLANGIC_KARTI = """
<div style="border: 1px dashed rgba(148,163,184,0.35); border-radius: 16px;
            padding: 40px 24px; text-align: center; background: rgba(148,163,184,0.05);">
    <div style="font-size: 36px; margin-bottom: 10px;">📊</div>
    <h3 style="margin: 0 0 8px 0; font-size: 18px;">Sonuç Paneli Hazır</h3>
    <p style="margin: 0; opacity: 0.75; font-size: 14px; line-height: 1.5;">
        Soldaki bilgileri doldurup <b>Riski Hesapla</b> butonuna bastığınızda<br>
        tahmini diyabet risk skorunuz ve kişisel önleme adımlarınız burada görünecektir.
    </p>
</div>
"""


def bmi_durumu(bmi: float) -> str:
    if bmi < 18.5:
        return "Zayıf"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Fazla Kilolu"
    return "Obezite Sınırı Üstü"


def risk_ve_oneri_hesapla(
    yas, cinsiyet, boy, kilo, genel_saglik,
    high_bp, high_chol, chol_check, heart_disease, stroke, diff_walk,
    phys_activity, smoker, fruits, veggies, hvy_alcohol,
    phys_hlth, ment_hlth
):
    # Boy ve kilodan otomatik BMI hesapla
    boy_m = max(boy, 50) / 100.0
    bmi = round(kilo / (boy_m ** 2), 1)
    bmi_etiket = bmi_durumu(bmi)

    # Kullanıcı girdilerini modelin beklediği tabloya çevir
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

    sutun_sirasi = list(getattr(model, "feature_names_in_", veriler.keys()))
    hasta_df = pd.DataFrame([veriler])[sutun_sirasi]

    # Model tahmini
    risk_yuzde = float(model.predict_proba(hasta_df)[0, 1]) * 100

    # Risk seviyesine göre renk ve mesaj seç
    if risk_yuzde >= 65:
        renk, rozet_bg, seviye = "#ef4444", "rgba(239,68,68,0.16)", "Yüksek Risk"
        aciklama = "Hekim kontrolü ve açlık kan şekeri / HbA1c tahlili önerilir."
    elif risk_yuzde >= 45:
        renk, rozet_bg, seviye = "#f59e0b", "rgba(245,158,11,0.16)", "Orta Risk"
        aciklama = "Ön tarama ve yaşam tarzı düzenlemesi ile risk belirgin biçimde azaltılabilir."
    else:
        renk, rozet_bg, seviye = "#10b981", "rgba(16,185,129,0.16)", "Düşük Risk"
        aciklama = "Mevcut sağlıklı alışkanlıklarınızı korumanız önerilir."

    # Kişiselleştirilmiş önleme simülasyonu (yalnızca değiştirilebilir faktörler)
    senaryolar = []
    if bmi > 25.0:
        hedef_bmi = round(max(24.5, bmi - 3.5), 1)
        senaryolar.append((f"BMI değerini <b>{bmi} → {hedef_bmi}</b> seviyesine düşürmek", {"BMI": hedef_bmi}))
    if high_bp:
        senaryolar.append(("Yüksek tansiyonu hekim kontrolünde dengelemek", {"HighBP": 0.0}))
    if high_chol:
        senaryolar.append(("Yüksek kolesterolü hekim kontrolünde dengelemek", {"HighChol": 0.0}))
    if SAGLIK_SECENEKLERI[genel_saglik] >= 3.0:
        senaryolar.append(("Genel sağlık durumunu 1 kademe iyileştirmek", {"GenHlth": SAGLIK_SECENEKLERI[genel_saglik] - 1.0}))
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

    # Öneri kartlarını HTML olarak oluştur
    if oneriler:
        oneri_html = ""
        for dusus, metin, yeni_risk in oneriler[:3]:
            oneri_html += f"""
            <div style="display:flex; justify-content:space-between; align-items:center; gap:12px;
                        padding:12px 14px; border-radius:10px; margin-bottom:8px;
                        background:rgba(148,163,184,0.08); border:1px solid rgba(148,163,184,0.18);">
                <div style="font-size:13.5px; line-height:1.4;">{metin}</div>
                <div style="white-space:nowrap; text-align:right;">
                    <span style="background:rgba(16,185,129,0.16); color:#10b981; font-weight:700;
                                 font-size:12.5px; padding:4px 9px; border-radius:999px;">
                        ▼ -{dusus:.1f} puan
                    </span>
                    <div style="font-size:11px; opacity:0.65; margin-top:4px;">Yeni risk: %{yeni_risk:.1f}</div>
                </div>
            </div>
            """
    else:
        oneri_html = """
        <div style="padding:14px; border-radius:10px; background:rgba(16,185,129,0.10);
                    border:1px solid rgba(16,185,129,0.25); font-size:13.5px; line-height:1.5;">
            Bu profilde tahmini risk zaten düşük seviyede. Mevcut beslenme ve hareket
            düzeninizi korumanız yeterlidir.
        </div>
        """

    bar_genislik = min(max(risk_yuzde, 2.0), 100.0)
    saglik_kisa = genel_saglik.split(" - ")[-1]

    # Sağ panelin tam görsel HTML çıktısı
    return f"""
    <div style="display:flex; flex-direction:column; gap:14px;">

        <!-- Ana Risk Kartı -->
        <div style="border-radius:16px; padding:22px; background:rgba(148,163,184,0.07);
                    border:1px solid rgba(148,163,184,0.22);">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:12px; font-weight:600; letter-spacing:0.06em; opacity:0.7;">
                    TAHMİNİ DİYABET RİSK SKORU
                </span>
                <span style="background:{rozet_bg}; color:{renk}; font-weight:700; font-size:12.5px;
                             padding:4px 12px; border-radius:999px;">
                    {seviye}
                </span>
            </div>

            <div style="font-size:44px; font-weight:800; color:{renk}; margin:8px 0 12px 0; line-height:1;">
                %{risk_yuzde:.1f}
            </div>

            <!-- Risk İlerleme Çubuğu -->
            <div style="width:100%; height:10px; border-radius:999px;
                        background:rgba(148,163,184,0.20); overflow:hidden;">
                <div style="width:{bar_genislik:.1f}%; height:100%; background:{renk};
                            border-radius:999px; transition:width 0.4s ease;"></div>
            </div>

            <p style="margin:12px 0 0 0; font-size:13.5px; opacity:0.85; line-height:1.45;">
                {aciklama}
            </p>
        </div>

        <!-- Özet Bilgi Kutucukları -->
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px;">
            <div style="border-radius:12px; padding:14px 16px; background:rgba(148,163,184,0.07);
                        border:1px solid rgba(148,163,184,0.20);">
                <div style="font-size:11.5px; opacity:0.65; margin-bottom:4px;">Hesaplanan BMI</div>
                <div style="font-size:22px; font-weight:700;">{bmi}</div>
                <div style="font-size:12px; color:#14b8a6; font-weight:600; margin-top:2px;">{bmi_etiket}</div>
            </div>
            <div style="border-radius:12px; padding:14px 16px; background:rgba(148,163,184,0.07);
                        border:1px solid rgba(148,163,184,0.20);">
                <div style="font-size:11.5px; opacity:0.65; margin-bottom:4px;">Seçilen Profil</div>
                <div style="font-size:17px; font-weight:700; margin-top:2px;">{yas} yaş · {cinsiyet}</div>
                <div style="font-size:12px; opacity:0.75; margin-top:4px;">Genel Sağlık: {saglik_kisa}</div>
            </div>
        </div>

        <!-- Kişisel Önleme Adımları -->
        <div style="border-radius:16px; padding:18px 20px; background:rgba(148,163,184,0.07);
                    border:1px solid rgba(148,163,184,0.22);">
            <div style="font-size:14.5px; font-weight:700; margin-bottom:12px;">
                Profilinize Özel En Etkili Önleme Adımları
            </div>
            {oneri_html}
        </div>

        <!-- Bilimsel Uyarı -->
        <div style="border-left:3px solid #14b8a6; padding:10px 14px; border-radius:6px;
                    background:rgba(20,184,166,0.07); font-size:12.5px; opacity:0.85; line-height:1.45;">
            <b>Bilimsel Uyarı:</b> Bu panel gözlemsel anket verisiyle eğitilmiş bir <i>ön tarama</i>
            aracıdır; tıbbi tanı koymaz. Kesin değerlendirme için hekime danışınız.
        </div>

    </div>
    """


# 2. Modern Sağlık Teması
TEMA = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="emerald",
    neutral_hue="slate",
    radius_size="lg",
)

UST_BASLIK = """
<div style="border-radius:16px; padding:22px 26px; margin-bottom:6px;
            background:linear-gradient(135deg, rgba(13,148,136,0.18), rgba(16,185,129,0.08));
            border:1px solid rgba(20,184,166,0.30);">
    <div style="display:flex; align-items:center; gap:12px;">
        <div style="width:42px; height:42px; border-radius:12px; display:flex; align-items:center;
                    justify-content:center; background:rgba(20,184,166,0.22); font-size:22px;">
            🩺
        </div>
        <div>
            <h1 style="margin:0; font-size:23px; font-weight:800;">
                Diyabet Risk Tahmini ve Kişisel Önleme Paneli
            </h1>
            <p style="margin:4px 0 0 0; font-size:13.5px; opacity:0.82;">
                BRFSS veri seti ve HistGradientBoosting modeliyle etkileşimli ön tarama simülasyonu
            </p>
        </div>
    </div>
</div>
"""

# 3. Gradio Arayüz Düzeni
with gr.Blocks(title="Diyabet Risk Tahmini ve Önleme Paneli", theme=TEMA) as demo:
    gr.HTML(UST_BASLIK)

    with gr.Row(equal_height=False):
        # Sol Sütun: Düzenli Girdi Kartları
        with gr.Column(scale=11):
            with gr.Group():
                gr.Markdown("#### 1. Temel Bilgiler")
                with gr.Row():
                    yas = gr.Dropdown(list(YAS_SECENEKLERI.keys()), value="50 - 54", label="Yaş Aralığı")
                    cinsiyet = gr.Radio(["Kadın", "Erkek"], value="Erkek", label="Cinsiyet")
                with gr.Row():
                    boy = gr.Number(value=172, minimum=120, maximum=230, label="Boy (cm)")
                    kilo = gr.Number(value=88, minimum=35, maximum=220, label="Kilo (kg)")
                genel_saglik = gr.Dropdown(
                    list(SAGLIK_SECENEKLERI.keys()), value="3 - İyi", label="Genel Sağlık Algısı"
                )

            with gr.Group():
                gr.Markdown("#### 2. Klinik Geçmiş")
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

            hesapla_btn = gr.Button("Riski Hesapla", variant="primary", size="lg")

        # Sağ Sütun: Görsel Sonuç Paneli
        with gr.Column(scale=9):
            sonuc_alani = gr.HTML(BASLANGIC_KARTI)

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
    # Sunumda dışarıdan erişim linki (gradio.live) için share=True bırakabilirsin
    demo.launch(share=True)