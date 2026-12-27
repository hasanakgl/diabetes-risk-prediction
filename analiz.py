# %% [BÖLÜM 1] KURULUM VE VERİ YÜKLEME (VS CODE + GOOGLE COLAB UYUMLU)
from pathlib import Path
import json
import sqlite3
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, classification_report,
    ConfusionMatrixDisplay, RocCurveDisplay,
)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
HEDEF = "Diabetes"

# Çalışma klasörünü ve veri dosyasını otomatik bul (Colab, Windows ve Mac uyumlu)
CALISMA_DIZINI = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
aday_yollar = [
    Path("/content/diabetes_data.csv"),
    CALISMA_DIZINI / "diabetes_data.csv",
    Path.cwd() / "diabetes_data.csv",
]
DOSYA_YOLU = next((yol for yol in aday_yollar if yol.exists()), None)

if DOSYA_YOLU is None:
    raise FileNotFoundError(
        "diabetes_data.csv bulunamadı! Dosyayı Colab'da /content içine veya "
        f"VS Code'da bu kodun yanına ({CALISMA_DIZINI}) koyun."
    )

df = pd.read_csv(DOSYA_YOLU)
print(f"Veri yüklendi: {DOSYA_YOLU}")
print(f"Boyut: {df.shape[0]:,} satır, {df.shape[1]} sütun")
print(f"Eksik değer sayısı : {df.isna().sum().sum()}")
print(f"Tekrarlanan satır  : {df.duplicated().sum():,} (%{df.duplicated().mean() * 100:.2f})")

print("\nİlk 5 satır:")
print(df.head())

print("\nÖzet istatistikler:")
print(df.describe().T[["mean", "std", "min", "50%", "max"]].round(2))

print("\nHedef değişken (Diabetes) dağılımı:")
print(pd.DataFrame({
    "Adet": df[HEDEF].value_counts(),
    "Yüzde (%)": (df[HEDEF].value_counts(normalize=True) * 100).round(2),
}))


# %% [BÖLÜM 2] SQL (SQLite) İLE KOD ÇÖZME (0/1 -> KADIN/ERKEK) VE ÖZET SORGULAR
conn = sqlite3.connect(":memory:")
df.to_sql("diyabet", conn, index=False, if_exists="replace")

# 1. Sayısal kodları SQL CASE WHEN ile okunabilir metin etiketlere çevirme
etiket_sorgusu = """
SELECT
    CASE WHEN Sex = 1 THEN 'Erkek' ELSE 'Kadın' END AS Cinsiyet,
    CASE WHEN HighBP = 1 THEN 'Var' ELSE 'Yok' END AS Tansiyon,
    CASE WHEN HighChol = 1 THEN 'Var' ELSE 'Yok' END AS Kolesterol,
    CASE WHEN PhysActivity = 1 THEN 'Var' ELSE 'Yok' END AS Fiziksel_Aktivite,
    CASE GenHlth
        WHEN 1 THEN 'Mükemmel'
        WHEN 2 THEN 'Çok İyi'
        WHEN 3 THEN 'İyi'
        WHEN 4 THEN 'Orta'
        ELSE 'Kötü'
    END AS Genel_Saglik,
    CASE CAST(Age AS INT)
        WHEN 1  THEN '18-24'
        WHEN 2  THEN '25-29'
        WHEN 3  THEN '30-34'
        WHEN 4  THEN '35-39'
        WHEN 5  THEN '40-44'
        WHEN 6  THEN '45-49'
        WHEN 7  THEN '50-54'
        WHEN 8  THEN '55-59'
        WHEN 9  THEN '60-64'
        WHEN 10 THEN '65-69'
        WHEN 11 THEN '70-74'
        WHEN 12 THEN '75-79'
        ELSE '80+'
    END AS Yas_Araligi,
    BMI,
    Diabetes
FROM diyabet
"""
df_etiketli = pd.read_sql_query(etiket_sorgusu, conn)

print("=" * 70)
print("SQL İLE ETİKETLENMİŞ ÖRNEK SATIRLAR")
print("=" * 70)
print(df_etiketli.head())

# 2. Cinsiyete göre özet SQL sorgusu (GROUP BY)
cinsiyet_ozet = pd.read_sql_query("""
SELECT
    CASE WHEN Sex = 1 THEN 'Erkek' ELSE 'Kadın' END AS Cinsiyet,
    COUNT(*) AS Kisi_Sayisi,
    ROUND(AVG(BMI), 2) AS Ort_BMI,
    ROUND(AVG(Diabetes) * 100, 2) AS Diyabet_Orani_Yuzde
FROM diyabet
GROUP BY Sex
""", conn)

print("\n" + "=" * 70)
print("SQL ÖZET 1: CİNSİYETE GÖRE DİYABET VE BMI DAĞILIMI")
print("=" * 70)
print(cinsiyet_ozet.to_string(index=False))

# 3. Genel sağlık algısına göre özet SQL sorgusu (GROUP BY)
saglik_ozet = pd.read_sql_query("""
SELECT
    CASE GenHlth
        WHEN 1 THEN '1 - Mükemmel'
        WHEN 2 THEN '2 - Çok İyi'
        WHEN 3 THEN '3 - İyi'
        WHEN 4 THEN '4 - Orta'
        ELSE '5 - Kötü'
    END AS Genel_Saglik,
    COUNT(*) AS Kisi_Sayisi,
    ROUND(AVG(BMI), 2) AS Ort_BMI,
    ROUND(AVG(Diabetes) * 100, 2) AS Diyabet_Orani_Yuzde
FROM diyabet
GROUP BY GenHlth
ORDER BY GenHlth
""", conn)

print("\n" + "=" * 70)
print("SQL ÖZET 2: GENEL SAĞLIK DURUMUNA GÖRE DİYABET ORANI")
print("=" * 70)
print(saglik_ozet.to_string(index=False))

conn.close()


# %% [BÖLÜM 3] KEŞİFSEL VERİ ANALİZİ (EDA) VE GÖRSELLEŞTİRME
sayisal_cols = ["BMI", "MentHlth", "PhysHlth"]

print("=" * 70)
print("SAYISAL DEĞİŞKENLERİN DAĞILIM ÖZETİ")
print("=" * 70)
for col in sayisal_cols:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    print(
        f"{col:10s} | Ort: {df[col].mean():5.2f} | Medyan: {df[col].median():5.2f} | "
        f"IQR: {q3 - q1:5.2f} | Çarpıklık: {df[col].skew():5.2f}"
    )

print("\nDiyabet durumuna göre sayısal ortalamalar:")
print(df.groupby(HEDEF)[sayisal_cols].agg(["mean", "median", "std"]).round(2))

# Grafik 1: Sayısal Değişkenlerin Dağılımı (Histogram + Kutu Grafiği)
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
for idx, col in enumerate(sayisal_cols):
    sns.histplot(df[col], bins=30, kde=True, ax=axes[0, idx], color="steelblue")
    axes[0, idx].axvline(df[col].mean(), color="red", ls="--", label="Ortalama")
    axes[0, idx].axvline(df[col].median(), color="green", ls="-", label="Medyan")
    axes[0, idx].set_title(f"{col} — Histogram & KDE")
    axes[0, idx].legend()

    sns.boxplot(x=df[col], ax=axes[1, idx], color="lightcoral")
    axes[1, idx].set_title(f"{col} — Kutu Grafiği")

plt.suptitle("1. Sayısal Değişkenlerin Dağılımı", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# Grafik 2: SQL Etiketleriyle Kategorik Gruplara Göre Diyabet Oranları (2x3 Düzen)
kategorik_ayarlar = [
    ("Cinsiyet", ["Kadın", "Erkek"], 0),
    ("Tansiyon", ["Yok", "Var"], 0),
    ("Kolesterol", ["Yok", "Var"], 0),
    ("Fiziksel_Aktivite", ["Yok", "Var"], 0),
    ("Genel_Saglik", ["Mükemmel", "Çok İyi", "İyi", "Orta", "Kötü"], 20),
    ("Yas_Araligi", [
        "18-24", "25-29", "30-34", "35-39", "40-44", "45-49",
        "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80+"
    ], 45),
]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, (sutun, sira, aci) in zip(axes.ravel(), kategorik_ayarlar):
    oran = pd.crosstab(df_etiketli[sutun], df_etiketli[HEDEF], normalize="index") * 100
    oran = oran.reindex(sira)
    oran.plot(kind="bar", stacked=True, ax=ax, color=["#4c72b0", "#dd8452"])
    ax.set_title(f"{sutun.replace('_', ' ')} — Diyabet Oranı (%)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Yüzde (%)")
    ax.legend(["Yok (0)", "Var (1)"], title="Diabetes", loc="upper right", fontsize=8)
    ax.tick_params(axis="x", rotation=aci)
    if aci > 0:
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")

plt.suptitle("2. Kategorik Gruplara Göre Diyabet Dağılımı (SQL Etiketli)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# Grafik 3: Pearson Korelasyon Isı Haritası
plt.figure(figsize=(13, 10))
sns.heatmap(
    df.corr(method="pearson"), cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    annot=True, fmt=".2f", annot_kws={"size": 7.5}
)
plt.title("3. Pearson Korelasyon Matrisi", fontsize=13, fontweight="bold", pad=12)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.show()

# Grafik 4: Spearman Korelasyon Isı Haritası (Sıralı ve çarpık değişkenler için)
plt.figure(figsize=(13, 10))
sns.heatmap(
    df.corr(method="spearman"), cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    annot=True, fmt=".2f", annot_kws={"size": 7.5}
)
plt.title("4. Spearman Korelasyon Matrisi", fontsize=13, fontweight="bold", pad=12)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.show()

# Pearson vs Spearman Karşılaştırması (Hedef değişken Diabetes ile ilişki)
korelasyon_kiyas = pd.DataFrame({
    "Pearson": df.corr(method="pearson")[HEDEF],
    "Spearman": df.corr(method="spearman")[HEDEF],
}).drop(index=HEDEF)
korelasyon_kiyas["Fark (|S - P|)"] = (korelasyon_kiyas["Spearman"] - korelasyon_kiyas["Pearson"]).abs()

print("=" * 65)
print("DİYABET İLE KORELASYON KIYASLAMASI: PEARSON vs SPEARMAN")
print("=" * 65)
print(korelasyon_kiyas.sort_values("Spearman", ascending=False).round(3))


# %% [BÖLÜM 4] SIZINTISIZ VERİ BÖLME (60/20/20), AYKIRI DEĞER VE ÖN İŞLEME KONTROLLERİ
X = df.drop(columns=[HEDEF])
y = df[HEDEF]

# Önce %20 kilitli Test setini ayır, kalan %80 (X_temp) eğitim ve doğrulama için
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

# Kalan %80'in %25'i Validation (%20), %75'i Train (%60)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp
)

bolme_ozeti = pd.DataFrame({
    "Satır Sayısı": [len(X_train), len(X_val), len(X_test)],
    "Oran (%)": [len(X_train)/len(df)*100, len(X_val)/len(df)*100, len(X_test)/len(df)*100],
    "Diyabet=1 (%)": [y_train.mean()*100, y_val.mean()*100, y_test.mean()*100],
}, index=["Train (Eğitim)", "Validation (Doğrulama)", "Test (Kilitli Nihai)"])

print("=" * 70)
print("1. VERİ BÖLME ÖZETİ")
print("=" * 70)
print(bolme_ozeti.round(2))

# Aykırı değer kontrolü (IQR yöntemi — sadece X_train üzerinde!)
print("\n2. Aykırı değer tespiti (IQR çitleri — sadece X_train):")
for col in sayisal_cols:
    q1, q3 = X_train[col].quantile(0.25), X_train[col].quantile(0.75)
    iqr = q3 - q1
    alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    aykiri = ((X_train[col] < alt) | (X_train[col] > ust)).sum()
    print(f"{col:10s} | Çitler: [{alt:5.1f}, {ust:5.1f}] | Aykırı: {aykiri:,} (%{aykiri/len(X_train)*100:.2f})")

# Veri Sızıntısızlığı Kanıtı (Scaler sadece X_train üzerinde fit edilir!)
kontrol_cols = ["BMI", "MentHlth", "PhysHlth", "Age", "GenHlth"]
scaler_kanit = StandardScaler()
X_tr_olcekli = scaler_kanit.fit_transform(X_train[kontrol_cols])
X_va_olcekli = scaler_kanit.transform(X_val[kontrol_cols])

kanit_df = pd.DataFrame({
    "Train_Ort": X_tr_olcekli.mean(axis=0),
    "Train_Std": X_tr_olcekli.std(axis=0),
    "Val_Ort": X_va_olcekli.mean(axis=0),
    "Val_Std": X_va_olcekli.std(axis=0),
}, index=kontrol_cols)

print("\n" + "=" * 70)
print("3. VERİ SIZINTISIZLIĞI KANIT TABLOSU (Train: 0 / 1 | Val: ~0 / ~1)")
print("=" * 70)
print(kanit_df.round(4))

# StandardScaler vs RobustScaler ve log1p Dönüşümü Kıyası (Lojistik Regresyon — VAL)
carpik_cols = ["BMI", "MentHlth", "PhysHlth"]
diger_cols = [c for c in X_train.columns if c not in carpik_cols]

on_isleme_sonuclari = []
for olcek_ad, olcek_sinif in [("StandardScaler", StandardScaler), ("RobustScaler", RobustScaler)]:
    for log_uygula in [False, True]:
        carpik_adimlar = [("imputer", SimpleImputer(strategy="median"))]
        if log_uygula:
            carpik_adimlar.append(("log1p", FunctionTransformer(np.log1p)))
        carpik_adimlar.append(("scaler", olcek_sinif()))

        on_islemci = ColumnTransformer([
            ("carpik", Pipeline(carpik_adimlar), carpik_cols),
            ("diger", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", olcek_sinif())]), diger_cols),
        ])

        pipe_test = Pipeline([
            ("on_isleme", on_islemci),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ])
        pipe_test.fit(X_train, y_train)
        val_prob = pipe_test.predict_proba(X_val)[:, 1]
        val_pred = pipe_test.predict(X_val)

        on_isleme_sonuclari.append({
            "Ölçekleyici": olcek_ad,
            "log1p_Uygulandı": log_uygula,
            "Val_Acc": accuracy_score(y_val, val_pred),
            "Val_LogLoss": log_loss(y_val, val_prob),
            "Val_ROC_AUC": roc_auc_score(y_val, val_prob),
        })

print("\n" + "=" * 70)
print("4. ÖLÇEKLEYİCİ (Standard vs Robust) VE log1p KIYASLAMASI (VAL)")
print("=" * 70)
print(pd.DataFrame(on_isleme_sonuclari).round(4).to_string(index=False))


# %% [BÖLÜM 5] İSTATİSTİKSEL ÇIKARIM: GÜVEN ARALIKLARI VE HİPOTEZ TESTLERİ (SADECE X_train)
train_df = pd.concat([X_train, y_train], axis=1)
ALPHA = 0.05

bmi_diyabet = train_df[train_df[HEDEF] == 1]["BMI"]
bmi_saglikli = train_df[train_df[HEDEF] == 0]["BMI"]

print("=" * 70)
print("1. %95 GÜVEN ARALIĞI (NÜFUS ORTALAMASI — BMI)")
print("=" * 70)
for ad, seri in [("Diyabet Var (1)", bmi_diyabet), ("Diyabet Yok (0)", bmi_saglikli)]:
    ort = seri.mean()
    se = seri.std(ddof=1) / np.sqrt(len(seri))
    hata_payi = 1.96 * se
    print(f"{ad:16s} | Ort: {ort:.2f} | %95 GA: [{ort - hata_payi:.2f}, {ort + hata_payi:.2f}]")

print("\n" + "=" * 70)
print("2. TEK ÖRNEKLEM Z-TESTİ (BÜYÜK ÖRNEKLEM) VE t-TESTİ (n=25)")
print("=" * 70)
# A) Tek Örneklem Z-Testi (Sağ Kuyruk, alpha=0.01) -> H0: mu <= 30.0 vs H1: mu > 30.0
mu_0 = 30.0
n_z = len(bmi_diyabet)
ort_z = bmi_diyabet.mean()
se_z = bmi_diyabet.std(ddof=1) / np.sqrt(n_z)
z_hesap = (ort_z - mu_0) / se_z
z_kritik = stats.norm.ppf(1 - 0.01)
p_z = 1 - stats.norm.cdf(z_hesap)

print(f"[A. Z-Testi | n={n_z:,} | alpha=0.01 | Sağ Kuyruk]")
print(f"    Ort={ort_z:.2f} | SE={se_z:.4f} | Z_hesap={z_hesap:.2f} | Z_kritik={z_kritik:.3f} | p={p_z:.2e}")
print(f"    Karar: {'H0 RED -> Diyabetlilerin BMI ortalaması 30 üstündedir.' if p_z < 0.01 else 'H0 RED EDİLEMEZ'}")

# B) Tek Örneklem t-Testi (Küçük Örneklem n=25, Çift Kuyruk, alpha=0.05) -> H0: mu = 30.0
kucuk_orneklem = bmi_diyabet.sample(n=25, random_state=RANDOM_STATE)
t_kucuk, p_kucuk = stats.ttest_1samp(kucuk_orneklem, popmean=mu_0)
t_kritik = stats.t.ppf(1 - 0.05 / 2, df=24)

print(f"\n[B. t-Testi | n=25, df=24 | alpha=0.05 | Çift Kuyruk]")
print(f"    Ort={kucuk_orneklem.mean():.2f} | s={kucuk_orneklem.std(ddof=1):.2f} | t_hesap={t_kucuk:.3f} | t_kritik=±{t_kritik:.3f} | p={p_kucuk:.4f}")
print(f"    Karar: {'H0 RED' if p_kucuk < 0.05 else 'H0 RED EDİLEMEZ -> 25 kişilik küçük örneklemde yeterli kanıt yok.'}")

# Kritik Değer ve Red Bölgesi Grafiği
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
xz = np.linspace(-4, 4, 400)
axes[0].plot(xz, stats.norm.pdf(xz), color="#2c5aa0", lw=2)
axes[0].fill_between(xz, stats.norm.pdf(xz), where=(xz >= z_kritik), color="#e74c3c", alpha=0.35, label=f"Red Bölgesi (Z > {z_kritik:.2f})")
axes[0].axvline(z_kritik, color="#c0392b", ls="--")
axes[0].set_title(f"Sağ Kuyruk Z-Testi (Hesaplanan Z = {z_hesap:.2f} -> H0 Red)")
axes[0].set_xlabel("Z")
axes[0].set_ylabel("Yoğunluk")
axes[0].legend()

xt = np.linspace(-4.5, 4.5, 400)
axes[1].plot(xt, stats.t.pdf(xt, df=24), color="#2c5aa0", lw=2)
axes[1].fill_between(xt, stats.t.pdf(xt, df=24), where=(np.abs(xt) >= t_kritik), color="#e74c3c", alpha=0.35, label=f"Red Bölgesi (|t| > {t_kritik:.2f})")
axes[1].axvline(t_kritik, color="#c0392b", ls="--")
axes[1].axvline(-t_kritik, color="#c0392b", ls="--")
axes[1].axvline(t_kucuk, color="#27ae60", ls=":", lw=2.5, label=f"Hesaplanan t = {t_kucuk:.2f}")
axes[1].set_title("Çift Kuyruk t-Testi (n=25, df=24)")
axes[1].set_xlabel("t")
axes[1].legend()

plt.suptitle("Örneklem Büyüklüğünün Hipotez Testine Etkisi", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()

print("\n" + "=" * 70)
print("3. F-TESTİ (VARYANS EŞİTLİĞİ) VE İKİ ÖRNEKLEM t-TESTİ (BMI ORTALAMA FARKI)")
print("=" * 70)
var1, var0 = bmi_diyabet.var(ddof=1), bmi_saglikli.var(ddof=1)
df1, df0 = len(bmi_diyabet) - 1, len(bmi_saglikli) - 1
f_stat = var1 / var0
p_f = 2 * min(stats.f.cdf(f_stat, df1, df0), 1 - stats.f.cdf(f_stat, df1, df0))
varyans_esit = p_f >= ALPHA
print(f"F-Testi -> F = {f_stat:.4f} | p = {p_f:.2e} | Varyanslar eşit mi? {varyans_esit}")

t_stat, p_t = stats.ttest_ind(bmi_diyabet, bmi_saglikli, equal_var=varyans_esit)
print(
    f"t-Testi -> Fark = {bmi_diyabet.mean() - bmi_saglikli.mean():.2f} | "
    f"t = {t_stat:.2f} | p = {p_t:.2e} | Karar: {'H0 RED' if p_t < ALPHA else 'H0 RED EDİLEMEZ'}"
)

print("\n" + "=" * 70)
print("4. İKİ ÖRNEKLEM ORAN Z-TESTİ (YÜKSEK TANSİYON vs DİYABET ORANI)")
print("=" * 70)
g1 = train_df[train_df["HighBP"] == 1][HEDEF]
g0 = train_df[train_df["HighBP"] == 0][HEDEF]
p1, p0 = g1.mean(), g0.mean()
p_ortak = (g1.sum() + g0.sum()) / (len(g1) + len(g0))
se_oran = np.sqrt(p_ortak * (1 - p_ortak) * (1 / len(g1) + 1 / len(g0)))
z_oran = (p1 - p0) / se_oran
p_oran = 1 - stats.norm.cdf(z_oran)

print(f"HighBP=1 diyabet oranı: %{p1*100:.2f} | HighBP=0 diyabet oranı: %{p0*100:.2f}")
print(f"Z = {z_oran:.2f} | p = {p_oran:.2e} | Karar: {'H0 RED' if p_oran < ALPHA else 'H0 RED EDİLEMEZ'}")

print("\n" + "=" * 70)
print("5. Kİ-KARE BAĞIMSIZLIK TESTİ VE CRAMER'S V (KATEGORİK ÖZELLİKLER vs DİYABET)")
print("=" * 70)
kategorikler = [
    "GenHlth", "HighBP", "Age", "HighChol", "DiffWalk", "HeartDiseaseorAttack",
    "PhysActivity", "Stroke", "CholCheck", "HvyAlcoholConsump", "Smoker", "Veggies", "Fruits", "Sex"
]
chi2_liste = []
for col in kategorikler:
    tablo = pd.crosstab(train_df[col], train_df[HEDEF])
    chi2_val, p_val, dof, _ = stats.chi2_contingency(tablo)
    cramers_v = np.sqrt(chi2_val / (len(train_df) * (min(tablo.shape) - 1)))
    chi2_liste.append({"Özellik": col, "Chi2": chi2_val, "df": dof, "p_değeri": p_val, "Cramers_V": cramers_v})

chi2_df = pd.DataFrame(chi2_liste).sort_values("Cramers_V", ascending=False)
print(chi2_df.round({"Chi2": 2, "Cramers_V": 4}).to_string(index=False))


# %% [BÖLÜM 6] MODELLEME, RIDGE vs LASSO, 5-KATLI CV VE ÖĞRENME EĞRİLERİ
def pipeline_olustur(model):
    """Eksik doldurma ve ölçeklemeyi modelle birleştirir (veri sızıntısını engeller)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])

# 1. Farklı Model Ailelerini Eğitim ve Doğrulama Setinde Karşılaştırma
modeller = {
    "Lojistik Regresyon (L2 - Ridge)": LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=RANDOM_STATE),
    "Lojistik Regresyon (L1 - Lasso)": LogisticRegression(penalty="l1", C=0.05, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE),
    "Karar Ağacı (Sınırsız - Overfitting)": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Karar Ağacı (Budanmış, depth=6)": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RANDOM_STATE),
    "Rastgele Orman (Random Forest)": RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, max_depth=4, min_samples_leaf=100, learning_rate=0.1, l2_regularization=1.0, random_state=RANDOM_STATE),
}

val_sonuclari = []
for ad, model in modeller.items():
    pipe = pipeline_olustur(model)
    pipe.fit(X_train, y_train)

    tr_pred = pipe.predict(X_train)
    va_pred = pipe.predict(X_val)
    va_prob = pipe.predict_proba(X_val)[:, 1]

    val_sonuclari.append({
        "Model": ad,
        "Train_Acc": accuracy_score(y_train, tr_pred),
        "Val_Acc": accuracy_score(y_val, va_pred),
        "Val_Recall": recall_score(y_val, va_pred),
        "Val_F1": f1_score(y_val, va_pred),
        "Val_LogLoss": log_loss(y_val, va_prob),
        "Val_ROC_AUC": roc_auc_score(y_val, va_prob),
    })

print("=" * 85)
print("1. ADAY MODELLERİN EĞİTİM (TRAIN) VE DOĞRULAMA (VAL) PERFORMANSI")
print("=" * 85)
print(pd.DataFrame(val_sonuclari).set_index("Model").sort_values("Val_ROC_AUC", ascending=False).round(4))

# 2. Düzenlileştirme: Ridge (L2) vs Lasso (L1) Lambda Grafiği
sc_reg = StandardScaler()
X_tr_s = sc_reg.fit_transform(X_train)
X_va_s = sc_reg.transform(X_val)

lambdalar = np.logspace(-1, 4.5, 12)
ridge_loss, lasso_loss, lasso_katsayi = [], [], []

for lam in lambdalar:
    c_val = 1.0 / lam
    mr = LogisticRegression(penalty="l2", C=c_val, max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_s, y_train)
    ml = LogisticRegression(penalty="l1", C=c_val, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_s, y_train)
    ridge_loss.append(log_loss(y_val, mr.predict_proba(X_va_s)[:, 1]))
    lasso_loss.append(log_loss(y_val, ml.predict_proba(X_va_s)[:, 1]))
    lasso_katsayi.append(ml.coef_[0])

lasso_katsayi = np.array(lasso_katsayi)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(np.log10(lambdalar), lasso_loss, "o-", color="#e74c3c", label="Lasso (L1)")
axes[0].plot(np.log10(lambdalar), ridge_loss, "s-", color="#1abc9c", label="Ridge (L2)")
axes[0].set_xlabel("log10(lambda)")
axes[0].set_ylabel("Validation Log-Loss")
axes[0].set_title("Ridge vs Lasso — Doğrulama Hatası")
axes[0].legend()

for j in range(lasso_katsayi.shape[1]):
    axes[1].plot(np.log10(lambdalar), lasso_katsayi[:, j], alpha=0.8)
axes[1].axhline(0, color="black", ls="--", lw=0.8)
axes[1].set_xlabel("log10(lambda)")
axes[1].set_ylabel("Standardize Katsayılar")
axes[1].set_title("Lasso (L1) Katsayı Küçülme Yolları")

plt.suptitle("Düzenlileştirme Analizi (Ridge vs Lasso)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# 3. 5-Katlı Katmanlı Çapraz Doğrulama (5-Fold Stratified CV — sadece X_temp üzerinde)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_adaylar = {
    "Lojistik Regresyon (L2)": LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
    "Karar Ağacı (Budanmış, depth=6)": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RANDOM_STATE),
    "Rastgele Orman": RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, max_depth=4, min_samples_leaf=100, learning_rate=0.1, l2_regularization=1.0, random_state=RANDOM_STATE),
}

cv_sonuclari = []
for ad, model in cv_adaylar.items():
    res = cross_validate(
        pipeline_olustur(model), X_temp, y_temp, cv=cv,
        scoring={"auc": "roc_auc", "acc": "accuracy", "f1": "f1", "ll": "neg_log_loss"},
        n_jobs=-1,
    )
    cv_sonuclari.append({
        "Model": ad,
        "CV_AUC": res["test_auc"].mean(),
        "CV_AUC_Std": res["test_auc"].std(),
        "CV_Acc": res["test_acc"].mean(),
        "CV_F1": res["test_f1"].mean(),
        "CV_LogLoss": -res["test_ll"].mean(),
    })

print("\n" + "=" * 85)
print("2. 5-KATLI ÇAPRAZ DOĞRULAMA (5-FOLD STRATIFIED CV) SONUÇLARI")
print("=" * 85)
cv_df = pd.DataFrame(cv_sonuclari).set_index("Model").sort_values("CV_AUC", ascending=False)
print(cv_df.round(4))

# 4. Öğrenme Eğrileri (Underfitting / Overfitting / Dengeli Model Tanısı)
tanilama = {
    "Underfitting (Çok Sığ Ağaç, depth=2)": DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
    "Overfitting (Sınırsız Ağaç)": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Dengeli Model (HistGradientBoosting)": HistGradientBoostingClassifier(
        max_iter=150, max_depth=4, min_samples_leaf=100, learning_rate=0.1, l2_regularization=1.0, random_state=RANDOM_STATE
    ),
}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, (ad, model) in zip(axes, tanilama.items()):
    boyutlar, tr_s, va_s = learning_curve(
        pipeline_olustur(model), X_temp, y_temp, cv=cv,
        train_sizes=np.linspace(0.1, 1.0, 5), scoring="neg_log_loss", n_jobs=-1
    )
    ax.plot(boyutlar, -tr_s.mean(axis=1), "o-", color="#1f77b4", label="Eğitim Hatası")
    ax.plot(boyutlar, -va_s.mean(axis=1), "s-", color="#d62728", label="CV Doğrulama Hatası")
    ax.set_xticks(boyutlar)
    ax.set_xticklabels([f"{int(round(b / 1000))}k" for b in boyutlar])
    ax.set_title(ad, fontsize=10, fontweight="bold")
    ax.set_xlabel("Eğitim Örnek Sayısı")
    ax.set_ylabel("Log-Loss (Düşük = İyi)")
    ax.legend()

plt.suptitle("Öğrenme Eğrileri: Underfitting vs Overfitting Tanısı", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()


# %% [BÖLÜM 7] NİHAİ TEST DEĞERLENDİRMESİ (TEST SETİ YALNIZCA BİR KEZ!) VE MODEL KAYDI
nihai_model = pipeline_olustur(
    HistGradientBoostingClassifier(
        max_iter=150, max_depth=4, min_samples_leaf=100,
        learning_rate=0.1, l2_regularization=1.0, random_state=RANDOM_STATE
    )
)
nihai_model.fit(X_temp, y_temp)

y_test_prob = nihai_model.predict_proba(X_test)[:, 1]
y_test_pred = (y_test_prob >= 0.50).astype(int)

test_metrikleri = {
    "model": "HistGradientBoostingClassifier",
    "test_roc_auc": round(float(roc_auc_score(y_test, y_test_prob)), 4),
    "test_accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
    "test_recall": round(float(recall_score(y_test, y_test_pred)), 4),
    "test_precision": round(float(precision_score(y_test, y_test_pred)), 4),
    "test_f1": round(float(f1_score(y_test, y_test_pred)), 4),
    "test_log_loss": round(float(log_loss(y_test, y_test_prob)), 4),
    "ozellik_sirasi": list(X.columns),
}

print("=" * 70)
print(f"NİHAİ TEST SONUÇLARI ({len(X_test):,} HİÇ GÖRÜLMEMİŞ GÖZLEM)")
print("=" * 70)
for k, v in test_metrikleri.items():
    if k != "ozellik_sirasi":
        print(f"{k:18s}: {v}")

print("\nSınıflandırma Raporu:")
print(classification_report(y_test, y_test_pred, target_names=["Diyabet Yok (0)", "Diyabet Var (1)"]))

# Karmaşıklık Matrisi ve ROC Eğrisi
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_test_pred, display_labels=["Diyabet Yok (0)", "Diyabet Var (1)"],
    cmap="Blues", ax=axes[0], colorbar=False
)
axes[0].set_title("Karmaşıklık Matrisi (Test Seti)")

RocCurveDisplay.from_predictions(y_test, y_test_prob, ax=axes[1], name="HistGradientBoosting")
axes[1].plot([0, 1], [0, 1], "k--", label="Rastgele Tahmin (AUC = 0.50)")
axes[1].set_title("ROC Eğrisi (Test Seti)")
axes[1].legend(loc="lower right")

plt.suptitle("Nihai Test Değerlendirmesi", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# Modeli ve özet bilgileri kaydet (Ekstra sınıf dosyası gerekmeden her yerde açılır!)
model_yolu = CALISMA_DIZINI / "diyabet_model.joblib"
ozet_yolu = CALISMA_DIZINI / "model_ozet.json"

joblib.dump(nihai_model, model_yolu, compress=3)
ozet_yolu.write_text(json.dumps(test_metrikleri, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"\nModel kaydedildi -> {model_yolu}")
print(f"Özet kaydedildi  -> {ozet_yolu}")


# %% [BÖLÜM 8] KARARLILIK TESTLERİ: 3 FARKLI RANDOM SEED VE FARKLI ÖRNEKLEMLER
print("=" * 75)
print("A. 3 FARKLI RANDOM SEED İLE ÖĞRENME KARARLILIĞI (80/20 BÖLME + MODEL)")
print("=" * 75)

SEEDS = [42, 123, 2026]
seed_sonuclari = []

for seed in SEEDS:
    X_eg, X_ts, y_eg, y_ts = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    model_seed = pipeline_olustur(
        HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, min_samples_leaf=100,
            learning_rate=0.1, l2_regularization=1.0, random_state=seed
        )
    )
    model_seed.fit(X_eg, y_eg)
    prob = model_seed.predict_proba(X_ts)[:, 1]
    pred = (prob >= 0.50).astype(int)

    seed_sonuclari.append({
        "Seed": str(seed),
        "Accuracy": accuracy_score(y_ts, pred),
        "Recall": recall_score(y_ts, pred),
        "F1_Score": f1_score(y_ts, pred),
        "ROC_AUC": roc_auc_score(y_ts, prob),
        "LogLoss": log_loss(y_ts, prob),
    })

seed_df = pd.DataFrame(seed_sonuclari).set_index("Seed")
seed_ozet = pd.concat([
    seed_df,
    pd.DataFrame({"Ortalama": seed_df.mean(), "Std_Sapma": seed_df.std()}).T
])
print(seed_ozet.round(4))


print("\n" + "=" * 75)
print("B. FARKLI ÖRNEKLEM BÜYÜKLÜKLERİYLE DENEME (%10, %25, %50, %100 -> AYNI X_test)")
print("=" * 75)

orneklem_oranlari = [0.10, 0.25, 0.50, 1.00]
boyut_sonuclari = []

for oran in orneklem_oranlari:
    if oran < 1.0:
        X_alt, _, y_alt, _ = train_test_split(
            X_temp, y_temp, train_size=oran, random_state=RANDOM_STATE, stratify=y_temp
        )
    else:
        X_alt, y_alt = X_temp, y_temp

    model_alt = pipeline_olustur(
        HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, min_samples_leaf=100,
            learning_rate=0.1, l2_regularization=1.0, random_state=RANDOM_STATE
        )
    )
    model_alt.fit(X_alt, y_alt)
    prob = model_alt.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.50).astype(int)

    boyut_sonuclari.append({
        "Örneklem_Oranı": f"%{int(oran * 100)}",
        "Eğitim_Satır": len(X_alt),
        "Test_Acc": accuracy_score(y_test, pred),
        "Test_F1": f1_score(y_test, pred),
        "Test_ROC_AUC": roc_auc_score(y_test, prob),
    })

boyut_df = pd.DataFrame(boyut_sonuclari)
print(boyut_df.round(4).to_string(index=False))

# Örneklem büyüklüğü grafiği
plt.figure(figsize=(8, 4))
plt.plot(boyut_df["Eğitim_Satır"], boyut_df["Test_ROC_AUC"], "o-", color="#2980b9", lw=2, label="Test ROC-AUC")
plt.plot(boyut_df["Eğitim_Satır"], boyut_df["Test_Acc"], "s-", color="#27ae60", lw=2, label="Test Accuracy")
for _, r in boyut_df.iterrows():
    plt.text(r["Eğitim_Satır"], r["Test_ROC_AUC"] + 0.004, f"{r['Test_ROC_AUC']:.4f}", ha="center", fontsize=8.5)
plt.title("Farklı Örneklem Büyüklüklerinin Kilitli Test Performansına Etkisi", fontweight="bold")
plt.xlabel("Eğitim Örneklem Büyüklüğü (Satır Sayısı)")
plt.ylabel("Skor")
plt.ylim(0.70, 0.86)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


print("\n" + "=" * 75)
print("C. FARKLI DEMOGRAFİK ALT ÖRNEKLEMLERDE NİHAİ MODEL PERFORMANSI (X_test)")
print("=" * 75)

alt_gruplar = {
    "Kadınlar (Sex = 0)": X_test["Sex"] == 0,
    "Erkekler (Sex = 1)": X_test["Sex"] == 1,
    "50 Yaş Altı (Age <= 6)": X_test["Age"] <= 6,
    "50 Yaş ve Üstü (Age >= 7)": X_test["Age"] >= 7,
}

grup_sonuclari = []
for ad, maske in alt_gruplar.items():
    p_g = nihai_model.predict_proba(X_test[maske])[:, 1]
    t_g = (p_g >= 0.50).astype(int)
    y_g = y_test[maske]

    grup_sonuclari.append({
        "Alt_Örneklem": ad,
        "Kişi_Sayısı": int(maske.sum()),
        "Diyabet_Oranı (%)": round(float(y_g.mean() * 100), 1),
        "Accuracy": accuracy_score(y_g, t_g),
        "Recall": recall_score(y_g, t_g),
        "ROC_AUC": roc_auc_score(y_g, p_g),
    })

print(pd.DataFrame(grup_sonuclari).round(4).to_string(index=False))