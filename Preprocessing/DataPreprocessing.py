import pandas as pd
import numpy as np
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from collections import Counter

# Veri Seti Yolunu Ekleme(target değişkeni 'class' olarak varsayıldı)
start_time = time.time() # Süre Ölçümü Başlatma
FILE_PATH = '../data/creditcard.csv'
TARGET_COLUMN = 'Class'
RANDOM_STATE = 42
OUTPUT_DIR = '../data/processed'

METRIC_COLS_FOR_INFO = ['Time', 'Amount']

# Aykırı değerleri tespit etme ve IQR ile baskılama (Capping)
def cap_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Alt ve üst limitlere baskılama
    outlier_count_before = ((series < lower_bound) | (series > upper_bound)).sum()
    series = series.clip(lower=lower_bound, upper=upper_bound)

    return series, outlier_count_before


def preprocess_data():

    start_time = time.time()

    # Veri setini yükleme
    try:
        df = pd.read_csv(FILE_PATH)
        # Sütun başlıklarının dosyadakilerle eşleştiğini varsayarak kontrol ediyoruz
    except Exception as e:
        print(f"HATA: Veri yüklenirken sorun oluştu: {e}")
        return

    print(f"1. Ham Veri Boyutu: {df.shape}")
    print(f"   - Toplam Örnek: {df.shape[0]}")
    print(f"   - Toplam Özellik: {df.shape[1] - 1} (Target hariç)")

    # 2. Eksik Verilerin Tespiti ve Doldurulması
    print("\n2. Eksik Veri Tespiti ve Doldurma:")
    missing_data = df.isnull().sum()
    missing_cols = missing_data[missing_data > 0].index

    if len(missing_cols) > 0:
        for col in missing_cols:
            mean_val = df[col].mean()
            df[col].fillna(mean_val, inplace=True)
            print(f"  - '{col}' ortalama ('{mean_val:.2f}') ile dolduruldu.")
    else:
        print("  - Eksik veri bulunamadı.")

    # 3. Aykırı Değer Analizi (Sadece 'Amount' sütununa uygulanır)
    print("\n3. Aykırı Değer Analizi (IQR Yöntemi - Capping - Sadece Amount):")
    df['Amount'], outlier_count = cap_outliers(df['Amount'])
    print(f"   ✓ 'Amount': {outlier_count} aykırı değer baskılandı.")

    # 4. Hedef (Y) Sütununu Kodlama
    # Zaten 0 ve 1 olduğu için sadece değişkeni ayırıyoruz.
    Y = df[TARGET_COLUMN].values

    # Hedef Sütunu Kaldırma
    X = df.drop(TARGET_COLUMN, axis=1)

    print(f"\n4. Etiket (Y) hazır. Sınıf Dağılımı: {Counter(Y)}")

    # 5. Veri Setinin Ayrılması (Stratified Split - Sınıf Dengesizliği nedeniyle kullanıyorum)

    print("\n5. Veri Seti Ayrılması (Stratified Split):")

    X_train_val, X_test, Y_train_val, Y_test = train_test_split(
        X, Y, test_size=0.15, random_state=RANDOM_STATE, stratify=Y
    )
    X_train, X_validation, Y_train, Y_validation = train_test_split(
        X_train_val, Y_train_val, test_size=(0.15 / 0.85), random_state=RANDOM_STATE, stratify=Y_train_val
    )

    X_train = pd.DataFrame(X_train, columns=X.columns)
    X_validation = pd.DataFrame(X_validation, columns=X.columns)
    X_test = pd.DataFrame(X_test, columns=X.columns)

    print("\nVeri Bölme Tamamlandı ")

    # 6. Ölçekleme (Min-Max Normalizasyon)
    # V1-V28 zaten ölçeklidir, ancak Time ve Amount'ın da aynı ölçeğe gelmesi için tümüne uygulanır.
    print("\n6. Ölçekleme (Min-Max Normalizasyon):")
    scaler = MinMaxScaler()

    # TRAIN SETİ: Fit ve Transform
    X_train_scaled = scaler.fit_transform(X_train)
    # VALIDATION VE TEST SETİ: Sadece Transform
    X_validation_scaled = scaler.transform(X_validation)
    X_test_scaled = scaler.transform(X_test)

    # DataFrame olarak tutma
    X_train = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_validation = pd.DataFrame(X_validation_scaled, columns=X.columns)
    X_test = pd.DataFrame(X_test_scaled, columns=X.columns)

    print("✓ Tüm sütunlar 0-1 aralığına normalize edildi.")

    # Son NaN Kontrolü (Güvenlik için)
    X_train.fillna(0, inplace=True)
    X_validation.fillna(0, inplace=True)
    X_test.fillna(0, inplace=True)

    # 7. Verilerin Kaydedilmesi
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.save(os.path.join(OUTPUT_DIR, 'Y_train.npy'), Y_train)
    np.save(os.path.join(OUTPUT_DIR, 'Y_validation.npy'), Y_validation)
    np.save(os.path.join(OUTPUT_DIR, 'Y_test.npy'), Y_test)


    X_validation.to_csv(os.path.join(OUTPUT_DIR, 'X_validation.csv'), index=False)
    X_test.to_csv(os.path.join(OUTPUT_DIR, 'X_test.csv'), index=False)

    end_time = time.time()
    processing_time = end_time - start_time

    print(f"\n{'=' * 60}")
    print(f"✅ KREDİ KARTI VERİ ÖN İŞLEME TAMAMLANDI")
    print(f"⏱️  Toplam Süre: {processing_time:.2f} saniye")
    print(f"💾 Veriler '{OUTPUT_DIR}' klasörüne kaydedildi.")
    print(f"{'=' * 60}")

if __name__ == '__main__':
    preprocess_data()