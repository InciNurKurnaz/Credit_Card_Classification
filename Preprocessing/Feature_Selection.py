import pandas as pd
import numpy as np
import os
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.preprocessing import MinMaxScaler

OUTPUT_DIR = '../Outputs/feature_analysis'
PROCESSED_DIR = '../data/processed'


def feature_analysis():
    print("--- Özellik Analizi Başlatılıyor ---")

    # İşlenmiş veriyi yükle
    try:
        X_train = pd.read_csv(f'{PROCESSED_DIR}/X_train.csv')
        X_validation = pd.read_csv(f'{PROCESSED_DIR}/X_validation.csv')
        X_test = pd.read_csv(f'{PROCESSED_DIR}/X_test.csv')
        Y_train = np.load(f'{PROCESSED_DIR}/Y_train.npy')
    except FileNotFoundError:
        print("HATA: İşlenmiş veriler bulunamadı. Lütfen 1_Data_Preprocessing.py dosyasını çalıştırın.")
        return

    # Gerekli çıktı klasörlerini oluştur
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    k_best = X_train.shape[1]  # F-Anova ile seçilecek en iyi özellik sayısı
    N_COMPONENTS = 29 # PCA ile indirgenecek bileşen sayısı

    # A. Özellik Seçimi (Feature Selection) - F-Anova

    print(f"\n--- A. F-Anova ile En İyi {k_best} Özelliğin Seçimi ---")

    selector = VarianceThreshold(threshold=0)
    X_train_filtered = X_train.loc[:, selector.fit(X_train).get_support()]

    # 2. F-Anova Skorlama
    f_anova_selector = SelectKBest(f_classif, k=X_train_filtered.shape[1])
    f_anova_selector.fit(X_train_filtered, Y_train)
    scores = pd.Series(f_anova_selector.scores_, index=X_train_filtered.columns)

    # 3. En iyi K özelliği seçme
    best_features = scores.sort_values(ascending=False).index.tolist()
    scores.sort_values(ascending=False).to_csv(f'{OUTPUT_DIR}/feature_scores_f_classif.csv', header=['F_Score'])

    print(f"✓ F-Anova Skorları kaydedildi. Seçilen En İyi {k_best} Özellik: {best_features}")
    print(', '.join(best_features))

    # Veriyi sadece seçilen bu k_best özelliklerle filtreleme
    X_train_for_pca = X_train.copy()
    X_validation_for_pca = X_validation.copy()
    X_test_for_pca = X_test.copy()

    # B. Boyut İndirgeme (Dimensionality Reduction) - PCA
    print("\n--- B. PCA ile Boyut İndirgeme ---")

    full_scaler = MinMaxScaler()

    X_train_scaled = full_scaler.fit_transform(X_train_for_pca)
    X_validation_scaled = full_scaler.transform(X_validation_for_pca)
    X_test_scaled = full_scaler.transform(X_test_for_pca)

    print(f"✓ Ölçekleme yapıldı. PCA, {X_train.shape[1]} özellikli veri üzerine uygulanacak.")

    # PCA: 30 özellikten N_COMPONENTS=29 bileşene indirgeme
    pca = PCA(n_components=N_COMPONENTS)

    # TRAIN SETİ: Fit ve Transform
    X_train_pca = pca.fit_transform(X_train_scaled)

    # VALIDATION VE TEST SETİ: Sadece Transform
    X_validation_pca = pca.transform(X_validation_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # PCA Grafiğini Çizme (n_components=None ile tüm varyansı hesaplar)
    pca_full = PCA(n_components=None).fit(X_train_scaled)
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

    plt.figure(figsize=(10, 6))
    plt.plot(cumulative_variance, marker='o', linestyle='--')

    # N_COMPONENTS bileşenindeki varyansı işaretle
    explained_var_at_N = cumulative_variance[N_COMPONENTS - 1]

    plt.axhline(y=explained_var_at_N, color='g', linestyle='-',
                label=f'Açıklanan Varyans ({N_COMPONENTS} Bileşen): {explained_var_at_N:.4f}')

    plt.title('Açıklanan Varyansın Birikimli Toplamı (PCA)')
    plt.xlabel('Bileşen Sayısı')
    plt.ylabel('Birikimli Açıklanan Varyans Oranı')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{OUTPUT_DIR}/PCA_Cumulative_Variance_Final.png')
    plt.close()

    print(f"✓ PCA analizi yapıldı. Veri {X_train.shape[1]} özellikten {N_COMPONENTS} bileşene indirildi.")

    # C. Seçili Özellikli Veriyi Kaydetme (Model Kullanımı İçin)

    # PCA verilerini DataFrame'e dönüştürme
    pca_columns = [f'PC{i + 1}' for i in range(N_COMPONENTS)]

    X_train_sel = pd.DataFrame(X_train_pca, columns=pca_columns)
    X_validation_sel = pd.DataFrame(X_validation_pca, columns=pca_columns)
    X_test_sel = pd.DataFrame(X_test_pca, columns=pca_columns)

    # Kaydet
    X_train_sel.to_csv(f'{PROCESSED_DIR}/X_train_selected.csv', index=False)
    X_validation_sel.to_csv(f'{PROCESSED_DIR}/X_validation_selected.csv', index=False)
    X_test_sel.to_csv(f'{PROCESSED_DIR}/X_test_selected.csv', index=False)

    print(f"\n✓ PCA ile seçilmiş {N_COMPONENTS} bileşenli veri setleri kaydedildi.")


if __name__ == '__main__':
    feature_analysis()