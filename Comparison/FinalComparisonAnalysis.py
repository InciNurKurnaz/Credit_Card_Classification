import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, confusion_matrix
import joblib
import os


def run_final_analysis():
    # Veri Yükleme
    try:
        X_test = pd.read_csv('../data/processed/X_test_selected.csv')
        Y_test = np.load('../data/processed/Y_test.npy')
        final_df = pd.read_csv('../Outputs/final_metrics_comparison.csv')
    except FileNotFoundError:
        print(
            "❌ HATA: Gerekli dosyalar bulunamadı! Lütfen tüm model dosyalarını (2.1, 2.2, 2.3) ve X_test_selected.csv'yi çalıştırdığınızdan emin olun.")
        return

    os.makedirs('../Outputs', exist_ok=True)
    os.makedirs('../Outputs/FinalAnalysis', exist_ok=True)

    #  1. ROC Eğrileri Kıyaslaması
    print("\n" + "=" * 70)
    print("📊 MODELLERIN PERFORMANS KIYASLAMASI")
    print("=" * 70)

    plt.figure(figsize=(10, 8))
    ax = plt.gca()

    model_files = {
        'Random Forest': '../Modelling/models/best_rf_model.pkl',
        'XGBoost': '../Modelling/models/best_xgb_model.pkl',
        'SVM': '../Modelling/models/best_svm_model.pkl'
    }

    colors = {'Random Forest': 'green', 'XGBoost': 'red', 'SVM': 'purple'}

    print("\n🔄 ROC Eğrileri Çiziliyor...")
    roc_plot_successful = True
    for name, path in model_files.items():
        try:
            model = joblib.load(path)
            auc_val = final_df[final_df['Model'] == name]['ROC_AUC'].values[0]

            RocCurveDisplay.from_estimator(
                model, X_test, Y_test,
                name=f'{name} (AUC = {auc_val:.4f})',
                ax=ax, color=colors.get(name, 'blue')
            )
            print(f"   ✅ {name}: AUC = {auc_val:.4f}")
        except Exception as e:
            print(f"   ❌ HATA: {name} ROC çizimi başarısız! Veri uyuşmazlığı kontrol edilmeli. Hata: {e}")
            roc_plot_successful = False

    if roc_plot_successful:
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Rastgele Tahmin (AUC=0.50)')
        plt.title('Algoritmaların ROC Eğrisi Kıyaslaması', fontsize=16, fontweight='bold')
        plt.xlabel('Yanlış Pozitif Oranı (False Positive Rate)', fontsize=12)
        plt.ylabel('Doğru Pozitif Oranı (True Positive Rate)', fontsize=12)
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('../Outputs/FinalAnalysis/Final_ROC_Comparison.png', dpi=300)
        plt.close()
        print("✓ Final ROC Kıyaslama grafiği kaydedildi.")
    else:
        print("❌ ROC Kıyaslama grafiği, yükleme/uyumsuzluk hatası nedeniyle kaydedilemedi.")

    # 2. Detaylı Metrik Tablosu
    print("\n" + "=" * 70)
    print("📋 DETAYLI METRİK TABLOSU")
    print("=" * 70)

    final_df['Training_Time_min'] = final_df['Training_Time_sec'] / 60
    final_df = final_df.sort_values(by='Accuracy', ascending=False)

    display_df = final_df[['Model', 'Accuracy', 'Precision_p', 'Recall_p',
                           'F1_p', 'ROC_AUC', 'Training_Time_min']].copy()
    display_df.columns = ['Model', 'Accuracy', 'Precision (F)', 'Recall (F)',
                          'F1-Score (F)', 'ROC-AUC', 'Süre (dk)']

    print(display_df.to_string(index=False))

    # 3. Görselleştirme: Metrik Karşılaştırması (ROC, F1, Süre)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Modellerin Metrik Karşılaştırması', fontsize=16, fontweight='bold')

    # Sıralamayı F1'e göre yapalım (dengesiz veride daha anlamlı)
    final_df_sorted = final_df.sort_values(by='F1_p', ascending=False)

    # A. F1-Score (Fraud)
    axes[0, 0].bar(final_df_sorted['Model'], final_df_sorted['F1_p'], color=['red', 'purple', 'green'])
    axes[0, 0].set_title('F1-Score (Fraud) Karşılaştırması', fontsize=14)
    axes[0, 0].set_ylabel('F1-Score')
    axes[0, 0].set_ylim([0.7, 1.0])
    for i, v in enumerate(final_df_sorted['F1_p']):
        axes[0, 0].text(i, v + 0.005, f"{v:.4f}", ha='center', fontweight='bold')

    # B. ROC-AUC
    axes[0, 1].bar(final_df_sorted['Model'], final_df_sorted['ROC_AUC'], color=['red', 'purple', 'green'])
    axes[0, 1].set_title('ROC-AUC Karşılaştırması', fontsize=14)
    axes[0, 1].set_ylabel('ROC-AUC')
    axes[0, 1].set_ylim([0.9, 1.0])
    for i, v in enumerate(final_df_sorted['ROC_AUC']):
        axes[0, 1].text(i, v + 0.005, f"{v:.4f}", ha='center', fontweight='bold')

    # C. Precision (Fraud)
    axes[1, 0].bar(final_df_sorted['Model'], final_df_sorted['Precision_p'], color=['red', 'purple', 'green'])
    axes[1, 0].set_title('Precision (Fraud) Karşılaştırması', fontsize=14)
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_ylim([0.7, 1.0])
    for i, v in enumerate(final_df_sorted['Precision_p']):
        axes[1, 0].text(i, v + 0.005, f"{v:.4f}", ha='center', fontweight='bold')

    # D. Training Time
    axes[1, 1].bar(final_df_sorted['Model'], final_df_sorted['Training_Time_min'], color=['red', 'purple', 'green'])
    axes[1, 1].set_title('Eğitim Süresi Karşılaştırması', fontsize=14)
    axes[1, 1].set_ylabel('Süre (Dakika)')
    # Y ekseni limitini dinamik yapma
    max_time = final_df_sorted['Training_Time_min'].max()
    axes[1, 1].set_ylim([0, max_time * 1.2])
    for i, v in enumerate(final_df_sorted['Training_Time_min']):
        axes[1, 1].text(i, v + 0.1, f"{v:.2f}", ha='center', fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Super title için yer aç
    plt.savefig('../Outputs/FinalAnalysis/Metrics_Comparison.png', dpi=300)
    plt.close()
    print("✓ Metrik Karşılaştırma grafiği kaydedildi.")

    # 4. Final Rapor Çıktısı

    best_model = final_df.sort_values(by='F1_p', ascending=False).iloc[0]['Model']
    best_f1 = final_df.sort_values(by='F1_p', ascending=False).iloc[0]['F1_p']

    print("\n" + "=" * 70)
    print("✅ ANALİZ TAMAMLANDI")
    print(f"🏆 EN YÜKSEK F1-SCORE: {best_model} ({best_f1:.4f})")
    print("📁 Gerekli tüm grafikler ve metrikler '../Outputs/FinalAnalysis' klasörüne kaydedildi.")
    print("=" * 70)


if __name__ == '__main__':
    run_final_analysis()