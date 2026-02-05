import pandas as pd
import numpy as np
import time
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay
)



MODEL_NAME = 'Random Forest'
CLASS_LABELS = ['Normal (0)', 'Fraud (1)']
MODEL_FILE = '../Modelling/models/best_rf_model.pkl'
OUTPUT_DIR = '../Outputs'

def run_rf_model():

    print(f"\n{'=' * 60}")
    print(f"--- {MODEL_NAME} Modeli Başlatılıyor ---")
    print(f"{'=' * 60}")

    # Veri Yükleme
    try:
        X_train = pd.read_csv('../data/processed/X_train_selected.csv')
        X_validation = pd.read_csv('../data/processed/X_validation_selected.csv')
        X_test = pd.read_csv('../data/processed/X_test_selected.csv')
        Y_train = np.load('../data/processed/Y_train.npy')
        Y_validation = np.load('../data/processed/Y_validation.npy')
        Y_test = np.load('../data/processed/Y_test.npy')

    except FileNotFoundError:
        print("HATA: İşlenmiş veriler bulunamadı. Lütfen 1_Data_Preprocessing.py dosyasını çalıştırın.")
        return

    os.makedirs('../Modelling/models', exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("✓ Veri setleri ve klasör yapıları yüklendi.")

    Y_train = np.clip(Y_train, 0, 1)
    Y_validation = np.clip(Y_validation, 0, 1)
    Y_test = np.clip(Y_test, 0, 1)


    # 1. Random Forest ve Hiperparametre Optimizasyonu (GridSearchCV)

    print("\n--- 1. GridSearchCV ile Optimizasyon (Cross-Validation) ---")
    rf_param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20],
        'min_samples_leaf': [1, 2]
    }

    rf_grid_start = time.time()
    rf_grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42, class_weight='balanced'),
        param_grid=rf_param_grid,
        scoring='roc_auc', # Dengeli veri setleri için ROC_AUC kullanımı
        cv=2,
        verbose=2,
        n_jobs=4
    )

    rf_grid.fit(X_train, Y_train)
    rf_grid_end = time.time()
    best_rf = rf_grid.best_estimator_
    rf_training_time = rf_grid_end - rf_grid_start

    print(f"✓ En İyi RF Parametreleri: {rf_grid.best_params_}")
    print(f"⏱️ RF Optimizasyon ve Eğitim Süresi: {rf_training_time:.2f} saniye")


    # 2. Validation ve Test Seti Değerlendirmesi

    val_preds = best_rf.predict(X_validation)
    test_preds = best_rf.predict(X_test)

    val_accuracy = accuracy_score(Y_validation, val_preds)
    test_accuracy = accuracy_score(Y_test, test_preds)

    # Metrik Hesaplamaları
    rf_probs = best_rf.predict_proba(X_test)[:, 1]  # Sınıf 1 (Fraud) olasılıkları
    rf_roc_auc = roc_auc_score(Y_test, rf_probs)
    rf_conf_matrix = confusion_matrix(Y_test, test_preds)
    rf_report_dict = classification_report(Y_test, test_preds, target_names=CLASS_LABELS, output_dict=True)

    print(f"\n--- Sonuçlar (Accuracy) ---")
    print(f"VALIDATION ACCURACY (Optimizasyon Kontrolü): {val_accuracy:.4f}")
    print(f"TEST ACCURACY (Nihai Performans): {test_accuracy:.4f}")
    print(f"ROC-AUC: {rf_roc_auc:.4f}")
    print("\nClassification Report:\n", classification_report(Y_test, test_preds, target_names=CLASS_LABELS))


    # 3. Model Açıklanabilirliği (SHAP)

    print("\n--- 3. SHAP ile Model Açıklanabilirliği ---")

    # SHAP Explainer oluşturma
    explainer = shap.TreeExplainer(best_rf)
    # Performans için daha küçük bir örneklem seçme
    X_sample = X_test.sample(n=1000, random_state=42)
    shap_values = explainer.shap_values(X_sample)

    # Global Etki: Özelliklerin göreceli önemini görselleştirme
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title('Random Forest Global Özellik Önemi (SHAP)')
    plt.savefig('../Outputs/RandomForest/RandomForest_SHAP_Global_Summary.png')
    plt.close()  # Grafiği göstermeden kapat
    print("✓ SHAP Global Özellik Önemi grafiği kaydedildi.")

    # 4. Kayıt ve Görselleştirme

    joblib.dump(best_rf, MODEL_FILE)
    print("✓ En iyi Random Forest modeli kaydedildi.")

    # Confusion Matrix Görselleştirmesi
    plt.figure(figsize=(6, 5))
    sns.heatmap(rf_conf_matrix, annot=True, fmt='d', cmap='Greens',
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)
    plt.title('Random Forest Confusion Matrix')
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen Etiket')
    plt.savefig('../Outputs/RandomForest/RandomForest_Confusion_Matrix.png')
    plt.close()

    # ROC Eğrisi Görselleştirmesi
    plt.figure(figsize=(7, 6))
    RocCurveDisplay.from_estimator(best_rf, X_test, Y_test,
                                   name=f'RandomForest (AUC = {rf_roc_auc:.4f})', ax=plt.gca())
    plt.title('Random Forest ROC Eğrisi')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.savefig('../Outputs/RandomForest/RandomForest_ROC_Curve.png')
    plt.close()

    print("✓ Görsel çıktılar kaydedildi.")

    # Sonuçları Kıyaslama Tablosu İçin Kaydetme
    rf_final_results = {
        'Model': MODEL_NAME,
        'Accuracy': test_accuracy,
        'Precision_p': rf_report_dict['Fraud (1)']['precision'],
        'Recall_p': rf_report_dict['Fraud (1)']['recall'],
        'F1_p': rf_report_dict['Fraud (1)']['f1-score'],
        'ROC_AUC': rf_roc_auc,
        'Training_Time_sec': rf_training_time,
        'Best_Params': str(rf_grid.best_params_)
    }

    try:
        final_df = pd.read_csv('../Outputs/final_metrics_comparison.csv')
        final_df = final_df[final_df['Model'] != MODEL_NAME]
        final_df = pd.concat([final_df, pd.DataFrame([rf_final_results])], ignore_index=True)
    except FileNotFoundError:
        final_df = pd.DataFrame([rf_final_results])

    final_df.to_csv('../Outputs/final_metrics_comparison.csv', index=False)
    print("\nRandom Forest sonuçları kıyaslama dosyasına kaydedildi.")

    # Hiperparametre Optimizasyon Sonuçlarının Kaydedilmesi (Ek Rapor Detayı)
    rf_cv_results = pd.DataFrame(rf_grid.cv_results_)
    rf_cv_results.to_csv('../Outputs/RandomForest/rf_cv_results.csv', index=False)
    print("✓ CV sonuçları (rf_cv_results.csv) kaydedildi.")

    print(f"\n{'=' * 60}")


if __name__ == '__main__':
    run_rf_model()