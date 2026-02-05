import pandas as pd
import numpy as np
import time
import joblib
import os
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC  # Support Vector Classifier (SVM)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay
)

MODEL_NAME = 'SVM'
CLASS_LABELS = ['Normal (0)', 'Fraud (1)']


def run_svm_model():
    print(f"\n{'=' * 60}")
    print(f"--- {MODEL_NAME} Modeli Başlatılıyor ---")
    print(f"{'=' * 60}")

    # Veri Yükleme
    try:
        # X_validation ve Y_validation verilerini ekliyoruz (Modelin Validation setinde de test edilebilmesi için)
        X_train = pd.read_csv('../data/processed/X_train_selected.csv')
        X_test = pd.read_csv('../data/processed/X_test_selected.csv')
        X_validation = pd.read_csv('../data/processed/X_validation_selected.csv')
        Y_train = np.load('../data/processed/Y_train.npy')
        Y_test = np.load('../data/processed/Y_test.npy')
        Y_validation = np.load('../data/processed/Y_validation.npy')
    except FileNotFoundError:
        print("HATA: İşlenmiş veriler bulunamadı. Lütfen 1_Data_Preprocessing.py dosyasını çalıştırın.")
        return

    Y_train = np.clip(Y_train, 0, 1)
    Y_test = np.clip(Y_test, 0, 1)
    Y_validation = np.clip(Y_validation, 0, 1)

    os.makedirs('../Modelling/models', exist_ok=True)
    os.makedirs('../Outputs', exist_ok=True)
    print("✓ Veri setleri ve klasör yapıları yüklendi.")


    # 1. SVM ve Hiperparametre Optimizasyonu (GridSearchCV)

    print("\n--- 1. GridSearchCV ile Optimizasyon (Cross-Validation) ---")

    svm_param_grid = {
        'C': [1],  # Düzenleme (Regularization) parametresi
        'kernel': ['linear'],  # Çekirdek (Kernel) fonksiyonu
        'gamma': ['scale']  # Çekirdek katsayısı
    }

    # probability=True: ROC-AUC metriklerini hesaplamak için gereklidir.
    svm_grid_start = time.time()
    svm_grid = GridSearchCV(
        estimator=SVC(random_state=42, probability=True),
        param_grid=svm_param_grid,
        scoring='accuracy',
        cv=3,
        verbose=2,
        n_jobs=4
    )

    svm_grid.fit(X_train, Y_train)
    svm_grid_end = time.time()
    best_svm = svm_grid.best_estimator_
    svm_training_time = svm_grid_end - svm_grid_start

    print(f"✓ En İyi SVM Parametreleri: {svm_grid.best_params_}")
    print(f"⏱️ SVM Optimizasyon ve Eğitim Süresi: {svm_training_time:.2f} saniye")


    # 2. Validation ve Test Seti Değerlendirmesi

    val_preds = best_svm.predict(X_validation)
    test_preds = best_svm.predict(X_test)

    val_accuracy = accuracy_score(Y_validation, val_preds)
    test_accuracy = accuracy_score(Y_test, test_preds)

    # Metrik Hesaplamaları (Test Seti Üzerinden)
    svm_probs = best_svm.predict_proba(X_test)[:, 1]
    svm_roc_auc = roc_auc_score(Y_test, svm_probs)
    svm_conf_matrix = confusion_matrix(Y_test, test_preds)
    svm_report_dict = classification_report(Y_test, test_preds, target_names=CLASS_LABELS, output_dict=True)

    print(f"\n--- Sonuçlar (Accuracy) ---")
    print(f"VALIDATION ACCURACY (Optimizasyon Kontrolü): {val_accuracy:.4f}")
    print(f"TEST ACCURACY (Nihai Performans): {test_accuracy:.4f}")
    print(f"ROC-AUC: {svm_roc_auc:.4f}")
    print("\nClassification Report:\n", classification_report(Y_test, test_preds, target_names=CLASS_LABELS))

    # 3. Model Açıklanabilirliği (SHAP) - SVM İçin KernelExplainer Kullanımı

    print("\n--- 3. SHAP ile Model Açıklanabilirliği ---")
    try:

        X_sample = X_test.sample(n=100, random_state=42)
        # KernelExplainer kullanıyoruz çünkü SVM ağaç tabanlı değildir.
        # Bu işlem çok yavaş olabilir.
        X_sample_numpy = X_sample.values
        explainer = shap.KernelExplainer(best_svm.predict_proba, X_train.sample(100).values)  # KernelExplainer, SVC için daha güvenlidir
        shap_values = explainer.shap_values(X_sample_numpy)
        shap.summary_plot(shap_values, X_sample, show=False, feature_names=X_test.columns.tolist())
        plt.title('SVM Global Özellik Önemi (SHAP - Kernel Explainer)')
        plt.savefig('../Outputs/SVM/SVM_SHAP_Global_Summary.png')
        plt.close()
        print("✓ SHAP Global Özellik Önemi grafiği kaydedildi.")

    except Exception as e:
        print(f"UYARI: SHAP görselleştirme hatası: {e}. (Görsel kaydedilemedi)")
        print("İPUCU: KernelExplainer çok yavaştır. Daha az nsamples veya daha küçük X_sample ile deneyin.")

    # 4. Model Kaydı ve Sonuçları Raporlama

    joblib.dump(best_svm, '../Modelling/models/best_svm_model.pkl')
    print("✓ En iyi SVM modeli kaydedildi.")

    # Sonuçları Nihai Kıyaslama Tablosu İçin Kaydetme
    svm_final_results = {
        'Model': MODEL_NAME,
        'Accuracy': test_accuracy,
        'Precision_p': svm_report_dict['Fraud (1)']['precision'],
        'Recall_p': svm_report_dict['Fraud (1)']['recall'],
        'F1_p': svm_report_dict['Fraud (1)']['f1-score'],
        'ROC_AUC': svm_roc_auc,
        'Training_Time_sec': svm_training_time,
        'Best_Params': str(svm_grid.best_params_)
    }

    try:
        final_df = pd.read_csv('../Outputs/final_metrics_comparison.csv')
        final_df = final_df[final_df['Model'] != MODEL_NAME]
        final_df = pd.concat([final_df, pd.DataFrame([svm_final_results])], ignore_index=True)
    except FileNotFoundError:
        final_df = pd.DataFrame([svm_final_results])

    final_df.to_csv('../Outputs/final_metrics_comparison.csv', index=False)
    print("✓ Sonuçlar nihai kıyaslama dosyasına kaydedildi.")

    # Hiperparametre Optimizasyon Sonuçlarının Kaydedilmesi
    svm_cv_results = pd.DataFrame(svm_grid.cv_results_)
    svm_cv_results.to_csv('../Outputs/SVM/svm_cv_results.csv', index=False)
    print("✓ CV sonuçları (svm_cv_results.csv) kaydedildi.")

    # 5. Görselleştirme ve Kayıt

    # Confusion Matrix Görselleştirmesi
    plt.figure(figsize=(6, 5))
    sns.heatmap(svm_conf_matrix, annot=True, fmt='d', cmap='Purples',
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)
    plt.title('SVM Confusion Matrix')
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen Etiket')
    plt.savefig('../Outputs/SVM/SVM_Confusion_Matrix.png')
    plt.close()

    # ROC Eğrisi Görselleştirmesi
    plt.figure(figsize=(7, 6))
    RocCurveDisplay.from_estimator(best_svm, X_test, Y_test,
                                   name=f'SVM (AUC = {svm_roc_auc:.4f})', ax=plt.gca())
    plt.title('SVM ROC Eğrisi')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.savefig('../Outputs/SVM/SVM_ROC_Curve.png')
    plt.close()

    print("✓ Görsel çıktılar kaydedildi.")
    print(f"\n{'=' * 60}")


if __name__ == '__main__':
    run_svm_model()