import pandas as pd
import numpy as np
import time
import joblib
import os
import sys
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay
)



current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, project_root)

from Preprocessing.DataPreprocessing import RANDOM_STATE

# Sabitler
MODEL_NAME = 'XGBoost'
CLASS_LABELS = ['Normal (0)', 'Fraud (1)']


def run_xgb_model():
    print(f"\n{'=' * 60}")
    print(f"--- {MODEL_NAME} Modeli Başlatılıyor ---")
    print(f"{'=' * 60}")

    # Veri Yükleme
    try:
        X_train = pd.read_csv('../data/processed/X_train_selected.csv')
        X_test = pd.read_csv('../data/processed/X_test_selected.csv')
        X_validation = pd.read_csv('../data/processed/X_validation_selected.csv')
        Y_train = np.load('../data/processed/Y_train.npy')
        Y_test = np.load('../data/processed/Y_test.npy')
        Y_validation = np.load('../data/processed/Y_validation.npy')
    except FileNotFoundError:
        print("HATA: İşlenmiş veriler bulunamadı. Lütfen 1_Data_Preprocessing.py dosyasını çalıştırın.")
        return

    Y_train = Y_train.astype(int)
    Y_test = Y_test.astype(int)
    Y_validation = Y_validation.astype(int)

    Y_train = np.clip(Y_train, 0, 1)
    Y_test = np.clip(Y_test, 0, 1)
    Y_validation = np.clip(Y_validation, 0, 1)

    os.makedirs('../Modelling/models', exist_ok=True)
    os.makedirs('../Outputs', exist_ok=True)
    print("✓ Veri setleri ve klasör yapıları yüklendi.")


    # 1. XGBoost ve Hiperparametre Optimizasyonu (GridSearchCV)

    print("\n--- 1. GridSearchCV ile Optimizasyon (Cross-Validation) ---")

    xgb_param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 6],
        'subsample': [0.7, 1.0]
    }

    xgb_grid_start = time.time()
    xgb_grid = GridSearchCV(
        estimator=XGBClassifier(
            random_state=RANDOM_STATE,
            objective='binary:logistic',
            eval_metric='logloss',

        ),
        param_grid=xgb_param_grid,
        scoring='roc_auc',
        cv=3,
        verbose=2,
        n_jobs=4
    )

    xgb_grid.fit(X_train, Y_train)
    xgb_grid_end = time.time()
    best_xgb = xgb_grid.best_estimator_
    xgb_training_time = xgb_grid_end - xgb_grid_start

    print(f"✓ En İyi XGBoost Parametreleri: {xgb_grid.best_params_}")
    print(f"⏱️ XGBoost Optimizasyon ve Eğitim Süresi: {xgb_training_time:.2f} saniye")


    # 2. Validation ve Test Seti Değerlendirmesi

    val_preds = best_xgb.predict(X_validation)
    test_preds = best_xgb.predict(X_test)

    val_accuracy = accuracy_score(Y_validation, val_preds)
    test_accuracy = accuracy_score(Y_test, test_preds)

    xgb_probs = best_xgb.predict_proba(X_test)[:, 1]
    xgb_roc_auc = roc_auc_score(Y_test, xgb_probs)
    xgb_conf_matrix = confusion_matrix(Y_test, test_preds)
    xgb_report_dict = classification_report(Y_test, test_preds, target_names=CLASS_LABELS, output_dict=True)

    print(f"\n--- Sonuçlar (Accuracy) ---")
    print(f"VALIDATION ACCURACY (Optimizasyon Kontrolü): {val_accuracy:.4f}")
    print(f"TEST ACCURACY (Nihai Performans): {test_accuracy:.4f}")
    print(f"ROC-AUC: {xgb_roc_auc:.4f}")
    print("\nClassification Report:\n", classification_report(Y_test, test_preds, target_names=CLASS_LABELS))

    # 3. Model Açıklanabilirliği (SHAP)

    print("\n--- 3. SHAP ile Model Açıklanabilirliği ---")

    # SHAP Explainer oluşturma
    explainer = shap.TreeExplainer(best_xgb)
    # Performans için daha küçük bir örneklem seçme
    X_sample = X_test.sample(n=1000, random_state=42)
    shap_values = explainer.shap_values(X_sample)

    # Global Etki: Özelliklerin göreceli önemini görselleştirme
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title('XGBoost Global Özellik Önemi (SHAP)')
    plt.savefig('../Outputs/XGBoost/XGBoost_SHAP_Global_Summary.png')
    plt.close()  # Grafiği göstermeden kapat
    print("✓ SHAP Global Özellik Önemi grafiği kaydedildi.")

    # 4. Kayıt ve Görselleştirme

    joblib.dump(best_xgb, '../Modelling/models/best_xgb_model.pkl')
    print("✓ En iyi XGBoost modeli kaydedildi.")

    # Sonuçları Nihai Kıyaslama Tablosu İçin Kaydetme
    xgb_final_results = {
        'Model': MODEL_NAME,
        'Accuracy': test_accuracy,
        'Precision_p': xgb_report_dict['Fraud (1)']['precision'],
        'Recall_p': xgb_report_dict['Fraud (1)']['recall'],
        'F1_p': xgb_report_dict['Fraud (1)']['f1-score'],
        'ROC_AUC': xgb_roc_auc,
        'Training_Time_sec': xgb_training_time,
        'Best_Params': str(xgb_grid.best_params_)
    }

    try:
        final_df = pd.read_csv('../Outputs/final_metrics_comparison.csv')
        final_df = final_df[final_df['Model'] != MODEL_NAME]
        final_df = pd.concat([final_df, pd.DataFrame([xgb_final_results])], ignore_index=True)
    except FileNotFoundError:
        final_df = pd.DataFrame([xgb_final_results])

    final_df.to_csv('../Outputs/final_metrics_comparison.csv', index=False)
    print("✓ Sonuçlar nihai kıyaslama dosyasına kaydedildi.")

    # Hiperparametre Optimizasyon Sonuçlarının Kaydedilmesi (Ek Rapor Detayı)
    xgb_cv_results = pd.DataFrame(xgb_grid.cv_results_)
    xgb_cv_results.to_csv('../Outputs/XGBoost/xgb_cv_results.csv', index=False)
    print("✓ CV sonuçları (xgb_cv_results.csv) kaydedildi.")

    # Confusion Matrix Görselleştirmesi
    plt.figure(figsize=(6, 5))
    sns.heatmap(xgb_conf_matrix, annot=True, fmt='d', cmap='Reds',
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)
    plt.title('XGBoost Confusion Matrix')
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen Etiket')
    plt.savefig('../Outputs/XGBoost/XGBoost_Confusion_Matrix.png')
    plt.close()

    # ROC Eğrisi Görselleştirmesi
    plt.figure(figsize=(7, 6))
    RocCurveDisplay.from_estimator(best_xgb, X_test, Y_test,
                                   name=f'XGBoost (AUC = {xgb_roc_auc:.4f})', ax=plt.gca())
    plt.title('XGBoost ROC Eğrisi')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.savefig('../Outputs/XGBoost/XGBoost_ROC_Curve.png')
    plt.close()

    print("✓ Görsel çıktılar kaydedildi.")
    print(f"\n{'=' * 60}")


if __name__ == '__main__':
    run_xgb_model()