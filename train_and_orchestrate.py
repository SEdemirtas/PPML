import os
import subprocess
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

def create_synthetic_data(filepath, n_samples=500, n_features=4):
    """Eğer veri seti yoksa sentetik bir veri seti oluşturur."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = (X[:, 0] + 2 * X[:, 1] - 1.5 * X[:, 2] + np.random.randn(n_samples) > 0).astype(int)
    
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    df['label'] = y
    df.to_csv(filepath, index=False)
    print(f"[Python] Sentetik veri seti oluşturuldu: {filepath}")

def export_weights(model, filepath, is_svm=False):
    """Eğitilmiş modelin ağırlıklarını (w) ve bias (b) değerini C++ motoru için CSV'ye aktarır."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        # Ağırlıklar
        weights = model.coef_[0]
        f.write(",".join(map(str, weights)) + "\n")
        # Bias
        bias = model.intercept_[0]
        f.write(str(bias) + "\n")
    print(f"[Python] Model ağırlıkları dışa aktarıldı: {filepath}")

def export_data(X, filepath):
    """Test verisini C++ motoru için CSV'ye aktarır (başlıksız, sadece float değerler)."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.savetxt(filepath, X, delimiter=",", fmt="%.6f")
    print(f"[Python] Test verisi dışa aktarıldı: {filepath}")

def export_knn_data(X, y, filepath):
    """KNN için eğitim verisini C++ motoruna aktarır."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = pd.DataFrame(X)
    df['label'] = y
    df.to_csv(filepath, index=False, header=False)
    print(f"[Python] KNN eğitim verisi dışa aktarıldı: {filepath}")

def export_nb_weights(model, filepath):
    """NB parametrelerini C++ motoruna aktarır."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        f.write(",".join(map(str, np.log(model.class_prior_))) + "\n")
        for i in range(len(model.classes_)):
            f.write(",".join(map(str, model.theta_[i])) + "\n")
        for i in range(len(model.classes_)):
            f.write(",".join(map(str, model.var_[i])) + "\n")
    print(f"[Python] NB ağırlıkları dışa aktarıldı: {filepath}")

def run_seal_inference(algo, weights_path, data_path, output_path):
    """C++ ile yazılmış SEAL tabanlı şifreli çıkarım motorunu çalıştırır."""
    engine_exe = os.path.join("seal_engine", "build", "seal_inference")
    
    if not os.path.exists(engine_exe):
        print(f"[HATA] C++ motoru bulunamadı: {engine_exe}")
        print("Lütfen önce 'seal_engine' klasörüne gidip C++ kodunu derleyin (cmake & make).")
        return False
        
    cmd = [
        engine_exe,
        "--algo", algo,
        "--weights", weights_path,
        "--data", data_path,
        "--output", output_path
    ]
    
    print(f"\n{'='*50}")
    print(f"[Python] C++ Şifreli Çıkarım Motoru Çağrılıyor ({algo.upper()})...")
    start_time = time.time()
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    end_time = time.time()
    
    if result.returncode != 0:
        print("[HATA] C++ motoru çalışırken bir hata oluştu!")
        print(result.stderr)
        return False
        
    print(result.stdout)
    print(f"[Python] C++ motoru {end_time - start_time:.2f} saniyede tamamlandı.")
    print(f"{'='*50}\n")
    return True

def evaluate_predictions(y_true, predictions_file, algo):
    """C++ motorunun ürettiği tahminleri/skorları okuyup doğruluğu (accuracy) hesaplar."""
    if not os.path.exists(predictions_file):
        print(f"[HATA] Tahmin dosyası bulunamadı: {predictions_file}")
        return
        
    scores = np.loadtxt(predictions_file)
    
    if algo == 'lr':
        # Logistic Regression skorları sigmoid fonksiyonundan geçmiş olasılıklardır (0 ile 1 arası)
        y_pred = (scores > 0.5).astype(int)
    elif algo == 'svm':
        # SVM skorları hiperdüzleme olan uzaklıktır (negatif veya pozitif)
        y_pred = (scores > 0.0).astype(int)
    elif algo in ['knn', 'nb']:
        # KNN ve NB doğrudan sınıf tahmini döndürür
        y_pred = scores.astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    print(f"[Sonuç] {algo.upper()} Şifreli Çıkarım Doğruluğu: %{acc*100:.2f}")

def main():
    print("="*60)
    print("PPML Hybrid Architecture (Python ML + C++ SEAL Encryption)")
    print("Yazar: Ömer Demirtaş")
    print("="*60 + "\n")

    dataset_path = "datasets/synthetic_data.csv"
    if not os.path.exists(dataset_path):
        create_synthetic_data(dataset_path)
        
    print("[Python] Veri seti yükleniyor...")
    df = pd.read_csv(dataset_path)
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standartlaştırma çok önemlidir
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Test verisini C++ için dışa aktar
    test_data_path = "transfer_data/X_test.csv"
    export_data(X_test, test_data_path)
    
    # ---------------------------------------------------------
    # Logistic Regression
    # ---------------------------------------------------------
    print("\n[Python] Logistic Regression eğitiliyor...")
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train)
    
    lr_weights_path = "transfer_data/lr_weights.csv"
    export_weights(lr_model, lr_weights_path)
    
    lr_output_path = "transfer_data/lr_predictions.csv"
    success = run_seal_inference("lr", lr_weights_path, test_data_path, lr_output_path)
    if success:
        evaluate_predictions(y_test, lr_output_path, "lr")
        
    # ---------------------------------------------------------
    # Support Vector Machine (SVM) - Linear Kernel
    # ---------------------------------------------------------
    print("\n[Python] Linear SVM eğitiliyor...")
    svm_model = SVC(kernel='linear')
    svm_model.fit(X_train, y_train)
    
    svm_weights_path = "transfer_data/svm_weights.csv"
    export_weights(svm_model, svm_weights_path, is_svm=True)
    
    svm_output_path = "transfer_data/svm_predictions.csv"
    success = run_seal_inference("svm", svm_weights_path, test_data_path, svm_output_path)
    if success:
        evaluate_predictions(y_test, svm_output_path, "svm")
        
    # ---------------------------------------------------------
    # K-Nearest Neighbors (KNN)
    # ---------------------------------------------------------
    print("\n[Python] KNN eğitiliyor...")
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train, y_train)
    
    knn_weights_path = "transfer_data/knn_weights.csv"
    export_knn_data(X_train, y_train, knn_weights_path)
    
    knn_output_path = "transfer_data/knn_predictions.csv"
    success = run_seal_inference("knn", knn_weights_path, test_data_path, knn_output_path)
    if success:
        evaluate_predictions(y_test, knn_output_path, "knn")
        
    # ---------------------------------------------------------
    # Naive Bayes (Gaussian NB)
    # ---------------------------------------------------------
    print("\n[Python] Gaussian Naive Bayes eğitiliyor...")
    nb_model = GaussianNB(var_smoothing=1e-8)
    nb_model.fit(X_train, y_train)
    
    nb_weights_path = "transfer_data/nb_weights.csv"
    export_nb_weights(nb_model, nb_weights_path)
    
    nb_output_path = "transfer_data/nb_predictions.csv"
    success = run_seal_inference("nb", nb_weights_path, test_data_path, nb_output_path)
    if success:
        evaluate_predictions(y_test, nb_output_path, "nb")
        
    print("\n[Python] Tüm işlemler tamamlandı!")

if __name__ == "__main__":
    main()
