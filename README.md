# PPML Hybrid Architecture: Privacy-Preserving Machine Learning

Bu proje, **Makine Öğrenmesi (Python)** ve **Tam Homomorfik Şifreleme (C++ & Microsoft SEAL)** teknolojilerini bir araya getiren hibrit bir mimari sunar. Veri sahiplerinin gizliliğini koruyarak makine öğrenmesi modelleriyle tahmin (inference) yapılabilmesini sağlayan uçtan uca (end-to-end) bir çerçevedir (framework).

**Geliştirici / Yazar:** Ömer Demirtaş

## 📌 Projenin Amacı ve Mimari

Günümüzde veri gizliliği giderek daha fazla önem kazanmaktadır. Bu projenin temel amacı, makine öğrenmesi modellerini kullanırken kullanıcı verilerinin asla açık metin (plaintext) olarak açığa çıkmamasını sağlamaktır.

Mimarimiz iki temel bileşenden oluşur:
1. **Python (Eğitim ve Orkestrasyon):** Veri işleme, model eğitimi (Logistic Regression, SVM) ve genel akışın yönetimi `scikit-learn` kullanılarak Python'da yapılır. Eğitilen modellerin ağırlıkları (weights) C++ tarafına aktarılır.
2. **C++ (Şifreli Çıkarım - Inference):** Kullanıcı verileri şifrelenir ve C++ ile yazılmış yüksek performanslı çıkarım motoruna gönderilir. Motor, Microsoft SEAL (Simple Encrypted Arithmetic Library) kullanarak doğrudan **şifreli veriler üzerinde** (CKKS şemasıyla) tahminleme işlemlerini gerçekleştirir.

Bu sayede, "Eğitim" tarafı Python'un sunduğu kolaylıklardan faydalanırken, "Şifreli İşlem" tarafı C++ ve Microsoft SEAL'in sunduğu yüksek performans ve güvenlikten faydalanır.

## 🚀 Başlarken (Kurulum ve Çalıştırma)

Projeyi GitHub'dan indirdikten sonra, kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz.

### 1. Gereksinimler

- **Python 3.8+** (pandas, numpy, scikit-learn kütüphaneleri)
- **C++17 destekli bir derleyici** (g++, clang++)
- **CMake** (3.14 veya üzeri)
- **Microsoft SEAL** (Projenin C++ kısmı Microsoft SEAL 4.1 sürümünü kullanacak şekilde optimize edilmiştir)

### 2. C++ Şifreli Çıkarım Motorunun Derlenmesi

Python kodu C++ motorunu çağıracağı için öncelikle C++ projesini derlemeniz gerekmektedir. Proje kök dizininde bir terminal açın ve sırasıyla şu komutları çalıştırın:

```bash
cd seal_engine
mkdir build
cd build
cmake ..
make -j4
```

Bu işlem sonucunda `seal_engine/build/` klasörü içinde `seal_inference` isimli çalıştırılabilir dosya oluşturulacaktır.

### 3. Sistemin Çalıştırılması

C++ motoru derlendikten sonra, ana dizine dönerek Python orkestrasyon betiğini çalıştırabilirsiniz:

```bash
cd ..
python train_and_orchestrate.py
```

Bu komutu çalıştırdığınızda şu işlemler sırasıyla gerçekleşecektir:
1. `datasets/` klasörü içine sentetik bir veri seti oluşturulur.
2. Veriler eğitim (train) ve test (test) olarak ayrılıp standartlaştırılır.
3. Python üzerinden **Logistic Regression** ve **SVM** modelleri eğitilir.
4. Test verileri ve model ağırlıkları `transfer_data/` klasörüne CSV formatında kaydedilir.
5. Python betiği, arkaplanda `seal_inference` (C++ motoru) programını çağırır.
6. C++ motoru SEAL kütüphanesini kullanarak verileri **şifreler**, şifreli veriler üzerinden modelleri çalıştırır ve şifreli sonucu çözerek tahminleri tekrar Python'a iletir.
7. Son olarak, şifreli verilerle yapılmış olan tahminlerin doğruluğu (accuracy) Python tarafında hesaplanarak ekrana yazdırılır.

## 📁 Proje Yapısı

- `train_and_orchestrate.py`: Model eğitimi, veri yönetimi ve C++ motorunun tetiklenmesini sağlayan ana Python betiği.
- `seal_engine/`: Tam Homomorfik Şifreleme işlemlerini gerçekleştiren C++ projesinin bulunduğu dizin.
  - `src/`: C++ kaynak kodları (main, classifiers, secure ops).
  - `include/`: C++ başlık dosyaları (header).
  - `CMakeLists.txt`: C++ projesi derleme ayarları.
- `datasets/`: Eğitim ve test veri setlerinin saklandığı klasör.
- `transfer_data/`: Python ile C++ arasındaki iletişimi sağlayan ara dosyaların (ağırlıklar, test verileri) bulunduğu klasör.

## 💡 Teknik Detaylar

- **Şifreleme Şeması:** Microsoft SEAL'in CKKS (Cheon-Kim-Kim-Song) şeması kullanılmıştır. CKKS şeması ondalıklı sayılarla (floating-point) aritmetik işlemler yapılabilmesini sağlar, bu da onu Makine Öğrenmesi algoritmaları için ideal kılar.
- **Güvenlik Seviyesi:** Polinom modül derecesi (Poly Modulus Degree) $N = 8192$ olarak seçilmiş ve ölçekleme gücü $2^{40}$ olarak ayarlanmıştır. Bu parametreler, veri güvenliği ile işlem hızı arasında optimal bir denge sunar.

---
*Bu proje, makine öğrenmesi süreçlerinde veri gizliliğini donanımsal ya da güvenilir üçüncü partilere (Trusted Third Parties) ihtiyaç duymadan, saf matematiksel yöntemlerle (Homomorfik Şifreleme) nasıl koruyabileceğimizi göstermektedir.*
