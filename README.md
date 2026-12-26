# Mac vs Mac Olmayan Bilgisayar Tespit Modeli (Colab + Roboflow + YOLO11)

Bu klasör, **Google Colab** üzerinde **Roboflow** veri seti indirerek **`mac`** ve **`mac_olmayan`** sınıflarıyla bir YOLO11 nesne tespit modeli eğitmeniz için hazır notebook içerir.

## Dosyalar
- `mac_vs_pc_tespit_egitimi.ipynb`: Uçtan uca Google Colab eğitim notebook'u.

## Kullanım Adımları

1. **Notebook'u Google Colab'a yükleyin**
   - [Google Colab](https://colab.research.google.com/) adresine gidin.
   - **Dosya → Not defteri yükle** seçeneği ile `mac_vs_pc_tespit_egitimi.ipynb` dosyasını yükleyin.
   - Üst menüden **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.

2. **Roboflow API anahtarınızı alın**
   - [Roboflow](https://app.roboflow.com/) hesabınıza giriş yapın.
   - **Settings → Roboflow API** bölümünden **Private API Key** değerini kopyalayın.
   - Colab'ın sol menüsündeki 🔑 **Secrets** bölümüne `ROBOFLOW_API_KEY` adıyla eklemeniz önerilir.

3. **Roboflow Universe'ten veri seti seçin**
   - [Roboflow Universe](https://universe.roboflow.com/) üzerinden uygun bir veri seti bulun:
     - Çok markalı arama: `macbook laptop brand`, `laptop logo detection`, `acer hp dell lenovo mac`
     - İki ayrı veri seti kullanacaksanız: biri için `class:mac` / `macbook`, diğeri için `class:laptop` arayın ve notebook'taki `DATASETS` listesinde 2. bloğun yorum satırlarını kaldırıp `force_class` değerini ayarlayın.
   - Projenin `workspace`, `project` ve `version` bilgilerini 3. hücredeki `DATASETS` alanına yazın.

4. **Hücreleri sırayla çalıştırın**
   - 4. hücre tüm sınıf etiketlerini otomatik olarak `0: mac` ve `1: mac_olmayan` olarak dönüştürür ve sınıf dağılımını ekrana yazdırır.
   - Eğitim tamamlandığında `mAP@50`, `mAP@50-95`, `Precision`, `Recall`, karmaşıklık matrisi (confusion matrix) ve PR eğrisi gösterilir.
   - Son hücre `best.pt` (ve isteğe bağlı `best.onnx`) dosyasını bilgisayarınıza indirir.

## Eğitilen Modeli Bilgisayarda Kullanma (İsteğe Bağlı)

```bash
pip install ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict(source="test_foto.jpg", conf=0.35, show=True, save=True)
```
