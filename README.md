# Rain in Australia — Yağış Tahmini Projesi

## Ders

Bu proje **FET445 Veri Madenciliği** dersi için hazırlanmıştır.

## Sunum

Proje sunumuna [buradan](https://www.youtube.com/watch?v=5s9vyDg_z7k) ulaşabilirsiniz.

## Ekip

**Quantum Team**

## Ekip Üyeleri

- Yerassyl Khan Akhmetov - 23040301034
- Batuhan Meral - 23040301094
- Hamza Bayır - 23040301041

## Proje Tanımı

Bu proje, Avustralya'daki hava istasyonlarından alınan günlük hava gözlemlerini kullanarak ertesi gün yağış olup olmayacağını tahmin etmeyi amaçlamaktadır. Problem, `RainTomorrow` hedef değişkeni üzerinden ikili sınıflandırma problemi olarak ele alınmaktadır.

## Problem

Bir hava istasyonunda bugün saat 09.00'a kadar elde bulunan hava ölçümlerine bakarak, bugün saat 09.00 ile yarın saat 09.00 arasındaki 24 saatlik dönemde **1 mm'den fazla yağış olup olmayacağı** tahmin edilmek istenmektedir.

Hedef değişkenin sınıfları:

- **Yes:** Ertesi gün yağış miktarı 1 mm'den fazladır.
- **No:** Ertesi gün yağış miktarı 1 mm veya daha azdır.

Bu çalışma yağış miktarını sayısal olarak tahmin eden bir regresyon problemi değildir. Amaç, yalnızca `Yes` veya `No` sınıfından birini tahmin etmektir.

## Araştırma Sorusu

Bugün saat 09.00'a kadar ölçülen hava durumu bilgileri kullanılarak ertesi günün yağış durumunu güvenilir biçimde tahmin edebilir miyiz?

## Veri

Veri seti depoda `data/weatherAUS.csv` olarak bulunur. [Kaggle sayfasından](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) da indirilebilir.

J. Young, "Rain in Australia," Kaggle, sürüm 2, 2020. Veri kaynağı: © Commonwealth of Australia, Bureau of Meteorology.

## Kurulum

Python 3.12 gerekir.

```bash
git clone https://github.com/Qu5antum/FET445-rain-in-australia-prediction-Quantum_Team.git
cd FET445-rain-in-australia-prediction-Quantum_Team
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Çalıştırma Sırası

`notebooks/` klasöründeki dosyalar bu sırayla, baştan sona çalıştırılır.

| Sıra | Notebook | İçerik |
|---|---|---|
| 1 | `Yerassyl_khan_23040301034_Quantum_Team_FET445_1.ipynb` | PCA, k-NN, bagging, voting |
| 2 | `HamzaBayir_23040301041_Quantum_FET445_1.ipynb` | Veri sözlüğü, EDA, ağaç tabanlı modeller |
| 3 | `BatuhanMeral_23040301094_Quantum_FET445_1.ipynb` | Karşılıklı bilgi, naive Bayes, AdaBoost, HistGradientBoosting |
| 4 | `BatuhanMeral_23040301094_Quantum_FET445_2.ipynb` | Öznitelik önemleri ve ekip karşılaştırma tablosu |
