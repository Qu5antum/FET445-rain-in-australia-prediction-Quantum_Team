# Rain in Australia — Yağış Tahmini Projesi

## Ders

Bu proje **FET445 Veri Madenciliği** dersi için hazırlanmıştır.

## Ekip

**Quantum Team**

## Katılımcılar

- Yerassyl Khan Akhmetov
- Batuhan Meral
- Hamza Bayır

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