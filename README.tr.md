# Syphon Filter: Dark Mirror - PC sürümü (statik yeniden derleme)

PSP oyunu *Syphon Filter: Dark Mirror*'ın (ABD sürümü, `UCUS98641`) resmî olmayan Windows sürümü.
Oyunun PSP kodu önceden C++'a çevrilir ve PSP sisteminin yerini tutan küçük bir katman üzerinde, Vulkan ile çalışır.
Remaster değildir: oyun özgün hâli gibi görünür ve oynanır.

[English](README.md)

> **Beta.** Otomatik testimizde bütün görevler açılıyor, ama oyun henüz baştan sona oynanıp denenmedi. Kayıtlarını yedekle.

> **Oyunun kendi kopyan gerekir.** Burada ISO, oyun verisi ya da Sony yazılımı yoktur, bulmana da yardım edemeyiz.

## Özellikler

- PSP'nin özgün çözünürlüğünden 4K'ya kadar, pencere ya da tam ekran
- Klavye ve fare ya da gamepad için modern kontroller, istersen özgün PSP kontrolleri
- Fare ve gamepad için kapatılabilen nişan yardımı
- Kullandığın aygıta göre değişen tuş simgeleri: klavye, Xbox, PlayStation
- Ara sahne videoları ve oyun içi konuşmalar
- ISO'ya dokunmadan oyun dosyalarını değiştiren `mods` klasörü
- İsteğe bağlı Discord durumu
- Türkçe ve İngilizce launcher

## Oynamak

64 bit Windows 10 ya da 11 ve Vulkan destekleyen, sürücüsü güncel bir ekran kartı gerekir.

1. **Releases** sayfasından `.zip` dosyasını indir, tamamını bir klasöre çıkar.
2. `sf_dark_mirror.exe` dosyasını aç.
3. "Oyunun ISO Dosyasını Seç" düğmesine bas, kendi ABD (`UCUS98641`) ISO'nu göster. Yalnız okunur, değişmez.
4. Çözünürlüğü ve kontrolleri seçip oyunu başlat.

Dosya imzalı olmadığı için Windows "bilinmeyen yayıncı" uyarısı verebilir.

| Dosya ya da klasör | Ne işe yarar |
|---|---|
| `ms0` | Kayıtların, ilk açılışta oluşur. Yeni sürüme geçerken bunu taşı. |
| `sfdm_launcher.ini` | Ayarların. |
| `mods` | Yamalar. `mods/<ad>/` içindeki dosya, diskte aynı yoldaki dosyanın yerine geçer. |

Özgün oyun dosyası içeren yamaları paylaşma.

## Türkçe yama

Patriots Çeviri'nin (Dante) Türkçe yaması bu depoda ve indirmede yoktur, çünkü oyunun videolarını ve görsellerini içerir.

## Kaynaktan derlemek

Oyundan üretilen C++ kodu depoda **yoktur**, onu kendi ISO'ndan sen üretirsin. Komutlar: [README.md](README.md#build-from-source).
`generated/` klasörünü hiçbir zaman commit etme.

## Hata bildirmek

Yeni bir issue aç ve formu doldur: sürüm, görev, ne yaptığın, ekran görüntüsü. ISO ya da oyun dosyası ekleme.

## İletişim

Sorular için Discord: `hz.sago_` ya da [Patriots Çeviri sunucusu](https://discord.gg/acQQ8VuuPd). Hataları lütfen issue olarak bildir, böylece herkes görebilir.

## Teşekkür

Portu test edip hataları bulmama yardım eden whitecrow24'e (Discord) teşekkürler.

## Lisans

Bu proje için yazılan kod [MIT](LICENSE) lisanslıdır. `runtime/psp-hle/src/audio_hle.cpp` LGPL-2.1 (ve sonrası) lisanslı ATRAC3/ATRAC3+ tabloları içerir ve o lisansla dağıtılır. Bkz. [THIRD_PARTY.md](THIRD_PARTY.md).

*Syphon Filter* ve *PlayStation*, Sony Interactive Entertainment markalarıdır. Projenin Sony ya da Bend Studio ile ilgisi yoktur.
