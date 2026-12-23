# Low Light Image Enhancement — Yol Haritası

Bilgisayarlı görü dersi term projesi. Bu dosya hem proje planı hem de Claude Code için çalışma talimatıdır.

## Proje özeti

**Amaç:** Karanlıkta çekilmiş fotoğrafları aydınlatan, kendi tasarladığımız iki yöntemi yazmak ve karşılaştırmak.

- **v1 — Klasik pipeline:** Öğrenme yok. Renk uzayı ayırma, eğri ile aydınlatma, yerel kontrast, gürültü bastırma.
- **v2 — Küçük öğrenen model:** Küçük bir U-Net, LOL veri setinin karanlık/aydınlık çiftleriyle eğitilir.
- **Baseline'lar:** Hiçbir şey yapmama (identity), gamma, CLAHE.

**Hedef rekabet etmek değil.** Kendi yöntemimizi sıfırdan yazıp aynı ölçümle baseline'larla dürüstçe karşılaştırmak yeterli. İyi ya da kötü çıkması fark etmez, nedenini açıklayabilmek önemli.

## Çalışma kuralları (Claude Code için)

1. **Kullanıcı bu konuya yabancı.** Her adımda ne yaptığını ve nedenini 2-4 cümleyle açıkla. **Dil:** Sohbetteki açıklamalar Türkçe; projenin içindeki her şey İngilizce (kod yorumları, değişken/fonksiyon adları, grafik başlık/etiketleri, dosya adları, CSV sütun başlıkları, log mesajları, README.md, PROGRESS.md ve commit mesajları). Kod yorumları açıklayıcı olsun. (PROGRESS.md'nin bu kuraldan önce yazılmış Türkçe girdileri olduğu gibi kalır.)
2. **Fazları sırayla ilerle.** Bir faz bitince dur: ne yapıldığını özetle, "bitti sayılır" kriterlerinin karşılandığını göster, kullanıcıdan onay bekle. Onay almadan sonraki faza geçme.
3. **İlerlemeyi takip et.** Her faz sonunda bu dosyadaki kutuları işaretle (`[ ]` → `[x]`) ve `PROGRESS.md` dosyasına tarihli kısa bir not ekle (ne yapıldı, ne çıktı, açık sorun var mı).
4. **Test setine (eval15) sadece son değerlendirmede bak.** Parametre seçimi ve ayarlar doğrulama kümesinde (val) yapılır.
5. **Tekrarlanabilirlik:** Rastgelelik olan her yerde sabit seed kullan (`seed=42`). Tüm ayarlar komut satırı argümanı ya da tek bir config dosyasından gelsin, kodun içine gömülmesin.
6. **Donanım:** Makine bir laptop, güçlü GPU yok. PyTorch'un CPU sürümünü kur, modelleri küçük tut. Süre ölçmeden uzun eğitim başlatma.
7. **Her faz sonunda `git commit`** (ilk fazda `git init`). Mesajlar kısa ve Türkçe olabilir.
8. **Büyük dosyaları (veri seti, model ağırlıkları, sonuç görselleri) git'e ekleme.** `.gitignore` kullan.
9. Emin olmadığın bir karar (kütüphane seçimi, parametre aralığı) varsa varsayım yapıp ilerlemek yerine kullanıcıya sor.
10. Çalıştırdığın hiçbir şeyin sonucunu uydurma. Hata çıkarsa olduğu gibi raporla.

## Klasör yapısı

```
lowlight/
├── ROADMAP.md
├── PROGRESS.md
├── data/
│   └── LOL/
│       ├── our485/{low,high}/     # eğitim (val buradan ayrılır)
│       └── eval15/{low,high}/     # test (en sonda kullanılır)
├── src/
│   ├── dataset.py
│   ├── metrics.py
│   ├── methods/
│   │   ├── baselines.py           # identity, gamma, clahe
│   │   ├── v1_classical.py
│   │   └── v2_unet.py
│   └── train_v2.py
├── scripts/
│   ├── check_data.py
│   ├── evaluate.py
│   └── make_figures.py
├── configs/
├── results/                       # tablolar, görseller, loglar
└── checkpoints/                   # v2 ağırlıkları
```

---

## Faz 0 — Ortam

**Amaç:** Her şeyin kurulduğu ve çalıştığı temiz bir proje klasörü.

**Yapılacaklar**
- [x] `git init`, `.gitignore` (data/, checkpoints/, venv/, results/ içindeki büyük dosyalar)
- [x] Python venv, kurulum: `numpy`, `opencv-python`, `scikit-image`, `matplotlib`, `tqdm`, `pandas`
- [x] PyTorch **CPU** sürümü (pytorch.org seçicisindeki güncel komutla)
- [x] Donanım kontrolü: CPU çekirdek sayısı, RAM, GPU var mı (`torch.cuda.is_available()`) — sonucu `PROGRESS.md`'ye yaz
- [x] Klasör yapısını oluştur

**Bitti sayılır:** `python -c "import torch, cv2, skimage"` hatasız çalışıyor, donanım bilgisi yazıldı.

## Faz 1 — Veri

**Amaç:** LOL v1 veri setini yerleştirmek ve doğru okunduğunu görmek.

**Açıklama:** LOL, aynı sahnenin karanlık (`low`) ve aydınlık (`high`) halinden oluşan 485 eğitim + 15 test çifti içerir. Görüntüler 600×400.

**Yapılacaklar**
- [x] Veriyi `data/LOL/` altına yerleştir (indirmeyi kullanıcı yapar ya da Claude Code erişebiliyorsa birlikte)
- [x] `scripts/check_data.py`: birkaç low/high çiftini yan yana çizip `results/data_check.png` olarak kaydet
- [x] Dosya sayılarını ve boyutları doğrula (485 + 15 çift, 600×400)
- [x] Eğitim setinden sabit seed ile **50 çiftlik doğrulama (val) kümesi** ayır ve dosya listesini `data/splits.json` olarak kaydet

**Bitti sayılır:** `data_check.png` doğru çiftleri gösteriyor, `splits.json` var (435 train / 50 val), test seti dokunulmamış.

## Faz 2 — Ölçüm hattı ve baseline'lar

**Amaç:** Tüm yöntemlerin aynı koşulda ölçüldüğü tek bir hat. Bunu yöntemlerden önce kurmak, sonradan eklenen her yöntemin kolayca karşılaştırılmasını sağlar.

**Açıklama:** PSNR ve SSIM, sonucun "doğru" aydınlık görüntüye ne kadar yakın olduğunu ölçer (yüksek = iyi). Parlaklığı yükselten bir yöntem otomatik olarak daha iyi olmaz, bu yüzden "hiçbir şey yapmama" baseline'ı da gerekir.

**Yapılacaklar**
- [x] `src/metrics.py`: PSNR ve SSIM (RGB, [0,1] aralığında, aynı fonksiyon her yerde kullanılacak)
- [x] `src/methods/baselines.py`: `identity`, `gamma` (sabit γ), `clahe` (Lab `L` kanalında)
- [x] Ortak arayüz: her yöntem `enhance(image: np.ndarray) -> np.ndarray` fonksiyonu (giriş/çıkış float32, [0,1], HWC, RGB)
- [x] `scripts/evaluate.py --method NAME --split val|test`: sonuç görsellerini `results/NAME/` altına yazar, görüntü başına PSNR/SSIM'i `results/NAME_metrics.csv`'ye, ortalamayı konsola yazar
- [x] Baseline'ları **val** üzerinde ölç ve tablo üret

**Bitti sayılır:** Üç baseline val üzerinde ölçülmüş, tablo `results/` altında, her yöntem tek komutla çalışıyor.

## Faz 3 — v1: klasik pipeline

**Amaç:** Öğrenme içermeyen, kendi tasarladığımız aydınlatma yöntemi.

**Pipeline**
1. RGB → Lab (ya da HSV) dönüşümü; yalnızca parlaklık kanalı (`L` veya `V`) işlenir
2. **Eğri ile aydınlatma:** gamma düzeltmesi

$$y = x^{\gamma}, \quad 0 < \gamma < 1, \; x \in [0,1]$$

   $\gamma$ küçüldükçe karanlık bölgeler daha çok açılır. İki varyant dene: sabit $\gamma$ ve görüntünün ortalama parlaklığına göre otomatik seçilen $\gamma$ (görüntü ne kadar karanlıksa o kadar küçük)
3. **Yerel kontrast:** CLAHE (clip limit ve tile boyutu parametre)
4. **Gürültü bastırma:** bilateral filtre ya da non-local means (kenarları koruyarak). Aydınlatmadan önce mi sonra mı uygulanacağını **denemeyle** belirle
5. Parlaklık kanalını renk kanallarıyla birleştir, RGB'ye dön

**Yapılacaklar**
- [x] `src/methods/v1_classical.py`: yukarıdaki adımlar, her adım açılıp kapanabilen parametre ile
- [x] Parametre taraması **sadece val kümesinde** (γ, CLAHE ayarı, denoise gücü). Sonuçları tablo olarak sakla
- [x] **Ablation:** her adımı tek tek kapatıp PSNR/SSIM'e etkisini ölç. Hangi adım ne kadar fark yarattı?
- [x] En iyi ayarı `configs/v1.yaml` olarak kaydet

**Bitti sayılır:** v1 tek komutla çalışıyor, ablation tablosu var, en iyi ayar kaydedildi, val sonucu baseline'larla aynı tabloda.

## Faz 4 — v1 analizi (tam proje kontrol noktası)

**Amaç:** v1 ile elimizde tek başına savunulabilir bir proje olduğundan emin olmak.

**Yapılacaklar**
- [x] **Test seti (eval15) üzerinde bir kez** ölç: identity, gamma, CLAHE, v1 (v1_original, v1_fixed, v1_fixed_blotch — ana yöntem: v1_fixed_blotch)
- [x] `scripts/make_figures.py`: örnek görüntülerde karanlık / baseline'lar / v1 / hedef yan yana
- [x] En iyi ve **en kötü** üç örneği seç, neden öyle olduğunu kısaca yorumla (gürültü mü, patlama mı, renk kayması mı)
- [ ] Kendi çektiğimiz 3-5 karanlık fotoğrafta v1'i dene (isteğe bağlı, hedefi olmadığı için sadece görsel)

**Bitti sayılır:** Test tablosu ve görseller `results/` altında, `PROGRESS.md`'de v1 için kısa bir özet. **Burada duraklayıp kullanıcıya sor:** v2'ye geçelim mi?

## Faz 5 — v2 hazırlığı: eşli veri yükleyici

**Açıklama:** v2 eşli öğrenme yapar: model karanlık görüntüyü görür, aydınlık eşini hedef olarak alır. Küçük veri ve CPU nedeniyle tam görüntü yerine **rastgele kırpmalarla** eğitiriz.

**Yapılacaklar**
- [x] `src/dataset.py`: eşli yükleyici; **aynı** rastgele kırpmayı low ve high'a uygular (örn. 96×96), yatay/dikey çevirme ve 90° döndürme ile veri artırma
- [x] Val için kırpma yok, tam görüntü (ya da sabit merkez kırpma)
- [x] Hızlı doğrulama: bir batch'i çizip low/high kırpmalarının hizalı olduğunu göster

**Bitti sayılır:** Bir batch görselleştirilmiş ve hizalama doğru.

## Faz 6 — v2: model, loss ve eğitim

**Model:** Küçük U-Net (2-3 seviye kodlayıcı/çözücü, az filtre; hedef: yüz binlerle ifade edilen parametre). Parametre sayısını yazdır.

**Loss:**

$$\mathcal{L} = \mathcal{L}_1 + \lambda\,\bigl(1 - \mathrm{SSIM}\bigr)$$

$\mathcal{L}_1$ piksel farkını, SSIM terimi yapı ve kontrastı korur. $\lambda$ bir hiperparametredir.

**Yapılacaklar**
- [ ] `src/methods/v2_unet.py`: model; `enhance(image)` arayüzünü v1 ile aynı tut (tam görüntüyü ver, çıkış [0,1]'e kırpılsın)
- [ ] **Sağlamlık testi (sanity check):** modeli 4-8 görüntü üzerinde aşırı öğrenmeye zorla. Loss neredeyse sıfıra inmiyorsa kod hatalıdır, devam etme
- [ ] **Süre ölçümü:** 1 epoch kaç saniye sürüyor, kullanıcıya bildir ve toplam eğitim süresini tahmin et
- [ ] `src/train_v2.py`: Adam, doğrulama kaybını her epoch yazdır, **en iyi val** ağırlığını `checkpoints/` altına kaydet, erken durdurma (örn. 10 epoch iyileşme yoksa dur)
- [ ] Eğitim logunu `results/train_log.csv` olarak kaydet ve loss eğrisini çiz

**Bitti sayılır:** Sağlamlık testi geçti, eğitim tamamlandı, en iyi checkpoint kaydedildi, loss eğrisi var.

## Faz 7 — v2 değerlendirmesi ve karşılaştırma

**Yapılacaklar**
- [ ] v2'yi aynı `evaluate.py` ile val üzerinde ölç; ardından test (eval15) üzerinde **bir kez**
- [ ] **Ablation (en az biri):** SSIM terimi var/yok, ya da $\lambda$ için 2-3 değer, ya da model boyutu
- [ ] Nihai tablo: identity, gamma, CLAHE, v1, v2 (PSNR, SSIM, model boyutu / parametre sayısı, görüntü başına süre)
- [ ] Yan yana görseller ve v2'nin iyi/kötü örneklerine yorum (gürültü, renk kayması, aşırı yumuşatma)
- [ ] Dürüst sonuç: v2 v1'i geçti mi? Neden evet/hayır?

**Bitti sayılır:** Nihai tablo ve görseller hazır, yorumlar `PROGRESS.md`'de.

## Faz 8 — Rapor malzemesi

**Yapılacaklar**
- [ ] `README.md`: projenin amacı, kurulum, her yöntemi çalıştırma komutları
- [ ] Rapor için hazır paket: tablolar (CSV + biçimlendirilmiş), şekiller (`results/figures/`), ablation sonuçları
- [ ] Sınırlılıklar bölümü için not: küçük veri, 15 çiftlik test seti, CPU eğitimi, referans yöntemlerle kıyaslama yapılmadığı
- [ ] Tüm sonuçların tek komutla yeniden üretilebildiğini doğrula

**Bitti sayılır:** Temiz bir klasörde README'deki komutlarla sonuçlar yeniden üretilebiliyor.

---

## İsteğe bağlı eklemeler (zaman kalırsa)

- v1'e daha akıllı otomatik $\gamma$ seçimi ya da çok ölçekli (multi-scale) aydınlatma
- v2'de renk tutarlılığı için ek loss terimi
- LOL v2 ile ek eğitim verisi
- Kendi çektiğimiz karanlık fotoğraflarda niteliksel test
- Referanssız metrik (NIQE) eklemek

## Açık sorular (kullanıcıdan netleştirilecek)

- Hocanın proje yönergesi: "yöntem öner" mi, "yöntem incele" mi? Teslim formatı (rapor, sunum, kod)?
- Teslim tarihi veya ara kontrol noktası var mı?
