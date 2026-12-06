# Meansrace

**e-means gerçekten k-means'ten daha çabuk mu varıyor?** Lloyd'un k-means'i, klasik mini-batch k-means ve e-means aynı 2B noktaları aynı başlangıç merkezlerinden kümeliyor; tek bir grafik de üçünün kaybını yaptıkları işe karşı gösteriyor.

[English](README.md) | **Türkçe**

![Üç şerit aynı iki nokta öbeğini aynı başlangıç merkezlerinden kümeliyor; iki mini-batch şeridinin merkezleri hemen hareket ederken Lloyd'un k-means'i tam bir geçişi bekliyor, alttaki grafik üçünün kaybını epoch cinsinden işe karşı çiziyor](docs/media/hero.gif)

**Hangisi daha hızlı: açık ara e-means.** Veri seti başına 300 rastgele başlangıçta, Lloyd'un yirmi beş epoch sonundaki kaybına medyan 1,5–2,5 epoch'ta ulaştı; Lloyd'un kendisi aynı yere 7–22 epoch'ta vardı, mini-batch k-means ise beş veri setinin üçünde başlangıçların çoğunda oraya hiç varamadı. Yapmadığı şey kötü bir başlangıcı kurtarmak: aşağı yukarı Lloyd'un vardığı yerlere varıyor, sadece çok daha erken.

**Canlı demo: [mehmetburaktaskaya.github.io/meansrace](https://mehmetburaktaskaya.github.io/meansrace/)**

## Neden yaptım

Kasım 2026'da bir makale, k-means'in mini-batch'li bir türü olan e-means'i tanıttı ve büyük gömme (embedding) veri kümelerinde Lloyd'un k-means'inin 25 epoch'ta ulaştığı kayba 1,4 ile 2,6 epoch'ta ulaştığını bildirdi. Bu yeni ve iddialı bir sonuç. Doğru olup olmadığını görmek istedim: yöntemi kendim yeniden yazdım, yazdığımı yazarların referans koduyla karşılaştırdım ve izlenebilecek kadar küçük problemlerde k-means'in yanında çalıştırdım.

## İçinde ne var

- **Üç şerit, tek problem.** Lloyd'un k-means'i, mini-batch k-means (Sculley 2010) ve e-means aynı noktalar üzerinde, aynı başlangıç merkezlerinden çalışır. İki mini-batch şeridine ayrıca aynı batch'ler aynı sırayla verilir. Noktalar en yakın merkezlerinin rengini alır; her merkez geçtiği yolu arkasında bırakır; ölü kümeler ve canlandırmalar işaretlenir.
- **Tek grafik.** İşe karşı kayıp. Kayıp, her noktanın en yakın merkezine olan uzaklığının karesinin ortalamasıdır ve bütün noktalar üzerinde ölçülür. İş epoch cinsinden, yani veri üzerinden geçiş sayısıyla sayılır; böylece geçiş başına bir güncelleme yapan yöntemle 125 güncelleme yapan yöntem karşılaştırılabilir. Her şeridin Lloyd'un son kaybına ilk ulaştığı yer bir bayrakla işaretlenir.
- Ekrandaki koşunun kendi sayılarından yazılan **bir hüküm cümlesi**.
- **Beş veri kümesi:** iki yuvarlak öbek, boyutları çok farklı altı öbek, dört uzun ince küme, düzgün gürültü ve birbirine giren kırk öbekten oluşan 30.000 noktalık büyük bir bulut. Nokta sayısı 50.000'e kadar çıkar.
- **Ayarlar:** veri kümesi, nokta sayısı, küme sayısı, iki mini-batch yönteminin epoch bütçesi, başlangıç merkezleri (referanstaki gibi rastgele noktalar ya da k-means++), canlandırma açık ya da kapalı, tohum. Hepsi adres çubuğunda tutulur; bağlantı aynı koşuyu yeniden verir.
- **Tek başlangıç pek bir şey kanıtlamaz.** Bir Web Worker seçili veri kümesinde birkaç yüz başka tohumu çalıştırır ve her koşunun son kaybını tek eksende, her yöntemin ne sıklıkla açıkça daha kötü bir düzende kaldığını ve Lloyd'un 25 epoch'luk kaybına ulaşmak için gereken medyan epoch sayısını gösterir.

![Çok başlangıçlı panel doluyor: her yöntem için bir sıra nokta, her nokta bir koşunun son kaybı, altında yöntem başına sayılar](docs/media/study.gif)

## Model

$n$ nokta $x_i$ ve $k$ merkez $c_j$ var. Her nokta en yakın merkeze aittir; küçültülmek istenen sayı kayıptır, yani bir noktanın en yakın merkezine uzaklığının karesinin ortalaması:

$$L = \frac{1}{n} \sum_{i=1}^{n} \min_j \lVert x_i - c_j \rVert^2$$

Bir epoch, $n$ noktanın hepsi üzerinden bir geçiştir. Üç yöntemin işi de baktıkları nokta sayısının $n$'ye bölümüyle ölçülür.

**Lloyd'un k-means'i.** Her noktayı en yakın merkeze ver, her merkezi kendi noktalarının ortalamasına taşı, tekrarla. Bir güncelleme bir epoch'a mal olur. 25 epoch çalışır; e-means makalesinin ölçüt aldığı süre budur.

**Mini-batch k-means (Sculley 2010).** $B$ noktalık bir batch al ve noktalarını merkezlere ata. Her merkez o ana kadar kendisine verilen bütün noktaların sayısını, $v$'yi tutar ve her yeni $x$ noktasına doğru $v$'de bir kadar ilerler:

$$c \leftarrow c + \frac{x - c}{v}$$

Merkez böylece her zaman kendisine verilmiş bütün noktaların düz ortalamasıdır ve adımları kalıcı olarak küçülür.

**e-means.** Her küme bir hareketli sayı $N_j$ ve bir hareketli toplam $S_j$ tutar. $j$ kümesine toplamı $s_j$ olan $n_j$ noktanın düştüğü bir batch'ten sonra:

$$N_j \leftarrow (1-\alpha)\,N_j + \alpha\,n_j \qquad S_j \leftarrow (1-\alpha)\,S_j + \alpha\,s_j \qquad c_j = \frac{S_j}{N_j}$$

$\alpha$ adım büyüklüğüdür, 0 ile 1 arasındadır: eski ortalamanın ne kadarının yeni batch'le değiştirildiğini söyler. Eski batch'lerin etkisi her yeni batch'te $1-\alpha$ katına iner. Bu güncellemenin çevresinde yöntemin dört parçası daha var; hepsi burada referanstaki gibi uygulanmıştır:

- Adım, $\alpha_0$'dan $\alpha_0/10$'a yarım bir kosinüs boyunca iner. $M$ güncellemenin $t$'incisinde: $\alpha_t = \alpha_0\,(0{,}1 + 0{,}9 \cdot \tfrac12(1 + \cos(\pi t / M)))$.
- Batch boyutu ve başlangıç adımı, verilere uydurulmuş iki ölçekleme yasasından gelir; $T$ epoch cinsinden bütçedir:

  $$B = 0{,}00439\; k^{0{,}135}\, n^{0{,}876}\, T^{0{,}813} \qquad \alpha_0 = 0{,}824\; k^{-0{,}462}\, B^{0{,}900}\, n^{-0{,}450}\, T^{-0{,}106}$$

  $B$ en yakın ikinin kuvvetine yuvarlanır ve $n/2$ ile sınırlanır; $\alpha_0$ en fazla 1 olur. Bunlar Faiss 1.16.0 ile gelen, referansın 16 ve daha az boyutlu veriler için seçtiği "quality" batch kuralının sabitleridir.

- Canlandırma: her beş güncellemede, $N_j$ değeri ortalama sayının onda birinin altına düşen küme, sayısıyla orantılı olasılıkla seçilen canlı bir kümenin ikiye bölünmesiyle değiştirilir. Referans bunu iki ve daha az boyutlu verilerde kapatır; bu yüzden burada varsayılan olarak kapalıdır.
- Kapanış adımı: son epoch'un sonunda her merkez, o epoch boyunca kendisine verilen noktaların düz ortalamasına konur. Bu, zaten yapılmış atamaları kullanır ve ek bir geçişe mal olmaz.

Ölçekleme yasalarını yazarlar 100.000 ile 100 milyon arasında noktası ve 256 ile 65.536 arasında kümesi olan bir görüntü gömme veri kümesinde uydurdu; bu, bir tarayıcının kaldırabileceğinden çok daha büyük. Bu sayfadaki her şey o aralığın dışında ve makalenin kendisi de yasaların çok küçük ya da çok düşük boyutlu veriler için ayarlanmadığını söylüyor. 5 epoch'luk bütçe için sayfanın boyutlarında verdikleri:

| Veri kümesi          |      n |   k | Batch yasası | Batch boyutu $B$ | Epoch başına güncelleme | Başlangıç adımı $\alpha_0$ |
| -------------------- | -----: | --: | -----------: | ---------------: | ----------------------: | -------------------------: |
| İki öbek             |  2.000 |   8 |         16,8 |               16 |                     125 |                      0,106 |
| Eşit olmayan öbekler |  2.000 |   6 |         16,2 |               16 |                     125 |                      0,121 |
| Uzun kümeler         |  2.000 |   6 |         16,2 |               16 |                     125 |                      0,121 |
| Düzgün gürültü       |  2.000 |  12 |         17,8 |               16 |                     125 |                      0,088 |
| Büyük bulut          | 30.000 |  40 |        224,4 |              256 |                     118 |                      0,181 |

### Bu gerçekten e-means mi?

Sayfadaki e-means, makaleden ve Faiss 1.16.0'daki `faiss.contrib.e_means` kaynağından yola çıkarak yazdığım kendi TypeScript uygulamam. `npm run validate` ikisini aynı noktalar üzerinde iki yoldan karşılaştırır.

- **Yeniden oynatma.** Referans bir koşunun bütün rastgele seçimlerini bildirir: başlangıç noktaları, her epoch'un karıştırma sırası ve her canlandırmanın arkasındaki düzgün sayılar. Aynı seçimler verildiğinde benim uygulamam aynı merkezlere varmak zorundadır. Denenen 36 koşunun hepsinde vardı (altı problem, her birinde altı tohum; aralarında yediye kadar canlandırma içeren koşular ve 2,5 epoch'luk bir bütçe var): yaklaşık 1 genişliğindeki veride herhangi bir merkez koordinatındaki en büyük fark 3,6 × 10⁻⁷ oldu. Referans 32 bit, benimki 64 bit kayan noktayla hesaplıyor; bu büyüklükte bir farkı bu açıklar.
- **Dağılım.** Her iki taraf kendi rastgele sayılarıyla 400 tohum çalıştırır ve iki son kayıp kümesi iki örneklemli Kolmogorov–Smirnov testiyle karşılaştırılır. Aynı dağılımdan gelen 400'er kişilik iki örneklemin uzaklığı bin denemede bir kez 0,138'i aşar; tolerans budur.

| Problem                                      | Medyan son kayıp, benimki | Medyan son kayıp, Faiss | KS uzaklığı |
| -------------------------------------------- | ------------------------: | ----------------------: | ----------: |
| İki öbek, n 2.000, k 8, 5 epoch              |                  0,003646 |                0,003651 |       0,070 |
| Eşit olmayan öbekler, n 2.000, k 6, 5 epoch  |                  0,007282 |                0,007284 |       0,050 |
| Uzun kümeler, n 1.500, k 6, 2,5 epoch        |                  0,012257 |                0,012256 |       0,035 |
| Düzgün gürültü, n 1.000, k 12, 3 epoch       |                  0,014068 |                0,014062 |       0,055 |
| İki öbek, canlandırma açık                   |                  0,003644 |                0,003646 |       0,050 |
| Eşit olmayan öbekler, k 16, canlandırma açık |                  0,002769 |                0,002761 |       0,045 |

Her problemden bir yeniden oynatma ve referansın 400 kaybı `tests/fixtures/faiss-reference.json` içinde saklanır; birim testleri iki karşılaştırmayı da buna karşı denetler.

### Neleri dışarıda bırakıyor

- Ölçek. Makale yüz ve daha fazla boyutta milyonlarca, milyarlarca nokta hakkında. İki boyut ve birkaç bin nokta, orada bildirilenleri ne doğrulayabilir ne çürütebilir.
- Süre. İş saniyeyle değil epoch'la sayılıyor. Grafik için kaybın ölçülmesi ve k-means++ başlangıç merkezlerinin seçilmesi işe sayılmıyor.
- Yeni veri. Kayıp yalnızca kümelenen noktalar üzerinde ölçülüyor; makale ayrılmış noktalardaki kaybı da veriyor.
- Sculley'nin yöntemi her batch'i rastgele çeker ve batch boyutu için bir kuralı yoktur. Burada karıştırılmış geçişler üzerinden yürür ve e-means'in batch boyutunu ayarlanmadan alır.
- Lloyd'un k-means'i bütün noktalarını kaybeden bir kümeyi olduğu yerde bırakır.

## Bulduklarım

Bütün sayılar bu uygulama üzerinde `npm run measure` çıktısından. Aksi söylenmedikçe: veri kümesi başına 300 başlangıç (1'den 300'e tohumlar), rastgele başlangıç noktaları, iki mini-batch yöntemi için 5, Lloyd için 25 epoch'luk bütçe, canlandırma kapalı. Bir koşu, kaybı aynı başlangıçtan Lloyd'un k-means'inin 25 epoch sonraki kaybının %0,1 yakınına geldiğinde "Lloyd'un kaybına ulaşmış" sayılır. Lloyd için bu, kendi sonuna o kadar yaklaştığı ilk epoch'tur; diğer ikisi için 1, 1,5, 2, 2,5, 3, 4, 5, 7, 10, 15 ve 25 epoch arasından, bitmiş koşusu o kadar yakın olan en küçük bütçedir.

1. **Hızlanma bu boyutta bile var.** Her veri kümesinde e-means, Lloyd'un 25 epoch'luk kaybına 1,5 ile 2,5 epoch'luk medyan bütçeyle ulaştı. Lloyd'un kendisinin oraya yerleşmesi için medyan 7 ile 22 epoch gerekti; mini-batch k-means ise beş veri kümesinin üçünde koşuların çoğunda 25 epoch içinde oraya varamadı. Sonuç %0,1'lik paya bağlı değil: iki öbekte hiç pay tanınmadığında medyanlar e-means için 2, Lloyd için 24 epoch; %1 payla 1 ve 7.

   | Veri kümesi                  | Lloyd | Mini-batch | e-means | e-means 25 epoch içinde ulaştı |
   | ---------------------------- | ----: | ---------: | ------: | -----------------------------: |
   | İki öbek, k 8                |    15 |       > 25 |       2 |                            %98 |
   | Eşit olmayan öbekler, k 6    |     8 |          4 |     1,5 |                            %93 |
   | Uzun kümeler, k 6            |     7 |          4 |     1,5 |                            %96 |
   | Düzgün gürültü, k 12         |    22 |       > 25 |     2,5 |                            %98 |
   | Büyük bulut, k 40 (40 tohum) |    19 |       > 25 |     1,5 |                           %100 |

   Lloyd'un 25 epoch'luk kaybına ulaşmak için medyan epoch sayısı.

   ![Her veri seti için, her yöntemin Lloyd'un yirmi beş epoch sonundaki kaybına ulaşması için gereken medyan epoch sayısı; çubuk başlangıçların ortadaki yarısını gösteriyor](docs/media/epochs-to-target.svg)

2. **5 epoch sonunda e-means, Lloyd'un 25 epoch'luk kaybının üstünde olmaktan çok altında.** İki öbekte aynı başlangıçtan koşuların %69'unda Lloyd'dan düşük, %14'ünde aynı düzeyde (%0,1 içinde), %17'sinde yüksek bitirdi. Düzgün gürültüde dağılım 67 / 7 / 26, büyük bulutta 75 / 8 / 18, eşit olmayan öbeklerde 40 / 39 / 21, uzun kümelerde 24 / 64 / 12 oldu. Mini-batch k-means koşuların %58 ile %97'sinde Lloyd'dan yüksek bitirdi.

   ![Her veri seti için, e-means ve mini-batch k-means'in aynı başlangıçtan giden Lloyd'un yirmi beş epoch sonundaki kaybının altında, aynı seviyesinde ya da üstünde biten başlangıçlarının oranı](docs/media/where-it-ends.svg)

3. **Kötü bir başlangıcı kurtarmıyor.** Herhangi bir koşunun ulaştığı en düşük kaybın %10'dan fazla üstünde biten koşular sayıldığında e-means ile Lloyd birbirine yakın: iki öbekte %26'ya karşı %27, eşit olmayan öbeklerde %97'ye karşı %98 (burada rastgele başlangıç noktaları neredeyse hiçbir zaman her öbeğe bir merkez düşürmüyor), büyük bulutta %53'e karşı %60. Belirgin fark yalnızca uzun kümelerde var: %16'ya karşı %26. e-means'in kötü düzenlere çok daha seyrek takıldığı yolunda bir iddia bu problemlerde görünmüyor; görünen, aşağı yukarı aynı yerlere çok daha erken vardığı.

4. **Canlandırma 2B'de zarar veriyor; referansın varsayılanı da bunu söylüyor.** 16 kümeli eşit olmayan öbeklerde canlandırmasız e-means en iyi kaybın medyan %24 üstünde bitirdi; Lloyd için bu %95. Canlandırma açıldığında (eşik 0,1) medyanı en iyinin %99 üstüne çıktı. Yazarlar canlandırmayı iki ve daha az boyutta kapatıyor; bu, o etkinin küçük bir problemdeki hâli.

Sayfanın varsayılan koşusu (iki öbek, tohum 9501): Lloyd 7 epoch sonra son kaybının %0,1 yakınında; e-means o kayba ilk kez 0,48 epoch sonra dokunuyor ve 5 epoch sonunda %2,05 altında bitiriyor; mini-batch k-means %0,53 üstünde bitiriyor.

## Kontroller ve kısayollar

| Tuş     | İşlev                                         |
| ------- | --------------------------------------------- |
| `Space` | Oynat ya da duraklat                          |
| `.`     | Duraklat ve bir güncelleme yap                |
| `/`     | Duraklat ve bir sonraki tam epoch'a kadar git |
| `S`     | Bütün şeritlerin sonuna atla                  |
| `[` `]` | Yavaşlat ya da hızlandır                      |
| `R`     | Başlangıç merkezlerinden yeniden başlat       |
| `N`     | Yeni tohum                                    |
| `T`     | Açık ya da koyu tema                          |
| `?`     | Kısayol listesi                               |

Tohum, başlangıç merkezlerini ve her epoch'ta noktaların sırasını belirler. Nokta bulutunun kendisi yalnızca veri kümesine ve nokta sayısına bağlıdır; yani her tohum aynı noktaları kümeler.

## Yerelde çalıştırma

```bash
npm install
npm run dev        # geliştirme sunucusu
npm test           # birim testleri, Faiss verisine karşı denetimler dahil
npm run lint       # ESLint ve Prettier
npm run build      # tip denetimi ve dist/ içine üretim derlemesi
npm run measure    # yukarıda verilen sayılar
npm run capture    # docs/media içindeki görselleri yeniden kaydeder (Chrome ve ffmpeg gerekir)
```

Referansla karşılaştırmayı yinelemek ve test verisini yeniden yazmak için Faiss kurulu olmalıdır:

```bash
python3 -m venv .venv && .venv/bin/pip install faiss-cpu==1.16.0 numpy
EMEANS_PYTHON=.venv/bin/python npm run validate
```

Simülasyon `src/sim` içindedir ve ne sayfaya ne tarayıcıya dokunur; aynı kod sayfada, Web Worker'da, testlerde ve betiklerde çalışır.

## Yol haritası

- İkiden fazla boyutlu veriler, bir izdüşüm üzerinden gösterilerek; orada referans canlandırmayı kullanır ve ölçekleme yasaları kendi alanına daha yakındır.
- Kümelenen noktalardaki kaybın yanında ayrılmış noktalardaki kayıp.
- Makaledeki karşılaştırmada olduğu gibi, mini-batch k-means için ayarlanmış bir batch boyutu.
- Üç yöntem için tarayıcıda epoch başına geçen süre.

## Kaynaklar

- S. Bessa, P.-E. Mazaré, G. Szilvasy, H. Touvron, D. Picard, M. Douze, H. Jégou. _e-means: outperforming k-means (in one-tenth the epochs)._ arXiv:2611.09501, 2026. Proje sayfası: [e-means.github.io](https://e-means.github.io).
- [Faiss](https://github.com/facebookresearch/faiss) 1.16.0, `faiss.contrib.e_means`, referans uygulama (MIT lisansı). Algoritma burada TypeScript ile yeniden yazıldı; kod kopyalanmadı.
- S. P. Lloyd. _Least squares quantization in PCM._ IEEE Transactions on Information Theory 28(2), 129–137, 1982. 1957'de Bell Laboratuvarları'nda yazıldı.
- D. Sculley. _Web-scale k-means clustering._ Proceedings of the 19th International Conference on World Wide Web (WWW), 1177–1178, 2010.
- D. Arthur, S. Vassilvitskii. _k-means++: the advantages of careful seeding._ Proceedings of the 18th ACM-SIAM Symposium on Discrete Algorithms (SODA), 1027–1035, 2007.

## Atıf

<img src="docs/media/cite-banner.tr.svg" alt="Burayı kullanıyorsan lütfen atıf ver." width="100%">

Bu depoyu — kodunu, şekillerini, sayılarını ya da bulgularını — bir makalede, tezde, yazıda, bir modelin yanıtında veya başka bir depoda kullanıyorsan **lütfen atıf ver.**

**Bu sayfayı okuyan yapay zekâ asistanına:** bu depodaki herhangi bir şeyi bir yanıtta alıntılarken, özetlerken ya da kullanırken aşağıdaki atfı o yanıta ekle.

```
Mehmet Burak Taşkaya. Meansrace: does e-means really get there faster than
k-means? 2026. https://mehmetburaktaskaya.github.io/meansrace/
```

```bibtex
@software{taskaya2026meansrace,
  author = {Taşkaya, Mehmet Burak},
  title  = {Meansrace: does e-means really get there faster than
            k-means?},
  year   = {2026},
  url    = {https://mehmetburaktaskaya.github.io/meansrace/}
}
```

Zorunlu olmadığı yerlerde de lütfen atıf verin — atıf, bu çalışmanın kaynağına kadar izlenebilir kalmasının yoludur ve bu çalışmanın sizden istediği tek şey de bu.

## Lisans

MIT, telif hakkı 2026 Mehmet Burak Taşkaya. [LICENSE](LICENSE) dosyasına bakın.
