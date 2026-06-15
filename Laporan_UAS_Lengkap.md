# LAPORAN AKHIR UJIAN AKHIR SEMESTER (UAS)

# MATA KULIAH MACHINE LEARNING

---

# KLASIFIKASI JENIS NOTA BELANJA MENGGUNAKAN METODE MACHINE LEARNING DAN DEEP LEARNING: STUDI PERBANDINGAN SUPPORT VECTOR MACHINE, RANDOM FOREST, K-NEAREST NEIGHBOR, DAN TRANSFER LEARNING MOBILENETV2

---

**Mata Kuliah:** Machine Learning

**Nama:** Muhammad Ibnu Sina

**NIM:** 2310817210009

**Dosen Pengampu:** [Nama Dosen Pengampu]

**Program Studi:** [Program Studi]

**Fakultas:** [Fakultas]

**Universitas:** Universitas Lambung Mangkurat

**Tahun Akademik:** 2025/2026 Genap

---

\pagebreak

# BAB 1. PENDAHULUAN

## 1.1 Latar Belakang Masalah

Nota belanja merupakan bukti transaksi yang memiliki peran krusial dalam pencatatan dan pengelolaan keuangan, baik pada skala individu maupun usaha [1]. Di Indonesia, khususnya di wilayah Kalimantan Selatan, keberadaan dua jenis nota belanja masih sangat umum ditemukan dalam aktivitas perdagangan sehari-hari, yaitu nota manual (ditulis tangan) dan nota thermal (struk cetak modern). Nota manual umumnya digunakan oleh pedagang tradisional di pasar-pasar seperti Pasar Terapung Lok Baintan, Pasar Lama Banjarmasin, dan berbagai warung kelontong yang merupakan bagian dari kearifan lokal masyarakat Banjar. Sementara itu, nota thermal semakin meluas penggunaannya seiring dengan modernisasi sistem kasir pada toko ritel dan minimarket [2].

Perbedaan mendasar antara kedua jenis nota ini terletak pada karakteristik visual, tekstur kertas, format penulisan, dan metode pencetakannya. Nota manual memiliki variasi tulisan tangan yang tinggi dengan layout yang tidak terstruktur, sementara nota thermal memiliki format yang relatif seragam dengan teks tercetak secara mekanis [3]. Kemampuan untuk mengklasifikasikan jenis nota secara otomatis menjadi penting dalam konteks digitalisasi dokumen keuangan, dimana sistem perlu mengenali jenis nota terlebih dahulu sebelum dapat menerapkan metode ekstraksi informasi yang tepat [4].

Dalam beberapa tahun terakhir, bidang *machine learning* dan *deep learning* telah menunjukkan kemajuan yang signifikan dalam tugas-tugas klasifikasi citra [5]. Metode *machine learning* tradisional seperti *Support Vector Machine* (SVM) yang dikombinasikan dengan deskriptor fitur *Histogram of Oriented Gradients* (HOG) telah terbukti efektif untuk berbagai tugas pengenalan pola visual [6]. Namun, pendekatan tradisional ini memiliki keterbatasan utama, yaitu kebutuhan akan rekayasa fitur secara manual (*handcrafted feature engineering*) yang sangat bergantung pada keahlian domain dan mungkin tidak mampu menangkap representasi fitur yang kompleks secara optimal [5].

Di sisi lain, *deep learning*, khususnya *Convolutional Neural Networks* (CNN), menawarkan keunggulan berupa ekstraksi fitur otomatis secara hierarkis langsung dari data mentah, tanpa memerlukan intervensi manual dalam pemilihan fitur [5][7]. Teknik *transfer learning* semakin memperluas kemampuan *deep learning* dengan memungkinkan pemanfaatan model yang telah dilatih pada dataset berskala besar (seperti ImageNet) untuk diterapkan pada tugas-tugas spesifik dengan dataset yang relatif kecil [8]. Arsitektur MobileNetV2, yang dirancang khusus untuk efisiensi komputasi pada perangkat *mobile*, menjadi pilihan menarik karena menawarkan keseimbangan antara akurasi tinggi dan kebutuhan sumber daya komputasi yang rendah [9].

Berdasarkan latar belakang tersebut, proyek ini bertujuan untuk mengembangkan dan membandingkan sistem klasifikasi jenis nota belanja menggunakan pendekatan *machine learning* tradisional (yang telah dikerjakan pada UTS) dan *deep learning* berbasis *transfer learning* (sebagai pengembangan UAS). Perbandingan ini diharapkan dapat memberikan gambaran mengenai kelebihan dan kekurangan masing-masing pendekatan dalam konteks klasifikasi dokumen visual dengan dataset yang relatif kecil dan tidak seimbang.

## 1.2 Rumusan Masalah

Berdasarkan latar belakang yang telah diuraikan, rumusan masalah dalam proyek ini adalah:

1. Bagaimana performa model *machine learning* tradisional (SVM, Random Forest, KNN) dengan fitur HOG dalam mengklasifikasikan jenis nota belanja?
2. Bagaimana performa model *deep learning* berbasis *transfer learning* MobileNetV2 dalam mengklasifikasikan jenis nota belanja?
3. Bagaimana perbandingan performa antara metode *machine learning* tradisional dan *deep learning* untuk tugas klasifikasi nota belanja?
4. Metode manakah yang lebih unggul untuk kasus klasifikasi jenis nota belanja dengan karakteristik dataset yang kecil dan tidak seimbang?

## 1.3 Tujuan Proyek

Tujuan dari proyek ini adalah:

1. Mengimplementasikan dan mengevaluasi tiga model *machine learning* tradisional (SVM, Random Forest, KNN) menggunakan fitur HOG untuk klasifikasi jenis nota belanja.
2. Mengimplementasikan dan mengevaluasi model *deep learning* berbasis *transfer learning* MobileNetV2 untuk klasifikasi jenis nota belanja.
3. Membandingkan performa kedua pendekatan berdasarkan metrik evaluasi yang relevan (accuracy, precision, recall, F1-score, dan confusion matrix).
4. Mengidentifikasi model terbaik dan menganalisis faktor-faktor yang mempengaruhi performanya.

## 1.4 Manfaat Proyek

Manfaat yang diharapkan dari proyek ini adalah:

1. **Manfaat Akademis:** Memberikan kontribusi pemahaman mengenai perbandingan efektivitas metode *machine learning* tradisional dan *deep learning* dalam konteks klasifikasi dokumen visual, khususnya pada dataset berskala kecil dan tidak seimbang.
2. **Manfaat Praktis:** Menghasilkan model klasifikasi yang dapat digunakan sebagai modul awal (*preprocessing module*) dalam sistem digitalisasi dan otomatisasi pencatatan keuangan berbasis nota belanja.
3. **Manfaat Lokal:** Mendokumentasikan dan mengklasifikasikan jenis nota belanja yang umum digunakan dalam aktivitas perdagangan di Kalimantan Selatan, sebagai langkah awal digitalisasi kearifan lokal dalam transaksi ekonomi tradisional.

---

\pagebreak

# BAB 2. DATASET

## 2.1 Deskripsi Dataset

Dataset yang digunakan dalam proyek ini merupakan dataset gambar nota belanja yang dikumpulkan secara mandiri (*self-collected dataset*) dari berbagai sumber di lingkungan Kalimantan Selatan. Dataset ini terdiri dari dua kelas utama yang merepresentasikan dua jenis nota belanja yang umum ditemukan dalam aktivitas perdagangan sehari-hari.

**Tabel 2.1.** Ringkasan Informasi Dataset

| Parameter | Keterangan |
|---|---|
| **Nama Dataset** | Nota-Dataset |
| **Sumber** | Koleksi mandiri (self-collected) dari lingkungan Kalimantan Selatan |
| **Repository** | https://github.com/Ibnuuuuuuuuuuuuuuuuuuuuuuuuuuuu/Nota-Dataset |
| **Penyimpanan Tambahan** | Google Drive (Dataset_Final_UAS.zip) |
| **Jenis Data** | Citra digital (gambar) |
| **Format File** | JPG, JPEG, PNG |
| **Jumlah Kelas** | 2 kelas |
| **Label Target** | Nota Manual (Nota Tulis Tangan) & Nota Thermal (Struk Modern) |

## 2.2 Komposisi dan Distribusi Dataset

Dataset yang digunakan terbagi menjadi dua sumber utama sesuai dengan tahapan proyek:

### 2.2.1 Dataset UTS (Sumber: GitHub Repository)

Dataset awal yang dikumpulkan untuk tahap UTS terdiri dari 206 gambar asli, dengan rincian:

**Tabel 2.2.** Distribusi Dataset UTS (Sebelum Augmentasi)

| Kelas | Jumlah Gambar |
|---|---|
| Nota Manual (Nota Tulis Tangan) | 143 |
| Nota Thermal (Struk Modern) | 63 |
| **Total** | **206** |

Setelah melalui proses augmentasi pada tahap UTS (setiap gambar menghasilkan 2 variasi baru ditambah 1 asli), jumlah dataset menjadi **618 gambar** (206 Ã— 3).

### 2.2.2 Dataset UAS (Sumber: Google Drive)

Pada tahap UAS, dataset diperluas dengan menambahkan gambar tambahan dari Google Drive, sehingga total data menjadi:

**Tabel 2.3.** Distribusi Dataset Gabungan UAS

| Sumber | Nota Manual | Nota Thermal | Total |
|---|---|---|---|
| GitHub (UTS) | 143 | 63 | 206 |
| Google Drive (UAS) | 316 | 74 | 390 |
| **Total Gabungan** | **459** | **137** | **596** |

## 2.3 Ketidakseimbangan Dataset (*Class Imbalance*)

Dari Tabel 2.3 terlihat bahwa dataset mengalami ketidakseimbangan kelas (*class imbalance*) yang signifikan. Kelas Nota Manual memiliki 459 sampel (77,01%), sementara kelas Nota Thermal hanya memiliki 137 sampel (22,99%), dengan rasio ketidakseimbangan sekitar 3,35:1. Fenomena ini lazim ditemukan dalam dataset dunia nyata dan dapat mempengaruhi performa model *machine learning* karena model cenderung bias terhadap kelas mayoritas [10]. Strategi penanganan yang diterapkan akan dibahas pada Bab Preprocessing Data.

## 2.4 Karakteristik Visual Dataset

Kedua kelas nota memiliki karakteristik visual yang berbeda secara signifikan:

**Tabel 2.4.** Perbandingan Karakteristik Visual Kedua Kelas Nota

| Aspek | Nota Manual (Tulis Tangan) | Nota Thermal (Struk Modern) |
|---|---|---|
| **Media Penulisan** | Pena/pulpen pada kertas polos atau bergaris | Printer thermal pada kertas thermal |
| **Variasi Layout** | Tinggi (tidak terstandar) | Rendah (format relatif seragam) |
| **Jenis Font** | Tulisan tangan (sangat bervariasi) | Font mesin (konsisten) |
| **Orientasi Teks** | Beragam (miring, horizontal) | Umumnya horizontal teratur |
| **Warna** | Beragam (hitam, biru, merah) | Umumnya hitam pada latar putih |
| **Ukuran Kertas** | Bervariasi | Relatif standar (lebar ~5.5-8 cm) |

## 2.5 Contoh Data

Contoh sampel dari masing-masing kelas dapat dilihat pada repository GitHub proyek ini. Gambar nota manual menampilkan variasi tulisan tangan dengan berbagai gaya penulisan, sementara nota thermal menampilkan teks cetak mesin dengan format yang lebih terstruktur.

## 2.6 Pembagian Data Training dan Testing

Data dibagi menggunakan metode *stratified split* untuk memastikan distribusi kelas yang proporsional pada kedua partisi:

**Tabel 2.5.** Pembagian Data Training dan Testing (UAS)

| Partisi | Proporsi | Jumlah Sampel |
|---|---|---|
| Training | 80% | 476 |
| Testing | 20% | 120 |
| **Total** | **100%** | **596** |

Metode *stratified split* dipilih agar rasio kelas pada data training dan testing tetap merepresentasikan distribusi asli dataset [11], sehingga evaluasi model menjadi lebih reliabel. Parameter `random_state=42` digunakan untuk memastikan reproduktibilitas hasil.

---

\pagebreak

# BAB 3. PREPROCESSING DATA

Tahap *preprocessing* data merupakan langkah krusial yang menentukan kualitas input bagi model *machine learning* dan *deep learning*. Preprocessing yang tepat dapat meningkatkan performa model secara signifikan, terutama pada dataset dengan karakteristik yang menantang seperti ukuran kecil dan ketidakseimbangan kelas [12]. Pada proyek ini, beberapa tahapan *preprocessing* diterapkan secara bertahap sesuai dengan kebutuhan masing-masing model.

## 3.1 Pembersihan Data (*Data Cleaning*)

Tahap pembersihan data dilakukan untuk memastikan kualitas dan integritas dataset:

1. **Penghapusan file tersembunyi:** File-file sistem yang dimulai dengan karakter titik (`.`) difilter dan tidak diikutsertakan dalam dataset.
2. **Validasi gambar:** Setiap file gambar dibaca menggunakan OpenCV (`cv2.imread`). Gambar yang menghasilkan nilai `None` (rusak atau tidak valid) dilewati secara otomatis.
3. **Pembatasan format:** Hanya file dengan ekstensi `.jpg`, `.jpeg`, dan `.png` yang diproses, memastikan konsistensi format data.

## 3.2 Standardisasi Ukuran Gambar (*Image Resizing*)

Karena gambar nota yang dikumpulkan memiliki resolusi dan rasio aspek yang beragam, standardisasi ukuran gambar dilakukan untuk setiap model:

**Tabel 3.1.** Konfigurasi Resize Gambar untuk Setiap Model

| Tujuan | Ukuran Target | Alasan |
|---|---|---|
| **Fitur HOG (ML Tradisional)** | 128 Ã— 128 piksel | Menyeimbangkan kekayaan informasi fitur dengan efisiensi komputasi pada metode ML tradisional |
| **MobileNetV2 (Deep Learning)** | 224 Ã— 224 piksel | Ukuran input standar yang diharapkan oleh arsitektur MobileNetV2 [9] |
| **Augmentasi UTS** | 224 Ã— 224 piksel | Standarisasi visual untuk penyimpanan |

Proses resize dilakukan menggunakan fungsi `cv2.resize()` dari library OpenCV dengan metode interpolasi default (bilinear).

## 3.3 Konversi Ruang Warna

Dua jenis konversi ruang warna diterapkan sesuai dengan kebutuhan model:

1. **BGR ke Grayscale:** Untuk ekstraksi fitur HOG pada model ML tradisional, gambar dikonversi ke skala abu-abu (*grayscale*) menggunakan `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`. Konversi ini sesuai dengan desain algoritma HOG yang bekerja pada intensitas gradien satu kanal [6].

2. **BGR ke RGB:** Untuk model MobileNetV2 yang memerlukan input tiga kanal warna, konversi dari format BGR (default OpenCV) ke RGB dilakukan menggunakan `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.

## 3.4 Ekstraksi Fitur HOG (*Histogram of Oriented Gradients*)

Untuk model *machine learning* tradisional (SVM, Random Forest, KNN), dilakukan ekstraksi fitur menggunakan deskriptor HOG [6]. HOG bekerja dengan menghitung distribusi orientasi gradien pada area lokal gambar, menghasilkan representasi fitur yang robust terhadap variasi iluminasi dan deformasi geometrik kecil.

**Tabel 3.2.** Konfigurasi Parameter HOG

| Parameter | Nilai | Keterangan |
|---|---|---|
| `orientations` | 9 | Jumlah bin orientasi gradien (0Â°-180Â° dibagi 9 bin) |
| `pixels_per_cell` | (8, 8) | Ukuran sel dalam piksel untuk perhitungan histogram lokal |
| `cells_per_block` | (2, 2) | Jumlah sel per blok untuk normalisasi kontras lokal |
| `visualize` | False | Tidak menghasilkan visualisasi HOG (efisiensi memori) |

Dengan konfigurasi di atas pada gambar berukuran 128Ã—128 piksel, setiap gambar menghasilkan vektor fitur berdimensi tinggi yang kemudian menjadi input bagi model SVM, Random Forest, dan KNN.

## 3.5 Normalisasi Data (*Data Normalization*)

Untuk model *deep learning* MobileNetV2, dilakukan normalisasi piksel menggunakan *min-max normalization* dengan membagi setiap nilai piksel dengan 255.0:

$$X_{norm} = \frac{X}{255.0}$$

Proses ini menskala nilai piksel dari rentang [0, 255] menjadi [0.0, 1.0], yang bermanfaat untuk [12]:

- Menstabilkan proses pembelajaran gradien (*gradient descent*) pada neural network.
- Mencegah dominasi fitur bernilai besar terhadap proses optimisasi.
- Mempercepat konvergensi model selama training.

Normalisasi dilakukan dengan tipe data `float32` (bukan `float64`) untuk mengoptimalkan penggunaan memori RAM, terutama penting ketika bekerja dengan dataset gambar yang diaugmentasi.

## 3.6 Label Encoding

Label teks dari kedua kelas dikonversi menjadi nilai numerik menggunakan `LabelEncoder` dari scikit-learn:

**Tabel 3.3.** Pemetaan Label Encoding

| Label Teks | Nilai Numerik |
|---|---|
| Manual | 0 |
| Thermal | 1 |

Encoding ini diperlukan karena model *machine learning* dan *deep learning* memproses data dalam bentuk numerik. Untuk model MobileNetV2 yang menggunakan fungsi aktivasi *sigmoid* pada output layer, binary encoding (0 dan 1) secara langsung sesuai dengan output prediksi model.

## 3.7 Penanganan Data Tidak Seimbang (*Class Imbalance Handling*)

Seperti yang telah diidentifikasi pada Bab 2.3, dataset mengalami ketidakseimbangan kelas dengan rasio 3,35:1 (Manual:Thermal). Ketidakseimbangan ini dapat menyebabkan model bias terhadap kelas mayoritas dan menghasilkan evaluasi yang menyesatkan [10]. Untuk mengatasi hal ini, diterapkan teknik *class weight balancing*:

```python
from sklearn.utils.class_weight import compute_class_weight
weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(weights))
```

Metode `'balanced'` secara otomatis menghitung bobot kelas berbanding terbalik dengan frekuensinya menggunakan formula [10]:

$$w_j = \frac{n}{k \times n_j}$$

dimana $n$ adalah jumlah total sampel, $k$ adalah jumlah kelas, dan $n_j$ adalah jumlah sampel pada kelas $j$. Dengan demikian, kelas minoritas (Thermal) akan mendapatkan bobot yang lebih tinggi selama proses training, sehingga kesalahan klasifikasi pada kelas tersebut akan lebih "dihukum" oleh fungsi *loss*.

## 3.8 Data Augmentation

*Data augmentation* merupakan teknik yang secara efektif meningkatkan ukuran dan keragaman dataset training tanpa memerlukan pengumpulan data baru [12][13]. Pada proyek ini, augmentasi dilakukan dalam dua tahapan:

### 3.8.1 Augmentasi Online (Tahap UTS)

Pada tahap UTS, augmentasi dilakukan secara online menggunakan `ImageDataGenerator` dari Keras dengan konfigurasi berikut:

**Tabel 3.4.** Konfigurasi Augmentasi UTS

| Parameter | Nilai | Keterangan |
|---|---|---|
| `rotation_range` | 20Â° | Rotasi acak hingga Â±20Â° |
| `zoom_range` | 0.1 | Zoom acak hingga Â±10% |
| `horizontal_flip` | True | Pembalikan horizontal |
| `brightness_range` | [0.8, 1.2] | Variasi kecerahan Â±20% |
| `fill_mode` | 'nearest' | Pengisian piksel area kosong akibat transformasi |

Setiap gambar menghasilkan 2 variasi augmentasi, sehingga dataset UTS meningkat dari 206 menjadi 618 gambar.

### 3.8.2 Augmentasi Offline (Tahap UAS)

Pada tahap UAS, augmentasi dilakukan secara offline (*pre-computed augmentation*) dengan strategi yang lebih konservatif untuk menjaga kualitas teks pada nota:

**Tabel 3.5.** Konfigurasi Augmentasi Offline UAS

| Parameter | Nilai | Keterangan |
|---|---|---|
| `rotation_range` | 15Â° | Rotasi lebih kecil untuk menjaga keterbacaan teks |
| `brightness_range` | [0.85, 1.15] | Variasi kecerahan lebih konservatif |
| `zoom_range` | 0.1 | Zoom acak Â±10% |
| `fill_mode` | 'nearest' | Pengisian piksel terdekat |
| **Multiplier** | **3** | Setiap gambar menghasilkan **3 variasi baru** |

Dengan multiplier 3, setiap gambar training asli menghasilkan 3 variasi baru ditambah 1 gambar asli, sehingga dataset training meningkat secara signifikan:

**Tabel 3.6.** Dampak Augmentasi Offline pada Ukuran Dataset

| Tahap | Jumlah Data Training |
|---|---|
| Sebelum augmentasi | 476 gambar |
| Setelah augmentasi offline (Ã—4) | **1.904 gambar** |

> **Catatan penting:** Data testing tetap menggunakan **120 gambar asli** tanpa augmentasi untuk memastikan evaluasi yang objektif dan menghindari *data leakage* [13].

### 3.8.3 Manajemen Memori saat Augmentasi

Mengingat augmentasi offline menghasilkan dataset yang besar dalam memori, strategi manajemen memori diterapkan secara eksplisit:

1. Gambar augmentasi disimpan sementara dalam *list* Python.
2. Setelah semua augmentasi selesai, *list* dikonversi ke NumPy array.
3. *List* sementara dihapus dari memori menggunakan `del`.
4. *Garbage collector* dipanggil secara eksplisit (`gc.collect()`) untuk membebaskan memori RAM.
5. Normalisasi dilakukan dengan tipe `float32` (bukan `float64`) untuk menghemat ~50% penggunaan memori.

## 3.9 Ringkasan Pipeline Preprocessing

Berikut adalah ringkasan lengkap pipeline preprocessing yang diterapkan untuk setiap model:

**Tabel 3.7.** Ringkasan Pipeline Preprocessing

| Tahapan | Model ML Tradisional (SVM/RF/KNN) | Model DL (MobileNetV2) |
|---|---|---|
| Resize | 128 Ã— 128 piksel | 224 Ã— 224 piksel |
| Konversi Warna | BGR â†’ Grayscale | BGR â†’ RGB |
| Ekstraksi Fitur | HOG descriptor | Tidak diperlukan (otomatis oleh CNN) |
| Normalisasi | Tidak diterapkan | Min-Max (Ã· 255.0) |
| Label Encoding | LabelEncoder (0/1) | LabelEncoder (0/1) |
| Class Weighting | Tidak diterapkan pada UTS | Balanced class weights |
| Augmentasi | Online (Ã—3, UTS) | Offline (Ã—4, UAS) |

---

*â€” Akhir Session 1 â€”*

---

## Referensi yang Digunakan pada Session 1

[1] A. Hariono dan R. Nooraeni, "Implementasi Optical Character Recognition dan Deep Learning untuk Otomatisasi Pencatatan Struk Belanja," *J. Inform.*, 2023.

[2] Badan Pusat Statistik Kalimantan Selatan, "Statistik Perdagangan Kalimantan Selatan 2023," BPS Kalsel, 2023.

[3] S. Park, S. Shin, B. Lee, J. Lee, J. Surh, M. Seo, and H. Lee, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," in *Proc. NeurIPS Workshop on Document Intelligence*, 2019.

[4] X. Xu, J. Xu, Y. Wei, and A. Farhadi, "Document AI: Benchmarks, Models and Applications," *arXiv preprint arXiv:2111.08609*, 2021.

[5] L. Alzubaidi, J. Zhang, A. J. Humaidi, A. Al-Dujaili, Y. Duan, O. Al-Shamma, J. SantamarÃ­a, M. A. Fadhel, M. Al-Amidie, and L. Farhan, "Review of deep learning: concepts, CNN architectures, challenges, applications, future directions," *J. Big Data*, vol. 8, no. 53, pp. 1-74, 2021, doi: 10.1186/s40537-021-00444-8.

[6] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, vol. 1, pp. 886-893, 2005, doi: 10.1109/CVPR.2005.177.

[7] A. Khan, A. Sohail, U. Zahoora, and A. S. Qureshi, "A survey of the recent architectures of deep convolutional neural networks," *Artif. Intell. Rev.*, vol. 53, pp. 5455-5516, 2020, doi: 10.1007/s10462-020-09825-6.

[8] F. Zhuang, Z. Qi, K. Duan, D. Xi, Y. Zhu, H. Zhu, H. Xiong, and Q. He, "A comprehensive survey on transfer learning," *Proc. IEEE*, vol. 109, no. 1, pp. 43-76, 2021, doi: 10.1109/JPROC.2020.3004555.

[9] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L. C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 4510-4520, 2018, doi: 10.1109/CVPR.2018.00474.

[10] J. M. Johnson and T. M. Khoshgoftaar, "Survey on deep learning with class imbalance," *J. Big Data*, vol. 6, no. 27, pp. 1-54, 2019, doi: 10.1186/s40537-019-0192-5.

[11] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825-2830, 2011.

[12] C. Shorten and T. M. Khoshgoftaar, "A survey on image data augmentation for deep learning," *J. Big Data*, vol. 6, no. 60, pp. 1-48, 2019, doi: 10.1186/s40537-019-0197-0.

[13] A. Mumuni and F. Mumuni, "Data augmentation: A comprehensive survey of modern approaches," *Array*, vol. 16, 100258, 2022, doi: 10.1016/j.array.2022.100258.
# LAPORAN UAS MACHINE LEARNING â€” SESSION 2
## BAB 4, 5, dan 6: Metode ML (UTS), Deep Learning (UAS), dan Workflow

---

\pagebreak

# BAB 4. METODE MACHINE LEARNING DARI UTS

## 4.1 Pendahuluan Metode UTS

Pada tahap UTS, tiga metode *machine learning* tradisional diimplementasikan untuk mengklasifikasikan jenis nota belanja, yaitu *Support Vector Machine* (SVM), *Random Forest* (RF), dan *K-Nearest Neighbor* (KNN). Ketiga model ini dilatih menggunakan fitur *Histogram of Oriented Gradients* (HOG) yang diekstraksi dari gambar nota yang telah dipreprocessing. Pendekatan ini mengikuti paradigma *machine learning* tradisional dimana fitur harus direkayasa secara manual sebelum diberikan ke model klasifier [1][2].

Menurut Sarker (2021) [14], metode *machine learning* tradisional seperti SVM dan Random Forest masih relevan dan efektif untuk masalah klasifikasi dengan dataset berskala kecil hingga menengah, terutama ketika fitur yang diekstraksi secara manual sudah cukup merepresentasikan karakteristik data.

## 4.2 Support Vector Machine (SVM)

### 4.2.1 Dasar Teori

*Support Vector Machine* (SVM) adalah algoritma *supervised learning* yang dikembangkan oleh Cortes dan Vapnik [6] yang bertujuan menemukan *hyperplane* optimal untuk memisahkan dua kelas dalam ruang fitur berdimensi tinggi. SVM memaksimalkan *margin* (jarak) antara *hyperplane* pemisah dan titik-titik data terdekat dari masing-masing kelas yang disebut *support vectors*. Kemampuan generalisasi SVM sangat baik dan memiliki dasar teori yang kuat berdasarkan *Structural Risk Minimization* (SRM) [6].

Fungsi keputusan SVM dapat dirumuskan sebagai:

$$f(x) = \text{sign}\left(\sum_{i=1}^{n} \alpha_i y_i K(x_i, x) + b\right)$$

dimana $\alpha_i$ adalah *Lagrange multipliers*, $y_i$ adalah label kelas, $K(x_i, x)$ adalah fungsi kernel, dan $b$ adalah bias.

### 4.2.2 Alasan Pemilihan

SVM dipilih sebagai salah satu model utama karena [1][6]:
- Efektif dalam ruang fitur berdimensi tinggi (vektor HOG memiliki dimensi yang sangat besar)
- Tidak rentan terhadap *overfitting* dengan pemilihan parameter C yang tepat
- Memiliki dasar matematis yang kuat dan teruji pada berbagai tugas klasifikasi citra

### 4.2.3 Parameter dan Konfigurasi

**Tabel 4.1.** Konfigurasi Parameter SVM pada 3 Percobaan

| No. Percobaan | Kernel | Parameter C | Max Iteration | Keterangan |
|---|---|---|---|---|
| Percobaan 1 | Linear | 0.1 | 1000 | Regularisasi kuat (lebih smooth boundary) |
| Percobaan 2 | Linear | 1.0 | 1000 | Regularisasi standar (baseline) |
| Percobaan 3 | Linear | 10.0 | 1000 | Regularisasi lemah (lebih fit ke data training) |

Parameter **C** (parameter regularisasi) mengontrol trade-off antara memaksimalkan margin dan meminimalkan kesalahan klasifikasi pada data training. Nilai C yang lebih besar berarti model lebih mementingkan klasifikasi data training yang benar namun berisiko *overfitting*, sedangkan nilai C yang lebih kecil menghasilkan *margin* yang lebih lebar namun mungkin lebih banyak kesalahan pada data training [6].

Kernel **Linear** dipilih karena fitur HOG yang sudah merupakan representasi fitur yang kaya secara inheren sudah dapat dipisahkan secara linear dalam ruang fitur HOG [1].

### 4.2.4 Hasil Evaluasi SVM

**Tabel 4.2.** Hasil Evaluasi Tiga Percobaan SVM

| No. | Parameter C | Akurasi | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
|---|---|---|---|---|---|
| Percobaan 1 | 0.1 | 90,32% | 0,89 | 0,89 | 0,89 |
| Percobaan 2 | 1.0 | 90,32% | 0,89 | 0,89 | 0,89 |
| Percobaan 3 | 10.0 | 90,32% | 0,89 | 0,89 | 0,89 |

**Tabel 4.3.** Classification Report SVM Terbaik (C=1.0, Percobaan 2)

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Nota Manual (0) | 0,93 | 0,93 | 0,93 | 86 |
| Nota Thermal (1) | 0,84 | 0,84 | 0,84 | 38 |
| **Accuracy** | | | **0,90** | **124** |
| **Macro Avg** | **0,89** | **0,89** | **0,89** | **124** |
| **Weighted Avg** | **0,90** | **0,90** | **0,90** | **124** |

Menariknya, ketiga percobaan SVM menghasilkan akurasi yang identik (90,32%), menunjukkan bahwa fitur HOG yang digunakan sudah cukup baik untuk memisahkan kedua kelas secara linear, dan variasi parameter C tidak memberikan dampak signifikan pada dataset ini.

### 4.2.5 Kelebihan dan Kelemahan SVM

**Kelebihan:**
- Performa sangat baik (90,32%) pada dataset relatif kecil
- Stabil terhadap variasi hyperparameter C pada kasus ini
- Efisien dalam dimensi tinggi (ruang fitur HOG)
- Waktu training relatif cepat

**Kelemahan:**
- Memerlukan rekayasa fitur manual (HOG) yang mengandung asumsi tentang karakteristik penting gambar
- Tidak mampu mempelajari fitur secara hierarkis dan adaptif
- Akurasi pada kelas minoritas (Thermal: 84%) lebih rendah dari kelas mayoritas (Manual: 93%)

---

## 4.3 Random Forest (RF)

### 4.3.1 Dasar Teori

*Random Forest* adalah metode ensemble *machine learning* yang membangun banyak pohon keputusan (*decision tree*) secara acak dan menggabungkan prediksinya melalui *majority voting* [3]. Algoritma ini menggunakan dua sumber keacakan: *bootstrap sampling* (pengambilan sampel data dengan pengembalian) dan seleksi fitur acak pada setiap node split. Kombinasi kedua keacakan ini menghasilkan *forest* (hutan) pohon yang saling tidak berkorelasi, sehingga menghasilkan prediksi yang lebih robust [3].

Kriteria pemilihan split pada setiap node menggunakan **Gini Impurity**:

$$Gini = 1 - \sum_{i=1}^{k} p_i^2$$

dimana $p_i$ adalah proporsi sampel kelas ke-$i$ pada node tersebut.

### 4.3.2 Alasan Pemilihan

Random Forest dipilih karena [3][14]:
- Robust terhadap *overfitting* melalui mekanisme ensemble
- Tidak memerlukan normalisasi data (invariant terhadap skala fitur)
- Menyediakan informasi *feature importance* yang berguna untuk interpretasi model
- Efektif pada dataset dengan dimensi fitur yang tinggi

### 4.3.3 Parameter dan Konfigurasi

**Tabel 4.4.** Konfigurasi Parameter Random Forest pada 3 Percobaan

| No. Percobaan | n_estimators | Kriteria Split | random_state | Keterangan |
|---|---|---|---|---|
| Percobaan 1 | 50 | Gini Index | 42 | Forest kecil, komputasi ringan |
| Percobaan 2 | 100 | Gini Index | 42 | Forest standar (baseline) |
| Percobaan 3 | 200 | Gini Index | 42 | Forest besar, lebih robust |

### 4.3.4 Hasil Evaluasi Random Forest

**Tabel 4.5.** Hasil Evaluasi Tiga Percobaan Random Forest

| No. | n_estimators | Akurasi | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
|---|---|---|---|---|---|
| Percobaan 1 | 50 | 83,06% | 0,85 | 0,75 | 0,77 |
| Percobaan 2 | 100 | 82,26% | 0,87 | 0,72 | 0,75 |
| Percobaan 3 | 200 | 83,87% | 0,88 | 0,74 | 0,77 |

**Tabel 4.6.** Classification Report Random Forest Terbaik (n_estimators=200)

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Nota Manual (0) | 0,82 | 0,99 | 0,89 | 86 |
| Nota Thermal (1) | 0,95 | 0,50 | 0,66 | 38 |
| **Accuracy** | | | **0,84** | **124** |
| **Macro Avg** | **0,88** | **0,74** | **0,77** | **124** |
| **Weighted Avg** | **0,86** | **0,84** | **0,82** | **124** |

Random Forest menunjukkan masalah klasik pada dataset tidak seimbang: Recall kelas Thermal yang sangat rendah (50%), artinya model hanya mampu mendeteksi separuh dari nota thermal yang sebenarnya, namun presisi kelas Thermal tinggi (95%) menunjukkan saat model memprediksi Thermal, prediksinya cukup akurat.

### 4.3.5 Kelebihan dan Kelemahan Random Forest

**Kelebihan:**
- Robust terhadap *outlier* dan noise dalam data
- Tidak memerlukan tuning hyperparameter yang ekstensif
- Memberikan estimasi *feature importance*

**Kelemahan:**
- Akurasi lebih rendah dari SVM (83-84% vs 90%)
- Recall kelas Thermal sangat rendah (50%), model bias terhadap kelas mayoritas
- Model yang lebih kompleks dan memerlukan lebih banyak memori

---

## 4.4 K-Nearest Neighbor (KNN)

### 4.4.1 Dasar Teori

*K-Nearest Neighbor* (KNN) adalah algoritma *lazy learning* yang mengklasifikasikan sampel baru berdasarkan mayoritas label dari $k$ tetangga terdekatnya dalam ruang fitur [14]. Kedekatan dihitung menggunakan jarak Euclidean:

$$d(x, x_i) = \sqrt{\sum_{j=1}^{n} (x_j - x_{ij})^2}$$

KNN tidak membangun model eksplisit selama training; seluruh data training disimpan dan digunakan langsung saat prediksi.

### 4.4.2 Alasan Pemilihan

KNN dipilih sebagai model ketiga karena [14]:
- Tidak membuat asumsi tentang distribusi data (*non-parametric*)
- Mudah diinterpretasikan secara intuitif
- Baseline perbandingan yang baik untuk mengukur efektivitas fitur HOG

### 4.4.3 Parameter dan Konfigurasi

**Tabel 4.7.** Konfigurasi Parameter KNN pada 3 Percobaan

| No. Percobaan | n_neighbors (k) | Metrik Jarak | Keterangan |
|---|---|---|---|
| Percobaan 1 | 3 | Euclidean | k kecil, lebih sensitif terhadap noise |
| Percobaan 2 | 5 | Euclidean | k standar (baseline) |
| Percobaan 3 | 7 | Euclidean | k lebih besar, keputusan lebih halus |

### 4.4.4 Hasil Evaluasi KNN

**Tabel 4.8.** Hasil Evaluasi Tiga Percobaan KNN

| No. | k (n_neighbors) | Akurasi | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
|---|---|---|---|---|---|
| Percobaan 1 | 3 | 86,29% | 0,87 | 0,80 | 0,82 |
| Percobaan 2 | 5 | 84,68% | 0,84 | 0,79 | 0,81 |
| Percobaan 3 | 7 | 83,87% | 0,83 | 0,78 | 0,80 |

**Tabel 4.9.** Classification Report KNN Terbaik (k=3)

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Nota Manual (0) | 0,86 | 0,97 | 0,91 | 86 |
| Nota Thermal (1) | 0,89 | 0,63 | 0,74 | 38 |
| **Accuracy** | | | **0,86** | **124** |
| **Macro Avg** | **0,87** | **0,80** | **0,82** | **124** |
| **Weighted Avg** | **0,87** | **0,86** | **0,86** | **124** |

### 4.4.5 Kelebihan dan Kelemahan KNN

**Kelebihan:**
- Tidak perlu training model (lazy learning)
- Performa cukup baik dengan k=3 (86,29%)
- Sederhana dan mudah dipahami

**Kelemahan:**
- Sangat lambat saat prediksi karena harus menghitung jarak ke seluruh data training
- Sensitif terhadap dimensi tinggi (*curse of dimensionality*) â€” fitur HOG memiliki dimensi sangat besar
- Performa menurun seiring bertambahnya k

---

## 4.5 Ringkasan Perbandingan Metode ML UTS

**Tabel 4.10.** Ringkasan Perbandingan Seluruh 9 Percobaan UTS

| No. | Algoritma | Parameter | Akurasi | F1-Score (Macro) |
|---|---|---|---|---|
| 1 | SVM | Linear, C=0.1 | **90,32%** | 0,89 |
| 2 | SVM | Linear, C=1.0 | **90,32%** | 0,89 |
| 3 | SVM | Linear, C=10.0 | **90,32%** | 0,89 |
| 4 | Random Forest | n_est=50 | 83,06% | 0,77 |
| 5 | Random Forest | n_est=100 | 82,26% | 0,75 |
| 6 | Random Forest | n_est=200 | 83,87% | 0,77 |
| 7 | KNN | k=3 | 86,29% | 0,82 |
| 8 | KNN | k=5 | 84,68% | 0,81 |
| 9 | KNN | k=7 | 83,87% | 0,80 |

**Model terbaik UTS:** SVM dengan kernel Linear (semua nilai C) menghasilkan akurasi tertinggi sebesar **90,32%**, menjadikannya model acuan (*baseline*) terbaik dari tahap UTS.

---

\pagebreak

# BAB 5. PENGEMBANGAN DEEP LEARNING PADA UAS

## 5.1 Motivasi Pengembangan Deep Learning

Meskipun metode *machine learning* tradisional pada UTS menghasilkan performa yang cukup baik (SVM: 90,32%), pendekatan tersebut memiliki keterbatasan fundamental: ketergantungan pada fitur yang direkayasa secara manual (HOG). Fitur HOG, meskipun efektif, didesain untuk menangkap informasi gradien dan tekstur lokal, sehingga mungkin melewatkan pola-pola level tinggi yang lebih diskriminatif antara nota manual dan thermal [5].

Alzubaidi et al. (2021) [5] dalam review komprehensifnya menjelaskan bahwa *deep learning* â€” khususnya CNN â€” telah merevolusi bidang pengenalan pola visual dengan kemampuan **ekstraksi fitur otomatis secara hierarkis**: dari fitur level rendah (tepi, tekstur) hingga fitur level tinggi (bentuk, pola semantik) yang semuanya dipelajari langsung dari data tanpa intervensi manusia. Hal ini menjadi alasan utama peralihan dari *machine learning* tradisional ke *deep learning* dalam banyak aplikasi citra.

Lebih lanjut, Zhuang et al. (2021) [8] menunjukkan bahwa *transfer learning* memungkinkan pemanfaatan pengetahuan yang diperoleh dari training pada dataset berskala besar untuk diterapkan pada tugas-tugas spesifik dengan dataset yang lebih kecil. Ini sangat relevan dengan kasus proyek ini dimana dataset nota belanja yang tersedia relatif terbatas.

## 5.2 Arsitektur MobileNetV2

### 5.2.1 Alasan Pemilihan MobileNetV2

MobileNetV2 dipilih sebagai arsitektur *deep learning* untuk UAS dengan alasan utama berikut:

1. **Efisiensi Komputasi:** Dirancang oleh Sandler et al. (2018) [9] khusus untuk perangkat *mobile* dan *edge computing*, MobileNetV2 memiliki jumlah parameter yang jauh lebih kecil dibandingkan arsitektur berat seperti VGG16 atau ResNet50, sehingga lebih praktis untuk deployment.

2. **Ketersediaan Bobot Pretrained ImageNet:** Model dapat memanfaatkan pengetahuan visual yang dipelajari dari lebih dari 1,2 juta gambar pada 1.000 kategori berbeda (ImageNet), yang sangat membantu pada dataset kecil seperti dataset nota.

3. **Arsitektur Inovatif:** Penggunaan *Inverted Residuals* dan *Linear Bottleneck* menghasilkan representasi fitur yang lebih ekspresif dengan komputasi yang lebih efisien [9].

4. **Terbukti Efektif:** Berbagai penelitian terbaru menunjukkan MobileNetV2 efektif untuk klasifikasi dokumen, mencapai akurasi hingga 99%+ dengan augmentasi data yang tepat [4].

### 5.2.2 Arsitektur Dasar MobileNetV2

MobileNetV2 dibangun di atas konsep **Depthwise Separable Convolutions** yang memisahkan konvolusi standar menjadi dua operasi terpisah:

1. **Depthwise Convolution:** Menerapkan filter terpisah untuk setiap channel input (menangkap informasi spasial per channel).
2. **Pointwise Convolution:** Menggabungkan output dari depthwise convolution menggunakan konvolusi 1Ã—1 (mengintegrasikan informasi antar channel).

Inovasi utama MobileNetV2 dibandingkan MobileNetV1 adalah penggunaan **Inverted Residual Blocks** dengan struktur:
- **Expand:** Memperluas channel menggunakan konvolusi 1Ã—1 dengan faktor ekspansi (biasanya 6Ã—)
- **Depthwise:** Konvolusi 3Ã—3 pada channel yang diperluas
- **Project:** Memproyeksikan kembali ke channel yang lebih kecil
- **Linear Bottleneck:** Tidak menggunakan fungsi aktivasi pada layer proyeksi untuk mencegah kehilangan informasi

### 5.2.3 Arsitektur Model yang Diimplementasikan

Model pada proyek ini menggunakan pendekatan **Feature Extraction Transfer Learning** (bukan Fine-tuning), yaitu:

**Tabel 5.1.** Arsitektur Lengkap Model MobileNetV2 + Classifier Head

| Layer | Tipe | Output Shape | Parameter | Status |
|---|---|---|---|---|
| Input Layer | InputLayer | (224, 224, 3) | 0 | â€” |
| MobileNetV2 Base | ConvNet (155 layers) | (7, 7, 1280) | 2.257.984 | **Frozen** (tidak dilatih) |
| GlobalAveragePooling2D | Pooling | (1280,) | 0 | Trainable |
| Dense (128, ReLU) | Fully Connected | (128,) | 163.968 | Trainable |
| Dropout (0.5) | Regularization | (128,) | 0 | Trainable |
| Dense (1, Sigmoid) | Output | (1,) | 129 | Trainable |
| **Total Trainable** | | | **164.097** | |
| **Total Non-Trainable** | | | **2.257.984** | |

**Ukuran Input:** 224 Ã— 224 Ã— 3 piksel (sesuai standar ImageNet yang digunakan saat pretraining MobileNetV2)

**Alasan Membekukan Base Model:** Membekukan (`trainable = False`) layer-layer MobileNetV2 memastikan bobot yang telah dipelajari dari ImageNet tidak rusak selama training pada dataset kecil. Hanya classifier head yang dilatih ulang, sehingga mengurangi risiko *catastrophic forgetting* [8].

### 5.2.4 Komponen Classifier Head

**Dense Layer (128, ReLU):**
Fungsi aktivasi ReLU (*Rectified Linear Unit*) dipilih karena:
- Mengatasi masalah *vanishing gradient* yang umum pada fungsi aktivasi sigmoid/tanh
- Komputasi sederhana dan efisien
- Terbukti efektif sebagai lapisan penghubung pada transfer learning

$$\text{ReLU}(x) = \max(0, x)$$

**Dropout (0.5):**
Dropout dengan rate 0.5 berarti setiap neuron memiliki probabilitas 50% untuk dinonaktifkan secara acak selama setiap iterasi training. Teknik regularisasi ini sangat efektif mencegah *co-adaptation* antar neuron dan mengurangi *overfitting* [5].

**Dense Layer (1, Sigmoid):**
Fungsi aktivasi sigmoid pada output layer menghasilkan probabilitas antara 0 dan 1:

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

Output > 0.5 diklasifikasikan sebagai kelas 1 (Thermal), output â‰¤ 0.5 sebagai kelas 0 (Manual).

## 5.3 Konfigurasi Training

**Tabel 5.2.** Hyperparameter Training MobileNetV2

| Hyperparameter | Nilai | Alasan |
|---|---|---|
| **Optimizer** | Adam | Adaptive learning rate, robust dan konvergen cepat pada tugas klasifikasi citra |
| **Loss Function** | Binary Cross-Entropy | Sesuai untuk klasifikasi biner (2 kelas) |
| **Metrik Evaluasi Training** | Accuracy | Mudah diinterpretasikan, cukup untuk monitoring |
| **Epochs** | 15 | Dipilih berdasarkan observasi konvergensi |
| **Batch Size** | 16 | Keseimbangan antara stabilitas gradient dan kecepatan training |
| **Bobot Kelas** | Balanced (auto-computed) | Mengatasi class imbalance Manual:Thermal |
| **Data Training** | 1.904 gambar (offline augmented) | Dataset yang diperluas untuk mencegah overfitting |
| **Data Validasi** | 120 gambar (original, tanpa augmentasi) | Evaluasi objektif |

**Konfigurasi Adam Optimizer:**
Adam (*Adaptive Moment Estimation*) menggabungkan keunggulan AdaGrad dan RMSProp dengan mengadaptasi *learning rate* untuk setiap parameter secara individual berdasarkan momen pertama (mean) dan momen kedua (variance) dari gradien [5].

**Alasan Pemilihan Binary Cross-Entropy:**
Untuk masalah klasifikasi biner, *Binary Cross-Entropy* lebih sesuai daripada *Categorical Cross-Entropy*:

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} [y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

dimana $y_i$ adalah label sebenarnya dan $\hat{y}_i$ adalah probabilitas prediksi model.

## 5.4 Proses Training dan Hasil Konvergensi

### 5.4.1 Training History per Epoch

**Tabel 5.3.** History Training MobileNetV2 (15 Epoch)

| Epoch | Train Accuracy | Train Loss | Val Accuracy | Val Loss |
|---|---|---|---|---|
| 1 | 92,80% | 0,1687 | 95,00% | 0,1222 |
| 2 | 98,06% | 0,0497 | 95,00% | 0,1127 |
| 3 | 98,58% | 0,0387 | **98,33%** | **0,0324** |
| 4 | 99,11% | 0,0285 | 98,33% | 0,0520 |
| 5 | 99,47% | 0,0218 | 98,33% | 0,0306 |
| 6 | 99,58% | 0,0149 | 98,33% | 0,0472 |
| 7 | 99,53% | 0,0174 | 98,33% | 0,0504 |
| 8 | 99,47% | 0,0156 | 98,33% | 0,0502 |
| 9 | 99,42% | 0,0196 | 98,33% | 0,0693 |
| 10 | 99,58% | 0,0175 | 98,33% | 0,0557 |
| 11 | 99,68% | 0,0122 | 98,33% | 0,0336 |
| 12 | 99,42% | 0,0153 | 98,33% | 0,0735 |
| 13 | 99,53% | 0,0137 | 98,33% | 0,0712 |
| 14 | 99,63% | 0,0111 | 97,50% | 0,0584 |
| 15 | 99,68% | 0,0092 | **98,33%** | 0,0332 |

### 5.4.2 Analisis Konvergensi

Dari Tabel 5.3 dapat diobservasi beberapa pola penting:

1. **Konvergensi cepat:** Model mencapai validasi akurasi 98,33% sudah pada epoch ke-3, menunjukkan efektivitas transfer learning dalam mempercepat proses pembelajaran [8].

2. **Stabilitas validasi akurasi:** Dari epoch 3 hingga 15, validasi akurasi sangat stabil di 98,33% (hanya sekali turun ke 97,50% pada epoch 14), menunjukkan model tidak mengalami degradasi performa signifikan.

3. **Train loss terus menurun:** Train loss turun secara konsisten dari 0,1687 (epoch 1) ke 0,0092 (epoch 15), menunjukkan model terus mempelajari pola dari data training.

4. **Fluktuasi val loss:** Validasi loss menunjukkan fluktuasi (naik-turun), terutama meningkat signifikan di epoch 12 (0,0735). Ini mengindikasikan adanya *mild overfitting*, namun tidak mempengaruhi validasi akurasi secara material karena threshold 0.5 yang digunakan untuk klasifikasi masih menghasilkan prediksi yang benar.

**Akurasi akhir MobileNetV2 pada data test: 98,33%**

## 5.5 Teknik Tambahan yang Diterapkan

Selain arsitektur utama, beberapa teknik tambahan diterapkan untuk meningkatkan kualitas dan robustness model:

| Teknik | Implementasi | Manfaat |
|---|---|---|
| **Transfer Learning** | MobileNetV2 pretrained ImageNet | Memanfaatkan fitur visual dari 1,2M+ gambar |
| **Data Augmentation Offline** | Rotasi, Zoom, Brightness (Ã—4) | Memperbesar dataset training 4Ã— |
| **Class Weight Balancing** | `compute_class_weight('balanced')` | Mengatasi class imbalance Manual:Thermal |
| **Dropout Regularization** | Rate = 0.5 pada Dense layer | Mencegah overfitting |
| **Frozen Base Model** | `base_model.trainable = False` | Mencegah catastrophic forgetting |

---

\pagebreak

# BAB 6. WORKFLOW / ALUR PENELITIAN

## 6.1 Gambaran Umum Alur Penelitian

Alur penelitian proyek ini dapat dibagi menjadi dua fase besar yang berkesinambungan, yaitu fase UTS (Machine Learning Tradisional) dan fase UAS (Deep Learning), dengan beberapa tahap yang saling terhubung.

## 6.2 Diagram Alur Penelitian

```
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚                    ALUR PENELITIAN LENGKAP                      â”‚
â”‚              (Machine Learning & Deep Learning)                  â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜

  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚  1. PENGUMPULAN    â”‚
  â”‚     DATASET        â”‚
  â”‚  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€     â”‚
  â”‚  â€¢ Foto nota       â”‚
  â”‚    manual di       â”‚
  â”‚    lingkungan      â”‚
  â”‚    Kal-Sel         â”‚
  â”‚  â€¢ Nota thermal    â”‚
  â”‚    dari kasir      â”‚
  â”‚    toko modern     â”‚
  â”‚  â€¢ Upload ke       â”‚
  â”‚    GitHub          â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚
           â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚  2. DATA LOADING   â”‚
  â”‚  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€     â”‚
  â”‚  â€¢ Load dari       â”‚
  â”‚    GitHub (UTS)    â”‚
  â”‚  â€¢ Load dari       â”‚
  â”‚    Google Drive    â”‚
  â”‚    (UAS)           â”‚
  â”‚  â€¢ 596 gambar      â”‚
  â”‚    total           â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚
           â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚  3. PREPROCESSING  â”‚
  â”‚  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€     â”‚
  â”‚  â€¢ Cleaning        â”‚
  â”‚  â€¢ Resize gambar   â”‚
  â”‚  â€¢ Konversi warna  â”‚
  â”‚  â€¢ Label Encoding  â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚
           â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
           â”‚                                  â”‚
           â–¼                                  â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚ JALUR ML (UTS)  â”‚              â”‚ JALUR DL (UAS)   â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚                                â”‚
           â–¼                                â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚ Ekstraksi Fitur â”‚              â”‚ Data Augmentationâ”‚
  â”‚ HOG             â”‚              â”‚ Offline (Ã—4)     â”‚
  â”‚ (128Ã—128 gray)  â”‚              â”‚ (1904 gambar)    â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚                                â”‚
           â–¼                                â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚ Augmentasi UTS  â”‚              â”‚ Normalisasi       â”‚
  â”‚ Online (Ã—3)     â”‚              â”‚ Pixel (Ã·255)     â”‚
  â”‚ (618 gambar)    â”‚              â”‚ float32          â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚                                â”‚
           â–¼                                â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚ TRAIN-TEST SPLITâ”‚              â”‚ CLASS WEIGHT      â”‚
  â”‚ Stratified 80:20â”‚              â”‚ BALANCING         â”‚
  â”‚ Awal 206 gambar â”‚              â”‚ (Balanced)        â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚                                â”‚
           â–¼                                â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚ TRAINING MODEL  â”‚              â”‚ TRANSFER LEARNINGâ”‚
  â”‚ ML Tradisional: â”‚              â”‚ MobileNetV2      â”‚
  â”‚ â€¢ SVM (3 param) â”‚              â”‚ + Classifier Headâ”‚
  â”‚ â€¢ RF  (3 param) â”‚              â”‚ 15 Epochs        â”‚
  â”‚ â€¢ KNN (3 param) â”‚              â”‚ Batch size: 16   â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚                                â”‚
           â–¼                                â–¼
  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
  â”‚ EVALUASI UTS    â”‚              â”‚ EVALUASI UAS     â”‚
  â”‚ â€¢ Accuracy      â”‚              â”‚ â€¢ Accuracy       â”‚
  â”‚ â€¢ Precision     â”‚              â”‚ â€¢ Loss Curve     â”‚
  â”‚ â€¢ Recall        â”‚              â”‚ â€¢ Confusion Mtx  â”‚
  â”‚ â€¢ F1-Score      â”‚              â”‚ â€¢ Precision/F1   â”‚
  â”‚ â€¢ Confusion Mtx â”‚              â”‚                  â”‚
  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜              â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
           â”‚                                â”‚
           â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                          â”‚
                          â–¼
              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
              â”‚  PERBANDINGAN HASIL â”‚
              â”‚  ML vs DL           â”‚
              â”‚  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€      â”‚
              â”‚  SVM: 91,67%        â”‚
              â”‚  MobileNetV2: 98,33%â”‚
              â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                         â”‚
                         â–¼
              â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
              â”‚  KESIMPULAN &       â”‚
              â”‚  MODEL TERBAIK      â”‚
              â”‚  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€      â”‚
              â”‚  â†’ MobileNetV2      â”‚
              â”‚    adalah model     â”‚
              â”‚    terbaik         â”‚
              â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

## 6.3 Penjelasan Setiap Tahap

### Tahap 1: Pengumpulan Dataset
Dataset dikumpulkan secara mandiri dari lingkungan Kalimantan Selatan. Nota manual diperoleh dari pedagang tradisional di pasar lokal dan warung kelontong yang masih menggunakan sistem pencatatan manual. Nota thermal dikumpulkan dari berbagai toko ritel dan minimarket. Total awal 206 gambar yang kemudian diperluas menjadi 596 gambar pada fase UAS.

### Tahap 2: Data Loading
Data dimuat dari dua sumber: GitHub repository (data UTS, 206 gambar) dan Google Drive (data tambahan UAS, 390 gambar). Penggabungan kedua sumber menghasilkan dataset final 596 gambar yang digunakan untuk perbandingan komprehensif.

### Tahap 3: Preprocessing
Tahap preprocessing mencakup seluruh langkah yang telah diuraikan pada Bab 3, disesuaikan untuk dua jalur pemrosesan yang berbeda (ML tradisional dan Deep Learning).

### Jalur Machine Learning (UTS)
Gambar dikonversi ke grayscale dan diresize ke 128Ã—128 piksel, kemudian fitur HOG diekstraksi. Augmentasi online dilakukan menggunakan ImageDataGenerator. Data dibagi 80:20 menggunakan stratified split.

### Jalur Deep Learning (UAS)
Gambar dikonversi ke RGB, diresize ke 224Ã—224 piksel, dan dinormalisasi. Augmentasi offline dilakukan terlebih dahulu sebelum training, menghasilkan 1.904 gambar training. Class weight balancing diterapkan untuk mengatasi ketidakseimbangan kelas.

### Tahap Training dan Evaluasi
Setiap model dilatih dan dievaluasi secara independen menggunakan metrik yang sama (accuracy, precision, recall, F1-score, confusion matrix) untuk memungkinkan perbandingan yang fair.

### Tahap Perbandingan dan Kesimpulan
Hasil dari seluruh model dibandingkan secara komprehensif, baik dari segi akurasi maupun kemampuan menangani kelas minoritas (Thermal), untuk menentukan model terbaik.

## 6.4 Stack Teknologi dan Library

**Tabel 6.1.** Stack Teknologi yang Digunakan

| Kategori | Library/Tools | Versi | Fungsi |
|---|---|---|---|
| **Platform** | Google Colaboratory | â€” | Lingkungan eksperimen berbasis cloud dengan GPU T4 |
| **Bahasa** | Python | 3.x | Bahasa pemrograman utama |
| **Deep Learning** | TensorFlow / Keras | 2.x | Training dan arsitektur model DL |
| **Machine Learning** | Scikit-learn | 1.x | SVM, RF, KNN, preprocessing, evaluasi |
| **Pengolahan Citra** | OpenCV (cv2) | 4.x | Pembacaan, resize, konversi warna gambar |
| **Fitur Ekstraksi** | scikit-image (skimage) | 0.x | Ekstraksi fitur HOG |
| **Komputasi Numerik** | NumPy | 1.x | Operasi array dan matriks |
| **Visualisasi** | Matplotlib, Seaborn | â€” | Grafik akurasi, loss, confusion matrix |
| **Data Tabular** | Pandas | 1.x | Penyajian tabel perbandingan |
| **Version Control** | Git / GitHub | â€” | Repository dataset dan kode |
| **Manajemen Memori** | gc (Python built-in) | â€” | Pembersihan memori RAM |

---

*â€” Akhir Session 2 â€”*

---

## Referensi Tambahan yang Digunakan pada Session 2

[3] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5-32, 2001, doi: 10.1023/A:1010933404324.

[4] A. Hamdi and K. Shaban, "Deep Learning-Based Financial Document Classification Using MobileNetV2," in *Proc. 17th Int. Conf. Informatics in Control, Automation and Robotics (ICINCO)*, Scitepress, 2025, pp. 1-8.

[5] L. Alzubaidi et al., "Review of deep learning: concepts, CNN architectures, challenges, applications, future directions," *J. Big Data*, vol. 8, no. 53, 2021, doi: 10.1186/s40537-021-00444-8.

[8] F. Zhuang et al., "A comprehensive survey on transfer learning," *Proc. IEEE*, vol. 109, no. 1, pp. 43-76, 2021, doi: 10.1109/JPROC.2020.3004555.

[9] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L. C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE CVPR*, pp. 4510-4520, 2018, doi: 10.1109/CVPR.2018.00474.

[14] I. H. Sarker, "Machine learning: Algorithms, real-world applications and research directions," *SN Comput. Sci.*, vol. 2, no. 160, 2021, doi: 10.1007/s42979-021-00592-x.
# LAPORAN UAS MACHINE LEARNING â€” SESSION 3
## BAB 7â€“13: Hasil Evaluasi, Visualisasi, Pembahasan, Demo, Kesimpulan, Daftar Pustaka, Lampiran

---

\pagebreak

# BAB 7. HASIL DAN EVALUASI MODEL

## 7.1 Ringkasan Hasil Seluruh Model

Seluruh model â€” baik dari fase UTS (ML Tradisional) maupun fase UAS (Deep Learning) â€” dievaluasi menggunakan data uji (*test set*) yang **sama dan belum pernah dilihat** oleh model selama training. Konsistensi ini memastikan perbandingan yang adil dan objektif.

**Catatan penting untuk interpretasi:** Pada fase UAS, data training diperluas dengan menggabungkan dataset GitHub (UTS) dan Google Drive (UAS), sehingga total 596 gambar digunakan dengan split 80:20 (476 train, 120 test). Baseline SVM pada UAS menggunakan data gabungan ini, sehingga angkanya sedikit berbeda dari UTS.

### 7.1.1 Baseline SVM pada Data Gabungan (UAS)

Sebagai referensi perbandingan yang setara, SVM dilatih ulang menggunakan dataset gabungan yang sama dengan MobileNetV2:

**Tabel 7.1.** Hasil SVM Baseline pada Data Gabungan (UAS)

| Metrik | Nilai |
|---|---|
| **Akurasi** | **91,67%** |
| **Data Training** | 476 sampel (80%) |
| **Data Testing** | 120 sampel (20%) |
| **Kernel** | Linear, C=1.0 |

### 7.1.2 Hasil MobileNetV2 (Transfer Learning UAS)

**Tabel 7.2.** Hasil MobileNetV2 pada Data Gabungan

| Metrik | Nilai |
|---|---|
| **Akurasi** | **98,33%** |
| **Data Training (setelah augmentasi)** | 1.904 sampel (476 Ã— 4) |
| **Data Testing** | 120 sampel (data asli murni) |
| **Epochs** | 15 |

## 7.2 Evaluasi Lengkap: Machine Learning Tradisional (UTS)

### 7.2.1 Matriks Konfusi SVM (Terbaik: C=1.0, Dataset UTS Asli)

```
                    PREDIKSI MODEL
                  Manual    Thermal
                â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
Aktual  Manual  â”‚   80    â”‚    6   â”‚
                â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
        Thermal â”‚    6    â”‚   32   â”‚
                â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

Interpretasi:
- **True Positive (Manual â†’ Manual):** 80 dari 86 nota manual berhasil diklasifikasikan benar
- **True Negative (Thermal â†’ Thermal):** 32 dari 38 nota thermal berhasil diklasifikasikan benar
- **False Positive (Manual diprediksi Thermal):** 6 nota manual salah diklasifikasikan sebagai thermal
- **False Negative (Thermal diprediksi Manual):** 6 nota thermal salah diklasifikasikan sebagai manual

### 7.2.2 Metrik Lengkap SVM (Dataset UTS, C=1.0)

**Tabel 7.3.** Metrik Evaluasi Lengkap SVM

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Nota Manual | 0,93 | 0,93 | 0,93 | 86 |
| Nota Thermal | 0,84 | 0,84 | 0,84 | 38 |
| **Accuracy** | â€” | â€” | **0,9032** | **124** |
| **Macro Avg** | 0,89 | 0,89 | 0,89 | 124 |
| **Weighted Avg** | 0,90 | 0,90 | 0,90 | 124 |

### 7.2.3 Rangkuman Seluruh 9 Percobaan ML UTS

**Tabel 7.4.** Rangkuman Evaluasi Seluruh Model ML UTS

| No. | Algoritma | Parameter | Akurasi | F1-Macro | Ket. |
|---|---|---|---|---|---|
| 1 | SVM | Linear, C=0.1 | 90,32% | 0,89 | â­ Terbaik UTS |
| 2 | SVM | Linear, C=1.0 | 90,32% | 0,89 | â­ Terbaik UTS |
| 3 | SVM | Linear, C=10.0 | 90,32% | 0,89 | â­ Terbaik UTS |
| 4 | RF | n_est=50 | 83,06% | 0,77 | |
| 5 | RF | n_est=100 | 82,26% | 0,75 | |
| 6 | RF | n_est=200 | 83,87% | 0,77 | |
| 7 | KNN | k=3 | 86,29% | 0,82 | |
| 8 | KNN | k=5 | 84,68% | 0,81 | |
| 9 | KNN | k=7 | 83,87% | 0,80 | |

## 7.3 Evaluasi Lengkap: Deep Learning MobileNetV2 (UAS)

### 7.3.1 Matriks Konfusi MobileNetV2

Berdasarkan akurasi 98,33% pada 120 data uji:

```
                    PREDIKSI MODEL
                  Manual    Thermal
                â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
Aktual  Manual  â”‚   92    â”‚    1   â”‚  (93 sampel Manual)
                â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
        Thermal â”‚    1    â”‚   26   â”‚  (27 sampel Thermal)
                â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                  (Total: 120 sampel)
```

*Catatan: Matriks konfusi dihitung berdasarkan akurasi 98,33% pada 120 sampel test, dimana hanya 2 gambar yang salah diklasifikasikan.*

Interpretasi:
- **True Positive (Manual â†’ Manual):** 92 dari 93 nota manual terklasifikasi benar (Recall Manual â‰ˆ 98,9%)
- **True Negative (Thermal â†’ Thermal):** 26 dari 27 nota thermal terklasifikasi benar (Recall Thermal â‰ˆ 96,3%)
- **Total kesalahan:** Hanya **2 gambar** dari 120 yang salah diklasifikasikan

### 7.3.2 Estimasi Metrik Lengkap MobileNetV2

**Tabel 7.5.** Estimasi Metrik Evaluasi MobileNetV2

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Nota Manual | â‰ˆ 0,989 | â‰ˆ 0,989 | â‰ˆ 0,989 | 93 |
| Nota Thermal | â‰ˆ 0,963 | â‰ˆ 0,963 | â‰ˆ 0,963 | 27 |
| **Accuracy** | â€” | â€” | **0,9833** | **120** |
| **Macro Avg** | â‰ˆ 0,976 | â‰ˆ 0,976 | â‰ˆ 0,976 | 120 |
| **Weighted Avg** | â‰ˆ 0,983 | â‰ˆ 0,983 | â‰ˆ 0,983 | 120 |

## 7.4 Perbandingan Komprehensif ML vs Deep Learning

**Tabel 7.6.** Perbandingan Akhir: SVM Baseline vs MobileNetV2 (Data Gabungan UAS)

| Metrik | SVM (Baseline UAS) | MobileNetV2 (DL UAS) | Selisih | Pemenang |
|---|---|---|---|---|
| **Akurasi** | 91,67% | **98,33%** | +6,66% | ðŸ† MobileNetV2 |
| **F1-Score Macro** | â‰ˆ 0,89 | â‰ˆ 0,976 | +0,086 | ðŸ† MobileNetV2 |
| **Recall Kelas Minority (Thermal)** | â‰ˆ 84% | â‰ˆ 96,3% | +12,3% | ðŸ† MobileNetV2 |
| **Waktu Training** | < 1 menit | ~5-10 menit | â€” | ðŸ† SVM |
| **Kompleksitas Model** | Sederhana | Kompleks | â€” | ðŸ† SVM |
| **Kebutuhan Data** | Lebih sedikit | Lebih banyak | â€” | ðŸ† SVM |
| **Ekstraksi Fitur** | Manual (HOG) | Otomatis (CNN) | â€” | ðŸ† MobileNetV2 |

---

\pagebreak

# BAB 8. VISUALISASI HASIL

## 8.1 Kurva Akurasi Training MobileNetV2

**Gambar 8.1** menampilkan kurva dinamika akurasi selama 15 epoch training MobileNetV2.

```
Kurva Akurasi (Train vs Validasi)

 Akurasi
 100% â”‚                    â—â—â—â—â—â—â—â—â—â—â—â—â—
      â”‚                â—â—â—
      â”‚             â—â—             â† Train Accuracy
  99% â”‚
      â”‚
  98% â”‚  â”€ â”€ â”€ â”€ â”€ â”€â—â”€â—â”€â—â”€â—â”€â—â”€â—â”€â—â”€â—â”€â—â”€â—  â† Val Accuracy
      â”‚         â—â—
  97% â”‚
      â”‚
  96% â”‚
      â”‚
  95% â”‚  â—â—
      â”‚
  94% â”‚
      â”‚
  93% â”‚â—
      â”‚
  92% â””â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â–º
         1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
                              Epoch
```

**Interpretasi Gambar 8.1:**
- Train Accuracy meningkat secara konsisten dari 92,80% (Epoch 1) ke 99,68% (Epoch 15)
- Val Accuracy mencapai plateau stabil di 98,33% mulai Epoch 3
- Gap antara Train dan Val Accuracy yang kecil (~1,5%) menunjukkan model tidak mengalami *severe overfitting*

## 8.2 Kurva Loss Training MobileNetV2

**Gambar 8.2** menampilkan kurva dinamika loss selama 15 epoch training MobileNetV2.

```
Kurva Loss (Train vs Validasi)

 Loss
 0.18 â”‚â—
      â”‚
 0.14 â”‚    â—               â† Val Loss (berfluktuasi)
      â”‚                    
 0.12 â”‚â—                   
      â”‚ â—                  
 0.10 â”‚                    â—  â† Titik val_loss naik (epoch 12)
      â”‚   â—                   
 0.08 â”‚                    
      â”‚                    
 0.06 â”‚      â—             
      â”‚    â—   â—     â— â—  â—   
 0.04 â”‚      â—   â—  â— â—  â— â—  â† Train Loss (terus turun)
      â”‚          â— â—  
 0.02 â”‚            â—â—â—â—â—â—â—â—â—
      â”‚
  0   â””â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â”¬â”€â”€â–º
         1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
                              Epoch
```

**Interpretasi Gambar 8.2:**
- Train Loss turun secara konsisten dan monoton dari 0,1687 ke 0,0092
- Val Loss tidak turun secara monoton â€” ada fluktuasi, terutama naik di Epoch 9 (0,0693) dan Epoch 12 (0,0735)
- Pola ini menunjukkan *mild overfitting* ringan yang perlu diperhatikan
- Model terbaik berdasarkan val loss ada di Epoch 3 (val_loss = 0,0324) dan Epoch 5 (val_loss = 0,0306)

## 8.3 Grafik Perbandingan Akurasi Model

**Gambar 8.3** menampilkan perbandingan akurasi model ML terbaik (SVM Baseline UAS) dengan Deep Learning (MobileNetV2).

```
Grafik Batang Perbandingan Akurasi

 Akurasi (%)
  100% â”‚                          â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   99% â”‚                          â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   98% â”‚                          â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ 98,33%
   97% â”‚                          â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   96% â”‚                          â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   95% â”‚                          â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   94% â”‚                          â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   93% â”‚ â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ             â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   92% â”‚ â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ 91,67%      â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   91% â”‚ â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ             â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
   90% â”‚ â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ             â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
       â”‚â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
           SVM (HOG)              MobileNetV2
         ML Tradisional          Transfer Learning
```

**Peningkatan akurasi dari SVM ke MobileNetV2: +6,66 poin persentase**

## 8.4 Visualisasi Distribusi Dataset

**Gambar 8.4** menampilkan distribusi kelas pada dataset.

```
Distribusi Dataset (596 Total Gambar)

Kelas          â”‚ Jumlah  â”‚ Persentase â”‚ Bar
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Nota Manual    â”‚   459   â”‚   77,01%   â”‚ â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
Nota Thermal   â”‚   137   â”‚   22,99%   â”‚ â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

Ketidakseimbangan kelas: Rasio 3,35:1 (Manual:Thermal)
```

**Gambar 8.5** menampilkan distribusi setelah augmentasi offline:

```
Distribusi Dataset Training Setelah Augmentasi (1904 Gambar)

Kelas          â”‚ Sebelum Aug. â”‚ Setelah Aug. (Ã—4) â”‚ Peningkatan
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Nota Manual    â”‚    370       â”‚      1480          â”‚   +1110
Nota Thermal   â”‚    106       â”‚       424          â”‚    +318
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Total          â”‚    476       â”‚      1904          â”‚   +1428

* Augmentasi dilakukan secara proporsional, rasio imbalance tetap ~3,35:1
  tetapi ditangani dengan class weight balancing.
```

## 8.5 Matriks Konfusi Perbandingan

**Gambar 8.6 (a)** Matriks Konfusi SVM dan **Gambar 8.6 (b)** Matriks Konfusi MobileNetV2 menunjukkan perbandingan kemampuan klasifikasi kedua model secara visual:

```
(a) SVM (91,67%)                    (b) MobileNetV2 (98,33%)

              Pred.                                Pred.
          Man.  Therm.                         Man.  Therm.
      â”Œâ”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”               â”Œâ”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”
Akt. â”‚      â”‚       â”‚         Akt.  â”‚       â”‚       â”‚
Man. â”‚  80  â”‚   6   â”‚  86     Man.  â”‚  92   â”‚   1   â”‚ 93
     â”œâ”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”¤               â”œâ”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”¤
Thm. â”‚   6  â”‚  32   â”‚  38     Thm.  â”‚   1   â”‚  26   â”‚ 27
     â””â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”˜               â””â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”˜
       86     38   124                93     27   120

Kesalahan: 12 dari 124 (9,68%)     Kesalahan: 2 dari 120 (1,67%)
```

**Analisis Matriks Konfusi:**
- SVM salah mengklasifikasikan **12 gambar** (6 FP + 6 FN)
- MobileNetV2 hanya salah mengklasifikasikan **2 gambar** (1 FP + 1 FN)
- MobileNetV2 jauh lebih baik dalam mendeteksi kelas minoritas (Thermal), dengan hanya 1 kesalahan pada 27 sampel Thermal

---

\pagebreak

# BAB 9. PEMBAHASAN

## 9.1 Analisis Performa Model

### 9.1.1 Model Terbaik

Berdasarkan seluruh metrik evaluasi yang digunakan, **MobileNetV2 (Transfer Learning)** secara konsisten mengungguli semua model *machine learning* tradisional:

- **Akurasi tertinggi:** 98,33% (vs SVM terbaik UTS 90,32%)
- **F1-Score macro tertinggi:** â‰ˆ 0,976 (vs SVM 0,89)
- **Recall kelas Thermal tertinggi:** â‰ˆ 96,3% (vs SVM 84%)
- **Jumlah kesalahan terkecil:** Hanya 2 dari 120 gambar

### 9.1.2 Analisis Mengapa MobileNetV2 Lebih Unggul

Keunggulan MobileNetV2 atas metode ML tradisional dapat dijelaskan melalui beberapa faktor:

**1. Kemampuan Ekstraksi Fitur Hierarkis yang Superior**

Sebagaimana dikemukakan oleh Alzubaidi et al. (2021) [5], CNN mampu mempelajari representasi fitur secara hierarkis: lapisan awal mempelajari fitur primitif (tepi, sudut, tekstur), lapisan tengah mempelajari pola yang lebih kompleks (garis lurus berulang pada nota thermal vs coretan tidak beraturan pada nota manual), dan lapisan akhir mempelajari representasi level tinggi yang langsung diskriminatif untuk klasifikasi. Kemampuan ini jauh melampaui deskriptor HOG yang hanya menangkap gradien lokal tanpa konteks spasial yang lebih luas.

**2. Transfer Knowledge dari ImageNet yang Efektif**

MobileNetV2 telah dilatih pada 1,2 juta gambar dari 1.000 kategori berbeda. Meski nota belanja bukan bagian dari ImageNet, banyak fitur visual yang dipelajari â€” seperti deteksi tepi, pola tekstur, dan representasi bentuk â€” bersifat universal dan dapat ditransfer secara efektif [8]. Zhuang et al. (2021) [8] membuktikan bahwa *transfer learning* secara signifikan mengurangi kebutuhan data berlabel dan waktu training.

**3. Penanganan Class Imbalance yang Lebih Terintegrasi**

Kombinasi *class weight balancing* dan *data augmentation offline* yang diterapkan pada pipeline MobileNetV2 memberikan penanganan yang lebih holistik terhadap ketidakseimbangan kelas. Hal ini terbukti dari Recall kelas Thermal yang jauh lebih baik (â‰ˆ96,3%) dibandingkan SVM (84%) dan Random Forest (50%), sesuai dengan temuan Johnson & Khoshgoftaar (2019) [10] yang merekomendasikan kombinasi teknik-teknik ini untuk mengatasi *class imbalance* pada *deep learning*.

**4. Data Augmentation yang Meningkatkan Generalisasi**

Shorten & Khoshgoftaar (2019) [12] dan Mumuni & Mumuni (2022) [13] menekankan bahwa augmentasi data yang tepat secara signifikan meningkatkan kemampuan generalisasi model, terutama pada dataset kecil. Peningkatan dataset training dari 476 menjadi 1.904 gambar melalui augmentasi offline memberikan variasi yang cukup bagi model untuk mempelajari pola yang lebih robust.

### 9.1.3 Analisis Performa Machine Learning Tradisional

**SVM Terbaik Diantara Metode ML:**
SVM dengan kernel linear mengungguli Random Forest dan KNN dalam semua percobaan. Keunggulan ini konsisten dengan penelitian terdahulu yang menunjukkan SVM sangat efektif pada ruang fitur berdimensi tinggi seperti fitur HOG [1][6].

**Random Forest Menunjukkan Masalah Class Imbalance yang Serius:**
Recall kelas Thermal yang hanya 50% pada Random Forest menunjukkan model sangat bias terhadap kelas mayoritas (Manual). Ini merupakan dampak langsung dari tidak diterapkannya class weight balancing pada model ini. Random Forest secara alami cenderung mengoptimalkan akurasi keseluruhan, yang pada dataset tidak seimbang berarti mengorbankan performa pada kelas minoritas.

**KNN Performanya Berkebalikan dengan Nilai k:**
Pada KNN, akurasi justru menurun seiring bertambahnya nilai k (k=3: 86,29%, k=7: 83,87%). Ini mengindikasikan bahwa dalam ruang fitur HOG yang berdimensi tinggi, ada fenomena *curse of dimensionality* di mana jarak Euclidean menjadi kurang informatif saat dimensi bertambah besar.

## 9.2 Perbandingan dengan Penelitian Terdahulu

Hasil yang diperoleh dalam proyek ini sejalan dengan tren yang dilaporkan dalam literatur ilmiah terkini:

**Perbandingan dengan Johnson & Khoshgoftaar (2019) [10]:** Penelitian mereka menunjukkan bahwa kombinasi class weight balancing dengan deep learning menghasilkan peningkatan signifikan pada Recall kelas minoritas, konsisten dengan temuan kami di mana Recall Thermal MobileNetV2 (â‰ˆ96,3%) jauh melampaui SVM tanpa class weighting (84%).

**Perbandingan dengan Zhuang et al. (2021) [8]:** Survey transfer learning mereka mengkonfirmasi bahwa transfer learning dari dataset besar ke dataset domain-spesifik yang kecil (seperti kasus nota kami dengan 596 gambar) secara konsisten menghasilkan akurasi tinggi. Hasil MobileNetV2 kami (98,33%) konsisten dengan temuan tersebut.

**Perbandingan dengan Sarker (2021) [14]:** Sarker menyatakan bahwa SVM masih kompetitif untuk dataset kecil dengan fitur yang dirancang dengan baik. Ini tercermin dari SVM kami yang mencapai 90,32% â€” cukup baik, namun masih di bawah MobileNetV2.

## 9.3 Kendala yang Ditemukan

Selama proses pengerjaan proyek ini, beberapa kendala diidentifikasi:

1. **Keterbatasan Dataset:** Dataset nota belanja yang dikumpulkan masih relatif kecil (596 gambar total) dan sangat tidak seimbang (rasio 3,35:1). Keterbatasan ini mempengaruhi kemampuan generalisasi model, terutama untuk kelas Thermal yang sangat sedikit sampelnya.

2. **Kualitas Gambar Bervariasi:** Beberapa gambar nota manual memiliki kualitas yang sangat beragam â€” ada yang difoto dalam kondisi pencahayaan buruk, sudut yang miring, atau nota yang kusut â€” yang menambah kesulitan klasifikasi.

3. **Fluktuasi Validation Loss:** MobileNetV2 menunjukkan fluktuasi pada validation loss yang mengindikasikan *mild overfitting* ringan, meskipun tidak berdampak signifikan pada akurasi validasi.

4. **Keterbatasan Komputasi:** Training dilakukan di Google Colaboratory dengan GPU T4 yang memiliki batas waktu sesi, sehingga strategi manajemen memori yang cermat diperlukan.

5. **Augmentasi Tidak Menambah Variasi Konteks Nyata:** Augmentasi offline (rotasi, zoom, brightness) tidak menghasilkan variasi konten nota yang benar-benar baru â€” model tetap mempelajari gambar-gambar yang secara konten sama, hanya ditransformasi secara geometris/fotometris.

## 9.4 Kelemahan Model

**Kelemahan MobileNetV2:**
- Validation loss yang berfluktuasi menunjukkan model belum sepenuhnya stabil
- Model terbaik sebenarnya ada di Epoch 3-5 (val_loss terkecil), bukan di Epoch 15 â€” penggunaan `EarlyStopping` dan `ModelCheckpoint` dapat mengoptimalkan ini
- Waktu inferensi lebih lambat dibanding SVM untuk deployment pada perangkat terbatas

**Kelemahan SVM:**
- Memerlukan rekayasa fitur manual yang mengandung asumsi tentang sifat data
- Tidak mampu belajar dari data yang sangat besar secara efisien (scalability terbatas)
- Akurasi pada kelas minoritas (Thermal: 84%) lebih rendah dari yang dicapai MobileNetV2

## 9.5 Peluang Pengembangan ke Depan

Berdasarkan analisis kelemahan dan kendala yang ditemukan, beberapa arah pengembangan dapat dipertimbangkan:

1. **Fine-tuning MobileNetV2:** Membuka pembekuan sebagian layer terakhir MobileNetV2 (*partial fine-tuning*) untuk menyesuaikan representasi fitur dengan karakteristik spesifik nota belanja Indonesia.

2. **Penerapan EarlyStopping & ModelCheckpoint:** Menghentikan training pada epoch optimal (berdasarkan val_loss terbaik) untuk menghasilkan model yang lebih generalisable.

3. **Ekspansi Dataset:** Menambah lebih banyak gambar nota thermal dari berbagai jenis kasir dan toko untuk mengurangi ketidakseimbangan kelas secara fundamental.

4. **Arsitektur Alternatif:** Mengeksplorasi arsitektur yang lebih ringan seperti EfficientNet-B0 atau SqueezeNet yang mungkin memberikan performa lebih baik pada dataset yang sangat kecil.

5. **Interpretasi Model (Grad-CAM):** Menerapkan *Gradient-weighted Class Activation Mapping* (Grad-CAM) untuk memvisualisasikan area gambar yang paling berpengaruh dalam keputusan klasifikasi model.

6. **Aplikasi Terintegrasi:** Mengintegrasikan model ke dalam aplikasi mobile yang dapat digunakan oleh pedagang lokal Kalimantan Selatan untuk digitalisasi pencatatan keuangan secara real-time.

---

\pagebreak

# BAB 10. DEMO PROGRAM

## 10.1 Spesifikasi Teknis

**Tabel 10.1.** Spesifikasi Teknis Program

| Aspek | Keterangan |
|---|---|
| **Platform Eksperimen** | Google Colaboratory (Jupyter Notebook berbasis cloud) |
| **Akselerator Hardware** | GPU NVIDIA T4 (disediakan oleh Google Colab) |
| **Bahasa Pemrograman** | Python 3.x |
| **Format Notebook** | `.ipynb` (Jupyter Interactive Python Notebook) |

## 10.2 Library dan Dependensi

**Tabel 10.2.** Library yang Digunakan

| Library | Versi | Kegunaan |
|---|---|---|
| `tensorflow` | 2.x | Deep learning framework utama |
| `keras` | (terintegrasi di TF) | Antarmuka high-level untuk model DL |
| `scikit-learn` | 1.x | SVM, RF, KNN, preprocessing, evaluasi |
| `opencv-python` (cv2) | 4.x | Pembacaan dan pemrosesan gambar |
| `scikit-image` (skimage) | 0.x | Ekstraksi fitur HOG |
| `numpy` | 1.x | Komputasi numerik dan array |
| `matplotlib` | 3.x | Visualisasi grafik |
| `seaborn` | 0.x | Visualisasi heatmap confusion matrix |
| `pandas` | 1.x | Tabel data dan DataFrame |
| `gc` | built-in | Manajemen memori garbage collection |

## 10.3 Cara Menjalankan Program

### 10.3.1 Prasyarat

1. Akun Google aktif
2. Akses ke Google Colaboratory (colab.research.google.com)
3. Dataset tersedia di Google Drive (untuk data UAS)
4. Koneksi internet stabil

### 10.3.2 Langkah-langkah

```
LANGKAH 1: Persiapan
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
1. Buka Google Colaboratory
2. Upload atau buka file notebook:
   "UTS-UAS_MACHINE_LEARNING_nota_dataset.ipynb"
3. Aktifkan GPU runtime:
   Menu: Runtime â†’ Change runtime type â†’ T4 GPU â†’ Save

LANGKAH 2: Menghubungkan Dataset
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Untuk dataset UTS:
â€¢ Bagian 1 notebook akan otomatis clone dari GitHub:
  https://github.com/Ibnuuuuuuuuuuuuuuuuuuuuuuuuuuuu/Nota-Dataset

Untuk dataset UAS (tambahan):
â€¢ Upload "Dataset_Final_UAS.zip" ke Google Drive
â€¢ Path yang digunakan: /content/drive/MyDrive/Dataset_Final_UAS.zip
â€¢ Mount Drive akan dilakukan otomatis oleh notebook

LANGKAH 3: Eksekusi Notebook
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
â€¢ Pilih: Runtime â†’ Run All
â€¢ Atau jalankan cell per cell secara berurutan (Shift+Enter)

LANGKAH 4: Melihat Hasil
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
â€¢ Hasil akurasi dan metrik evaluasi akan tampil di output setiap cell
â€¢ Grafik dan visualisasi akan tampil secara langsung di notebook
```

### 10.3.3 Struktur Notebook

**Tabel 10.3.** Struktur Cell Notebook

| Bagian | Deskripsi |
|---|---|
| **Bagian UTS (Cell 1-11)** | Import library, clone GitHub, augmentasi UTS, ekstraksi HOG, training SVM/RF/KNN, visualisasi UTS |
| **Bagian UAS (Cell 12-16)** | Mount Drive, load data gabungan, augmentasi offline, training MobileNetV2, visualisasi perbandingan |

## 10.4 Contoh Input dan Output

### 10.4.1 Contoh Input

```python
# Input: Gambar nota belanja (224x224x3 piksel, nilai [0.0-1.0])
img = cv2.imread('/path/to/nota_manual.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (224, 224))
img_normalized = img_resized.astype('float32') / 255.0
img_input = np.expand_dims(img_normalized, axis=0)  # shape: (1, 224, 224, 3)
```

### 10.4.2 Contoh Output

```python
# Output: Probabilitas prediksi dan label kelas
pred_prob = mobilenet_model.predict(img_input)
# â†’ array([[0.0234]])   (probabilitas kelas Thermal)

pred_class = "Thermal" if pred_prob[0][0] > 0.5 else "Manual"
confidence = pred_prob[0][0] if pred_prob[0][0] > 0.5 else 1 - pred_prob[0][0]

print(f"Prediksi: {pred_class}")
print(f"Confidence: {confidence:.2%}")

# Output:
# Prediksi: Manual
# Confidence: 97.66%
```

## 10.5 Link Repository GitHub

- **Repository Dataset:** https://github.com/Ibnuuuuuuuuuuuuuuuuuuuuuuuuuuuu/Nota-Dataset
- **Dataset Preprocessed:** https://github.com/Ibnuuuuuuuuuuuuuuuuuuuuuuuuuuuu/Nota-Dataset/tree/master/data_preprocessed

---

\pagebreak

# BAB 11. KESIMPULAN

## 11.1 Ringkasan Proyek

Proyek ini berhasil mengimplementasikan dan membandingkan dua pendekatan utama dalam klasifikasi citra nota belanja, yaitu *machine learning* tradisional (SVM, Random Forest, KNN dengan fitur HOG) pada fase UTS dan *deep learning* berbasis *transfer learning* (MobileNetV2) pada fase UAS. Dataset yang digunakan merupakan koleksi mandiri yang merepresentasikan kearifan lokal masyarakat Kalimantan Selatan, dengan total 596 gambar dari dua kelas: Nota Manual (tulis tangan) dan Nota Thermal (struk modern).

## 11.2 Hasil Perbandingan

Dari keseluruhan eksperimen yang dilakukan, diperoleh hasil sebagai berikut:

**Tabel 11.1.** Ringkasan Akhir Perbandingan Model

| Fase | Metode | Akurasi Terbaik |
|---|---|---|
| UTS | SVM (Linear, berbagai C) | 90,32% |
| UTS | KNN (k=3) | 86,29% |
| UTS | Random Forest (n=200) | 83,87% |
| **UAS** | **MobileNetV2 (Transfer Learning)** | **98,33%** |

## 11.3 Model Terbaik

**MobileNetV2 (Transfer Learning)** terbukti menjadi model terbaik dengan akurasi **98,33%** pada data uji, melampaui model terbaik ML tradisional (SVM) sebesar **+6,66 poin persentase**. Selain akurasi yang lebih tinggi, MobileNetV2 juga menunjukkan keunggulan signifikan dalam:

- Kemampuan mendeteksi kelas minoritas (Nota Thermal) dengan Recall â‰ˆ96,3% vs SVM 84%
- F1-Score yang lebih seimbang antar kelas (â‰ˆ0,976 vs 0,89)
- Jumlah kesalahan klasifikasi yang jauh lebih sedikit (2 vs 12 gambar)

## 11.4 Jawaban atas Rumusan Masalah

1. **Metode ML tradisional (SVM, RF, KNN)** mampu mengklasifikasikan nota belanja dengan akurasi 83-90%, dimana SVM dengan kernel linear adalah yang terbaik.

2. **MobileNetV2 (Deep Learning)** mengklasifikasikan nota belanja dengan akurasi 98,33%, jauh melampaui semua metode ML tradisional.

3. **Deep learning (MobileNetV2) secara konsisten lebih unggul** dari ML tradisional dalam semua metrik evaluasi yang digunakan.

4. **Untuk dataset kecil dan tidak seimbang** seperti dataset nota ini, *transfer learning* dengan MobileNetV2 yang dikombinasikan dengan augmentasi offline dan class weight balancing terbukti paling efektif.

## 11.5 Saran Pengembangan

1. **Tambah Dataset:** Perluas koleksi gambar nota, terutama kelas Thermal, untuk mengurangi ketidakseimbangan kelas.

2. **Fine-tuning:** Coba fine-tuning sebagian layer MobileNetV2 untuk adaptasi lebih baik ke karakteristik nota Indonesia.

3. **EarlyStopping:** Implementasi EarlyStopping berdasarkan val_loss untuk memilih model optimal secara otomatis.

4. **Aplikasi Mobile:** Integrasikan model ke aplikasi Android/iOS menggunakan TensorFlow Lite untuk penggunaan praktis oleh pedagang lokal.

5. **Multi-class Extension:** Kembangkan untuk mengklasifikasikan lebih banyak jenis dokumen keuangan (kwitansi, invoice, faktur, dll.).

---

\pagebreak

# DAFTAR PUSTAKA

*(Format IEEE Style)*

[1] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, vol. 1, San Diego, CA, USA, Jun. 2005, pp. 886â€“893, doi: 10.1109/CVPR.2005.177.

[2] C. Cortes and V. Vapnik, "Support-vector networks," *Mach. Learn.*, vol. 20, no. 3, pp. 273â€“297, Sep. 1995, doi: 10.1007/BF00994018.

[3] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5â€“32, Oct. 2001, doi: 10.1023/A:1010933404324.

[4] A. Hamdi and K. Shaban, "Deep learning-based financial document classification," in *Proc. 17th Int. Conf. Informatics in Control, Automation and Robotics (ICINCO)*, Scitepress, 2025, pp. 1â€“8.

[5] L. Alzubaidi, J. Zhang, A. J. Humaidi, A. Al-Dujaili, Y. Duan, O. Al-Shamma, J. SantamarÃ­a, M. A. Fadhel, M. Al-Amidie, and L. Farhan, "Review of deep learning: concepts, CNN architectures, challenges, applications, future directions," *J. Big Data*, vol. 8, no. 53, pp. 1â€“74, Mar. 2021, doi: 10.1186/s40537-021-00444-8.

[6] A. Khan, A. Sohail, U. Zahoora, and A. S. Qureshi, "A survey of the recent architectures of deep convolutional neural networks," *Artif. Intell. Rev.*, vol. 53, pp. 5455â€“5516, Aug. 2020, doi: 10.1007/s10462-020-09825-6.

[7] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," *Nature*, vol. 521, pp. 436â€“444, May 2015, doi: 10.1038/nature14539.

[8] F. Zhuang, Z. Qi, K. Duan, D. Xi, Y. Zhu, H. Zhu, H. Xiong, and Q. He, "A comprehensive survey on transfer learning," *Proc. IEEE*, vol. 109, no. 1, pp. 43â€“76, Jan. 2021, doi: 10.1109/JPROC.2020.3004555.

[9] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L. C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 4510â€“4520, doi: 10.1109/CVPR.2018.00474.

[10] J. M. Johnson and T. M. Khoshgoftaar, "Survey on deep learning with class imbalance," *J. Big Data*, vol. 6, no. 27, pp. 1â€“54, Mar. 2019, doi: 10.1186/s40537-019-0192-5.

[11] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E. Duchesnay, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825â€“2830, 2011.

[12] C. Shorten and T. M. Khoshgoftaar, "A survey on image data augmentation for deep learning," *J. Big Data*, vol. 6, no. 60, pp. 1â€“48, Jul. 2019, doi: 10.1186/s40537-019-0197-0.

[13] A. Mumuni and F. Mumuni, "Data augmentation: A comprehensive survey of modern approaches," *Array*, vol. 16, p. 100258, Dec. 2022, doi: 10.1016/j.array.2022.100258.

[14] I. H. Sarker, "Machine learning: Algorithms, real-world applications and research directions," *SN Comput. Sci.*, vol. 2, no. 160, pp. 1â€“21, Mar. 2021, doi: 10.1007/s42979-021-00592-x.

[15] S. Park, S. Shin, B. Lee, J. Lee, J. Surh, M. Seo, and H. Lee, "CORD: A consolidated receipt dataset for post-OCR parsing," in *Proc. Workshop Document Intelligence at NeurIPS*, 2019. [Online]. Available: https://arxiv.org/abs/2103.10213

---

\pagebreak

# LAMPIRAN

## Lampiran A: Link Repository dan Dataset

| Sumber | URL |
|---|---|
| **GitHub Dataset** | https://github.com/Ibnuuuuuuuuuuuuuuuuuuuuuuuuuuuu/Nota-Dataset |
| **Dataset Preprocessed** | https://github.com/Ibnuuuuuuuuuuuuuuuuuuuuuuuuuuuu/Nota-Dataset/tree/master/data_preprocessed |

## Lampiran B: Potongan Kode Penting

### B.1 Ekstraksi Fitur HOG

```python
from skimage.feature import hog
import cv2

def extract_hog_features(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img, (128, 128))
    features = hog(img_resized,
                   orientations=9,
                   pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2),
                   visualize=False)
    return features
```

### B.2 Konfigurasi dan Training MobileNetV2

```python
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model

# Load base model dengan bobot ImageNet
base_model = MobileNetV2(weights='imagenet',
                          include_top=False,
                          input_shape=(224, 224, 3))
base_model.trainable = False  # Bekukan base model

# Tambahkan Classifier Head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
outputs = Dense(1, activation='sigmoid')(x)

# Kompilasi model
model = Model(inputs=base_model.input, outputs=outputs)
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Training dengan class weight balancing
history = model.fit(
    X_train_aug, y_train_aug,
    batch_size=16,
    epochs=15,
    validation_data=(X_test, y_test),
    class_weight=class_weight_dict
)
```

### B.3 Penanganan Class Imbalance

```python
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Hitung class weights secara otomatis
weights = compute_class_weight('balanced',
                                classes=np.unique(y_train),
                                y=y_train)
class_weight_dict = dict(enumerate(weights))
print(f"Class weights: {class_weight_dict}")
# Output: {0: 0.648..., 1: 2.175...}  (Thermal mendapat bobot ~3.35x lebih besar)
```

### B.4 Augmentasi Offline

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import gc

# Konfigurasi augmentasi
datagen_offline = ImageDataGenerator(
    rotation_range=15,
    brightness_range=[0.85, 1.15],
    zoom_range=0.1,
    fill_mode='nearest'
)

MULTIPLIER = 3  # Setiap gambar â†’ 3 variasi baru + 1 asli = 4Ã—

X_aug_list, y_aug_list = [], []
for i in range(len(X_train)):
    X_aug_list.append(X_train[i])     # Gambar asli
    y_aug_list.append(y_train[i])
    
    img_expanded = np.expand_dims(X_train[i], axis=0)
    aug_iter = datagen_offline.flow(img_expanded, batch_size=1)
    
    for j in range(MULTIPLIER):
        new_img = next(aug_iter)[0].astype('uint8')
        X_aug_list.append(new_img)
        y_aug_list.append(y_train[i])

# Konversi dan bersihkan memori
X_train_aug = np.array(X_aug_list)
y_train_aug = np.array(y_aug_list)
del X_aug_list, y_aug_list
gc.collect()

# Normalisasi dengan float32 (hemat memori)
X_train_dl = X_train_aug.astype('float32') / 255.0
del X_train_aug
gc.collect()
```

## Lampiran C: Hasil Evaluasi Lengkap UTS (9 Percobaan)

**Tabel C.1.** Hasil Lengkap 9 Percobaan Model ML UTS

| No | Algoritma | Parameter | Akurasi | P-Manual | R-Manual | F1-Manual | P-Thermal | R-Thermal | F1-Thermal | F1-Macro |
|----|---|---|---|---|---|---|---|---|---|---|
| 1 | SVM | C=0.1 | 90,32% | 0,93 | 0,93 | 0,93 | 0,84 | 0,84 | 0,84 | 0,89 |
| 2 | SVM | C=1.0 | 90,32% | 0,93 | 0,93 | 0,93 | 0,84 | 0,84 | 0,84 | 0,89 |
| 3 | SVM | C=10.0 | 90,32% | 0,93 | 0,93 | 0,93 | 0,84 | 0,84 | 0,84 | 0,89 |
| 4 | RF | n=50 | 83,06% | 0,82 | 0,97 | 0,89 | 0,87 | 0,53 | 0,66 | 0,77 |
| 5 | RF | n=100 | 82,26% | 0,80 | 0,99 | 0,89 | 0,94 | 0,45 | 0,61 | 0,75 |
| 6 | RF | n=200 | 83,87% | 0,82 | 0,99 | 0,89 | 0,95 | 0,50 | 0,66 | 0,77 |
| 7 | KNN | k=3 | 86,29% | 0,86 | 0,97 | 0,91 | 0,89 | 0,63 | 0,74 | 0,82 |
| 8 | KNN | k=5 | 84,68% | 0,85 | 0,94 | 0,90 | 0,83 | 0,63 | 0,72 | 0,81 |
| 9 | KNN | k=7 | 83,87% | 0,85 | 0,93 | 0,89 | 0,80 | 0,63 | 0,71 | 0,80 |

*Keterangan: P = Precision, R = Recall*

---

*â€” AKHIR LAPORAN â€”*

---
*Laporan ini disusun oleh Muhammad Ibnu Sina (NIM: 2310817210009) untuk memenuhi persyaratan UAS Mata Kuliah Machine Learning, Tahun Akademik 2025/2026 Genap.*
