# Klasifikasi Jenis Nota Belanja (Machine Learning vs Deep Learning)

Proyek ini merupakan pemenuhan tugas **Ujian Akhir Semester (UAS) Mata Kuliah Machine Learning**. 
Fokus utama dari proyek ini adalah melakukan klasifikasi otomatis terhadap dua jenis dokumen keuangan, yaitu **Nota Manual (tulis tangan)** dan **Nota Thermal (struk cetak mesin)** menggunakan pendekatan *Machine Learning* tradisional dan *Deep Learning*.

---

## 📖 Penjelasan Singkat Proyek
Dataset yang digunakan merupakan **dataset kearifan lokal** (koleksi mandiri) berupa nota belanja dari berbagai pasar tradisional, toko kelontong, dan warung di wilayah Kabupaten Balangan, Kalimantan Selatan, serta nota dari berbagai toko ritel modern. 

Proyek ini membandingkan kinerja ekstraksi fitur manual menggunakan **HOG (Histogram of Oriented Gradients)** yang diklasifikasikan dengan algoritma SVM, Random Forest, dan KNN, berbanding dengan ekstraksi fitur otomatis berbasis arsitektur *Convolutional Neural Network* (CNN) menggunakan metode **Transfer Learning (MobileNetV2)**.

**Metode yang Digunakan:**
*   **Machine Learning (UTS):** Support Vector Machine (SVM), Random Forest (RF), K-Nearest Neighbor (KNN).
*   **Deep Learning (UAS):** Transfer Learning dengan arsitektur **MobileNetV2**.

---

## 📊 Hasil Utama Model

Hasil evaluasi menunjukkan bahwa model *Deep Learning* secara signifikan mengungguli pendekatan *Machine Learning* tradisional, terutama dalam menangani ketidakseimbangan kelas (*class imbalance*).

| Metode | Algoritma / Arsitektur | Akurasi | F1-Score | Keterangan |
| :--- | :--- | :---: | :---: | :--- |
| **Machine Learning** | Support Vector Machine (Linear) | 91.67% | ~0.89 | Model ML Tradisional Terbaik |
| **Deep Learning** | **MobileNetV2 (Transfer Learning)** | **98.33%** | **~0.98** | **Model Terbaik (UAS)** |

*(Catatan: MobileNetV2 hanya salah mengklasifikasikan 2 gambar dari total 120 sampel data pengujian).*

---

## 📂 Struktur Dataset
Dataset (596 gambar) dibagi menjadi:
*   **Nota Manual:** 459 gambar (77.01%)
*   **Nota Thermal:** 137 gambar (22.99%)

Untuk mengatasi ketidakseimbangan (*imbalance*) ini pada saat *training*, kami mengaplikasikan *Data Augmentation* secara *offline* serta metode *Class Weight Balancing*.

---

## 🚀 Cara Menjalankan Program

Proyek ini dibuat menggunakan **Google Colaboratory (Python 3)**. Berikut adalah cara untuk mereproduksi hasilnya:

1. **Prasyarat:**
   *   Akun Google aktif.
   *   Browser modern (Chrome/Firefox/Edge).
   
2. **Langkah-langkah Eksekusi:**
   *   Buka [Google Colaboratory](https://colab.research.google.com/).
   *   Pilih tab **GitHub**, lalu tempel (*paste*) URL repositori ini: `https://github.com/Ibnuuuuuuuuuuuuuuuuuuuuuuuuuuuu/Nota-Dataset`
   *   Buka file `UTS-UAS_MACHINE_LEARNING_nota_dataset (4).ipynb`.
   *   Ubah tipe *runtime* untuk menggunakan akselerator perangkat keras: Klik menu **Runtime > Change runtime type > Pilih "T4 GPU" > Save**.
   *   Jalankan kode dengan menekan tombol **"Run All"** (atau `Ctrl + F9`).
   
3. **Catatan Dataset:**
   *   Bagian UTS (ML Tradisional) akan mengunduh dataset secara otomatis dari repositori GitHub ini.
   *   Bagian UAS (Deep Learning) menggunakan data tambahan yang di-*mount* melalui Google Drive.

---
*Proyek ini dikembangkan oleh Muhammad Ibnu Sina (NIM: 2310817210009) untuk Universitas Lambung Mangkurat, Tahun Akademik 2025/2026 Genap.*
