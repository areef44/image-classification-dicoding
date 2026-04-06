# Klasifikasi Sampah (Garbage Classification) dengan Deep Learning

Proyek ini bertujuan untuk mengklasifikasikan gambar sampah ke dalam 10 kategori berbeda menggunakan model *deep learning* berbasis arsitektur **MobileNetV2**. Model ini dilatih untuk mengenali berbagai jenis sampah guna mendukung upaya daur ulang dan pengelolaan limbah yang lebih baik.

## Dataset

Proyek ini menggunakan dataset publik dari Kaggle: **[Garbage Dataset (9 Classes)](https://www.kaggle.com/datasets/sudipp/garbage-dataset-9-classes)**. Dataset ini berisi 10 kategori sampah, yaitu:

1.  Baterai (Battery)
2.  Sampah Biologis (Biological)
3.  Karton (Cardboard)
4.  Pakaian (Clothes)
5.  Kaca (Glass)
6.  Logam (Metal)
7.  Kertas (Paper)
8.  Plastik (Plastic)
9.  Sepatu (Shoes)
10. Sampah Campuran (Trash)

*   **Total Gambar:** ~20.000 gambar
*   **Pembagian Data:** 70% Training, 15% Validation, 15% Test.

## Arsitektur Model

Model yang digunakan adalah *transfer learning* dengan **MobileNetV2** sebagai *base model*. Arsitektur lengkapnya adalah sebagai berikut:

*   **Input Layer:** (224, 224, 3)
*   **Base Model:** MobileNetV2 (pre-trained pada ImageNet, *freezed*)
*   **Head Model:**
    *   `GlobalAveragePooling2D`
    *   `Dropout(0.4)`
    *   `Dense(1024, activation='relu')`
    *   `Dropout(0.2)`
    *   `Dense(512, activation='relu')`
    *   `Dropout(0.2)`
    *   `Dense(256, activation='relu')`
    *   `Dropout(0.2)`
    *   `Dense(10, activation='softmax')`

**Total parameter:** ~4.2 Juta

## Cara Penggunaan

### 1. Setup & Instalasi
Pastikan Anda telah menginstal dependensi yang diperlukan:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn opencv-python pillow kagglehub tensorflowjs