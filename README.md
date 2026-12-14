# Klasifikasi Performa Siswa Ujian Masuk Perguruan Tinggi Menggunakan Graph Convolutional Network pada Similarity-Based Graph

Proyek mata kuliah **Graf Sains Data** — S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

## Ringkasan

Klasifikasi konvensional pada data tabular menganalisis setiap siswa secara terpisah. Proyek ini memanfaatkan **hubungan antarsiswa**: setiap siswa menjadi satu *node*, dua siswa dihubungkan dengan *edge* bila karakteristik pendidikan dan sosialnya mirip (diukur dengan **Hamming Distance**), lalu sebuah **Graph Convolutional Network (GCN)** mengklasifikasikan *node classification* performa siswa ke empat kategori: **Excellent, Vg, Good, Average**.

## Dataset

- Sumber: [Student Performance on an Entrance Examination (UCI)](https://archive.ics.uci.edu/dataset/582/student+performance+on+an+entrance+examination), file `data/CEE_DATA.arff`.
- 666 baris awal, tanpa *missing value*, seluruh fitur kategorikal.
- Target: `Performance` (Excellent, Vg, Good, Average).
- Setelah penghapusan duplikat penuh, tersisa **622 node**.

## Metode

**1. Preprocessing.** Pemisahan fitur dan target, penghapusan duplikat penuh, dan EDA (termasuk analisis asosiasi fitur dengan target).

**2. Fitur node.** One-Hot Encoding atribut kategorikal menjadi matriks fitur `X`.

**3. Pembentukan graf.** Kemiripan dua siswa dihitung dari Hamming Distance pada atribut kategorikal asli:

`S(i, j) = 1 − D(i, j)`, edge dibentuk bila `S(i, j) ≥ τ`.

Atribut `Performance` **tidak** dipakai untuk membentuk edge. Tiga skenario threshold dibandingkan:

| Skenario | Minimal atribut sama | τ | File edge |
|---|---|---|---|
| 1 | 8 dari 11 | 0,73 | `edges_08.npy` |
| 2 | 9 dari 11 | 0,82 | `edges_09.npy` |
| 3 | 10 dari 11 | 0,91 | `edges_010.npy` |

**4. Pembagian data.** *Transductive learning*: seluruh siswa berada dalam satu graf, sedangkan train/validasi/test dibagi pada node. Pembagian memakai `StratifiedGroupKFold` dengan grup `profile_id` (siswa dengan profil identik tidak terpisah antar subset). Hasilnya disimpan di `data/split.csv`.

**5. Model.** Dua lapisan GCN (`GCNConv`) dengan ReLU dan dropout, dilanjutkan lapisan Linear ke 4 kelas. *Self-loop* dan normalisasi adjacency `D̂^(-1/2) Â D̂^(-1/2)` dilakukan otomatis oleh `GCNConv`. Fungsi loss: Cross-Entropy (softmax dipakai saat inferensi).

**6. Pemilihan model.** Threshold τ, hyperparameter, dan epoch terbaik dipilih berdasarkan **macro F1 pada data validasi**. Data test hanya dipakai untuk evaluasi akhir.

**7. Evaluasi.** Accuracy, Precision, Recall, F1-Score (macro), dan Cross-Entropy Loss pada data test, ditambah confusion matrix.

## Struktur Repositori

```
.
├── data/
│   ├── CEE_DATA.arff          # data mentah
│   ├── data_clean.csv         # data bersih
│   ├── split.csv              # profile_id, split, fold
│   ├── X.npy, y.npy           # hasil notebook 02
│   └── edges_*.npy            # edge_index untuk tiap threshold
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_features_graph.ipynb
│   ├── 03_graph_check_baseline.ipynb
│   ├── 04_train_gcn.ipynb
│   └── 05_evaluation_inference.ipynb
├── results/                   # model, history, tabel, dan gambar
├── requirements.txt
└── README.md
```

## Alur Notebook

| No | Notebook | Isi |
|---|---|---|
| 01 | `01_eda_preprocessing` | Pembersihan data, EDA, pembagian data | 
| 02 | `02_features_graph` | Pembentukan fitur node dengan OHE & pembentukan graf dengan Hamming distance | 
| 03 | `03_graph_check_baseline` | Pemeriksaan kualitas graf (derajat, komponen, homophily, centrality) | 
| 04 | `04_train_gcn` | Training GCN 3 skenario serta hyperparameter tuning| 
| 05 | `05_evaluation_inference` | Evaluasi data test dan inferensi |

Jalankan **berurutan dari 01 sampai 05**.

## Cara Menjalankan

```bash
git clone https://github.com/serafiua/student-performance-gcn
cd student-performance-gcn
pip install -r requirements.txt
jupyter notebook
```
