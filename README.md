# Sistem Rekomendasi Film (Hybrid: CBF & Collaborative Filtering)

Proyek *Machine Learning Terapan* yang membangun sistem rekomendasi film menggunakan **The Movies Dataset** dengan dua pendekatan algoritma:
1. **Content-Based Filtering (CBF)**: `TfidfVectorizer` + `Cosine Similarity` pada fitur genre film.
2. **Collaborative Filtering (CF)**: arsitektur deep learning **`RecommenderNet`** berbasis Keras/TensorFlow.

## Dataset
Unduh dari Kaggle (*The Movies Dataset* oleh Rounak Banik):
- `movies_metadata.csv` (**45.466** baris awal; 30 duplikat ID dihapus; sampel **10.000** film untuk CBF)
- `ratings_small.csv` (**100.004** rating dari **671** pengguna; **2.800** film unik setelah sinkronisasi metadata untuk CF)

> File dataset `.csv` tidak disertakan di repositori ini.

## Hasil Evaluasi
| Pendekatan | Metode | Metrik Utama | Hasil |
|---|---|---|---|
| **Content-Based Filtering** | TF-IDF (`10000 × 22`) + Cosine Similarity | Precision@5 (*Toy Story*) | **100.00%** (5/5 relevan) |
| **Collaborative Filtering** | `RecommenderNet` (Embedding 50, L2 `1e-6`, 15 epoch) | Train / Val RMSE | **0.1985** / **0.2118** |

## Library Utama
`tensorflow`, `keras`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`

## Penulis
**M Rizki, S.Kom** — [LinkedIn](https://www.linkedin.com/in/kiyri)