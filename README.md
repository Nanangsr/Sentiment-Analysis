# Analisis Sentimen Ulasan Mobile Legends (LSTM, BiLSTM, GRU)

Klasifikasi sentimen 297.000 ulasan Google Play untuk Mobile Legends: Bang Bang (dataset Kaggle "mobile-legend-playstore-dataset") dengan tiga model deep learning.

## Data dan label
- Ulasan dengan bintang 4–5 = positif, 1–3 = negatif. Bintang 3 dimasukkan ke negatif; ini keputusan pemodelan yang memengaruhi hasil.
- Pembersihan teks (karakter khusus, angka, huruf kecil, stopword), tokenizer 5.000 kata, panjang 200 token.
- Data uji: 20% (59.400 ulasan).

## Hasil (data uji)
| Model | Akurasi | Macro F1 |
|---|---|---|
| LSTM | 0,88 | 0,87 |
| BiLSTM | 0,88 | 0,87 |
| GRU | 0,82 | 0,81 |

LSTM dan BiLSTM **setara**; BiLSTM tidak lebih baik pada data ini meskipun pelatihannya sekitar 1,6 kali lebih lama per epoch. GRU lebih rendah dan tidak stabil saat dilatih (loss epoch pertama meledak hingga ratusan juta), kemungkinan karena tidak ada gradient clipping.

## Keterbatasan dan langkah berikutnya
- Belum ada baseline sederhana (misalnya TF-IDF + regresi logistik) untuk membuktikan model deep learning memang perlu.
- Label diturunkan dari bintang, bukan anotasi manual.
- Hanya 3 epoch per model.

## Teknologi
Python, TensorFlow/Keras, scikit-learn, NLTK, Matplotlib, Seaborn, WordCloud.
