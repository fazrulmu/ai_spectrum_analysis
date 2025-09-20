# Langkah 1: Proses semua data mentah
python -m src.main --task process_data

# Langkah 2: Buat file label otomatis
python -m src.main --task generate_labels

# Langkah 3: Latih model AI
python -m src.main --task train_model

# Langkah 4: Lakukan prediksi pada sampel baru
# (Ganti 'samples_to_predict/' dengan nama folder Anda)
python -m src.main --task predict --predict_dir samples_to_predict/