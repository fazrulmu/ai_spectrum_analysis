# src/prediction.py (Versi Baru)

import os
import joblib
import numpy as np
import tensorflow as tf
from src.data_processing import parse_jdx, preprocess_spectrum, extract_metadata_feature

def predict_spectrum(file_path, config, spectrum_type):
    paths = config['paths']
    
    # Muat artefak yang sesuai (IR atau UV)
    try:
        model = tf.keras.models.load_model(os.path.join(paths['saved_models_dir'], f'cnn_model_{spectrum_type}.keras'))
        meta_encoder = joblib.load(os.path.join(paths['saved_models_dir'], f'metadata_encoder_{spectrum_type}.joblib'))
        label_binarizer = joblib.load(os.path.join(paths['saved_models_dir'], f'label_binarizer_{spectrum_type}.joblib'))
    except Exception as e:
        print(f"Error: Gagal memuat model/encoder untuk tipe '{spectrum_type}'. Latih dulu modelnya.")
        return None

    raw_data = parse_jdx(file_path)
    if not raw_data: return None
        
    processed_df = preprocess_spectrum(raw_data, config, spectrum_type)
    
    if spectrum_type == 'ir':
        spectrum_vector = processed_df['absorbance'].values
    else: # uv
        spectrum_vector = processed_df['log_epsilon'].values
        
    spectrum_input = spectrum_vector.reshape(1, -1, 1)
    
    metadata_vector = extract_metadata_feature(raw_data['metadata'])
    metadata_input = meta_encoder.transform([metadata_vector]).toarray()
    
    prediction_proba = model.predict([spectrum_input, metadata_input])
    prediction_binary = (prediction_proba > config['prediction']['probability_threshold']).astype(int)
    
    predicted_labels = label_binarizer.inverse_transform(prediction_binary)
    
    return predicted_labels[0]