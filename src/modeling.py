# src/modeling.py (Versi Baru)

import os
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Concatenate
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report
import pandas as pd
import joblib

def build_cnn_model(spec_shape, meta_shape, num_labels, config):
    # Fungsi ini tidak perlu diubah karena generik
    cnn_config = config['modeling']['cnn_params']
    spec_input = Input(shape=spec_shape, name='spectrum_input')
    x = Conv1D(filters=cnn_config['conv1_filters'], kernel_size=cnn_config['conv1_kernel'], activation='relu')(spec_input)
    x = MaxPooling1D(pool_size=cnn_config['pool1_size'])(x)
    x = Conv1D(filters=cnn_config['conv2_filters'], kernel_size=cnn_config['conv2_kernel'], activation='relu')(x)
    x = MaxPooling1D(pool_size=cnn_config['pool2_size'])(x)
    x = Flatten()(x)
    meta_input = Input(shape=meta_shape, name='metadata_input')
    y = Dense(cnn_config['dense_metadata_units'], activation='relu')(meta_input)
    combined = Concatenate()([x, y])
    z = Dense(cnn_config['dense_combined_units'], activation='relu')(combined)
    z = Dropout(cnn_config['dropout_rate'])(z)
    output = Dense(num_labels, activation='sigmoid', name='output')(z)
    return Model(inputs=[spec_input, meta_input], outputs=output)

def train_model(X_spec, X_meta, y, groups, config, spectrum_type):
    # Fungsi tunggal untuk melatih, bisa menangani keduanya
    paths, model_config = config['paths'], config['modeling']
    train_config = model_config['training_params']
    
    print(f"Membagi data {spectrum_type.upper()} menggunakan GroupShuffleSplit...")
    gss = GroupShuffleSplit(n_splits=1, test_size=model_config['test_set_size'], random_state=model_config['random_state'])
    train_idx, test_idx = next(gss.split(X_spec, y, groups=groups))
    
    X_spec_train, X_spec_test = X_spec[train_idx], X_spec[test_idx]
    X_meta_train, X_meta_test = X_meta[train_idx], X_meta[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    model = build_cnn_model((X_spec.shape[1], 1), (X_meta.shape[1],), y.shape[1], config)
    optimizer = tf.keras.optimizers.Adam(learning_rate=train_config['learning_rate'])
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    early_stopping = EarlyStopping(monitor='val_loss', patience=train_config['early_stopping_patience'], restore_best_weights=True)

    model.fit([X_spec_train, X_meta_train], y_train, epochs=train_config['epochs'],
              batch_size=train_config['batch_size'], validation_split=0.2,
              callbacks=[early_stopping], verbose=1)

    print(f"\nMengevaluasi model {spectrum_type.upper()}...")
    y_pred_proba = model.predict([X_spec_test, X_meta_test])
    y_pred = (y_pred_proba > config['prediction']['probability_threshold']).astype(int)

    # Dapatkan nama label yang benar
    label_binarizer = joblib.load(os.path.join(paths['saved_models_dir'], f'label_binarizer_{spectrum_type}.joblib'))
    report = classification_report(y_test, y_pred, target_names=label_binarizer.classes_, zero_division=0)
    
    print(f"\n--- Laporan Klasifikasi Akhir ({spectrum_type.upper()}) ---")
    print(report)
    
    # Simpan model dan laporan dengan nama unik
    model.save(os.path.join(paths['saved_models_dir'], f'cnn_model_{spectrum_type}.keras'))
    with open(os.path.join(paths['reports_dir'], f'classification_report_{spectrum_type}.txt'), 'w') as f:
        f.write(report)
    
    print(f"Model dan Laporan untuk {spectrum_type.upper()} berhasil disimpan.")