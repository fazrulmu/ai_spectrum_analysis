# src/data_processing.py (Versi FINAL dengan fallback UV & IR)

import jcamp
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
import re
import os
import glob
from tqdm import tqdm
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer
import joblib

from src.auto_labeler import autogenerate_functional_groups
from src.auto_labeler_uv import autogenerate_chromophores

# -------------------------------
# Parser JDX
# -------------------------------
def parse_jdx(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        lines = content.splitlines()
        metadata = {'file_path': file_path}
        for line in lines:
            if line.startswith('##'):
                parts = line[2:].split('=', 1)
                if len(parts) == 2:
                    key, value = parts[0].strip().lower(), parts[1].strip()
                    metadata[key] = value

        # --- Coba pakai jcamp.jcamp_read dulu
        try:
            jcamp_dict = jcamp.jcamp_read(content)
            x, y = jcamp_dict.get('x', np.array([])), jcamp_dict.get('y', np.array([]))
        except Exception:
            x, y = np.array([]), np.array([])

        # --- Fallback: XYPOINTS (sudah ada di versi lama)
        if x.size == 0 and 'xypoints' in metadata:
            x_manual, y_manual = [], []
            in_data_block = False
            for line in lines:
                line = line.strip()
                if line.startswith('##END='):
                    in_data_block = False
                if in_data_block:
                    try:
                        parts = re.split(r'[,;\s]+', line)
                        if len(parts) >= 2:
                            x_manual.append(float(parts[0]))
                            y_manual.append(float(parts[1]))
                    except (ValueError, IndexError):
                        continue
                if line.startswith('##XYPOINTS='):
                    in_data_block = True
            if x_manual:
                x, y = np.array(x_manual), np.array(y_manual)

        # --- NEW: Fallback untuk XYDATA (X++(Y..Y)) ---
        if x.size == 0 and any("##xydata" in l.lower() for l in lines):
            x_vals, y_vals = [], []
            x_step = None
            start_x = None
            for line in lines:
                line = line.strip()
                if re.match(r'^[0-9]', line):  # line data numeric
                    parts = line.split()
                    if start_x is None:
                        start_x = float(parts[0])
                        current_x = start_x
                    else:
                        current_x = float(parts[0])
                    y_series = [float(v) for v in parts[1:]]
                    for v in y_series:
                        x_vals.append(current_x)
                        y_vals.append(v)
                        if x_step is None and len(x_vals) >= 2:
                            x_step = abs(x_vals[-1] - x_vals[-2])
                        current_x -= x_step if x_step else 1
            if x_vals:
                x, y = np.array(x_vals), np.array(y_vals)

        if x.size == 0 or y.size == 0 or len(x) < 10:
            return None

        diff_x = np.diff(x)
        if not (np.all(diff_x >= 0) or np.all(diff_x <= 0)):
            return None

        return {"metadata": metadata, "x": x, "y": y}
    except Exception:
        return None


# -------------------------------
# Preprocessing
# -------------------------------
def preprocess_spectrum(data, config, spectrum_type, normalize=True):
    x, y, metadata = data['x'], data['y'], data['metadata']

    # Cleaning
    df = pd.DataFrame({'x': x, 'y': y})
    df_cleaned = df.groupby('x', as_index=False).mean()
    df_sorted = df_cleaned.sort_values(by='x').reset_index(drop=True)
    x_clean, y_clean = df_sorted['x'].values, df_sorted['y'].values

    if spectrum_type == 'ir':
        # IR konvensi: x menurun
        if x_clean[0] < x_clean[-1]:
            x_final, y_final = x_clean[::-1], y_clean[::-1]
        else:
            x_final, y_final = x_clean, y_clean

        if 'transmittance' in metadata.get('yunits', '').lower():
            y_final = 2 - np.log10(np.clip(y_final, 1e-9, 100))

        grid_config = config['preprocessing']['ir_grid']
        grid = np.linspace(grid_config['start'], grid_config['stop'], grid_config['num_points'])
        output_df = pd.DataFrame({'wavenumber': grid})
        output_col_name = 'absorbance'

    elif spectrum_type == 'uv':
        x_final, y_final = x_clean, y_clean  # UV sudah menaik
        grid_config = config['preprocessing']['uv_grid']
        grid = np.linspace(grid_config['start'], grid_config['stop'], grid_config['num_points'])
        output_df = pd.DataFrame({'wavelength': grid})
        output_col_name = 'log_epsilon'
    else:
        raise ValueError("Tipe spektrum tidak valid.")

    f = interp1d(x_final, y_final, bounds_error=False, fill_value=0.0)
    y_resampled = f(grid)
    y_smoothed = savgol_filter(y_resampled, window_length=7, polyorder=2)

    if normalize:
        min_val, max_val = np.min(y_smoothed), np.max(y_smoothed)
        y_out = (y_smoothed - min_val) / (max_val - min_val) if max_val > min_val else y_smoothed
    else:
        y_out = y_smoothed

    output_df[output_col_name] = y_out
    return output_df

# -------------------------------
# Metadata feature
# -------------------------------
def extract_metadata_feature(metadata):
    state = metadata.get('state', 'unknown').lower()
    if 'solid' in state:
        phase = 'solid'
    elif 'gas' in state:
        phase = 'gas'
    elif 'liquid' in state:
        phase = 'liquid'
    elif 'solution' in state:
        phase = 'solution'
    else:
        phase = 'unknown'
    return [phase]

# -------------------------------
# Dataset IR
# -------------------------------
def prepare_ir_dataset(config):
    paths = config['paths']

    all_jdx = glob.glob(os.path.join(paths['raw_data_dir'], '**', '*.jdx'), recursive=True)
    all_files = [f for f in all_jdx if re.search(r'(ftir|ft-ir|ir)', os.path.basename(f), re.IGNORECASE)]

    spectra, metas, labels, groups = [], [], [], []
    print("Mempersiapkan dataset IR...")
    print("Ditemukan file IR:", len(all_files))

    for file_path in tqdm(all_files):
        cas_no = os.path.basename(os.path.dirname(file_path))
        raw_data = parse_jdx(file_path)
        if not raw_data:
            print("❌ Parse gagal:", file_path)
            continue

        processed_df = preprocess_spectrum(raw_data, config, 'ir', normalize=True)
        if processed_df is None or processed_df.empty:
            print("⚠️ Spektrum kosong setelah preprocess:", file_path)
            continue

        if 'absorbance' not in processed_df.columns:
            print("⚠️ Kolom 'absorbance' tidak ada:", file_path, " -> kolom tersedia:", processed_df.columns.tolist())
            continue

        gen_labels = autogenerate_functional_groups(processed_df)
        if not gen_labels:
            print("ℹ️ Tidak ada label, fallback dipakai:", file_path)
            gen_labels = ["no_functional_group"]

        try:
            spectra.append(processed_df['absorbance'].values)
            metas.append(extract_metadata_feature(raw_data['metadata']))
            labels.append(gen_labels)
            groups.append(cas_no)
        except Exception as e:
            print("⚠️ Gagal append data:", file_path, " ->", str(e))

    if not spectra:
        raise ValueError("Tidak ada file IR valid ditemukan. Semua gagal diparse atau kosong.")

    # Encoder metadata & label
    meta_encoder = OneHotEncoder(handle_unknown='ignore')
    X_meta = meta_encoder.fit_transform(metas).toarray()

    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(labels)

    print("\nKelas IR ditemukan:", mlb.classes_)
    os.makedirs(paths['saved_models_dir'], exist_ok=True)
    joblib.dump(meta_encoder, os.path.join(paths['saved_models_dir'], 'metadata_encoder_ir.joblib'))
    joblib.dump(mlb, os.path.join(paths['saved_models_dir'], 'label_binarizer_ir.joblib'))
    print("Encoder IR disimpan.")

    X_spec = np.array(spectra).reshape(len(spectra), -1, 1)
    return X_spec, X_meta, y, np.array(groups)

# -------------------------------
# Dataset UV
# -------------------------------
def prepare_uv_dataset(config):
    paths = config['paths']

    all_jdx = glob.glob(os.path.join(paths['raw_data_dir'], '**', '*.jdx'), recursive=True)
    all_files = [f for f in all_jdx if re.search(r'uv[\-\s]?vis', os.path.basename(f), re.IGNORECASE)]

    spectra, metas, labels, groups = [], [], [], []
    print("Mempersiapkan dataset UV-Vis...")
    print("Ditemukan file UV:", len(all_files))

    for file_path in tqdm(all_files):
        cas_no = os.path.basename(os.path.dirname(file_path))
        raw_data = parse_jdx(file_path)
        if raw_data:
            unnormalized_df = preprocess_spectrum(raw_data, config, 'uv', normalize=False)
            gen_labels = autogenerate_chromophores(unnormalized_df)

            # --- fallback ---
            if not gen_labels:
                gen_labels = ["no_chromophore"]

            normalized_df = preprocess_spectrum(raw_data, config, 'uv', normalize=True)
            spectra.append(normalized_df['log_epsilon'].values)
            metas.append(extract_metadata_feature(raw_data['metadata']))
            labels.append(gen_labels)
            groups.append(cas_no)

    if not spectra:
        raise ValueError("Tidak ada file UV-Vis valid ditemukan. Periksa pola nama (*.jdx).")

    meta_encoder = OneHotEncoder(handle_unknown='ignore')
    X_meta = meta_encoder.fit_transform(metas).toarray()

    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(labels)

    print("\nKelas UV ditemukan:", mlb.classes_)
    os.makedirs(paths['saved_models_dir'], exist_ok=True)
    joblib.dump(meta_encoder, os.path.join(paths['saved_models_dir'], 'metadata_encoder_uv.joblib'))
    joblib.dump(mlb, os.path.join(paths['saved_models_dir'], 'label_binarizer_uv.joblib'))
    print("Encoder UV disimpan.")

    X_spec = np.array(spectra).reshape(len(spectra), -1, 1)
    return X_spec, X_meta, y, np.array(groups)
