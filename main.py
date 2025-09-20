# main.py
# main.py (Versi Baru dengan Kontrol Tipe Spektrum)

import yaml
import argparse
import os

from src.data_processing import prepare_ir_dataset, prepare_uv_dataset
from src.modeling import train_model
from src.prediction import predict_spectrum

def load_config(config_path="configs/main_config.yaml"):
    with open(config_path, 'r') as f: return yaml.safe_load(f)

def run_training(config, spectrum_type):
    if spectrum_type == 'ir':
        X_spec, X_meta, y, groups = prepare_ir_dataset(config)
    elif spectrum_type == 'uv':
        X_spec, X_meta, y, groups = prepare_uv_dataset(config)
    else:
        raise ValueError("Tipe spektrum tidak valid.")
        
    train_model(X_spec, X_meta, y, groups, config, spectrum_type)

def run_prediction(config, file_path, spectrum_type):
    predicted_groups = predict_spectrum(file_path, config, spectrum_type)
    
    if predicted_groups is not None:
        print(f"\n--- Hasil Prediksi ({spectrum_type.upper()}) ---")
        print(f"File: {os.path.basename(file_path)}")
        if predicted_groups:
            print(f"Gugus/Kromofor Terdeteksi: {', '.join(predicted_groups)}")
        else:
            print("Tidak ada gugus fungsi/kromofor yang terdeteksi.")

def main():
    parser = argparse.ArgumentParser(description="Pipeline AI Spektral (IR & UV-Vis)")
    parser.add_argument("mode", choices=["train", "predict"], help="Mode operasi")
    parser.add_argument("--type", choices=["ir", "uv"], required=True, help="Tipe spektrum yang akan diproses (ir atau uv)")
    parser.add_argument("--file", help="Path ke file .jdx untuk mode 'predict'.")
    args = parser.parse_args()
    
    config = load_config()
    
    if args.mode == "train":
        run_training(config, args.type)
    elif args.mode == "predict":
        if not args.file:
            parser.error("Argumen --file diperlukan untuk mode 'predict'.")
        run_prediction(config, args.file, args.type)

if __name__ == "__main__":
    main()