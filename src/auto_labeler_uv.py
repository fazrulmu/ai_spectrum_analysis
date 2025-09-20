# src/auto_labeler_uv.py
# Versi dengan aturan lebih longgar + fallback "no_chromophore"

import numpy as np
from scipy.signal import find_peaks

# DEFINISI ATURAN BERDASARKAN PROMINENCE (lebih longgar)
UV_SPECTRAL_RULES = [
    {
        "group": "aromatic_ring",
        "range": (240, 280),
        "min_prominence": 0.05
    },
    {
        "group": "carbonyl_group",
        "range": (260, 320),
        "min_prominence": 0.05
    },
    {
        "group": "conjugated_system",
        "range": (200, 450),
        "min_prominence": 0.1
    },
    {
        "group": "heteroaromatic",
        "range": (220, 350),
        "min_prominence": 0.05
    },
    {
        "group": "charge_transfer",
        "range": (350, 500),
        "min_prominence": 0.05
    },
]

def autogenerate_chromophores(spectrum_df, debug=False):
    """
    Deteksi kromofor dari spektrum UV-Vis berdasarkan aturan sederhana.
    
    Parameters
    ----------
    spectrum_df : pd.DataFrame
        Data spektrum dengan kolom ['wavelength', 'log_epsilon']
    debug : bool
        Jika True, print semua puncak yang terdeteksi untuk debugging
    
    Returns
    -------
    list
        Daftar kromofor yang terdeteksi (atau ["no_chromophore"] jika tidak ada)
    """
    detected_groups = set()
    wavelengths = spectrum_df['wavelength'].values
    log_epsilons = spectrum_df['log_epsilon'].values
    
    # Cari puncak dengan ambang rendah supaya sensitif
    all_peaks, properties = find_peaks(log_epsilons, prominence=0.01, width=1)
    
    if debug:
        peak_info = list(zip(wavelengths[all_peaks], properties['prominences']))
        print("DEBUG - Peaks detected:", peak_info)
    
    for rule in UV_SPECTRAL_RULES:
        for i, peak_idx in enumerate(all_peaks):
            wavelength_at_peak = wavelengths[peak_idx]
            prominence_at_peak = properties['prominences'][i]
            
            if rule['range'][0] <= wavelength_at_peak <= rule['range'][1]:
                if prominence_at_peak >= rule['min_prominence']:
                    detected_groups.add(rule['group'])
                    break
    
    # Tambahkan fallback jika tidak ada yang lolos
    if not detected_groups:
        detected_groups.add("no_chromophore")
    
    return list(detected_groups)
