# src/auto_labeler_ir.py (Versi baru dengan Prominence)

import numpy as np
from scipy.signal import find_peaks

# DEFINISI ATURAN BERDASARKAN PROMINENCE
# Prominence mengukur seberapa menonjol sebuah puncak dari sekitarnya
SPECTRAL_RULES = [
    {"group": "alcohol_phenol", "range": (3200, 3600), "min_prominence": 0.15},
    {"group": "carboxylic_acid_oh", "range": (2500, 3300), "min_prominence": 0.1},
    {"group": "amine_nh_primary", "range": (3300, 3500), "min_prominence": 0.05},
    {"group": "amine_nh_secondary", "range": (3300, 3500), "min_prominence": 0.05},
    {"group": "alkane_ch", "range": (2850, 3000), "min_prominence": 0.1},
    {"group": "aromatic_alkene_ch", "range": (3000, 3100), "min_prominence": 0.05},
    {"group": "carbonyl_co", "range": (1680, 1750), "min_prominence": 0.25},
    {"group": "aromatic_cc", "range": (1450, 1600), "min_prominence": 0.1}
]

def autogenerate_functional_groups(spectrum_df):
    detected_groups = set()
    wavenumbers = spectrum_df['wavenumber'].values
    absorbances = spectrum_df['absorbance'].values

    # Temukan semua puncak yang signifikan di seluruh spektrum terlebih dahulu
    all_peaks, properties = find_peaks(absorbances, prominence=0.02, width=1) # Prominence minimal dasar

    for rule in SPECTRAL_RULES:
        for i, peak_idx in enumerate(all_peaks):
            wavenumber_at_peak = wavenumbers[peak_idx]
            prominence_at_peak = properties['prominences'][i]

            # Periksa apakah puncak berada dalam rentang DAN memenuhi syarat prominence
            if rule['range'][0] <= wavenumber_at_peak <= rule['range'][1]:
                if prominence_at_peak >= rule['min_prominence']:
                    detected_groups.add(rule['group'])
                    break # Lanjut ke aturan berikutnya setelah satu puncak ditemukan

    if "carbonyl_co" in detected_groups and "carboxylic_acid_oh" in detected_groups:
        detected_groups.add("carboxylic_acid_combined")

    return list(detected_groups)