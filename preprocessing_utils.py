import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PLACEHOLDER_TEKS = {"?", "-", "tidak diisi", ""}

# Peta penulisan baku untuk tiap kolom kategorik (kunci = huruf kecil)
PEMETAAN_KATEGORI = {
    "jenis_kelamin": {"laki-laki": "Laki-laki", "perempuan": "Perempuan", "lainnya": "Lainnya"},
    "status_kuliah": {"tidak kuliah": "Tidak kuliah", "kuliah penuh waktu": "Kuliah penuh waktu",
                      "kuliah paruh waktu": "Kuliah paruh waktu"},
    "pendidikan": {"sd": "SD", "sma": "SMA", "s1": "S1", "s2": "S2", "s3": "S3"},
    "jurusan": {"stem": "STEM", "humaniora": "Humaniora", "bisnis": "Bisnis", "seni": "Seni",
                "lainnya": "Lainnya", "tanpa jurusan": "Tanpa jurusan"},
    "sumber_info": {"linkedin": "LinkedIn", "instagram": "Instagram", "teman": "Teman",
                    "website kampus": "Website kampus", "iklan": "Iklan"},
    "ukuran_perusahaan": {"oct-49": "10-49"},      # salah baca Excel dari "10-49"
    "tipe_perusahaan": {"swasta (pt)": "Swasta (PT)", "startup berpendanaan": "Startup berpendanaan",
                        "sektor publik": "Sektor publik", "startup tahap awal": "Startup tahap awal",
                        "lsm": "LSM", "lainnya": "Lainnya"},
    "sertifikasi_it": {},
    "kegiatan_ekstrakurikuler": {},
    "akses_lamaran_linkedin": {},
    "sudah_ajukan_resign": {},
    "pengalaman_relevan": {},
}


def _bersih_teks(x, pemetaan, huruf_besar=False):
    if pd.isna(x):
        return np.nan
    x = re.sub(r"\s+", " ", str(x)).strip()
    if x.lower() in PLACEHOLDER_TEKS:
        return np.nan
    if huruf_besar:
        return x.upper()
    return pemetaan.get(x.lower(), x)


def _ke_angka(x, khusus):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().lower()
    if x in khusus:
        return khusus[x]
    m = re.search(r"\d+(\.\d+)?", x)
    return float(m.group()) if m else np.nan


def _valid(s, minimum=None, maximum=None, min_eksklusif=False):
    s = pd.to_numeric(s, errors="coerce")
    if minimum is not None:
        s = s.where(s > minimum) if min_eksklusif else s.where(s >= minimum)
    if maximum is not None:
        s = s.where(s <= maximum)
    return s


def clean_data(df):
    # Pembersihan stateless: tidak mempelajari statistik apa pun dari data.
    df = df.copy()

    # 1) Kategorik: strip spasi, seragamkan penulisan, placeholder -> NaN
    for col, pemetaan in PEMETAAN_KATEGORI.items():
        if col in df.columns:
            df[col] = df[col].map(lambda v: _bersih_teks(v, pemetaan)).astype(object)
    if "kode_kota" in df.columns:
        df["kode_kota"] = df["kode_kota"].map(lambda v: _bersih_teks(v, {}, huruf_besar=True)).astype(object)

    if "kode_departemen_asal" in df.columns:      # seragamkan pemisah "_" menjadi "-"
        df["kode_departemen_asal"] = (df["kode_departemen_asal"].map(lambda v: _bersih_teks(v, {}, huruf_besar=True))
                                      .str.replace("_", "-", regex=False).astype(object))

    # 2) Kolom numerik yang tersimpan sebagai teks
    if "lama_pengalaman_thn" in df.columns:
        df["lama_pengalaman_thn"] = df["lama_pengalaman_thn"].map(
            lambda v: _ke_angka(v, {"<1": 0.5, ">20": 21})).astype(float)
    if "jeda_pindah_kerja_thn" in df.columns:
        df["jeda_pindah_kerja_thn"] = df["jeda_pindah_kerja_thn"].map(
            lambda v: _ke_angka(v, {"belum pernah": 0, ">4": 5})).astype(float)

    # 3) Nilai tidak wajar / placeholder numerik -> NaN (diimputasi di pipeline)
    if "indeks_pembangunan_kota" in df.columns:
        s = pd.to_numeric(df["indeks_pembangunan_kota"], errors="coerce")
        s = s.where(~((s > 1) & (s <= 10)), s / 10)       # salah desimal x10
        df["indeks_pembangunan_kota"] = _valid(s, 0, 1)
    if "jam_pelatihan" in df.columns:      # nilai negatif = salah tanda (sebaran |nilai| mirip data normal)
        df["jam_pelatihan"] = pd.to_numeric(df["jam_pelatihan"], errors="coerce").abs()
    aturan = {
        "skor_tes_awal": dict(minimum=0, maximum=100),     # 999 = placeholder
        "skor_kepuasan_kerja": dict(minimum=0, maximum=100),
        "jam_pelatihan": dict(minimum=0),                  # negatif tidak mungkin
        "persentase_kenaikan_gaji": dict(minimum=0, maximum=100),
        "estimasi_gaji_bulanan_juta": dict(minimum=0, min_eksklusif=True),
        "jarak_rumah_ke_kantor_km": dict(minimum=0, min_eksklusif=True),
        "jumlah_modul_selesai": dict(minimum=0),
    }
    for col, kw in aturan.items():
        if col in df.columns:
            df[col] = _valid(df[col], **kw)
    return df


class Winsorizer(BaseEstimator, TransformerMixin):
    # Memotong outlier ke batas IQR. Batas dipelajari HANYA dari data latih (fit).
    def __init__(self, faktor=1.5):
        self.faktor = faktor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.batas_bawah_ = q1 - self.faktor * iqr
        self.batas_atas_ = q3 + self.faktor * iqr
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.batas_bawah_, self.batas_atas_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
