import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing_utils import clean_data, Winsorizer  # dibutuhkan model

st.set_page_config(page_title="Prediksi Pindah Kerja", layout="wide")

KOSONG = "Tidak diketahui"
JEDA = ["Belum pernah", "1", "2", "3", "4", ">4"]
LAMA = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]

LABEL = {
    "skor_kepuasan_kerja": "Skor kepuasan kerja",
    "ukuran_perusahaan": "Jumlah karyawan perusahaan",
    "indeks_pembangunan_kota": "Indeks pembangunan kota",
    "tipe_perusahaan": "Tipe perusahaan",
    "kode_kota": "Kode kota",
    "persentase_kenaikan_gaji": "Kenaikan gaji (%)",
    "jurusan": "Jurusan",
    "pendidikan": "Pendidikan",
    "status_kuliah": "Status kuliah",
    "pengalaman_relevan": "Pengalaman relevan",
    "jeda_pindah_kerja_thn": "Jeda pindah kerja terakhir (tahun)",
    "lama_pengalaman_thn": "Lama pengalaman (tahun)",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke kantor (km)",
    "jumlah_modul_selesai": "Modul pelatihan selesai",
    "sertifikasi_it": "Sertifikasi IT",
}

KELOMPOK = {
    "Kondisi kerja": ["skor_kepuasan_kerja", "persentase_kenaikan_gaji",
                      "ukuran_perusahaan", "tipe_perusahaan", "jarak_rumah_ke_kantor_km"],
    "Latar belakang": ["pendidikan", "jurusan", "status_kuliah", "pengalaman_relevan",
                       "lama_pengalaman_thn", "jeda_pindah_kerja_thn"],
    "Kota dan pelatihan": ["kode_kota", "indeks_pembangunan_kota",
                           "jumlah_modul_selesai", "sertifikasi_it"],
}

CONTOH_A = {"skor_kepuasan_kerja": 30.0, "persentase_kenaikan_gaji": 1.0,
            "ukuran_perusahaan": KOSONG, "tipe_perusahaan": KOSONG,
            "indeks_pembangunan_kota": 0.62}
CONTOH_B = {"skor_kepuasan_kerja": 90.0, "persentase_kenaikan_gaji": 18.0,
            "ukuran_perusahaan": "100-500", "tipe_perusahaan": "Swasta (PT)",
            "indeks_pembangunan_kota": 0.92}


@st.cache_resource
def muat_model():
    return joblib.load("model_deploy.joblib"), joblib.load("info_deploy.joblib")


model, info = muat_model()


def nilai_awal(fitur):
    if fitur == "jeda_pindah_kerja_thn":
        return "1"
    if fitur == "lama_pengalaman_thn":
        return "9"
    if fitur in info["opsi_kategorik"]:
        umum = {"pendidikan": "S1", "jurusan": "STEM", "status_kuliah": "Tidak kuliah",
                "pengalaman_relevan": "Ada", "kode_kota": "K103",
                "ukuran_perusahaan": "50-99", "tipe_perusahaan": "Swasta (PT)"}.get(fitur)
        return umum if umum in info["opsi_kategorik"][fitur] else KOSONG
    median = info["rentang_numerik"][fitur]["median"]
    return int(round(median)) if fitur == "jumlah_modul_selesai" else float(median)


def isi_contoh(contoh):
    for fitur, nilai in contoh.items():
        if fitur in info["rentang_numerik"]:
            r = info["rentang_numerik"][fitur]
            nilai = float(min(max(nilai, r["min"]), r["max"]))
        st.session_state[fitur] = nilai


for f in info["kolom_input"]:
    if f not in st.session_state:
        st.session_state[f] = nilai_awal(f)


def buat_input(fitur):
    label = LABEL.get(fitur, fitur)
    if fitur == "jeda_pindah_kerja_thn":
        return st.selectbox(label, JEDA, key=fitur)
    if fitur == "lama_pengalaman_thn":
        return st.selectbox(label, LAMA, key=fitur)
    if fitur in info["opsi_kategorik"]:
        pilihan = st.selectbox(label, [KOSONG] + list(info["opsi_kategorik"][fitur]), key=fitur)
        return np.nan if pilihan == KOSONG else pilihan
    r = info["rentang_numerik"][fitur]
    if fitur == "jumlah_modul_selesai":
        return st.number_input(label, int(r["min"]), int(r["max"]), step=1, key=fitur)
    langkah = 0.01 if fitur == "indeks_pembangunan_kota" else 0.5
    return st.slider(label, float(r["min"]), float(r["max"]), step=langkah, key=fitur)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
h1, h2, h3, p, label, button, input { font-family: 'IBM Plex Sans', sans-serif !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1200px; padding-top: 3.5rem; }
.kepala { background: #0F2A43; border-radius: 10px; padding: 1.6rem 2rem; margin-bottom: 1rem;
          border-bottom: 4px solid #0F766E; }
.kepala .judul { color: #fff; font-size: 1.75rem; font-weight: 600; }
.kepala .sub { color: #C5D3E0; margin-top: .25rem; }
[data-testid="stForm"] { border: 0; padding: 0; }
[class*="st-key-kartu"] { background: #fff; border: 1px solid #D9E0E7; border-radius: 10px;
                          padding: 1.1rem 1.3rem 1.3rem; }
h3 { font-size: 1.05rem !important; color: #0F2A43; }
.st-key-kartu_hasil { border-top: 4px solid #0F2A43; }
.skala { position: relative; height: 10px; border-radius: 5px; background: #E5EAF0; margin: 1.4rem 0 .5rem; }
.isi { height: 100%; border-radius: 5px; }
.batas { position: absolute; left: 50%; top: -6px; height: 22px; width: 2px; background: #0F2A43; }
.ujung { display: flex; justify-content: space-between; font-size: .78rem; color: #5B6B7C; }
.angka { font-size: 3.2rem; font-weight: 600; line-height: 1.1; }
.kepala { text-align: center; padding: 2.2rem 1.5rem; }
.kepala .judul { font-size: 2.3rem; letter-spacing: -0.01em; line-height: 1.2; }
.kepala .sub { font-size: 1.05rem; margin-top: .6rem; }
h3 { text-align: center; padding-bottom: .9rem !important; }
[data-testid="stHeaderActionElements"] { display: none; }
.stTabs [role="tablist"] { justify-content: center; gap: 2rem; }
.st-key-kartu_hasil { text-align: center; }
</style>
<div class="kepala">
<div class="judul">Prediksi Keinginan Pindah Kerja</div>
<div class="sub">Analisis profil peserta pelatihan data science</div>
</div>
""", unsafe_allow_html=True)

tab_prediksi, tab_faktor, tab_model = st.tabs(["Prediksi", "Faktor berpengaruh", "Tentang model"])

with tab_prediksi:
    form_area, hasil_area = st.columns([2.2, 1], gap="large")

    with form_area:
        a, b, _ = st.columns([1.3, 1.3, 1.4])
        a.button("Contoh: berisiko pindah", on_click=isi_contoh, args=(CONTOH_A,))
        b.button("Contoh: cenderung bertahan", on_click=isi_contoh, args=(CONTOH_B,))
        with st.form("form_peserta"):
            data = {}
            for nomor, (judul, daftar) in enumerate(KELOMPOK.items()):
                with st.container(key=f"kartu_{nomor}"):
                    st.subheader(judul)
                    kolom = st.columns(2, gap="medium")
                    aktif = [f for f in daftar if f in info["kolom_input"]]
                    for i, fitur in enumerate(aktif):
                        with kolom[i % 2]:
                            data[fitur] = buat_input(fitur)
            kirim = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

    with hasil_area, st.container(key="kartu_hasil"):
        st.subheader("Hasil")
        if not kirim:
            st.write("Belum ada prediksi. Lengkapi profil, lalu tekan **Prediksi**.")
        else:
            X_baru = clean_data(pd.DataFrame([data]))[info["kolom_input"]]
            hasil = model.predict(X_baru)[0]
            skor = float(model.predict_proba(X_baru)[0, 1])
            warna = "#B42318" if hasil == 1 else "#0F766E"
            teks = "Cenderung ingin pindah kerja" if hasil == 1 else "Cenderung bertahan"
            st.markdown(f"""
<div class="angka" style="color:{warna}">{skor:.0%}</div>
<div><b>{teks}</b></div>
<div class="skala"><div class="isi" style="width:{skor:.1%};background:{warna}"></div>
<div class="batas"></div></div>
<div class="ujung"><span>0%</span><span>batas 50%</span><span>100%</span></div>
""", unsafe_allow_html=True)
            st.caption("Skor model, bukan peluang pasti. Gunakan sebagai bahan pertimbangan, "
                       "bukan satu-satunya dasar keputusan.")

with tab_faktor:
    st.subheader("Sepuluh fitur paling berpengaruh")
    imp = pd.read_csv("feature_importance.csv").head(10)
    imp["Fitur"] = imp["fitur"].map(lambda f: LABEL.get(f, f))
    st.bar_chart(imp, x="Fitur", y="penurunan_F1", horizontal=True, height=420)
    st.caption("Penurunan F1 saat fitur diacak, dihitung pada model 21 fitur. "
               "Ini hubungan, bukan sebab-akibat.")

with tab_model:
    st.subheader("Random Forest hasil tuning, 15 fitur")
    st.table(pd.DataFrame({"Metrik": ["Accuracy", "Precision", "Recall", "F1-score"],
                           "Data uji": ["81,3%", "60,1%", "74,1%", "66,4%"]}).set_index("Metrik"))
    st.write("Dari peserta yang diprediksi ingin pindah, sekitar 6 dari 10 memang ingin pindah. "
             "Dari yang benar-benar ingin pindah, sekitar 7 dari 10 terdeteksi.")