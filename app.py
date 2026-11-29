import os
import re
import time
import sqlite3
from datetime import datetime

import cv2
import numpy as np
import easyocr
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file

app = Flask(__name__)

# --- KONFIGURASI DIREKTORI & BASIS DATA (SELARAS DENGAN ktp_database.db) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "ktp_database.db")
UPLOAD_FOLDER = os.path.join("static", "citra_ktp")
EXPORT_FOLDER = os.path.join("static", "rekap")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(EXPORT_FOLDER, exist_ok=True)

# --- INISIALISASI MESIN OCR ---
print("Menginisialisasi EasyOCR...")
ocr_reader = easyocr.Reader(["id", "en"], gpu=False)
print("EasyOCR siap digunakan.")


# --- FUNGSI BASIS DATA ---
def koneksi_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def siapkan_tabel():
    conn = koneksi_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS data_ktp (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu_input TEXT,
            nik TEXT,
            nama TEXT,
            tempat_lahir TEXT,
            tgl_lahir TEXT,
            jenis_kelamin TEXT,
            gol_darah TEXT,
            alamat TEXT,
            rt_rw TEXT,
            kel_desa TEXT,
            kecamatan TEXT,
            agama TEXT,
            status_perkawinan TEXT,
            pekerjaan TEXT,
            kewarganegaraan TEXT,
            file_citra TEXT
        )
    """)

    # Tambah kolom pelengkap bila tabel data_ktp sudah ada sebelumnya tanpa kolom tersebut
    kolom_ada = [r["name"] for r in conn.execute("PRAGMA table_info(data_ktp)").fetchall()]
    tambahan_kolom = {
        "waktu_input": "TEXT",
        "gol_darah": "TEXT",
        "rt_rw": "TEXT",
        "kel_desa": "TEXT",
        "kecamatan": "TEXT",
        "agama": "TEXT",
        "status_perkawinan": "TEXT",
        "pekerjaan": "TEXT",
        "kewarganegaraan": "TEXT",
        "file_citra": "TEXT",
    }
    for nama_kolom, tipe_kolom in tambahan_kolom.items():
        if nama_kolom not in kolom_ada:
            conn.execute(f"ALTER TABLE data_ktp ADD COLUMN {nama_kolom} {tipe_kolom}")

    conn.commit()
    conn.close()


siapkan_tabel()


# --- FUNGSI PRA-PEMROSESAN CITRA ---
def potong_area_kartu(citra):
    tinggi, lebar = citra.shape[:2]
    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(abu, (5, 5), 0)
    tepi = cv2.Canny(blur, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    tutup = cv2.morphologyEx(tepi, cv2.MORPH_CLOSE, kernel)

    kontur, _ = cv2.findContours(tutup, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return citra

    terbesar = max(kontur, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(terbesar)
    rasio_luas = (w * h) / float(lebar * tinggi)
    rasio_aspek = w / float(max(h, 1))

    if 0.25 <= rasio_luas <= 0.94 and 1.30 <= rasio_aspek <= 1.90:
        pad_x = int(w * 0.015)
        pad_y = int(h * 0.015)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(lebar, x + w + pad_x)
        y2 = min(tinggi, y + h + pad_y)
        return citra[y1:y2, x1:x2]

    return citra


def luruskan_citra(abu):
    thresh = cv2.threshold(abu, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return abu
    sudut = cv2.minAreaRect(coords)[-1]
    if sudut < -45:
        sudut = -(90 + sudut)
    else:
        sudut = -sudut

    if 0.3 < abs(sudut) <= 12.0:
        tinggi, lebar = abu.shape[:2]
        pusat = (lebar // 2, tinggi // 2)
        matriks = cv2.getRotationMatrix2D(pusat, sudut, 1.0)
        return cv2.warpAffine(
            abu, matriks, (lebar, tinggi),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    return abu


def perjelas_citra_ktp(jalur_awal, jalur_hasil, mode_peningkatan=True):
    citra = cv2.imread(jalur_awal)
    if citra is None:
        raise ValueError("File citra tidak dapat dibaca.")

    citra = potong_area_kartu(citra)
    tinggi, lebar = citra.shape[:2]

    if lebar < 1800:
        rasio = 1800.0 / max(lebar, 1)
        citra = cv2.resize(
            citra, (int(lebar * rasio), int(tinggi * rasio)),
            interpolation=cv2.INTER_CUBIC
        )

    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    abu = luruskan_citra(abu)

    if mode_peningkatan:
        halus = cv2.bilateralFilter(abu, 7, 45, 45)
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        kontras = clahe.apply(halus)
        kernel_tajam = np.array([[0, -0.4, 0], [-0.4, 2.6, -0.4], [0, -0.4, 0]])
        hasil = cv2.filter2D(kontras, -1, kernel_tajam)
    else:
        hasil = abu

    cv2.imwrite(jalur_hasil, hasil)
    return hasil


# --- PENYUSUNAN BARIS & EKSTRAKSI FIELD KTP ---
def susun_baris_spasial(hasil_ocr, lebar_gambar, tinggi_gambar):
    kotak_teks = []
    for bbox, teks, skor in hasil_ocr:
        bersih = teks.strip()
        if skor < 0.01 or not bersih:
            continue

        titik_x = [pt[0] for pt in bbox]
        titik_y = [pt[1] for pt in bbox]
        x_kiri = min(titik_x)
        y_tengah = sum(titik_y) / len(titik_y)
        tinggi = max(titik_y) - min(titik_y)

        up = bersih.upper()
        if x_kiri > lebar_gambar * 0.78 and y_tengah > tinggi_gambar * 0.35 and "GOL" not in up and "DARAH" not in up:
            continue

        kotak_teks.append({
            "x_kiri": x_kiri,
            "x_rel": x_kiri / float(max(lebar_gambar, 1)),
            "y_tengah": y_tengah,
            "tinggi": tinggi,
            "teks": bersih
        })

    if not kotak_teks:
        return []

    rata_tinggi = sum(item["tinggi"] for item in kotak_teks) / len(kotak_teks)
    batas_y = max(14.0, min(34.0, rata_tinggi * 0.62))

    kotak_teks.sort(key=lambda item: (item["y_tengah"], item["x_kiri"]))
    kelompok_baris = []
    for item in kotak_teks:
        masuk = False
        for baris in kelompok_baris:
            y_baris = sum(b["y_tengah"] for b in baris) / len(baris)
            if abs(item["y_tengah"] - y_baris) <= batas_y:
                baris.append(item)
                masuk = True
                break
        if not masuk:
            kelompok_baris.append([item])

    baris_terstruktur = []
    for baris in kelompok_baris:
        baris.sort(key=lambda b: b["x_kiri"])
        teks_penuh = re.sub(r"\s+", " ", " ".join(b["teks"] for b in baris)).strip()
        token_nilai = [b["teks"] for b in baris if b["x_rel"] >= 0.28]
        teks_nilai = re.sub(r"\s+", " ", " ".join(token_nilai)).strip()

        if teks_penuh:
            baris_terstruktur.append({
                "penuh": teks_penuh,
                "nilai": teks_nilai if teks_nilai else teks_penuh,
            })

    return baris_terstruktur


def normalisasi_angka(teks):
    peta = str.maketrans({
        "O": "0", "o": "0", "Q": "0", "D": "0",
        "I": "1", "l": "1", "|": "1", "!": "1",
        "Z": "2", "z": "2",
        "S": "5", "s": "5",
        "G": "6",
        "T": "7",
        "B": "8"
    })
    return teks.translate(peta)


def rapikan_nilai(teks):
    teks = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9/() -]+$", "", teks).strip()
    teks = re.sub(r"^(?:[|:;=-]\s*)+", "", teks).strip()
    teks = re.sub(r"(?:\s*[|:;=-])+$", "", teks).strip()
    return re.sub(r"\s+", " ", teks).upper()


def bersihkan_prefix_label(teks):
    hasil = teks
    if ":" in hasil:
        hasil = hasil.split(":", 1)[1]
    elif ";" in hasil:
        hasil = hasil.split(";", 1)[1]

    pola_awal = [
        r"^(?:NAMA\s*LENGKAP|NAMA|NAMG|NMA|NAM)\b[\s:;-]*",
        r"^(?:TEMPAT/?TGL\s*LAHIR|TEMPAT\s*TGL\s*LAHIR|TEMPAT|TGL\s*LAHIR|LAHIR)\b[\s:;-]*",
        r"^(?:JENIS\s*KELAMIN|KELAMIN)\b[\s:;-]*",
        r"^(?:ALAMAT|ALAMAL|ALMT|ALAM)\b[\s:;-]*",
        r"^(?:RT/?RW|RT\s*RW)\b[\s:;-]*",
        r"^(?:KELURAHAN/?DESA|KEL/?DESA|KELL?DESA|KEL[I1|]DESA|KELURAHAN|DESA|KEL)\b[\s:;-]*",
        r"^(?:KECAMATAN|KECAMATN|KEC)\b[\s:;-]*",
        r"^(?:AGAMA)\b[\s:;-]*",
        r"^(?:STATUS\s*PERKAWINAN|PERKAWINAN|STATUS)\b[\s:;-]*",
        r"^(?:PEKERJAAN|PEKERIAAN|PEKERJA|KERJAAN)\b[\s:;-]*",
        r"^(?:KEWARGANEGARAAN)\b[\s:;-]*",
    ]
    for pola in pola_awal:
        hasil = re.sub(pola, "", hasil, flags=re.IGNORECASE).strip()
    return rapikan_nilai(hasil)


def apakah_header_wilayah(teks):
    up = teks.upper()
    return any(k in up for k in ["PROVINSI", "KABUPATEN", "KOTA ", "REPUBLIK INDONESIA"])


def ekstrak_data_ktp(baris_terstruktur):
    teks_semua = " | ".join(b["penuh"] for b in baris_terstruktur)

    hasil = {
        "nik": "",
        "nama": "",
        "tempat_lahir": "",
        "tgl_lahir": "",
        "jenis_kelamin": "",
        "gol_darah": "-",
        "alamat": "",
        "rt_rw": "",
        "kel_desa": "",
        "kecamatan": "",
        "agama": "",
        "status_perkawinan": "",
        "pekerjaan": "",
        "kewarganegaraan": "WNI",
    }

    idx_nik = -1
    for idx, b in enumerate(baris_terstruktur):
        norm = normalisasi_angka(b["penuh"])
        cocok_16 = re.search(r"(?<!\d)(?:\d\s*){16}(?!\d)", norm)
        if cocok_16:
            hasil["nik"] = re.sub(r"\D", "", cocok_16.group(0))
            idx_nik = idx
            break
        digit_saja = re.sub(r"\D", "", norm)
        if len(digit_saja) == 16:
            hasil["nik"] = digit_saja
            idx_nik = idx
            break

    if not hasil["nik"]:
        for idx, b in enumerate(baris_terstruktur):
            digit_saja = re.sub(r"\D", "", normalisasi_angka(b["nilai"]))
            if 15 <= len(digit_saja) <= 17:
                hasil["nik"] = digit_saja[:16]
                idx_nik = idx
                break

    idx_nama = -1
    for idx, b in enumerate(baris_terstruktur):
        up_penuh = b["penuh"].upper()
        if any(k in up_penuh for k in ["NAMA", "NAMG", "NMA"]) and not apakah_header_wilayah(up_penuh):
            kandidat = bersihkan_prefix_label(b["nilai"])
            if len(kandidat) >= 2 and not any(c.isdigit() for c in kandidat):
                hasil["nama"] = kandidat
                idx_nama = idx
                break

    if not hasil["nama"] and idx_nik != -1 and idx_nik + 1 < len(baris_terstruktur):
        kandidat = bersihkan_prefix_label(baris_terstruktur[idx_nik + 1]["nilai"])
        if len(kandidat) >= 2 and not any(c.isdigit() for c in kandidat) and not apakah_header_wilayah(kandidat):
            hasil["nama"] = kandidat
            idx_nama = idx_nik + 1

    idx_ttl = -1
    pola_tgl = r"\b(\d{1,2}\s*[-/. ]\s*\d{1,2}\s*[-/. ]\s*(?:19|20)\d{2})\b"
    for idx, b in enumerate(baris_terstruktur):
        if idx <= idx_nik or "BERLAKU" in b["penuh"].upper():
            continue
        norm_nilai = normalisasi_angka(b["nilai"])
        cocok_tgl = re.search(pola_tgl, norm_nilai)
        if cocok_tgl:
            idx_ttl = idx
            mentah = cocok_tgl.group(1)
            bagian = [p.strip().zfill(2) if i < 2 else p.strip() for i, p in enumerate(re.split(r"\s*[-/. ]\s*", mentah))]
            if len(bagian) == 3:
                hasil["tgl_lahir"] = "-".join(bagian)
            kiri_tgl = b["nilai"][:cocok_tgl.start()]
            kota = bersihkan_prefix_label(kiri_tgl.split(",")[0].split(";")[0])
            if len(kota) >= 3 and not any(c.isdigit() for c in kota):
                hasil["tempat_lahir"] = kota
            break

    if not hasil["tempat_lahir"]:
        kandidat_idx = []
        if idx_nama != -1 and idx_nama + 1 < len(baris_terstruktur):
            kandidat_idx.append(idx_nama + 1)
        for idx, b in enumerate(baris_terstruktur):
            if any(k in b["penuh"].upper() for k in ["TEMPAT", "LAHIR", "TGL"]) and "BERLAKU" not in b["penuh"].upper():
                kandidat_idx.append(idx)

        for idx in kandidat_idx:
            teks_kandidat = bersihkan_prefix_label(baris_terstruktur[idx]["nilai"])
            teks_kandidat = rapikan_nilai(re.sub(r"[\d,.;:/-]+.*$", "", teks_kandidat).strip())
            if len(teks_kandidat) >= 3 and not any(c.isdigit() for c in teks_kandidat):
                hasil["tempat_lahir"] = teks_kandidat
                if idx_ttl == -1:
                    idx_ttl = idx
                break

    idx_jk = -1
    for idx, b in enumerate(baris_terstruktur):
        up = b["penuh"].upper()
        if any(k in up for k in ["LAKI", "LAK1", "LAK-", "LAKI-"]):
            hasil["jenis_kelamin"] = "LAKI-LAKI"
            idx_jk = idx
            break
        if any(k in up for k in ["PEREMPU", "PEREMP", "PRMP"]):
            hasil["jenis_kelamin"] = "PEREMPUAN"
            idx_jk = idx
            break

    if not hasil["jenis_kelamin"] and idx_ttl != -1 and idx_ttl + 1 < len(baris_terstruktur):
        up = baris_terstruktur[idx_ttl + 1]["nilai"].upper()
        if "PER" in up or "PR" in up:
            hasil["jenis_kelamin"] = "PEREMPUAN"
            idx_jk = idx_ttl + 1
        elif "LAK" in up:
            hasil["jenis_kelamin"] = "LAKI-LAKI"
            idx_jk = idx_ttl + 1

    for b in baris_terstruktur:
        up = b["penuh"].upper()
        cocok = re.search(r"(?:GOL\.?\s*DARAH|GOLONGAN\s*DARAH|DARAH)\s*[:=;-]?\s*(AB|A|B|O|0|-)\b", up)
        if cocok:
            val = cocok.group(1)
            hasil["gol_darah"] = "O" if val == "0" else val
            break
        if "GOL" in up or "DARAH" in up:
            akhir = re.search(r"(?:^|[\s:/=-])(AB|A|B|O|0)\s*$", up)
            if akhir:
                val = akhir.group(1)
                hasil["gol_darah"] = "O" if val == "0" else val
                break

    idx_rtrw = -1
    for idx, b in enumerate(baris_terstruktur):
        if idx == idx_nik:
            continue
        up = b["penuh"].upper()
        norm = normalisasi_angka(b["penuh"])
        cocok_eksplisit = re.search(r"\bRT\.?\s*(\d{1,3})\s*[/\\|,-]?\s*RW\.?\s*(\d{1,3})\b", norm)
        if cocok_eksplisit:
            hasil["rt_rw"] = f"{cocok_eksplisit.group(1).zfill(3)}/{cocok_eksplisit.group(2).zfill(3)}"
            idx_rtrw = idx
            break
        cocok_rt = re.search(r"(?<!\d)(\d{1,3})\s*[/\\|]\s*(\d{1,3})(?!\d)", norm)
        if cocok_rt and idx > max(idx_ttl, idx_jk):
            hasil["rt_rw"] = f"{cocok_rt.group(1).zfill(3)}/{cocok_rt.group(2).zfill(3)}"
            idx_rtrw = idx
            break
        if "RT" in up or "RW" in up:
            cocok_spasi = re.search(r"(?<!\d)(\d{3})\s+(\d{3})(?!\d)", norm)
            if cocok_spasi:
                hasil["rt_rw"] = f"{cocok_spasi.group(1)}/{cocok_spasi.group(2)}"
                idx_rtrw = idx
                break

    for idx, b in enumerate(baris_terstruktur):
        if idx <= max(idx_nik, idx_ttl):
            continue
        up = b["penuh"].upper()
        if any(k in up for k in ["ALAMAT", "ALAMAL", "ALMT", "JL.", "JL ", "JALAN", "DUSUN", "DSN", "KP.", "KAMPUNG", "PERUM", "BLOK"]):
            kandidat = bersihkan_prefix_label(b["nilai"])
            kandidat = re.sub(r"(?i)\b(laki-laki|laki|perempuan)\b", "", kandidat)
            kandidat = re.sub(r"(?i)\bRT\.?\s*\d{1,3}\s*[/\\|,-]?\s*RW\.?\s*\d{1,3}\b.*$", "", kandidat)
            kandidat = rapikan_nilai(kandidat)
            if len(kandidat) >= 3:
                hasil["alamat"] = kandidat
                break

    if not hasil["alamat"] and idx_jk != -1 and idx_jk + 1 < len(baris_terstruktur):
        kandidat = bersihkan_prefix_label(baris_terstruktur[idx_jk + 1]["nilai"])
        kandidat = re.sub(r"(?i)\bRT\.?\s*\d{1,3}\s*[/\\|,-]?\s*RW\.?\s*\d{1,3}\b.*$", "", kandidat)
        kandidat = rapikan_nilai(kandidat)
        if len(kandidat) >= 3 and not re.fullmatch(r"\d{3}/\d{3}", kandidat):
            hasil["alamat"] = kandidat

    idx_kel = -1
    for idx, b in enumerate(baris_terstruktur):
        up = b["penuh"].upper()
        if any(k in up for k in ["KEL", "KE1", "DESA"]) and "GOL" not in up and "KELAMIN" not in up:
            kandidat = bersihkan_prefix_label(b["nilai"])
            if len(kandidat) >= 2 and "GOL" not in kandidat:
                hasil["kel_desa"] = kandidat
                idx_kel = idx
                break

    if not hasil["kel_desa"] and idx_rtrw != -1 and idx_rtrw + 1 < len(baris_terstruktur):
        kandidat = bersihkan_prefix_label(baris_terstruktur[idx_rtrw + 1]["nilai"])
        if len(kandidat) >= 2 and not any(c.isdigit() for c in kandidat) and "KEC" not in kandidat:
            hasil["kel_desa"] = kandidat
            idx_kel = idx_rtrw + 1

    for idx, b in enumerate(baris_terstruktur):
        up = b["penuh"].upper()
        if "KEC" in up:
            kandidat = bersihkan_prefix_label(b["nilai"])
            if len(kandidat) >= 2 and "AGAMA" not in kandidat:
                hasil["kecamatan"] = kandidat
                break

    if not hasil["kecamatan"] and idx_kel != -1 and idx_kel + 1 < len(baris_terstruktur):
        kandidat = bersihkan_prefix_label(baris_terstruktur[idx_kel + 1]["nilai"])
        if len(kandidat) >= 2 and not any(c.isdigit() for c in kandidat):
            hasil["kecamatan"] = kandidat

    daftar_agama = {
        "ISLAM": ["ISLAM", "1SLAM", "ISLM"],
        "KRISTEN": ["KRISTEN", "KR1STEN"],
        "KATOLIK": ["KATOLIK", "KATHOLIK"],
        "HINDU": ["HINDU", "H1NDU"],
        "BUDHA": ["BUDHA", "BUDDHA"],
        "KONGHUCU": ["KONGHUCU", "KHONGHUCU"],
    }
    for b in baris_terstruktur:
        up = b["penuh"].upper()
        for nama_agama, variasi in daftar_agama.items():
            if any(v in up for v in variasi):
                hasil["agama"] = nama_agama
                break
        if hasil["agama"]:
            break

    idx_status = -1
    for idx, b in enumerate(baris_terstruktur):
        up = b["penuh"].upper()
        if re.search(r"\bBELUM\s+KAWIN\b", up) or ("BELUM" in up and "BEKERJA" not in up):
            hasil["status_perkawinan"] = "BELUM KAWIN"
            idx_status = idx
            break
        if re.search(r"\bCERAI\s+HIDUP\b", up):
            hasil["status_perkawinan"] = "CERAI HIDUP"
            idx_status = idx
            break
        if re.search(r"\bCERAI\s+MATI\b", up):
            hasil["status_perkawinan"] = "CERAI MATI"
            idx_status = idx
            break
        if re.search(r"\bCERAI\b", up):
            hasil["status_perkawinan"] = "CERAI"
            idx_status = idx
            break
        if re.search(r"\bKAWIN\b", up):
            hasil["status_perkawinan"] = "KAWIN"
            idx_status = idx
            break

    kata_terlarang = {
        "KEWARGANEGARAAN", "WNI", "WNA", "BERLAKU", "HINGGA",
        "SEUMUR", "SEUMUR HIDUP", "GOL", "DARAH", "AGAMA", "STATUS",
        "BELUM KAWIN", "KAWIN", "CERAI", "LAKI-LAKI", "PEREMPUAN"
    }
    pekerjaan_umum = [
        "PEGAWAI SWASTA", "KARYAWAN SWASTA", "KARYAWAN BUMN", "KARYAWAN HONORER",
        "WIRASWASTA", "PENGUSAHA", "PNS", "PEGAWAI NEGERI SIPIL", "TNI", "POLRI",
        "PELAJAR/MAHASISWA", "PELAJAR", "MAHASISWA", "IBU RUMAH TANGGA",
        "MENGURUS RUMAH TANGGA", "PETANI/PEKEBUN", "PETANI", "PEKEBUN", "PETERNAK",
        "NELAYAN", "BURUH HARIAN LEPAS", "BURUH TANI", "BURUH", "GURU", "DOSEN",
        "DOKTER", "PERAWAT", "BIDAN", "SOPIR", "PEDAGANG", "TUKANG", "PENSIUNAN",
        "TIDAK/BELUM BEKERJA", "BELUM/TIDAK BEKERJA"
    ]

    for b in baris_terstruktur:
        up = b["penuh"].upper()
        if any(k in up for k in ["PEKER", "KERJAAN", "PEKERIA"]):
            kandidat = bersihkan_prefix_label(b["nilai"])
            if len(kandidat) >= 3 and kandidat not in kata_terlarang and not any(c.isdigit() for c in kandidat):
                hasil["pekerjaan"] = kandidat
                break

    if not hasil["pekerjaan"]:
        for b in baris_terstruktur:
            up = b["penuh"].upper()
            for kerja in pekerjaan_umum:
                if re.search(rf"\b{re.escape(kerja)}\b", up):
                    hasil["pekerjaan"] = kerja
                    break
            if hasil["pekerjaan"]:
                break

    if not hasil["pekerjaan"] and idx_status != -1 and idx_status + 1 < len(baris_terstruktur):
        kandidat = bersihkan_prefix_label(baris_terstruktur[idx_status + 1]["nilai"])
        if len(kandidat) >= 3 and kandidat not in kata_terlarang and not any(c.isdigit() for c in kandidat):
            hasil["pekerjaan"] = kandidat

    if re.search(r"\bWNA\b", teks_semua.upper()) and not re.search(r"\bWNI\b", teks_semua.upper()):
        hasil["kewarganegaraan"] = "WNA"
    else:
        hasil["kewarganegaraan"] = "WNI"

    # Alias agar tetap kompatibel jika ada pemanggil kunci lama
    hasil["nama_lengkap"] = hasil["nama"]
    hasil["tanggal_lahir"] = hasil["tgl_lahir"]
    hasil["golongan_darah"] = hasil["gol_darah"]

    return hasil


# --- ROUTE APLIKASI ---
@app.route("/")
def beranda():
    conn = koneksi_db()
    total = conn.execute("SELECT COUNT(*) FROM data_ktp").fetchone()[0]
    riwayat = [dict(r) for r in conn.execute("SELECT * FROM data_ktp ORDER BY id DESC LIMIT 20").fetchall()]
    conn.close()
    return render_template("index.html", total_data=total, riwayat=riwayat)


@app.route("/proses-ocr", methods=["POST"])
@app.route("/process-ocr", methods=["POST"])
def proses_ocr():
    berkas = request.files.get("ktp_image") or request.files.get("gambar_upload")
    if not berkas or berkas.filename == "":
        return jsonify({
            "status": "error",
            "message": "Tidak ada file gambar yang diunggah."
        }), 400

    nama_asli = os.path.basename(berkas.filename)
    nama_unik = f"{int(time.time())}_{nama_asli}"
    jalur_asli = os.path.join(UPLOAD_FOLDER, nama_unik)
    berkas.save(jalur_asli)

    try:
        mode_peningkatan = request.form.get("auto_enhance", "true").lower() == "true"
        nama_proses = f"proses_{nama_unik}"
        jalur_proses = os.path.join(UPLOAD_FOLDER, nama_proses)

        citra_hasil = perjelas_citra_ktp(jalur_asli, jalur_proses, mode_peningkatan=mode_peningkatan)
        tinggi_gambar, lebar_gambar = citra_hasil.shape[:2]

        hasil_ocr = ocr_reader.readtext(jalur_proses, paragraph=False)
        baris_spasial = susun_baris_spasial(hasil_ocr, lebar_gambar, tinggi_gambar)
        data_ktp = ekstrak_data_ktp(baris_spasial)
        baris_teks = [b["penuh"] for b in baris_spasial]
        citra_url = f"/{jalur_proses.replace(os.sep, '/')}"

        return jsonify({
            "status": "success",
            "message": "Ekstraksi KTP berhasil diproses.",
            "data": data_ktp,
            "baris_ocr": baris_teks,
            "raw_text": " | ".join(baris_teks),
            "citra_hasil": citra_url,
            "processed_image": citra_url
        })
    except Exception as exc:
        return jsonify({
            "status": "error",
            "message": str(exc)
        }), 500


@app.route("/simpan-data", methods=["POST"])
@app.route("/save-data", methods=["POST"])
def simpan_data():
    try:
        payload = request.get_json(silent=True) or request.form or {}
        waktu_simpan = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = koneksi_db()
        conn.execute("""
            INSERT INTO data_ktp (
                waktu_input, nik, nama, tempat_lahir, tgl_lahir,
                jenis_kelamin, gol_darah, alamat, rt_rw, kel_desa,
                kecamatan, agama, status_perkawinan, pekerjaan, kewarganegaraan, file_citra
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            waktu_simpan,
            payload.get("nik", "").strip(),
            (payload.get("nama") or payload.get("nama_lengkap") or "").strip(),
            (payload.get("tempat_lahir") or "").strip(),
            (payload.get("tgl_lahir") or payload.get("tanggal_lahir") or "").strip(),
            (payload.get("jenis_kelamin") or "").strip(),
            (payload.get("gol_darah") or payload.get("golongan_darah") or "-").strip(),
            (payload.get("alamat") or "").strip(),
            (payload.get("rt_rw") or "").strip(),
            (payload.get("kel_desa") or "").strip(),
            (payload.get("kecamatan") or "").strip(),
            (payload.get("agama") or "").strip(),
            (payload.get("status_perkawinan") or "").strip(),
            (payload.get("pekerjaan") or "").strip(),
            (payload.get("kewarganegaraan") or "WNI").strip(),
            (payload.get("file_citra") or payload.get("processed_image") or "").strip(),
        ))
        conn.commit()
        id_baru = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        total_baru = conn.execute("SELECT COUNT(*) FROM data_ktp").fetchone()[0]
        conn.close()

        return jsonify({
            "status": "success",
            "message": "Data berhasil disimpan ke tabel data_ktp.",
            "id": id_baru,
            "total_data": total_baru
        })
    except Exception as exc:
        return jsonify({
            "status": "error",
            "message": str(exc)
        }), 500


@app.route("/hapus-data/<int:record_id>", methods=["DELETE", "POST"])
def hapus_data(record_id):
    try:
        conn = koneksi_db()
        conn.execute("DELETE FROM data_ktp WHERE id = ?", (record_id,))
        conn.commit()
        total_baru = conn.execute("SELECT COUNT(*) FROM data_ktp").fetchone()[0]
        conn.close()
        return jsonify({
            "status": "success",
            "message": "Data berhasil dihapus dari database.",
            "total_data": total_baru
        })
    except Exception as exc:
        return jsonify({
            "status": "error",
            "message": str(exc)
        }), 500


@app.route("/ekspor-excel")
@app.route("/export-excel")
def ekspor_excel():
    conn = koneksi_db()
    df = pd.read_sql_query("""
        SELECT
            id AS "No",
            waktu_input AS "Waktu Input",
            nik AS "NIK",
            nama AS "Nama Lengkap",
            tempat_lahir AS "Tempat Lahir",
            tgl_lahir AS "Tanggal Lahir",
            jenis_kelamin AS "Jenis Kelamin",
            gol_darah AS "Gol. Darah",
            alamat AS "Alamat",
            rt_rw AS "RT / RW",
            kel_desa AS "Kel/Desa",
            kecamatan AS "Kecamatan",
            agama AS "Agama",
            status_perkawinan AS "Status Perkawinan",
            pekerjaan AS "Pekerjaan",
            kewarganegaraan AS "Kewarganegaraan"
        FROM data_ktp
        ORDER BY id ASC
    """, conn)
    conn.close()

    df = df.fillna("")
    jalur_excel = os.path.join(EXPORT_FOLDER, "Rekap_Data_KTP.xlsx")
    with pd.ExcelWriter(jalur_excel, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data KTP")
        lembar = writer.sheets["Data KTP"]
        for idx, kolom in enumerate(df.columns, 1):
            lebar_kolom = max(df[kolom].astype(str).map(len).max() if not df.empty else 0, len(kolom)) + 4
            lembar.column_dimensions[lembar.cell(row=1, column=idx).column_letter].width = lebar_kolom

    return send_file(jalur_excel, as_attachment=True, download_name="Rekap_Data_KTP.xlsx")


@app.errorhandler(404)
def not_found(e):
    return jsonify({"status": "error", "message": "Endpoint tidak ditemukan (404)."}), 404


@app.errorhandler(500)
def internal_error(e):
    return jsonify({"status": "error", "message": "Terjadi kesalahan internal server (500)."}), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)