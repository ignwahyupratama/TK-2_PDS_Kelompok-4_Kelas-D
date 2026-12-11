"""
Implementasi Naive Bayes Kategorikal untuk Prediksi Kesuksesan Pemasaran Produk.

Dataset dan kategori mengikuti soal Tugas Kelompok 2 Pemodelan dan Simulasi.
Program menggunakan perhitungan frekuensi secara langsung agar hasilnya dapat
ditelusuri dan dibandingkan dengan perhitungan matematika pada laporan.
"""

from collections import Counter, defaultdict
from itertools import product
import argparse


# Data latih sesuai tabel pada soal.
DATA_LATIH = [
    {"iklan": "Ya", "harga": "Rendah", "kesuksesan": "Berhasil"},
    {"iklan": "Tidak", "harga": "Tinggi", "kesuksesan": "Tidak Berhasil"},
    {"iklan": "Ya", "harga": "Sedang", "kesuksesan": "Berhasil"},
    {"iklan": "Tidak", "harga": "Rendah", "kesuksesan": "Tidak Berhasil"},
]

FITUR = {
    "iklan": ["Ya", "Tidak"],
    "harga": ["Rendah", "Sedang", "Tinggi"],
}
KELAS = ["Berhasil", "Tidak Berhasil"]


def validasi_data(data):
    """Memastikan setiap baris memiliki fitur dan kelas yang dikenal."""
    if not data:
        raise ValueError("Data latih tidak boleh kosong.")

    for nomor, baris in enumerate(data, start=1):
        for nama_fitur, kategori in FITUR.items():
            if nama_fitur not in baris:
                raise ValueError(f"Data ke-{nomor} tidak memiliki fitur '{nama_fitur}'.")
            if baris[nama_fitur] not in kategori:
                raise ValueError(
                    f"Nilai '{baris[nama_fitur]}' pada fitur '{nama_fitur}' "
                    f"tidak dikenal."
                )

        if baris.get("kesuksesan") not in KELAS:
            raise ValueError(f"Kelas kesuksesan pada data ke-{nomor} tidak dikenal.")


def hitung_probabilitas(data):
    """Menghitung prior dan likelihood kategorikal tanpa Laplace Smoothing."""
    validasi_data(data)

    jumlah_data = len(data)
    jumlah_kelas = Counter(baris["kesuksesan"] for baris in data)
    probabilitas_prior = {
        kelas: jumlah_kelas[kelas] / jumlah_data
        for kelas in KELAS
    }

    jumlah_fitur_per_kelas = defaultdict(Counter)
    for baris in data:
        kelas = baris["kesuksesan"]
        for nama_fitur in FITUR:
            jumlah_fitur_per_kelas[(kelas, nama_fitur)][baris[nama_fitur]] += 1

    probabilitas_likelihood = {}
    for kelas in KELAS:
        probabilitas_likelihood[kelas] = {}
        for nama_fitur, kategori_fitur in FITUR.items():
            probabilitas_likelihood[kelas][nama_fitur] = {}
            penyebut = jumlah_kelas[kelas]

            for kategori in kategori_fitur:
                frekuensi = jumlah_fitur_per_kelas[(kelas, nama_fitur)][kategori]
                probabilitas_likelihood[kelas][nama_fitur][kategori] = (
                    frekuensi / penyebut if penyebut else 0.0
                )

    return {
        "jumlah_data": jumlah_data,
        "jumlah_kelas": jumlah_kelas,
        "prior": probabilitas_prior,
        "likelihood": probabilitas_likelihood,
    }


def prediksi(data_baru, hasil_model):
    """Menghitung skor kelas dan posterior; menangani bukti dengan probabilitas nol."""
    for nama_fitur, kategori_fitur in FITUR.items():
        if nama_fitur not in data_baru:
            raise ValueError(f"Input belum memiliki fitur '{nama_fitur}'.")
        if data_baru[nama_fitur] not in kategori_fitur:
            raise ValueError(
                f"Nilai '{data_baru[nama_fitur]}' pada fitur '{nama_fitur}' "
                f"tidak dikenal."
            )

    skor = {}
    for kelas in KELAS:
        nilai = hasil_model["prior"][kelas]
        for nama_fitur in FITUR:
            nilai *= hasil_model["likelihood"][kelas][nama_fitur][data_baru[nama_fitur]]
        skor[kelas] = nilai

    total_skor = sum(skor.values())

    if total_skor == 0:
        return {
            "skor": skor,
            "posterior": None,
            "hasil": None,
            "status": "Tidak dapat ditentukan karena seluruh skor kelas bernilai nol.",
        }

    posterior = {
        kelas: skor[kelas] / total_skor
        for kelas in KELAS
    }

    if posterior[KELAS[0]] == posterior[KELAS[1]]:
        hasil = None
        status = "Kedua kelas memiliki probabilitas posterior yang sama."
    else:
        hasil = max(posterior, key=posterior.get)
        status = "Prediksi ditentukan dari kelas dengan probabilitas posterior terbesar."

    return {
        "skor": skor,
        "posterior": posterior,
        "hasil": hasil,
        "status": status,
    }


def format_persen(nilai):
    """Mengubah nilai probabilitas menjadi persentase dengan dua angka desimal."""
    return f"{nilai * 100:.2f}%"


def tampilkan_data(data):
    """Menampilkan dataset yang digunakan sebagai data latih."""
    print("\nDATA LATIH")
    print("-" * 57)
    print(f"{'No.':<5}{'Iklan':<12}{'Harga':<14}{'Kesuksesan':<22}")
    print("-" * 57)

    for nomor, baris in enumerate(data, start=1):
        print(
            f"{nomor:<5}{baris['iklan']:<12}{baris['harga']:<14}"
            f"{baris['kesuksesan']:<22}"
        )
    print("-" * 57)
    print(f"Jumlah data: {len(data)}")


def tampilkan_probabilitas(hasil_model):
    """Menampilkan probabilitas prior dan likelihood untuk setiap kelas."""
    print("\nPROBABILITAS PRIOR")
    for kelas in KELAS:
        jumlah = hasil_model["jumlah_kelas"][kelas]
        prior = hasil_model["prior"][kelas]
        print(
            f"P({kelas}) = {jumlah}/{hasil_model['jumlah_data']} "
            f"= {prior:.4f}"
        )

    print("\nPROBABILITAS LIKELIHOOD")
    for kelas in KELAS:
        print(f"\nKelas: {kelas}")
        for nama_fitur, kategori_fitur in FITUR.items():
            for kategori in kategori_fitur:
                nilai = hasil_model["likelihood"][kelas][nama_fitur][kategori]
                print(
                    f"P({nama_fitur}={kategori} | {kelas}) = {nilai:.4f}"
                )


def tampilkan_hasil_prediksi(data_baru, hasil):
    """Menampilkan input, skor, posterior, dan keputusan klasifikasi."""
    print("\nHASIL PREDIKSI")
    print("-" * 57)
    print(f"Iklan : {data_baru['iklan']}")
    print(f"Harga : {data_baru['harga']}")

    print("\nSkor Naive Bayes:")
    for kelas in KELAS:
        print(f"{kelas:<20}: {hasil['skor'][kelas]:.6f}")

    if hasil["posterior"] is not None:
        print("\nProbabilitas posterior:")
        for kelas in KELAS:
            print(f"{kelas:<20}: {format_persen(hasil['posterior'][kelas])}")

    print(f"\nKeterangan: {hasil['status']}")
    if hasil["hasil"] is not None:
        print(f"Prediksi kesuksesan: {hasil['hasil']}")
    else:
        print("Prediksi kesuksesan: Belum dapat ditentukan.")
    print("-" * 57)


def tampilkan_seluruh_kombinasi(hasil_model):
    """Menguji seluruh kombinasi kategori iklan dan harga yang tersedia."""
    print("\nPENGUJIAN SELURUH KOMBINASI FITUR")
    print("-" * 78)
    print(f"{'Iklan':<12}{'Harga':<14}{'P(Berhasil)':<18}"
          f"{'P(Tidak Berhasil)':<21}{'Prediksi'}")
    print("-" * 78)

    for nilai_iklan, nilai_harga in product(FITUR["iklan"], FITUR["harga"]):
        data_baru = {"iklan": nilai_iklan, "harga": nilai_harga}
        hasil = prediksi(data_baru, hasil_model)

        if hasil["posterior"] is None:
            probabilitas_berhasil = "Tidak terdefinisi"
            probabilitas_gagal = "Tidak terdefinisi"
        else:
            probabilitas_berhasil = format_persen(hasil["posterior"]["Berhasil"])
            probabilitas_gagal = format_persen(
                hasil["posterior"]["Tidak Berhasil"]
            )

        keputusan = hasil["hasil"] if hasil["hasil"] else "Tidak dapat ditentukan"
        print(
            f"{nilai_iklan:<12}{nilai_harga:<14}"
            f"{probabilitas_berhasil:<18}{probabilitas_gagal:<21}{keputusan}"
        )

    print("-" * 78)


def minta_input_pengguna():
    """Meminta kategori iklan dan harga melalui terminal."""
    print("\nMASUKKAN DATA PRODUK YANG AKAN DIPREDIKSI")

    while True:
        iklan = input("Apakah produk menggunakan iklan? (Ya/Tidak): ").strip().title()
        if iklan in FITUR["iklan"]:
            break
        print("Input iklan harus 'Ya' atau 'Tidak'.")

    while True:
        harga = input("Kategori harga produk (Rendah/Sedang/Tinggi): ").strip().title()
        if harga in FITUR["harga"]:
            break
        print("Input harga harus 'Rendah', 'Sedang', atau 'Tinggi'.")

    return {"iklan": iklan, "harga": harga}


def jalankan_pengujian():
    """Menjalankan pengujian dasar untuk memeriksa hasil perhitungan program."""
    hasil_model = hitung_probabilitas(DATA_LATIH)

    assert len(DATA_LATIH) == 4
    assert hasil_model["jumlah_kelas"]["Berhasil"] == 2
    assert hasil_model["jumlah_kelas"]["Tidak Berhasil"] == 2
    assert hasil_model["prior"]["Berhasil"] == 0.5
    assert hasil_model["prior"]["Tidak Berhasil"] == 0.5

    assert hasil_model["likelihood"]["Berhasil"]["iklan"]["Ya"] == 1.0
    assert hasil_model["likelihood"]["Berhasil"]["iklan"]["Tidak"] == 0.0
    assert hasil_model["likelihood"]["Tidak Berhasil"]["iklan"]["Tidak"] == 1.0
    assert hasil_model["likelihood"]["Berhasil"]["harga"]["Rendah"] == 0.5
    assert hasil_model["likelihood"]["Tidak Berhasil"]["harga"]["Tinggi"] == 0.5

    hasil_berhasil = prediksi({"iklan": "Ya", "harga": "Rendah"}, hasil_model)
    hasil_tidak_berhasil = prediksi(
        {"iklan": "Tidak", "harga": "Tinggi"}, hasil_model
    )
    hasil_nol = prediksi({"iklan": "Ya", "harga": "Tinggi"}, hasil_model)

    assert hasil_berhasil["hasil"] == "Berhasil"
    assert hasil_tidak_berhasil["hasil"] == "Tidak Berhasil"
    assert hasil_nol["hasil"] is None
    assert hasil_nol["posterior"] is None

    print("Seluruh pengujian berhasil.")
    print("Prior, likelihood, prediksi dua data yang teramati, dan kasus skor nol sesuai.")


def main():
    """Menjalankan program berdasarkan pilihan mode pada terminal."""
    parser = argparse.ArgumentParser(
        description="Prediksi kesuksesan pemasaran produk dengan Naive Bayes."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Menjalankan pengujian perhitungan tanpa meminta input pengguna.",
    )
    args = parser.parse_args()

    if args.test:
        jalankan_pengujian()
        return

    tampilkan_data(DATA_LATIH)
    hasil_model = hitung_probabilitas(DATA_LATIH)
    tampilkan_probabilitas(hasil_model)
    tampilkan_seluruh_kombinasi(hasil_model)

    data_baru = minta_input_pengguna()
    hasil = prediksi(data_baru, hasil_model)
    tampilkan_hasil_prediksi(data_baru, hasil)


if __name__ == "__main__":
    main()
