# stupa-engine &mdash; Modul 3: Transformasi 3D, Proyeksi, Tekstur & Real-Time

Mata kuliah: *Grafika Komputer / Computer Graphics* (`25MP7716G030`), S1 Informatika.

Renderer 3D buatan sendiri (Python + NumPy) dan viewer Three.js untuk model
candi low-poly bertekstur.

**Aturan tugas:** transform stack, z-buffer rasterizer, dan ray tracer ditulis
**hanya dengan NumPy**. Pillow hanya opsional (konversi tampilan / referensi).
Renderer real-time di `web/` memakai Three.js.

**Konvensi** (tertulis di bagian atas `transforms.py`):
- vektor kolom, pre-multiply (`p' = M @ p`), rantai dibaca dari kanan ke kiri
- right-handed; kamera menghadap `-z`
- NDC `[-1, 1]^3`, near di `z = -1`, far di `z = +1`
- viewport membalik `y` (y layar menghadap ke bawah)

---

## 1. Persiapan (sekali saja, sebelum demo)

Butuh **Python 3.11+** dan **internet** (hanya untuk `pip install` dan untuk viewer web, lihat bagian 4).

```powershell
cd C:\Users\venerdi\Documents\stupa-engine
pip install -r requirements.txt     # numpy==2.3.5, pillow==12.2.0
python make_model.py                # WAJIB: bikin folder data/ dan web/data/
python tests.py                     # harus berakhir: ALL CHECKS PASSED
```

> Folder `data/`, `web/data/`, dan `out/` **tidak ikut di-commit** (ada di `.gitignore`).
> Kalau repo baru di-clone, atau folder `data/` hilang, jalankan `python make_model.py` dulu,
> kalau tidak, hampir semua skrip akan gagal karena tidak menemukan model/tekstur.

Kalau `python` tidak dikenali di Windows, coba `py` (contoh: `py make_model.py`).

---

## 2. Urutan Demo (copy-paste dari atas ke bawah)

Semua perintah dijalankan dari folder repo. Perkiraan waktu diukur di laptop ini.

| # | Perintah | Waktu | Output yang diharapkan |
|---|---|---|---|
| 1 | `python make_model.py` | <1 dtk | `180 triangles`, `312 triangles`, `relief.ppm 256x256` |
| 2 | `python tests.py` | <1 dtk | 9 baris `OK ...` lalu **`ALL CHECKS PASSED`** |
| 3 | `python worked_example.py` | <1 dtk | titik (2,3,4) &rarr; world `(3,3,-3)` &rarr; NDC &rarr; layar `[589 158]` |
| 4 | `python raster3d.py --model data/pusaka_model.obj --w 256 --h 256` | ~1 dtk | `180 triangles`, menulis `out/temple_raster.ppm` |
| 5 | `python raytrace.py --model data/pusaka_model.obj --w 256 --h 256` | ~2 dtk | `pixels hit: 33842/65536`, menulis `out/temple_rt.ppm` |
| 6 | `python compare.py out/temple_raster.ppm out/temple_rt.ppm` | <1 dtk | `same size 256x256  PSNR: inf dB  SSIM: 1.000` (identik) |
| 7 | `python broken_scene.py --all` | ~1 dtk | 3 bug: `inside-out`, `zfight`, `stretched` + bukti angka |
| 8 | `python lab1_trace.py` | <1 dtk | jejak koordinat vertex 0 (Object &rarr; World &rarr; View &rarr; Clip &rarr; NDC &rarr; Screen) |
| 9 | `python e4_demo.py` | ~1 dtk | `u_naive = 0.5` vs `u_correct = 0.1` |
| 10 | `python mip_demo.py` | ~1 dtk | laporan mipmap (flicker turun >90%) |
| 11 | `python pitfall_demo.py` | ~8 dtk | laporan back-face culling + normal matrix |
| 12 | `python bench_frametime.py --runs 3` | **~45 dtk** | tabel waktu raster vs raytrace (raytrace jauh lebih lambat) |
| 13 | `python -m http.server 8000 --directory web` | langsung | buka **http://localhost:8000/** di browser |

**Penting soal langkah 6 (`compare.py`):** kedua gambar harus **berukuran sama**.
Kalau raster dirender 512&times;512 tapi raytrace 256&times;256, hasilnya error
`size mismatch`. Karena itu langkah 4 dan 5 di atas sama-sama memakai `--w 256 --h 256`.
Mau pakai 512? Pakai `--w 512 --h 512` di **kedua** perintah (raytrace 512 butuh sekitar 12 detik).

**Langkah 12 (benchmark) lambat** karena raytrace 512&times;512 saja ~12 detik per run.
Jalankan **sebelum** demo dan simpan screenshot hasilnya, atau pakai `--runs 2` kalau mau live.

### Melihat gambar hasil

Folder `out/` berisi file `.ppm` yang **tidak bisa dibuka** di Windows Photos.
Skrip `e4_demo`, `mip_demo`, `pitfall_demo`, dan `uv_orientation_check` sudah otomatis
menyimpan versi `.png`. Untuk sisanya (hasil raster, raytrace, broken_scene), konversi
semua `.ppm` ke `.png` dengan satu perintah:

```powershell
python -c "import glob; from PIL import Image; [Image.open(f).save(f[:-4]+'.png') for f in glob.glob('out/*.ppm')]"
start out\temple_raster.png
```

---

## 3. Apa yang dilihat dosen (peta Lab &rarr; perintah &rarr; file)

### Lab 1 &mdash; Model sendiri & jejak koordinat
- Model `data/mymodel.obj`: 26 kotak sejajar sumbu = **312 segitiga, 208 vertex** (&ge; 200 segitiga). Isinya alas 3 tingkat, badan sanctuary, cornice, atap 7 undak, puncak/spire, 8 stupa sudut, dan 3 anak tangga pintu masuk.
- `python lab1_trace.py` &mdash; menelusuri vertex 0 lewat semua ruang koordinat dan membaca kolom matriks `M`, `V`, `V·M`. Hasil juga disimpan ke `KUNCI_LAB1.txt` (file lokal, tidak di-commit). Opsi: `--vertex N --width W --height H`.
- `python uv_orientation_check.py` &mdash; memastikan orientasi UV benar memakai tekstur huruf 'F' yang asimetris &rarr; `out/uv_orientation.png`.

### Lab 2 &mdash; Pitfall, UV perspective-correct, mipmap
- `python e4_demo.py` &mdash; di tengah quad lantai yang menjauh, `u` yang benar = **0.1**, interpolasi linear naif = **0.5**. Rumusnya: interpolasikan `u/w` dan `1/w` di screen space, lalu bagi.
- `python mip_demo.py` &mdash; piramida mipmap 4 level dari kamera jauh: kelap-kelip saat kamera digeser 0.01 unit turun **>90%**, energi frekuensi tinggi (aliasing) turun **~50%**. Laporan lengkap: `out/mip_report.txt`.
- `python pitfall_demo.py` &mdash; (a) back-face culling: fragment turun ~20%, waktu render turun ~35%, **gambar identik** (PSNR &infin;); (b) normal matrix: tanpa inverse-transpose, normal salah pada permukaan miring di bawah non-uniform scale. Laporan: `out/pitfall_report.txt`.
- `python broken_scene.py --all` (atau `--bug inside-out`, `--bug zfight`, `--bug stretched`) &mdash; mereproduksi lalu memperbaiki 3 bug klasik, masing-masing dengan bukti angka:
  - `inside-out`: winding terbalik + culling &rarr; yang tampak bagian dalam candi.
  - `zfight`: `near` terlalu kecil (1e-3) + depth 16-bit &rarr; ~2852 piksel salah; menaikkan `near` ke 1.0 &rarr; tinggal ~184 piksel.
  - `stretched`: matriks model dengan skala tidak seragam/salah &rarr; model melar.

### Lab 3 &mdash; Real-time & benchmark
- `python bench_frametime.py [--runs N] [--shadow] [--model path.obj]` &mdash; waktu frame `raster3d` vs `raytrace` pada 256&times;256 dan 512&times;512. Hasil tipikal: raster ~0.25 dtk / ~0.55 dtk, raytrace ~2 dtk / ~12 dtk (raytrace **8&ndash;20&times; lebih lambat**).
- `web/` &mdash; viewer Three.js: orbit dengan mouse, pilih model (180 vs 312 segitiga), toggle wireframe, export PPM 512&times;512.

---

## 4. Viewer Web (Three.js)

```powershell
python -m http.server 8000 --directory web
```

Lalu buka **http://localhost:8000/** (tekan `Ctrl+C` di terminal untuk menghentikan server).

Hal yang harus diperhatikan:
- **Butuh internet.** Three.js dimuat dari CDN (`cdn.jsdelivr.net`). Tanpa internet, halaman tampil kosong. Sebelum demo, cek WiFi kampus dan buka viewer sekali. Siapkan hotspot HP sebagai cadangan.
- **Jangan buka `web/index.html` dengan double-click** (`file://`). Browser memblokir module dan `fetch` dari `file://`, jadi harus lewat server seperti di atas.
- `make_model.py` harus sudah dijalankan, karena viewer membaca `web/data/*.obj` dan `web/data/relief.ppm`.
- `npx serve .` juga bisa, tapi pada pemakaian pertama butuh mengunduh paket dulu. Pakai `python -m http.server` supaya lebih aman.
- Port 8000 terpakai? Ganti angkanya (misal `8765`).
- Opsional: `python webshot.py` mengambil screenshot viewer lewat Chrome/Edge lalu membandingkannya dengan render NumPy (`--browser PATH` kalau browser tidak terdeteksi). Ini tidak diuji pada pengecekan terakhir; tidak wajib untuk demo.

GitHub Pages: workflow `.github/workflows/pages.yml` otomatis menjalankan `make_model.py` + `tests.py` lalu mempublikasikan folder `web/` setiap push ke `main` (Settings &rarr; Pages &rarr; Source: GitHub Actions).

---

## 5. Troubleshooting cepat

| Gejala | Penyebab | Solusi |
|---|---|---|
| `FileNotFoundError: data/...` / model atau tekstur tidak ditemukan | `data/` belum dibuat | `python make_model.py` |
| `ModuleNotFoundError: numpy` / `PIL` | dependency belum terpasang | `pip install -r requirements.txt` |
| `'python' is not recognized` | Python tidak ada di PATH | pakai `py`, atau pasang ulang Python dengan opsi *Add to PATH* |
| `compare.py`: `size mismatch` | dua gambar beda resolusi | render raster & raytrace dengan `--w`/`--h` yang sama |
| Hasil `raster3d.py --out ...` aneh / jadi gambar abu-abu | nama file depth dibuat dengan mengganti kata `raster` &rarr; `depth` pada nama `--out`; kalau nama Anda tidak mengandung `raster`, gambar depth menimpa gambar warna | jangan pakai `--out`, atau beri nama yang mengandung `raster` (mis. `out/temple_raster256.ppm`) |
| Viewer web kosong / hitam | tidak ada internet (CDN), atau dibuka lewat `file://` | pakai server lokal + pastikan online; lihat konsol browser (F12) |
| Viewer: `404` untuk model/tekstur | `web/data/` kosong | `python make_model.py` |
| `Address already in use` saat menjalankan server | port 8000 terpakai | pakai port lain: `python -m http.server 8765 --directory web` |
| `bench_frametime.py` terasa "hang" | raytrace 512&times;512 memang ~12 dtk per run | tunggu (~45 dtk untuk `--runs 3`), atau `--runs 2` |
| Angka berbeda sedikit dari README | waktu/benchmark bergantung CPU | wajar; yang harus sama: jumlah segitiga, `ALL CHECKS PASSED`, PSNR/SSIM bukan-waktu |

---

## 6. Peta File

| File | Fungsi | Terkait |
|---|---|---|
| `transforms.py` | mat4 T/S/R, `perspective`, `look_at`, `project`, `viewport`, `perspective_divide_2d` | E1, E2, E3 |
| `objio.py` | loader OBJ minimal (`v`/`vt`/`f`, triangulasi fan, flip `v`) + `save_obj` | input Case Study |
| `ppm_io.py` | pembaca/penulis Netpbm P5 / P6 dari nol | I/O dasar |
| `srgb.py` | kurva sRGB asli dan gamma-2 | E4, E5 |
| `make_model.py` | membuat `pusaka_model.obj` (180 tri), `mymodel.obj` (312 tri), `relief.ppm`; menyalin ke `web/data/` | Case Study & Lab 1 |
| `raster3d.py` | MVP &rarr; near-clip &rarr; w-divide &rarr; z-buffer barycentric &rarr; Lambert | Worked Example langkah 2-3 |
| `raytrace.py` | sinar pinhole + M&ouml;ller-Trumbore, hit terdekat, shading identik | Worked Example langkah 4 |
| `worked_example.py` | titik (2,3,4) lewat Object &rarr; World &rarr; View &rarr; Clip &rarr; NDC &rarr; Screen | Worked Example langkah 1 |
| `broken_scene.py` | diagnosis + perbaikan `inside-out`, `zfight`, `stretched` | Lab 2 |
| `metrics.py` / `compare.py` | PSNR, SSIM global, selisih rata-rata/maks, gambar selisih | Step 4 |
| `lab1_trace.py`, `uv_orientation_check.py` | jejak koordinat; cek orientasi UV | Lab 1 |
| `e4_demo.py`, `mip_demo.py`, `pitfall_demo.py` | UV perspective-correct, mipmap, culling & normal matrix | Lab 2 |
| `bench_frametime.py` | benchmark waktu frame raster vs raytrace | Lab 3 |
| `web/index.html`, `viewer.js`, `style.css` | viewer Three.js (pilih model, OrbitControls, wireframe, export PPM) | Lab 3 |
| `webshot.py` | screenshot viewer + banding dengan render NumPy (opsional) | Lab 3 |
| `tests.py` | invarian E1-E5, pipeline proyeksi, render 1 segitiga, frame referensi, winding | Definition of Done |
| `verify_clean.ps1` | clone bersih &rarr; venv &rarr; install &rarr; `make_model` &rarr; `tests` &rarr; cek server web | verifikasi |
| `ref/temple_ref.ppm` | frame referensi untuk tes byte-identical | `tests.py` |

---

## 7. Status Verifikasi

Semua perintah di bagian 2 dijalankan ulang dari awal pada **2026-12-17** (Windows 11, Python 3.11.9, NumPy 2.3.5):

| Item | Hasil |
|---|---|
| `python make_model.py` | 180 segitiga + 312 segitiga (208 vertex) ditulis |
| `python tests.py` | **ALL CHECKS PASSED** (9 baris OK) |
| `raster3d.py` vs `raytrace.py` (256&times;256 dan 512&times;512) | identik: PSNR &infin;, SSIM 1.000 |
| `broken_scene.py --all` | 3 bug tereproduksi dan terperbaiki (SSIM bad vs fixed &asymp; 0.80 / 0.78 / 0.60) |
| `lab1_trace.py`, `uv_orientation_check.py`, `e4_demo.py`, `mip_demo.py`, `pitfall_demo.py` | semua berjalan tanpa error |
| `bench_frametime.py --runs 3` | raster 0.25 / 0.55 dtk, raytrace 2.0 / 12.0 dtk (256 / 512) |
| Server web (`python -m http.server --directory web`) | `index.html`, `viewer.js`, model, tekstur &rarr; HTTP 200; CDN Three.js &rarr; HTTP 200 |

Belum diuji pada pengecekan ini: tampilan viewer di browser sungguhan (hanya respons HTTP-nya) dan `webshot.py`.
`verify_clean.ps1` (clone bersih otomatis) tersedia, tapi tidak dijalankan ulang pada 2026-12-17.
