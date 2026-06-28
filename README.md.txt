# Dokumentasi Penggunaan dan Modifikasi Model

## Struktur Folder

Pada penelitian ini digunakan **3 metode modifikasi** arsitektur YOLO11, yang masing-masing tersedia pada folder berikut:

* **`/dhm`** : Modifikasi dengan menyisakan **Detection Head 40×40**.
* **`/dhl`** : Modifikasi dengan menyisakan **Detection Head 20×20**.
* **`/dhs`** : Modifikasi dengan menyisakan **Detection Head 80×80**.

## Konfigurasi Path

Seluruh kode menggunakan **hardcoded path**. Oleh karena itu, sebelum menjalankan program, sesuaikan terlebih dahulu lokasi file dan folder pada kode. Disarankan menggunakan fitur **Copy as Path** pada sistem operasi agar penulisan path lebih mudah dan akurat.

## Fungsi Folder

* **`/cekukuranobject`**
  Digunakan untuk mengecek ukuran objek atau mengetahui ukuran **bounding box** pada setiap frame video.

* **`/modeluji`**
  Digunakan untuk melakukan pengujian model pada video, termasuk proses deteksi dan perhitungan objek.

* **`/datatest`**
  Digunakan untuk melakukan pengujian seluruh metode modifikasi dan seluruh model yang tersedia.

## Langkah Melakukan Modifikasi Arsitektur

Untuk mempermudah proses modifikasi, disarankan (opsional) menggunakan aplikasi **Everything** untuk mencari file **`yolo11.yaml`** pada library Ultralytics yang telah terpasang di komputer.

Apabila tidak menggunakan Everything, pencarian dapat dilakukan melalui **Command Prompt (CMD)** dengan perintah berikut:

```cmd
dir C:\yolo11.yaml /s /b
```

Apabila library berada pada drive lain, cukup ganti huruf drive sesuai lokasi, misalnya:

```cmd
dir D:\yolo11.yaml /s /b
```

## File Konfigurasi Modifikasi

Seluruh perubahan konfigurasi arsitektur dapat dilihat pada folder:

```
/file-config
```

Salin (copy) isi file konfigurasi yang sesuai, kemudian tempel (paste) dan gantikan isi file **`yolo11.yaml`** pada library Ultralytics yang digunakan.

## Verifikasi Modifikasi

Setelah proses modifikasi selesai, jalankan proses training atau testing seperti biasa.

Pastikan memperhatikan output pada terminal. Salah satu bagian yang perlu diperhatikan adalah informasi **Detection Head**, misalnya:

```text
12                [11]  1     88081  ultralytics.nn.modules.head.Detect           [1, 16, None, [64]]
```

Pada bagian akhir saat arsitektur model ditampilkan, perhatikan nilai input pada layer **Detect**.

* Apabila Detection Head masih menggunakan output dari blok **16, 19, dan 22**, berarti file konfigurasi bawaan masih digunakan.
* Apabila nilai tersebut berubah (tidak lagi **16, 19, dan 22**), maka modifikasi yang dilakukan telah berhasil diterapkan dan file konfigurasi yang telah dimodifikasi sudah digunakan.

Dan Untuk lokasi data dapat dilihat pada link dibawah
https://app.roboflow.com/kickhands/detectionmotorcycle-0hskx/2

## Saran Penggunaan Environment

Untuk mempermudah pengelolaan proyek, disarankan membuat **environment Python** yang berbeda untuk setiap metode modifikasi (DHM, DHL, dan DHS). Dengan demikian, setiap metode memiliki library dan konfigurasi tersendiri sehingga tidak saling menimpa file **`yolo11.yaml`** yang telah dimodifikasi.
