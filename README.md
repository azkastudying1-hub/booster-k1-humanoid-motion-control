<div align="center">

# Booster K1 Humanoid Motion Control — Fighter Combo (22-DoF)

**Simulasi Kendali Gerak Dinamis Robot Humanoid Booster K1 Berbasis PD Feedback Control & Smoothstep Trajectory Interpolation di MuJoCo**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo_3.x-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)](https://mujoco.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![DoF](https://img.shields.io/badge/Actuators-22_DoF_Humanoid-10B981?style=for-the-badge)](#)
[![Event](https://img.shields.io/badge/TechXPerience_2026-KPP_Submission-F59E0B?style=for-the-badge)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-6366F1?style=for-the-badge)](LICENSE)

<br />

<img src="assets/hero_banner.jpg" alt="Booster K1 22-DoF Humanoid Motion Control Banner" width="100%" />

<p align="center">
  <a href="#-ringkasan-proyek">Ringkasan</a> •
  <a href="#-arsitektur-kendali--matematika">Arsitektur Kendali</a> •
  <a href="#-analisis-kinematika--grafik-trajektori">Analisis Kinematika</a> •
  <a href="#-inovasi--solusi-masalah-dunia-nyata">Inovasi Dunia Nyata</a> •
  <a href="#-instalasi--cara-menjalankan">Cara Menjalankan</a>
</p>

</div>

---

## Ringkasan Proyek

Repositori ini berisi implementasi sistem kendali gerak seluruh tubuh (*whole-body motion control*) untuk robot humanoid **Booster K1 (22 Degrees of Freedom / 22-DoF)** pada simulator fisika **MuJoCo**. Proyek ini dikembangkan sebagai bagian dari **TechXPerience 2026 Hands-On (KPP Submission)** oleh **Azka Ni'am — Universitas Airlangga**.

Melalui kombinasi **Proportional-Derivative (PD) Feedback Control** yang disetel berdasarkan inersia tiap kelompok sendi (*inertia-matched gains*) serta **interpolasi kurva halus Cubic Hermite (*smoothstep*)**, robot mampu mengeksekusi rangkaian gerakan bela diri eksplosif (*martial arts fighter combo*) secara presisi, berulang, dan bebas sentakan (*jerk-free*):

1. **Transisi Pembuka (`0.70 s`)** — Perubahan mulus dari *T-pose* netral (`POSE_ZERO`) ke kuda-kuda ortodoks + *boxing guard* (`POSE_STANCE`).
2. **Tendangan Depan Eksplosif (*Front Snap Kick*)** — Angkat lutut (*chamber*) → tendangan lurus sepanjang sumbu `+X` dengan jangkauan **0.455 m** → tahan impak singkat → retraksi cepat kembali ke kuda-kuda.
3. **Pukulan Lurus Kanan (*Right Straight Punch / Cross*)** — Dorongan bahu dan siku kanan secara cepat dengan jangkauan **0.336 m** sementara tangan kiri tetap menjaga pertahanan (*lead guard*) → tahan impak → kembali ke *guard*.
4. **Siklus Berkelanjutan (`1.60 s / kombo`)** — Pengulangan kombo secara otomatis dengan pembatasan torsi aman sesuai kapasitas fisik aktuator (hingga **112 N·m**).

### Artefak Utama Proyek

| File | Jenis | Deskripsi |
| :--- | :--- | :--- |
| [`my_motion.py`](my_motion.py) | Source Code | Implementasi utama kendali PD 22-DoF, definisi *keyframe pose*, interpolasi *smoothstep*, dan *control loop* MuJoCo. |
| [`robot_motion.mp4`](robot_motion.mp4) | Video Simulasi | Rekaman visual simulasi MuJoCo yang memperlihatkan eksekusi *fighter combo* secara *real-time* (45.6 MB). |
| [`my_motion_description.pdf`](my_motion_description.pdf) | Dokumentasi Teknis | Dokumen penjelasan rinci arsitektur pengendali, parameter sudut tiap fase, serta tabel *timeline* gerakan. |

---

## Arsitektur Kendali & Matematika

### 1. Diagram Blok Sistem Kendali Tertutup (*Closed-Loop PD Control*)

Sistem bekerja pada setiap langkah waktu simulasi MuJoCo (`model.opt.timestep`) dengan membaca state aktual 22 sendi (`q`, `qvel`), menghitung target sudut dari generator trajektori, menghasilkan torsi umpan balik, dan membatasinya sesuai batas aktuator fisik:

```mermaid
flowchart LR
    T["Simulation Clock t"] --> GEN["Trajectory Generator\ntarget_angles(t)\nSmoothstep Blending"]
    GEN -->|"q_target (22-DoF)"| SUM(("Error\nq_target - q"))
    SUM -->|"e_q"| KP["Proportional Gain\nKp * e_q"]
    SEN["MuJoCo State Feedback\nq = qpos, qvel = qvel"] -->|"q"| SUM
    SEN -->|"qvel"| KD["Derivative Damping\n-Kd * qvel"]
    KP --> ADD(("Torque Sum\ntau"))
    KD --> ADD
    ADD -->|"tau"| CLIP["Actuator Torque Clamping\nnp.clip(tau, force_min, force_max)\nMax 112 N·m"]
    CLIP -->|"data.ctrl"| SIM["MuJoCo Physics Engine\nBooster K1 22-DoF\nFixed-Base Trunk"]
    SIM --> SEN
```

### 2. Formulasi Matematis

#### Hukum Kendali PD dengan Pembatasan Torsi
Pada setiap *timestep* simulasi, torsi aktuator $\tau \in \mathbb{R}^{22}$ dihitung sebagai:

$$\tau(t) = \text{clip}\Big(K_p \odot \big(q_{\text{target}}(t) - q(t)\big) - K_d \odot \dot{q}(t),\;\tau_{\min},\;\tau_{\max}\Big)$$

- $q(t), \dot{q}(t) \in \mathbb{R}^{22}$: Posisi sudut (rad) dan kecepatan sudut (rad/s) aktual pada 22 sendi Booster K1.
- $K_p, K_d \in \mathbb{R}^{22}$: Vektor *gain* kekakuan (*stiffness*) dan redaman (*damping*) yang disesuaikan dengan inersia masing-masing segmen tubuh.
- $\tau_{\min}, \tau_{\max}$: Batas fisik torsi motor aktuator yang diekstrak langsung dari spesifikasi model MuJoCo (`model.actuator_forcerange`).

#### Interpolasi Halus (*Smoothstep Cubic Hermite Blending*)
Untuk berpindah antar *keyframe pose* ($q_A \rightarrow q_B$) dengan progres ternormalisasi $u \in [0, 1]$:

$$s(u) = 3u^2 - 2u^3, \qquad s'(u) = 6u(1 - u)$$

$$q_{\text{target}}(u) = \big(1 - s(u)\big) q_A + s(u)\,q_B$$

Keunggulan utama fungsi *smoothstep* adalah sifat **kecepatan nol di kedua titik batas** ($s'(0) = 0$ dan $s'(1) = 0$). Hal ini mencegah lonjakan torsi sesaat (*torque spike*) dan mengurangi beban kejut (*mechanical jerk*) pada *gearbox* aktuator saat robot melakukan perubahan arah gerak secara eksplosif.

### 3. Penyetelan *Gain* PD Berbasis Inersia (*Inertia-Matched Gains*)

| Kelompok Sendi | Jumlah DoF | $K_p$ (N·m/rad) | $K_d$ (N·m·s/rad) | Alasan Desain Mekanik |
| :--- | :---: | :---: | :---: | :--- |
| **Lutut (*Knee*)** | 2 | `160.0` | `6.0` | Inersia tungkai bawah tinggi; memerlukan torsi tinggi untuk *snap kick* eksplosif tanpa *overshoot*. |
| **Panggul (*Hip*)** | 6 | `140.0` | `5.5` | Menopang massa seluruh kaki saat *chamber* & ekstensi penuh serta menjaga postur kuda-kuda. |
| **Pergelangan Kaki (*Ankle*)** | 4 | `80.0` | `3.0` | Menjaga orientasi telapak kaki sejajar bidang lantai (*pitch/roll compensation*). |
| **Lengan (*Shoulder & Elbow*)** | 8 | `60.0` | `2.5` | Respons cepat dan lincah untuk *straight punch* dan penarikan cepat kembali ke *boxing guard*. |
| **Kepala (*Head*)** | 2 | `20.0` | `1.2` | Inersia sangat ringan; cukup untuk menjaga fokus pandangan ke depan secara stabil. |

<br />

<p align="center">
  <img src="assets/pd_gains_and_timeline.png" alt="Inertia-Matched PD Gains and 11-Segment Fighter Combo Timeline" width="100%" />
</p>

---

## Analisis Kinematika & Grafik Trajektori

Grafik di bawah ini dihasilkan langsung dari persamaan kinematika pada [`my_motion.py`](my_motion.py), memperlihatkan profil sudut referensi tungkai kanan, lengan kanan, serta kurva posisi dan kecepatan ternormalisasi dari interpolasi *smoothstep*:

<p align="center">
  <img src="assets/joint_trajectory_profile.png" alt="Booster K1 Reference Joint Trajectories and Smoothstep Profile" width="100%" />
</p>

### 1. Rincian *Timeline* Siklus Gerakan

Total waktu pembuka (*intro*) adalah **0.70 s**, dilanjutkan dengan siklus kombo berulang berdurasi **1.60 s** yang terdiri atas **11 segmen**:

| No | Fase Gerakan | Durasi | Pose Awal → Pose Akhir | Metrik / Karakteristik Utama |
| :-: | :--- | :-: | :--- | :--- |
| **0** | **Intro T-Pose** | `0.70 s` | `POSE_ZERO` → `POSE_STANCE` | Transisi pembuka halus tanpa sentakan dari posisi netral |
| **1** | **Siap Kuda-Kuda** | `0.35 s` | `POSE_STANCE` → `POSE_STANCE` | Postur *orthodox stance* kokoh & kedua lengan dalam *guard* |
| **2** | **Angkat Lutut (*Chamber*)** | `0.14 s` | `POSE_STANCE` → `POSE_KICK_CHAMBER` | Paha kanan terangkat (`-1.45 rad`), lutut terlipat (`1.85 rad`) |
| **3** | **Tendangan *Snap*** | `0.09 s` | `POSE_KICK_CHAMBER` → `POSE_KICK_EXTEND` | Ekstensi eksplosif ke sumbu `+X` — **jangkauan 0.455 m** |
| **4** | **Tahan Tendangan** | `0.08 s` | `POSE_KICK_EXTEND` → `POSE_KICK_EXTEND` | Titik puncak impak tendangan (*kick impact hold*) |
| **5** | **Tarik Kaki** | `0.10 s` | `POSE_KICK_EXTEND` → `POSE_KICK_CHAMBER` | Retraksi cepat untuk melindungi tungkai dari *counter* |
| **6** | **Jejak Kuda-Kuda** | `0.14 s` | `POSE_KICK_CHAMBER` → `POSE_STANCE` | Penurunan kaki kembali ke tumpuan kuda-kuda awal |
| **7** | **Jeda Stabil** | `0.12 s` | `POSE_STANCE` → `POSE_STANCE` | Stabilisasi transisi antara serangan kaki dan tangan |
| **8** | **Pukulan Kanan (*Cross*)** | `0.09 s` | `POSE_STANCE` → `POSE_PUNCH_RIGHT` | Pukulan lurus cepat — **jangkauan 0.336 m**, *lead guard* aktif |
| **9** | **Tahan Pukulan** | `0.07 s` | `POSE_PUNCH_RIGHT` → `POSE_PUNCH_RIGHT` | Titik puncak impak pukulan (*punch impact hold*) |
| **10** | **Tarik Tangan** | `0.12 s` | `POSE_PUNCH_RIGHT` → `POSE_STANCE` | Penarikan lengan kanan kembali menutup pertahanan dagu |
| **11** | **Reset Kuda-Kuda** | `0.30 s` | `POSE_STANCE` → `POSE_STANCE` | Pemulihan postur sebelum mengulang siklus kombo berikutnya |

### 2. Ringkasan Parameter Sudut *Keyframe* Utama (Radian)

> **Kerangka Koordinat:** `+X` ke depan, `+Y` ke kiri, `+Z` ke atas. Pada sudut `0.0 rad`, lengan berada dalam *T-pose* dan kedua kaki lurus ke bawah.

| Sendi Utama | `POSE_STANCE` | `POSE_KICK_CHAMBER` | `POSE_KICK_EXTEND` | `POSE_PUNCH_RIGHT` |
| :--- | :---: | :---: | :---: | :---: |
| `right_hip_pitch_joint` | `+0.05` | `-1.45` | **`-1.55`** | `+0.05` |
| `right_knee_pitch_joint` | `+0.65` | **`+1.85`** | **`+0.10`** | `+0.65` |
| `right_ankle_pitch_joint` | `-0.60` | `+0.20` | `+0.25` | `-0.60` |
| `aaright_shoulder_pitch_joint` | `-0.75` | `-0.75` | `-0.75` | **`-1.55`** |
| `right_shoulder_roll_joint` | `+1.25` | `+1.25` | `+1.25` | `+1.45` |
| `right_elbow_pitch_joint` | `+0.55` | `+0.55` | `+0.55` | **`+0.10`** |
| `right_elbow_yaw_joint` | `+1.85` | `+1.85` | `+1.85` | **`+0.05`** |

---

## Inovasi & Solusi Masalah Dunia Nyata

Meskipun demonstrasi pada repositori ini berbentuk *martial arts fighter combo*, **esensi teknik di baliknya bukanlah sekadar animasi beladiri**—melainkan fondasi *engineering* untuk **kendali gerak multi-sendi berdinamika tinggi (*high-dynamic whole-body control*)** yang dapat dikembangkan menjadi solusi nyata di berbagai sektor kritis:

| Sektor Masalah Nyata | Tantangan di Lapangan | Bagaimana Fondasi Proyek Ini Memecahkannya |
| :--- | :--- | :--- |
| **1. Search & Rescue / Respons Bencana** | Area gempa, reruntuhan, atau kebocoran bahan berbahaya terlalu berisiko bagi tim penyelamat manusia; robot perlu membuka pintu macet, mendorong/menyingkirkan puing, dan tetap menjaga postur tubuhnya. | Kemampuan menghasilkan dorongan/impak terkendali pada ekstremitas (tangan & kaki) dengan pembatasan torsi aman (`<= 112 N·m`) menjadi blok bangunan (*motion primitive*) untuk aksi *breaching*, pembersihan hambatan, dan manipulasi beban berat di medan darurat. |
| **2. Otomasi Industri & Manufaktur Berisiko Tinggi** | Gerakan robot konvensional yang kaku menimbulkan lonjakan torsi (*jerk*) yang mempercepat keausan *gearbox* dan berisiko merusak komponen atau membahayakan pekerja di sekitarnya. | Interpolasi *smoothstep* ($s'(0) = s'(1) = 0$) menjamin transisi kecepatan nol di setiap batas segmen gerak. Ketika diintegrasikan pada robot humanoid industri, pendekatan ini memperpanjang usia aktuator dan menghasilkan gerak *pick-and-place* yang halus serta aman. |
| **3. Rehabilitasi Medis & Eksoskeleton Asistif** | Pasien pasca-stroke atau lansia membutuhkan perangkat bantu gerak (*lower-limb exoskeleton* / robot pendamping) yang patuh (*compliant*), tidak menyentak sendi manusia, dan sesuai karakter tiap bagian tubuh. | Strategi *inertia-matched PD tuning* (kekakuan tinggi pada lutut/panggul penopang, namun lembut pada segmen ringan) serta *clamping* batas sudut (`jnt_min`, `jnt_max`) dan gaya (`force_min`, `force_max`) merupakan prinsip keamanan inti pada kendali impedansi (*impedance control*) untuk interaksi manusia-robot (*pHRI*). |
| **4. Akselerasi Riset *Sim-to-Real* & *Reinforcement Learning*** | Melatih robot humanoid fisik secara langsung di dunia nyata berisiko merusak perangkat keras bernilai ratusan juta rupiah. | Generator trajektori 22-DoF di MuJoCo ini dapat langsung dimanfaatkan sebagai **Reference Motion Prior** (seperti pada arsitektur *DeepMimic* / *AMP*) untuk melatih kebijakan *Reinforcement Learning* (RL) keseimbangan dinamis sebelum di-deploy ke robot fisik Booster K1. |

### Roadmap Pengembangan: Dari Simulasi ke Implementasi Dunia Nyata

```mermaid
flowchart LR
    P1["Fase 1 (Saat Ini)\nFixed-Base 22-DoF PD Control\nSmoothstep Trajectory\nTorque & Joint Clamping"] --> P2["Fase 2\nFloating-Base Dynamics\nZMP / CoM Balance Controller\nGround Contact Estimation"]
    P2 --> P3["Fase 3\nRL Whole-Body Imitation\nDomain Randomization\nSensor Noise & Terrain"]
    P3 --> P4["Fase 4 (Dunia Nyata)\nSim-to-Real Deployment\nBooster K1 Hardware\nRescue, Industri & Asistensi"]
```

---

## Struktur Repositori

```text
booster-k1-humanoid-motion-control/
├── assets/
│   ├── hero_banner.jpg                # Visual banner utama proyek
│   ├── joint_trajectory_profile.png   # Grafik profil trajektori 22-DoF & kurva smoothstep
│   └── pd_gains_and_timeline.png      # Dashboard inertia-matched PD gains & timeline 11 segmen
├── my_motion.py                       # Script utama pengendali PD 22-DoF di MuJoCo
├── my_motion_description.pdf          # Dokumentasi teknis rinci gerakan & parameter
├── robot_motion.mp4                   # Video hasil simulasi MuJoCo
├── requirements.txt                   # Daftar dependensi Python
├── .gitignore                         # Konfigurasi file yang diabaikan Git
├── LICENSE                            # Lisensi MIT
└── README.md                          # Dokumentasi utama repositori
```

---

## Instalasi & Cara Menjalankan

### Prasyarat
- **Python 3.10+**
- **MuJoCo 3.1+** dan **NumPy**
- File model deskripsi robot **Booster K1 MJCF** (`models/k1/K1_22dof.xml`) yang ditempatkan pada direktori kerja proyek (sesuai paket hands-on Booster K1 / TechXPerience 2026).

### Langkah Menjalankan Simulasi

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/azkastudying1-hub/booster-k1-humanoid-motion-control.git
   cd booster-k1-humanoid-motion-control
   ```

2. **Instal dependensi Python:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Atau menggunakan `uv`: `uv pip install -r requirements.txt`)*

3. **Pastikan model XML Booster K1 tersedia di `models/k1/K1_22dof.xml`**, lalu jalankan simulasi interaktif MuJoCo:
   ```bash
   python my_motion.py
   ```
   *(Atau dengan `uv`: `uv run python my_motion.py`)*

> **Catatan Teknis:** Pada `my_motion.py`, *free joint* pada *trunk* robot dihapus (`spec.delete(j)`) untuk memfokuskan eksperimen pada pengujian trajektori ekstremitas 22-DoF dan respons *gain* PD secara terisolasi tanpa memerlukan *floating-base balance controller*.

---

## Penulis & Kredit

- **Penulis:** Azka Ni'am
- **Institusi:** Universitas Airlangga
- **Program:** TechXPerience 2026 Hands-On — KPP Submission
- **GitHub:** [@azkastudying1-hub](https://github.com/azkastudying1-hub)

---

<div align="center">
  <sub>Dibuat dengan dedikasi untuk pengembangan inovasi robotika humanoid di Indonesia.</sub>
</div>
