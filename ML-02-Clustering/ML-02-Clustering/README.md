
# ML-02-Clustering

ใบงานที่ 2 วิชา Machine Learning (04-624-201) เรื่อง **การจัดกลุ่มข้อมูล (Clustering)** ข้อที่ 2: การจัดกลุ่มสัญญาณไฟฟ้าหัวใจ (ECG)

โปรเจกต์นี้ใช้ **K-Means** จัดกลุ่มจังหวะการเต้นของหัวใจ (heartbeat) จากชุดข้อมูล Heartbeat บน Kaggle ประกอบด้วยการโหลดข้อมูล การกรองสัญญาณ การสกัดคุณลักษณะ การจัดกลุ่ม การประเมินผล และการปรับพารามิเตอร์ ผลลัพธ์ทั้งหมดบันทึกเป็นไฟล์ `.csv` และแสดงเป็นกราฟใน `figures/`

## ความสำคัญของการจัดกลุ่มกับข้อมูล ECG

สัญญาณ ECG เป็นสัญญาณไฟฟ้าที่เกิดจากการทำงานของหัวใจ วัดผ่านขั้วไฟฟ้าที่ผิวหนัง หัวใจที่เต้นปกติจะให้รูปคลื่นที่ซ้ำกันทุกจังหวะ (คลื่น P, ชุดคลื่น QRS และคลื่น T) ส่วนจังหวะผิดปกติ (arrhythmia) จะมีรูปคลื่นและระยะเวลาที่เปลี่ยนไป

- **ข้อมูลมีปริมาณมาก** เครื่องวัดบันทึกต่อเนื่องหลายชั่วโมงหรือหลายวัน การให้แพทย์ตรวจทีละจังหวะทำไม่ได้ การจัดกลุ่มช่วยรวมจังหวะที่หน้าตาคล้ายกันไว้ด้วยกัน แพทย์ตรวจเพียงตัวแทนของแต่ละกลุ่ม
- **การจัดกลุ่มไม่ต้องใช้ label** การให้แพทย์ติด label ทีละจังหวะมีค่าใช้จ่ายสูง Clustering ใช้ได้ตั้งแต่ยังไม่มี label และช่วยค้นหารูปแบบหรือกลุ่มที่ผิดปกติ
- **ช่วยเตรียมข้อมูลสำหรับงานถัดไป** เช่น ใช้เป็นตัวช่วยเลือกจังหวะที่ควรให้ผู้เชี่ยวชาญ label ก่อน หรือใช้ตรวจจับจังหวะแปลกแยก
- **ในใบงานนี้** ชุดข้อมูลมี label จริงอยู่แล้ว จึงใช้ label เพื่อ *ตรวจสอบ* ว่ากลุ่มที่ K-Means ได้ตรงกับชนิดจังหวะจริงมากแค่ไหน (ไม่ได้ใช้ label ตอนเรียนรู้)

## ชุดข้อมูลและการตั้งค่าการทดลอง

| รายการ | ค่า |
| --- | --- |
| Dataset | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) ไฟล์ `archive.zip` |
| ข้อมูลนำเข้า | 1 แถว = 1 จังหวะการเต้น, 187 จุด, sampling 125 Hz (ประมาณ 1.5 วินาที), ค่าสัญญาณถูก normalize เป็น 0–1 และเติม 0 ท้ายจังหวะให้ยาวเท่ากัน |
| ชุด A: MIT-BIH | `mitbih_train.csv` + `mitbih_test.csv` รวม 109,446 จังหวะ, 5 ชนิด |
| ชนิดจังหวะ (MIT-BIH) | N = ปกติ · S = supraventricular ectopic · V = ventricular ectopic · F = fusion · Q = ไม่ทราบชนิด/paced |
| ชุด B: PTB | `ptbdb_normal.csv` + `ptbdb_abnormal.csv` รวม 14,552 จังหวะ, 2 ชนิด (ปกติ / ผิดปกติ ซึ่งเป็นกลุ่มโรคกล้ามเนื้อหัวใจขาดเลือด) |
| การสุ่มตัวอย่าง | สุ่มแบบสมดุล: MIT-BIH ชนิดละ 800 จังหวะ (รวม 4,000, ชนิด F มีทั้งหมด 803) · PTB ชนิดละ 2,000 จังหวะ (รวม 4,000), `random_state=42` |
| Preprocessing | Butterworth low-pass filter 40 Hz |
| Features | 21 features: std, skewness, kurtosis, line length, energy, ความยาวจังหวะจริง, ตำแหน่งและความกว้างของ R-peak, จำนวน peak, ความสูงและระยะห่างของ peak ที่ 2, ค่าเฉลี่ยก่อน/หลัง R-peak, log และ relative band power 4 ช่วงความถี่ (Welch PSD) |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm | K-Means, `n_init=10`, `random_state=42` |
| Models | MIT-BIH: k = 5 (ชนิด N,S,V,F,Q) และ k = 2 (ปกติ vs ผิดปกติ) · PTB: k = 2 |
| การเลือก k | Elbow method (inertia) + silhouette score, k = 2–10 |
| Visualization | PCA ลดเหลือ 2 มิติ (MIT-BIH: PC1 + PC2 อธิบายความแปรปรวนได้ 50.3%) |

## ผังงาน (Flowchart)

```mermaid
flowchart TD
    A["ข้อมูลดิบ archive.zip<br/>mitbih_train/test.csv, ptbdb_normal/abnormal.csv"] --> B["1. load_data.py<br/>รวมไฟล์ + สุ่มแบบสมดุล<br/>MIT-BIH 5x800, PTB 2x2000"]
    B --> C["2. preprocess.py<br/>Low-pass filter 40 Hz<br/>สกัด 21 features"]
    C --> D["3. k_mean.py<br/>StandardScaler"]
    D --> E["Elbow + Silhouette<br/>เลือกค่า k (2-10)"]
    E --> F["ฝึก K-Means<br/>MIT-BIH k=5, k=2 / PTB k=2"]
    F --> G["PCA 2 มิติ<br/>(ใช้แสดงภาพเท่านั้น)"]
    F --> H["4. evaluation.py<br/>Silhouette, Davies-Bouldin, Calinski-Harabasz<br/>ARI, NMI, Purity เทียบกับ label จริง"]
    H --> I["5. tune_kmean.py<br/>ปรับ scaler, k, init, n_init,<br/>max_iter, algorithm, ชนิด input"]
    I --> J["6. plot_result.py<br/>สร้างกราฟ figures/*.png"]
    G --> J
    J --> K["สรุปผล + README.md"]
```

## โครงสร้างโปรเจกต์

```text
ML-02-Clustering/
├── k_cluster_run.py      # รันทั้งโปรเจกต์ตามลำดับ
├── load_data.py          # Step 1: csv ดิบ -> results/*_raw.csv
├── preprocess.py         # Step 2: filter + features -> results/*_features.csv
├── k_mean.py             # Step 3: elbow + K-Means + PCA -> results/*_cluster_result.csv
├── evaluation.py         # Step 4: metrics -> results/evaluation.csv
├── tune_kmean.py         # Step 5: ปรับพารามิเตอร์ K-Means -> results/tuning_*.csv
├── plot_result.py        # Step 6: อ่าน csv -> figures/*.png
├── requirements.txt      # Python packages
├── ECG-Dataset/          # ข้อมูลดิบจาก Kaggle (ต้องดาวน์โหลดเอง ดู ECG-Dataset/README.md)
├── results/              # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/              # กราฟ .png ทั้งหมด
```

## ผลการจัดกลุ่ม (Clustering Performance)

| Model | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity | Purity ถ้าเดาคลาสใหญ่สุด |
|---|---|---:|---:|---:|---:|---:|---:|
| MIT-BIH, k = 5 | N / S / V / F / Q | 0.227 | 1.513 | 0.164 | 0.223 | 0.442 | 0.200 |
| MIT-BIH, k = 2 | ปกติ vs ผิดปกติ | 0.215 | 1.874 | 0.005 | 0.074 | 0.800 | 0.800 |
| PTB, k = 2 | ปกติ vs ผิดปกติ | 0.290 | 1.593 | 0.061 | 0.065 | 0.624 | 0.500 |

**สรุป:** K-Means แยกกลุ่มได้ดีกว่าการสุ่มเล็กน้อยเท่านั้น MIT-BIH k = 5 ได้ Purity 44.2% (การเดามั่วได้ 20%) และ ARI 0.164 ส่วน k = 2 ได้ Purity 80% ซึ่ง *เท่ากับ* การเดาว่าทุกจังหวะเป็น "ผิดปกติ" (ARI ≈ 0) แสดงว่ากลุ่ม "ผิดปกติ" ประกอบด้วยจังหวะหลายแบบ (S, V, F, Q) ที่หน้าตาต่างกันมาก K-Means จึงไม่ได้แบ่งตามปกติ/ผิดปกติ

ข้อสังเกตจากกราฟ: กลุ่มของ K-Means แบ่งตาม **รูปร่างและตำแหน่งของคลื่น** (เช่น ความกว้างของ QRS, ความยาวจังหวะ) ไม่ได้แบ่งตามชนิดทางการแพทย์โดยตรง จังหวะชนิดเดียวกันจึงกระจายไปหลายกลุ่ม

<table>
  <tr>
    <td align="center"><img src="figures/4_cluster_pca_k5.png" alt="PCA plot of true labels and K-Means clusters"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA: true label vs K-Means (k = 5)</b><br/>จังหวะแต่ละชนิดซ้อนทับกันมาก กลุ่มที่ได้เป็นก้อนตามรูปร่างคลื่น</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center"><img src="figures/14_cluster_mean_beats.png" alt="Average heartbeat of each cluster"></td>
  </tr>
  <tr>
    <td align="center"><b>รูปคลื่นเฉลี่ยของแต่ละกลุ่ม (k = 5)</b><br/>แต่ละกลุ่มมีรูปร่างเฉลี่ยต่างกัน (เช่น Cluster 0 มีคลื่นกว้างและเป็นกลุ่ม Q เป็นหลัก)</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/6_crosstab_k5.png" alt="Crosstab k=5"></td>
    <td align="center" width="50%"><img src="figures/17_crosstab_ptbdb_k2.png" alt="Crosstab PTB k=2"></td>
  </tr>
  <tr>
    <td align="center"><b>MIT-BIH: label จริง vs cluster (k = 5)</b></td>
    <td align="center"><b>PTB: label จริง vs cluster (k = 2)</b></td>
  </tr>
</table>

ภาพอื่น ๆ ใน `figures/`: `1_raw_signal.png` (ตัวอย่างสัญญาณ), `2_feature_boxplot.png` (การกระจายของ features), `3_elbow.png` (Elbow + Silhouette), `5_cluster_pca_k2.png`, `7_crosstab_k2.png`, `8_evaluation.png`, `15_ptbdb_raw_signal.png`, `16_ptbdb_cluster_pca_k2.png`

---
### การปรับพารามิเตอร์ K-Means (Fine-Tuning)

ทดสอบกับ MIT-BIH (k ตั้งแต่ 2 ถึง 6) ด้วย grid search 540 การตั้งค่า เลือกการตั้งค่าที่ดีที่สุดด้วย silhouette (ไม่ใช้ label) ส่วน ARI / NMI / Purity ใช้ตรวจสอบเท่านั้น

| Parameter | ค่าที่ทดสอบ | ผลที่พบ |
|---|---|---|
| `scaler` | standard, minmax, robust | Standard ให้ ARI สูงสุดเมื่อเทียบกับ label จริง (0.164 ที่ k = 5) ส่วน minmax / robust ได้ silhouette สูงกว่าแต่กลุ่มตรงกับ label น้อยกว่า |
| `n_clusters` | 2, 3, 4, 5, 6 | ARI เพิ่มขึ้นเมื่อ k มากขึ้น (k = 5–6 ดีที่สุด) silhouette ไม่ชี้ค่า k ที่ชัดเจน |
| `n_init` | 1, 10, 20 | ค่ามากขึ้นให้ผลเสถียรขึ้นมาก (std ของ inertia ข้าม 10 seeds: 1,440 → 0.10 → 0.04) |
| `init` | k-means++, random | ใช้ `n_init` ≥ 10 แล้วผลเกือบเท่ากัน |
| `max_iter` | 10, 100, 300 | 100 รอบเพียงพอสำหรับการลู่เข้า |
| `algorithm` | lloyd, elkan | ให้ผลเหมือนกัน |
| ชนิด input | 21 features / waveform ดิบ 187 จุด / waveform ดิบ + PCA 10 | waveform ดิบได้ ARI 0.215 สูงกว่า features ที่ออกแบบ (0.164) เล็กน้อย |

**สรุป:** การปรับพารามิเตอร์แทบไม่เปลี่ยนคุณภาพการจัดกลุ่ม ส่วนที่ช่วยได้จริงคือ `n_init` (ความเสถียร) ข้อจำกัดหลักอยู่ที่ข้อมูลและ K-Means เอง ไม่ใช่ค่าพารามิเตอร์

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/9_tuning_scaler_k.png" alt="Effect of scaler and k"></td>
    <td align="center" width="50%"><img src="figures/13_input_type.png" alt="Effect of input type"></td>
  </tr>
  <tr>
    <td align="center"><b>Scaler และ k</b><br/>silhouette สูงไม่ได้แปลว่ากลุ่มตรงกับ label</td>
    <td align="center"><b>ชนิด input</b><br/>waveform ดิบดีกว่าเล็กน้อย แต่ยังต่ำ</td>
  </tr>
</table>

---

## วิเคราะห์และอภิปรายผล

1. **ประสิทธิภาพ** Clustering แยกชนิดจังหวะได้ในระดับต่ำ (ARI 0.16–0.21) ชนิด F และ Q แยกได้ค่อนข้างชัด (F ส่วนใหญ่อยู่ Cluster 1–2, Q ส่วนใหญ่อยู่ Cluster 0) แต่ N, S, V ปนกันมาก
2. **ข้อจำกัดของ K-Means** ต้องกำหนด k ล่วงหน้า, ใช้ระยะทางแบบยูคลิดและสมมติว่ากลุ่มเป็นก้อนกลม, ไวต่อ outlier และมาตราส่วนของ feature และ K-Means แบ่งตามความคล้ายของ "รูปร่าง" ไม่ใช่ตามความหมายทางการแพทย์
3. **ข้อจำกัดของข้อมูล** แต่ละจังหวะถูกตัดหน้าต่างไม่เท่ากัน (ตำแหน่ง R-peak ไม่คงที่) และกลุ่ม "ผิดปกติ" รวมหลายโรคเข้าด้วยกัน การสุ่มแบบสมดุลทำให้สัดส่วนต่างจากความเป็นจริง (จังหวะปกติในข้อมูลจริงมีมากกว่า 80%)
4. **แนวทางปรับปรุง** จัดแนวจังหวะตาม R-peak ก่อนสกัด feature, ใช้ feature ที่เป็นตัวชี้วัดทางคลินิก (เช่น ความกว้าง QRS, ช่วง RR), ลองอัลกอริทึมอื่น (Gaussian Mixture, DBSCAN, hierarchical) หรือใช้ autoencoder สร้าง feature ก่อนจัดกลุ่ม
5. **การประยุกต์ใช้** ใช้เป็นขั้นตอนเตรียมข้อมูล เช่น คัดจังหวะที่ผิดแปลกให้แพทย์ดูก่อน ช่วยเลือกตัวอย่างไปติด label หรือสรุปภาพรวมของการบันทึกยาว ๆ **ไม่เหมาะ** ใช้วินิจฉัยโรคโดยตรง ถ้าต้องการจำแนกชนิดจังหวะให้แม่นยำควรใช้ Classification แบบมี label

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## วิธีติดตั้งและใช้งานบน Windows

รันคำสั่ง PowerShell ต่อไปนี้ที่โฟลเดอร์ `ML-02-Clustering` ใช้ **Python 3.10 ขึ้นไป (64-bit)**

### 1. สร้าง virtual environment

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารี

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ดาวน์โหลด Dataset

ดาวน์โหลดจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แตกไฟล์ `archive.zip` แล้ววาง 4 ไฟล์ไว้ในโฟลเดอร์ `ECG-Dataset`:

```text
ECG-Dataset/mitbih_train.csv
ECG-Dataset/mitbih_test.csv
ECG-Dataset/ptbdb_normal.csv
ECG-Dataset/ptbdb_abnormal.csv
```

### 4. รัน

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

ใช้เวลารวมประมาณ 3–5 นาที (ส่วนที่นานที่สุดคือ `tune_kmean.py`) หรือรันทีละขั้นด้วย `python load_data.py`, `python preprocess.py`, ... ตามลำดับก็ได้

## สรุป

K-Means จัดกลุ่มจังหวะการเต้นของหัวใจได้ตามรูปร่างคลื่น แต่กลุ่มที่ได้ตรงกับชนิดจังหวะจริงเพียงบางส่วน (MIT-BIH k = 5: Purity 44.2%, ARI 0.164) และแยก "ปกติ vs ผิดปกติ" ไม่ได้ดีไปกว่าการเดา การปรับพารามิเตอร์ไม่ช่วยให้ดีขึ้นมาก ควรปรับปรุงที่การสกัด feature และการจัดแนวสัญญาณ หรือเปลี่ยนไปใช้วิธีที่มี label

## References

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45–50.

[3] Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik, 40*(S1), 317.

[4] Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation, 101*(23), e215–e220.
