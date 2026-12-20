# ECG-Dataset

ไฟล์ข้อมูลดิบมีขนาดใหญ่เกินกว่าที่ GitHub รับได้ (`mitbih_train.csv` ≈ 411 MB) จึงไม่ได้อัปโหลดไว้ใน repository นี้

ดาวน์โหลดจาก Kaggle: https://www.kaggle.com/datasets/shayanfazeli/heartbeat

แตกไฟล์ `archive.zip` แล้ววาง 4 ไฟล์นี้ไว้ในโฟลเดอร์นี้:

```text
ECG-Dataset/mitbih_train.csv
ECG-Dataset/mitbih_test.csv
ECG-Dataset/ptbdb_normal.csv
ECG-Dataset/ptbdb_abnormal.csv
```

รูปแบบไฟล์: ไม่มี header, 1 แถว = 1 จังหวะการเต้นของหัวใจ, คอลัมน์ 0-186 คือค่าสัญญาณ (125 Hz), คอลัมน์ 187 คือ label
