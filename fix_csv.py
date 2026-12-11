import pandas as pd

csv_path = "data/raw/reports/TCGA_Reports.csv.csv"
df = pd.read_csv(csv_path)
df = df.rename(columns={'patient_filename': 'patient_id', 'text': 'report_text'})
df['patient_id'] = df['patient_id'].astype(str).str.replace('.txt', '', regex=False)
df.to_csv(csv_path, index=False)
print("CSV fixed and ready to go!")
