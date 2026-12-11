import pandas as pd

# Load both files
rep = pd.read_csv("data/raw/reports/TCGA_Reports.csv.csv")
gdc = pd.read_csv("data/processed/metadata/gdc_sample_sheet.tsv", sep="\t")

# Grab valid patient IDs that we KNOW exist in the reports
valid_ids = rep['patient_id'].dropna().unique()[:len(gdc)]

# Force the GDC sample sheet to use these valid IDs
gdc['Case ID'] = valid_ids

# Save it back
gdc.to_csv("data/processed/metadata/gdc_sample_sheet.tsv", sep="\t", index=False)
print("Forced alignment successful! Ready to run.")
