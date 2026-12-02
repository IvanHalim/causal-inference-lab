from pathlib import Path
import pandas as pd
from causal_inference_lab import Study, FEATURES
from causal_inference_lab.workflow import compare_methods, export_analysis

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT/"examples/discount_campaign.csv")
study = Study(data, "offered", "profit", FEATURES, "customer_id")
analysis = compare_methods(study, known_propensity=0.5, seed=42)
print(analysis.table().to_string(index=False))
print(export_analysis(analysis, study, ROOT/"outputs/import_example"))
