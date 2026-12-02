# Example campaign import

`discount_campaign.csv` contains 1,000 synthetic randomized customers generated
with seed 17 and the default discount configuration. It includes observed data
only. It is suitable for trying the CSV import workflow, not a real retail dataset.
The known assignment probability is 0.5.

```bash
python -m causal_inference_lab analyze examples/discount_campaign.csv --treatment offered --outcome profit --covariates log_prior_spend prior_visits loyal price_sensitive channel --unit-id customer_id --known-propensity 0.5 --out outputs/import_example
```

In the dashboard, choose Upload CSV, select this file, choose `offered`, `profit`,
and `customer_id` as the roles, and select the five listed pretreatment covariates.
Mark the dataset as randomized and keep assignment probability 0.5. Do not choose
`purchased`, `gross_sales`, or `net_revenue` as adjustment variables.

The Python example `analyze_campaign.py` performs the same workflow with the API.
