"""One analysis path shared by the dashboard, CLI, and notebook."""
from dataclasses import dataclass
import base64
import hashlib
import html
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .estimators import difference_in_means, g_computation, ipw, aipw, fit_nuisances
from .diagnostics import balance_table, overlap_summary
from .plots import effect_plot, overlap_plot, balance_plot


@dataclass
class Analysis:
    estimates: list
    balance: pd.DataFrame
    propensity: np.ndarray
    overlap: dict
    metadata: dict

    def table(self):
        return pd.DataFrame([{"method": r.method, "estimand": r.estimand, "estimate": r.estimate,
                              "standard_error": r.standard_error, "ci_low": r.ci_low,
                              "ci_high": r.ci_high, "p_value": r.p_value,
                              "confidence_level": r.confidence_level} for r in self.estimates])


def compare_methods(study, *, bootstrap=199, seed=42, folds=5, clip=0.02, known_propensity=None):
    results = [difference_in_means(study), g_computation(study, bootstrap=bootstrap, seed=seed),
               ipw(study, bootstrap=bootstrap, seed=seed, clip=clip, known_propensity=known_propensity),
               aipw(study, folds=folds, seed=seed, clip=clip, known_propensity=known_propensity)]
    pred = fit_nuisances(study, folds=folds, seed=seed, known_propensity=known_propensity)
    selected = study.data[[study.treatment, study.outcome, *study.covariates]]
    digest = hashlib.sha256(selected.to_csv(index=False, float_format="%.17g").encode()).hexdigest()
    metadata = {"version": "1.0.0", "n": study.n, "treatment": study.treatment, "outcome": study.outcome,
                "covariates": list(study.covariates), "unit_id": study.unit_id, "seed": seed,
                "folds": folds, "bootstrap": bootstrap, "clip": clip,
                "assignment": "Known probability supplied" if known_propensity is not None else "Estimated propensity",
                "selected_data_sha256": digest,
                "balance_propensities": "Out-of-fold (the IPW point estimator uses a full-sample propensity fit)",
                "causal_question": "Effect of assignment (1 vs 0) on the selected outcome per eligible unit."}
    return Analysis(results, balance_table(study, pred.propensity, clip=clip), pred.propensity,
                    overlap_summary(study.a, pred.propensity, clip=clip), metadata)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def analysis_json(analysis):
    return json.dumps(json_safe({"metadata": analysis.metadata,
                                 "estimates": [r.to_dict() for r in analysis.estimates],
                                 "overlap": analysis.overlap,
                                 "balance": analysis.balance.to_dict("records")}), indent=2, allow_nan=False)


def _image(fig):
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def render_report(analysis, a, *, title="Causal inference analysis", truth=None):
    """Self-contained HTML. All user-provided strings are escaped; no external scripts."""
    esc = html.escape
    table = analysis.table().to_html(index=False, float_format=lambda x: f"{x:,.3f}", escape=True, na_rep="—")
    charts = [_image(effect_plot(analysis.estimates, truth)), _image(overlap_plot(a, analysis.propensity)),
              _image(balance_plot(analysis.balance))]
    warnings = list(dict.fromkeys(w for r in analysis.estimates for w in r.warnings))
    metadata = esc(json.dumps(json_safe(analysis.metadata), indent=2))
    items = "".join(f"<li>{esc(w)}</li>" for w in warnings)
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><style>
:root{{color-scheme:light}}body{{font:16px/1.6 system-ui,sans-serif;background:#f3f6f5;color:#173042;margin:0}}
main{{max-width:1100px;margin:48px auto;padding:0 24px}}.eyebrow{{text-transform:uppercase;letter-spacing:.15em;color:#00867b;font-size:12px}}
h1{{font-size:clamp(30px,5vw,48px);line-height:1.1;margin:12px 0}}h2{{font-size:23px}}section{{background:white;border:1px solid #dce6e3;border-radius:14px;margin:22px 0;padding:26px}}
.metrics{{display:flex;flex-wrap:wrap;gap:24px}}.metrics div{{flex:1;min-width:180px}}strong{{font-size:24px;display:block}}img{{max-width:100%;display:block;margin:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #dce6e3}}.scroll{{overflow:auto}}pre{{overflow:auto;background:#f3f6f5;padding:16px}}summary{{cursor:pointer;font-weight:600}}footer{{color:#637887;font-size:13px}}
</style><main><div class="eyebrow">Causal Inference Lab · v1.0</div><h1>{esc(title)}</h1>
<p>Compare effects. Inspect assumptions. Make the decision in outcome units.</p>
<section class="metrics"><div>Eligible units<strong>{analysis.metadata['n']:,}</strong></div><div>Outcome<strong>{esc(analysis.metadata['outcome'])}</strong></div><div>Clipped propensities<strong>{analysis.overlap['clipped_fraction']:.1%}</strong></div></section>
<section><h2>Effect estimates</h2><p>Each method answers the stated estimand under its assumptions. Agreement is not proof of causality.</p><img alt="Method estimates and confidence intervals" src="{charts[0]}"><div class="scroll">{table}</div></section>
<section><h2>Can these groups be compared?</h2><img alt="Propensity overlap" src="{charts[1]}"><img alt="Balance before and after weighting" src="{charts[2]}"><p>Weighted effective sample sizes: control {analysis.overlap['ess_control']:.0f}; treated {analysis.overlap['ess_treated']:.0f}. Balance plots use out-of-fold propensities.</p></section>
<section><h2>Interpretation and limitations</h2><ul>{items}</ul></section>
<section><details><summary>Reproduction metadata</summary><pre>{metadata}</pre></details></section>
<footer>Generated locally by causal-inference-lab. Currency and outcome definitions come from the selected dataset. No automatic deployment recommendation.</footer></main></html>'''


def export_analysis(analysis, study, directory, *, title="Causal inference analysis", truth=None):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    (path/"analysis.json").write_text(analysis_json(analysis)+"\n", encoding="utf-8")
    analysis.table().to_csv(path/"estimates.csv", index=False)
    analysis.balance.to_csv(path/"balance.csv", index=False)
    (path/"report.html").write_text(render_report(analysis, study.a, title=title, truth=truth), encoding="utf-8")
    return path
