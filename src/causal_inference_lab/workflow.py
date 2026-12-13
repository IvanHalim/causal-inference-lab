"""One analysis path shared by the dashboard, CLI, and notebook."""
from dataclasses import dataclass, field
import base64
import hashlib
import html
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .estimators import difference_in_means, g_computation, ipw, _aipw_result, aipw_scores, fit_nuisances
from .diagnostics import balance_table, overlap_summary, bias_sensitivity, effective_sample_size, support_profile
from .models import bounded_propensity, probabilities
from .plots import effect_plot, overlap_plot, balance_plot


@dataclass
class Analysis:
    estimates: list
    balance: pd.DataFrame
    propensity: np.ndarray
    overlap: dict
    metadata: dict
    sensitivity: pd.DataFrame = field(default_factory=pd.DataFrame)
    hidden_bias: pd.DataFrame = field(default_factory=pd.DataFrame)
    support: pd.DataFrame = field(default_factory=pd.DataFrame)

    def table(self):
        return pd.DataFrame([{"method": r.method, "estimand": r.estimand, "estimate": r.estimate,
                              "standard_error": r.standard_error, "ci_low": r.ci_low,
                              "ci_high": r.ci_high, "p_value": r.p_value,
                              "confidence_level": r.confidence_level} for r in self.estimates])


def weight_sensitivity(study, pred, clip):
    """Same out-of-fold nuisances throughout. Trimming defines an exploratory fitted-support target."""
    rows = []
    for cutoff in sorted({0.0, 0.005, clip, 0.05, 0.10}):
        for mode in ("clip", "trim"):
            raw = pred.propensity
            keep = np.ones(study.n, dtype=bool) if mode == "clip" else (raw >= cutoff) & (raw <= 1-cutoff)
            a, y = study.a[keep], study.y[keep]
            n1 = int(a.sum())
            row = dict(operation=mode, cutoff=cutoff, retained=len(y), treated=n1, control=len(y)-n1,
                       target="all eligible" if mode == "clip" else "within fitted support band")
            if len(np.unique(a)) < 2 or (cutoff == 0 and np.any((raw == 0) | (raw == 1))):
                rows.append({**row, "status": "undefined weights or missing arm"})
                continue
            limit = cutoff if mode == "clip" else 0.0
            e = bounded_propensity(raw[keep], limit)
            score = aipw_scores(y, a, e, pred.mu0[keep], pred.mu1[keep], clip=0)
            delta = np.average(y[a == 1], weights=1/e[a == 1]) - np.average(y[a == 0], weights=1/(1-e[a == 0]))
            rows.append({**row, "status": "ok", "aipw": float(score.mean()), "oof_hajek": float(delta),
                         "changed_weights": int(np.sum(raw[keep] != e)),
                         "ess_control": effective_sample_size(1/(1-e[a == 0])),
                         "ess_treated": effective_sample_size(1/e[a == 1])})
    return pd.DataFrame(rows)


def compare_methods(study, *, bootstrap=199, seed=42, folds=5, clip=0.02, known_propensity=None):
    pred = fit_nuisances(study, folds=folds, seed=seed, known_propensity=known_propensity)
    raw = difference_in_means(study)
    randomized = known_propensity is not None
    uniform = randomized and np.ptp(probabilities(known_propensity, study.n)) == 0
    raw.estimand = "Assignment ATE" if uniform else "Marginal arm association"
    results = [raw, g_computation(study, bootstrap=bootstrap, seed=seed),
               ipw(study, bootstrap=bootstrap, seed=seed, clip=clip, known_propensity=known_propensity),
               _aipw_result(study, pred, folds, "linear", clip, 0.05, known_propensity)]
    selected = study.data[[study.treatment, study.outcome, *study.covariates]]
    digest = hashlib.sha256(selected.to_csv(index=False, float_format="%.17g").encode()).hexdigest()
    metadata = {"version": "1.1.0", "n": study.n, "treatment": study.treatment, "outcome": study.outcome,
                "covariates": list(study.covariates), "unit_id": study.unit_id, "seed": seed,
                "folds": folds, "bootstrap": bootstrap, "clip": clip,
                "assignment": "Known probability supplied" if known_propensity is not None else "Estimated propensity",
                "selected_data_sha256": digest,
                "balance_propensities": ("Known design probabilities" if randomized else
                                         "Out-of-fold (the IPW point estimator uses a full-sample propensity fit)"),
                "causal_question": f"ATE of {study.treatment}=1 versus 0 on {study.outcome} per eligible unit.",
                "population": "Eligible independent units represented by the input rows",
                "identification": ("Known randomized assignment probabilities, consistency, positive probability in both arms, no interference."
                                   if randomized else "Conditional exchangeability given the selected pretreatment variables, positivity, consistency and no interference."),
                "uncertainty": "95% independent-unit sampling intervals. Residual confounding and extrapolation bias are outside these intervals."}
    if randomized:
        p = probabilities(known_propensity, study.n)
        metadata["design_probability"] = float(p[0]) if uniform else {
            "min": float(p.min()), "max": float(p.max()), "aligned_vector_sha256": hashlib.sha256(p.astype("<f8").tobytes()).hexdigest()}
    return Analysis(results, balance_table(study, pred.propensity, clip=clip), pred.propensity,
                    results[-1].details["overlap"], metadata, weight_sensitivity(study, pred, clip),
                    bias_sensitivity(results[-1], outcome_effects=study.y.std(ddof=1)*np.array([0, 0.5, 1]))
                    if not randomized else pd.DataFrame(), support_profile(study, pred.propensity))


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
                                 "weight_sensitivity": analysis.sensitivity.to_dict("records"),
                                 "hidden_bias": analysis.hidden_bias.to_dict("records"),
                                 "support_profile": analysis.support.to_dict("records"),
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
    sensitivity = analysis.sensitivity.to_html(index=False, float_format=lambda x: f"{x:.3f}")
    diagnostics = analysis.overlap
    if "arms" not in diagnostics:
        diagnostics = overlap_summary(a, analysis.propensity, clip=diagnostics["clip"])
    arms = pd.DataFrame(diagnostics["arms"]).T.to_html(float_format=lambda x: f"{x:.3f}")
    support = pd.DataFrame(diagnostics["support_counts"]).to_html(index=False)
    profiles = analysis.support.to_html(index=False, float_format=lambda x: f"{x:.3f}")
    hidden = ""
    if not analysis.hidden_bias.empty:
        hidden = "<h2>Omitted-factor sensitivity</h2><p>Assume an additive outcome effect per unit of U and a residual treated-minus-control imbalance in U. Their product shifts the estimate and endpoints. These inputs are supplied assumptions.</p>" + analysis.hidden_bias.to_html(index=False, float_format=lambda x: f"{x:.3f}")
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><style>
:root{{color-scheme:light}}body{{font:16px/1.6 system-ui,sans-serif;background:#f3f6f5;color:#173042;margin:0}}
main{{max-width:1100px;margin:48px auto;padding:0 24px}}.eyebrow{{text-transform:uppercase;letter-spacing:.15em;color:#00867b;font-size:12px}}
h1{{font-size:clamp(30px,5vw,48px);line-height:1.1;margin:12px 0}}h2{{font-size:23px}}section{{background:white;border:1px solid #dce6e3;border-radius:14px;margin:22px 0;padding:26px}}
.metrics{{display:flex;flex-wrap:wrap;gap:24px}}.metrics div{{flex:1;min-width:180px}}strong{{font-size:24px;display:block}}img{{max-width:100%;display:block;margin:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #dce6e3}}.scroll{{overflow:auto}}pre{{overflow:auto;background:#f3f6f5;padding:16px}}summary{{cursor:pointer;font-weight:600}}footer{{color:#637887;font-size:13px}}
</style><main><h1>{esc(title)}</h1>
<p>{esc(analysis.metadata['causal_question'])} {esc(analysis.metadata.get('population', 'Eligible units represented by the input rows'))}.</p>
<p>{esc(analysis.metadata.get('identification', ''))} {esc(analysis.metadata.get('uncertainty', ''))}</p>
<section class="metrics"><div>Eligible units<strong>{analysis.metadata['n']:,}</strong></div><div>Outcome<strong>{esc(analysis.metadata['outcome'])}</strong></div><div>Clipped propensities<strong>{analysis.overlap['clipped_fraction']:.1%}</strong></div></section>
<section><h2>Effect estimates</h2><p>Each method answers the stated estimand under its assumptions. Agreement is not proof of causality.</p><img alt="Method estimates and confidence intervals" src="{charts[0]}"><div class="scroll">{table}</div></section>
<section><h2>Can these groups be compared?</h2><img alt="Propensity overlap" src="{charts[1]}"><img alt="Balance before and after weighting" src="{charts[2]}"><p>Weighted effective sample sizes are {analysis.overlap['ess_control']:.0f} in control and {analysis.overlap['ess_treated']:.0f} in treatment. Probability source for balance: {esc(analysis.metadata['balance_propensities'])}.</p></section>
<section class="scroll"><h2>Support and sensitivity</h2>{arms}{support}<details><summary>Who falls in the raw-score tails?</summary>{profiles}</details><p>Top 1% weight share is calculated within arm. Clipping keeps the full population. Trimming restricts the target to the retained probability band. Both contrasts below use the same nuisance predictions. Selection of an estimated band adds uncertainty, so this table reports point estimates.</p>{sensitivity}{hidden}</section>
<section><h2>Interpretation and limitations</h2><ul>{items}</ul></section>
<section><details><summary>Reproduction metadata</summary><pre>{metadata}</pre></details></section>
<footer>Generated locally by causal-inference-lab. Currency and outcome definitions come from the selected dataset. No automatic deployment recommendation.</footer></main></html>'''


def export_analysis(analysis, study, directory, *, title="Causal inference analysis", truth=None):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    (path/"analysis.json").write_text(analysis_json(analysis)+"\n", encoding="utf-8")
    analysis.table().to_csv(path/"estimates.csv", index=False)
    analysis.balance.to_csv(path/"balance.csv", index=False)
    analysis.sensitivity.to_csv(path/"weight_sensitivity.csv", index=False)
    (path/"report.html").write_text(render_report(analysis, study.a, title=title, truth=truth), encoding="utf-8")
    return path
