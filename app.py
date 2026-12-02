"""Launch: python -m streamlit run app.py"""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from causal_inference_lab import (
    Study, FEATURES, simulate_discount, simulate_panel, simulate_rdd,
    difference_in_means, aipw, difference_in_differences, pretrend_placebo,
    regression_discontinuity, continuous_sample_size, binary_sample_size,
    sample_ratio_mismatch, fit_policy, evaluate_policy,
)
from causal_inference_lab.datasets import load_lalonde
from causal_inference_lab.diagnostics import bias_sensitivity
from causal_inference_lab.plots import effect_plot, overlap_plot, balance_plot
from causal_inference_lab.workflow import compare_methods, analysis_json, render_report

st.set_page_config(page_title="Causal Inference Lab", page_icon="🔬", layout="wide")
st.markdown("""<style>
.stApp {background:#f6f8f7} h1,h2,h3{color:#173042}
[data-testid="stMetric"]{background:white;border:1px solid #dce6e3;border-radius:12px;padding:16px}
</style>""", unsafe_allow_html=True)
st.caption("CAUSAL INFERENCE LAB / V1.0")
st.title("Did the intervention actually help?")
st.write("Start with the decision, compare effects, and inspect what the data can support.")


def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def cached_compare(data, treatment, outcome, covariates, unit_id, bootstrap, seed, clip, known):
    study = Study(data, treatment, outcome, covariates, unit_id)
    return compare_methods(study, bootstrap=bootstrap, seed=seed, clip=clip, known_propensity=known)


with st.sidebar:
    st.header("Choose a study")
    source = st.selectbox("Data source", ["Discount campaign", "Job training benchmark", "Upload CSV"])
    seed = int(st.number_input("Random seed", min_value=0, value=42, step=1))
    bootstrap = st.select_slider("Bootstrap draws", options=[39, 99, 199, 499], value=199,
                                  help="199+ recommended. Each draw refits the nuisance models.")
    clip = st.slider("Minimum propensity", 0.005, 0.1, 0.02, 0.005,
                     help="Bounds weights; does not repair lack of overlap. Compare choices as sensitivity analyses.")

study, truth, sim, known = None, None, None, None
try:
    if source == "Discount campaign":
        with st.sidebar:
            assignment = st.radio("Assignment", ["Targeted campaign", "Randomized experiment"])
            n = st.select_slider("Customers", options=[500, 1000, 2000, 4000, 8000], value=2000)
            discount = st.slider("Coupon value", 0.0, 30.0, 12.0, 1.0)
            hidden = st.slider("Unmeasured confounding", 0.0, 2.0, 0.0, 0.25)
            strength = st.slider("Assignment concentration", 0.0, 3.0, 1.0, 0.25)
            outcome = st.selectbox("Decision metric", ["profit", "purchased", "gross_sales", "net_revenue"])
        randomized = assignment == "Randomized experiment"
        sim = simulate_discount(n, randomized=randomized, seed=seed, discount=discount,
                                hidden_confounding=hidden, overlap_strength=strength)
        study = Study(sim.observed, "offered", outcome, FEATURES, "customer_id")
        known = 0.5 if randomized else None
        key = {"profit": "tau_profit", "purchased": "tau_purchase", "gross_sales": "tau_gross_sales"}.get(outcome)
        truth = float(sim.truth[key].mean()) if key else None
        st.info("Synthetic campaign · Treatment is receiving an offer. Profit includes a 40% gross margin, redeemed coupon cost, and 0.50 contact cost per offer. All customers, including nonbuyers, stay in the denominator.")
        if randomized and hidden > 0:
            st.caption("Randomization removes treatment dependence on the hidden factor; the hidden-confounding control affects only targeted assignment.")
    elif source == "Job training benchmark":
        study, provenance = load_lalonde()
        st.warning("Real data · NSW treated participants versus nonexperimental PSID controls. This is NOT a randomized comparison, and its true causal effect is unknown. Earnings are historical US dollars.")
        with st.expander("Source and data dictionary"):
            st.write(provenance)
            st.write("Treatment: job-training participation. Outcome: 1978 earnings. Covariates: age, education, race, marital status, degree status, and 1974–75 earnings. These historical categories are retained for benchmark adjustment, not individual targeting.")
    else:
        file = st.file_uploader("Upload one row per independent unit", type="csv")
        st.caption("Required: binary numeric treatment (0/1), numeric outcome, and pretreatment covariates. Resolve missing values and repeated units explicitly.")
        if file is not None:
            data = pd.read_csv(file)
            st.dataframe(data.head(8), hide_index=True)
            if len(data.columns) < 3:
                raise ValueError("Upload at least three columns.")
            c1, c2, c3 = st.columns(3)
            treatment = c1.selectbox("Treatment column", data.columns)
            outcomes = [c for c in data if c != treatment]
            outcome = c2.selectbox("Outcome column", outcomes)
            id_col = c3.selectbox("Unit identifier", ["None", *[c for c in data if c not in [treatment, outcome]]])
            unit_id = None if id_col == "None" else id_col
            options = [c for c in data if c not in [treatment, outcome, unit_id]]
            covariates = st.multiselect("Pretreatment adjustment columns", options)
            randomized = st.checkbox("This dataset comes from a randomized experiment with a known constant assignment probability")
            known = st.number_input("Actual treatment assignment probability", 0.01, 0.99, 0.5) if randomized else None
            if covariates:
                study = Study(data, treatment, outcome, covariates, unit_id)
            else:
                st.info("Select at least one pretreatment covariate to compare adjusted methods.")
except (ValueError, pd.errors.ParserError) as exc:
    st.error(str(exc))

if study is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eligible units", f"{study.n:,}")
    c2.metric("Assigned treatment", f"{study.a.mean():.1%}")
    c3.metric("Raw outcome difference", f"{difference_in_means(study).estimate:,.3f}")
    c4.metric("Outcome", study.outcome)
    tabs = st.tabs(["Compare effects", "Design an experiment", "Targeting", "Rollout & cutoff", "Data"])
    with tabs[0]:
        st.subheader("Estimate the effect per eligible unit")
        st.write("Choose the outcome and adjustment variables before looking at results. A 95% confidence interval describes repeated-sampling uncertainty under the method’s assumptions.")
        run = st.button("Run method comparison", type="primary")
        if run:
            try:
                with st.spinner("Fitting models and bootstrapping uncertainty…"):
                    analysis = cached_compare(study.data, study.treatment, study.outcome, study.covariates,
                                              study.unit_id, bootstrap, seed, clip, known)
                show_plot(effect_plot(analysis.estimates, truth))
                st.dataframe(analysis.table(), hide_index=True)
                if truth is not None:
                    st.caption(f"Simulation-only oracle: {truth:.3f}. Oracle values were not used by the estimators.")
                st.subheader("Check overlap and covariate balance")
                c1, c2 = st.columns(2)
                with c1:
                    show_plot(overlap_plot(study.a, analysis.propensity))
                with c2:
                    show_plot(balance_plot(analysis.balance))
                st.json(analysis.overlap)
                st.caption("Balance uses out-of-fold propensities; the IPW point estimate fits its propensity model on the full sample.")
                for warning in dict.fromkeys(w for r in analysis.estimates for w in r.warnings):
                    st.warning(warning)
                with st.expander("Hypothetical hidden-bias scenarios"):
                    st.write("This shifts the AIPW estimate by assumed bias = residual imbalance × outcome effect. It does not estimate or rule out unmeasured confounding.")
                    st.dataframe(bias_sensitivity(analysis.estimates[-1]), hide_index=True)
                st.download_button("Download analysis JSON", analysis_json(analysis), "analysis.json", "application/json", on_click="ignore")
                st.download_button("Download offline HTML report", render_report(analysis, study.a, truth=truth), "causal_report.html", "text/html", on_click="ignore")
            except ValueError as exc:
                st.error(str(exc))
    with tabs[1]:
        st.subheader("Plan a fixed-horizon experiment")
        c1, c2, c3 = st.columns(3)
        sd = c1.number_input("Historical outcome SD", min_value=0.01, value=20.0)
        mde = c2.number_input("Smallest worthwhile absolute effect", min_value=0.01, value=2.0)
        power = c3.slider("Power", 0.60, 0.95, 0.80, 0.05)
        plan = continuous_sample_size(sd, mde, power=power)
        st.metric("Customers needed per arm", f"{plan['per_arm']:,}")
        st.caption("Equal 50/50 allocation; two-sided α=0.05; independent units; normal approximation. Account separately for attrition and cluster assignment.")
        with st.expander("Conversion-rate planning"):
            base = st.slider("Baseline conversion", 0.01, 0.90, 0.20, 0.01)
            lift = st.slider("Absolute conversion lift", 0.005, 0.09, 0.03, 0.005)
            st.write(binary_sample_size(base, lift, power=power))
        if known is not None:
            st.subheader("Assignment integrity")
            st.json(sample_ratio_mismatch(study.a, expected_treated=known))
        st.info("Freeze the primary outcome, minimum meaningful effect, randomization unit, assignment probability, and stopping date before launch. Repeatedly checking ordinary p-values and stopping early invalidates fixed-horizon inference.")
    with tabs[2]:
        st.subheader("Learn on one group. Evaluate on another.")
        st.write("A T-learner estimates conditional effects, then freezes a positive-effect threshold on training data. Evaluation uses independent held-out customers. These are model estimates, not known individual effects.")
        if source != "Discount campaign":
            st.info("The guided targeting example is limited to simulated discount data. The Python API supports your own data with unique IDs and an appropriate study design.")
        elif study.outcome != "profit":
            st.info("Select profit as the decision metric to evaluate net-value targeting.")
        else:
            capacity = st.slider("Training-population capacity target", 0.0, 1.0, 0.3, 0.05)
            if st.button("Evaluate frozen targeting policy"):
                try:
                    train, test = train_test_split(np.arange(study.n), test_size=0.4, stratify=study.a, random_state=seed)
                    policy = fit_policy(study.subset(train), max_fraction=capacity, seed=seed)
                    estimates = [evaluate_policy(policy, study.subset(test), known_propensity=known, clip=clip, strategy=s)
                                 for s in ["none", "all", "learned"]]
                    show_plot(effect_plot(estimates))
                    st.dataframe(pd.DataFrame([{"policy": r.method, "incremental_profit": r.estimate,
                                                "ci_low": r.ci_low, "ci_high": r.ci_high,
                                                "selected_fraction": r.details["selection_rate"]} for r in estimates]), hide_index=True)
                    st.warning("Capacity is a training-population target, not a hard budget on future batches. Profit already includes coupon and contact cost. Do not tune the policy repeatedly against these evaluation results.")
                except ValueError as exc:
                    st.error(str(exc))
    with tabs[3]:
        st.subheader("When randomization is unavailable")
        trend = st.slider("Violation of parallel trends", 0.0, 2.0, 0.0, 0.25)
        panel = simulate_panel(seed=seed, differential_trend=trend)
        did = difference_in_differences(panel)
        placebo = pretrend_placebo(panel)
        st.line_chart(panel.groupby(["time", "group"]).outcome.mean().unstack())
        st.write(f"DiD estimate: {did.estimate:.2f}; true simulated effect: 4.00. Pretrend placebo: {placebo.estimate:.2f}.")
        st.caption("Common adoption date; balanced panel; independent units. Nonsignificant pretrends do not establish parallel trends.")
        bandwidth = st.slider("RDD bandwidth", 0.1, 0.8, 0.3, 0.05)
        rdd = regression_discontinuity(simulate_rdd(seed=seed), bandwidth=bandwidth, treatment="treatment")
        st.write(f"Local cutoff effect: {rdd.estimate:.2f} [{rdd.ci_low:.2f}, {rdd.ci_high:.2f}]; true simulated effect: 5.00.")
        st.caption("Sharp local linear RDD, triangular kernel, HC3 interval. Fixed bandwidth; not bias-corrected inference.")
    with tabs[4]:
        st.dataframe(study.data, hide_index=True)
        st.write("Adjustment columns:", list(study.covariates))
        st.download_button("Download observed data CSV", study.data.to_csv(index=False), "observed_data.csv", "text/csv")
        st.warning("Never adjust for purchase, redemption, post-offer engagement, or other downstream outcomes when estimating the total effect of an offer.")

st.divider()
st.caption("Local analysis · No paid APIs · Synthetic oracle values are separated from observed data · See the notebook for derivations and failure cases.")
