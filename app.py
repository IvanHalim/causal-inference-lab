"""Launch: python -m streamlit run app.py"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import json
from pathlib import Path

from causal_inference_lab import (
    Study, FEATURES, simulate_discount, simulate_panel, simulate_rdd,
    difference_in_means, aipw, difference_in_differences, pretrend_placebo,
    regression_discontinuity, continuous_sample_size, binary_sample_size,
    sample_ratio_mismatch,
)
from causal_inference_lab.datasets import load_lalonde
from causal_inference_lab.campaign import campaign_policy_report
from causal_inference_lab.hillstrom import load_email_moments, email_effects, contribution_scenario
from causal_inference_lab.simulation import discount_references
from causal_inference_lab.quasi import did_trend_sensitivity
from causal_inference_lab.plots import effect_plot, overlap_plot, balance_plot
from causal_inference_lab.workflow import compare_methods, analysis_json, render_report

st.set_page_config(page_title="Causal Inference Lab", page_icon="🔬", layout="wide")
st.markdown("""<style>
.stApp {background:#f6f8f7} h1,h2,h3{color:#173042}
[data-testid="stMetric"]{background:white;border:1px solid #dce6e3;border-radius:12px;padding:16px}
</style>""", unsafe_allow_html=True)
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
    source = st.selectbox("Data source", ["Discount campaign", "Job training benchmark", "Randomized retail email", "Upload CSV"])
    if source != "Randomized retail email":
        seed = int(st.number_input("Random seed", min_value=0, value=42, step=1))
        bootstrap = st.select_slider("Bootstrap draws", options=[39, 99, 199, 499], value=199,
                                     help="Each draw refits the nuisance models. Small numbers of draws give noisy endpoints.")
        clip = st.slider("Minimum propensity", 0.0, 0.1, 0.02, 0.005,
                         help="Zero uses exact interior probabilities. Larger values bound inverse weights.")

study, truth, sim, known = None, None, None, None
try:
    if source == "Discount campaign":
        with st.sidebar:
            assignment = st.radio("Assignment", ["Targeted campaign", "Randomized experiment"])
            n = st.select_slider("Customers", options=[500, 1000, 2000, 4000, 8000], value=2000)
            discount = st.slider("Coupon value", 0.0, 30.0, 12.0, 1.0)
            with st.expander("Campaign economics"):
                margin = st.slider("Gross margin fraction", 0.05, 1.0, 0.40, 0.05)
                contact = st.number_input("Contact expense per offer", min_value=0.0, value=0.50)
            hidden = st.slider("Unmeasured confounding", 0.0, 2.0, 0.0, 0.25)
            strength = st.slider("Assignment concentration", 0.0, 3.0, 1.0, 0.25)
            outcome = st.selectbox("Decision metric", ["profit", "purchased", "gross_sales", "net_revenue"])
        randomized = assignment == "Randomized experiment"
        sim = simulate_discount(n, randomized=randomized, seed=seed, discount=discount,
                                gross_margin=margin, contact_cost=contact, hidden_confounding=hidden, overlap_strength=strength)
        study = Study(sim.observed, "offered", outcome, FEATURES, "customer_id")
        known = 0.5 if randomized else None
        references = discount_references(sim, outcome)
        truth = references["sample_conditional_mean"]
        st.info(f"Synthetic campaign · Treatment is assignment to an offer. Profit equals {margin:.0%} of list-price sales minus the redeemed coupon and {contact:.2f} per assigned offer. All customers, including nonbuyers, stay in the denominator.")
        if randomized and hidden > 0:
            st.caption("Randomization removes treatment dependence on the hidden factor; the hidden-confounding control affects only targeted assignment.")
        elif hidden > 0:
            st.warning("This simulation gives unobserved motivation a role in both assignment and purchasing. Adjustment for the recorded features leaves residual confounding.")
    elif source == "Job training benchmark":
        study, provenance = load_lalonde()
        st.warning("Real data · NSW treated participants versus nonexperimental PSID controls. This is NOT a randomized comparison, and its true causal effect is unknown. Earnings are historical US dollars.")
        with st.expander("Source and data dictionary"):
            st.write(provenance)
            st.write("Treatment: job-training participation. Outcome: 1978 earnings. Covariates: age, education, race, marital status, degree status, and 1974–75 earnings. These historical categories are retained for benchmark adjustment, not individual targeting.")
    elif source == "Randomized retail email":
        moments, provenance = load_email_moments()
        effects = email_effects(moments)
        st.header("Two-week spending after a randomized email")
        st.write("Hillstrom's 2008 experiment randomized 64,000 recent customers across three arms. This comparison uses the 42,613 assigned to the men's merchandise email or no email. Every assigned customer contributes an outcome, including zero spending.")
        st.write("The primary estimand is the assignment ATE on two-week spending in dollars per eligible customer. Random assignment identifies the contrast under well-defined interventions and no spillovers. Welch intervals quantify customer sampling variation. Historical campaign margin and delivery expense are unavailable.")
        st.dataframe(effects, hide_index=True)
        st.caption("Conversion and visit differences are probability points. Prior new-customer status defines the exploratory subgroups. Intervals are pointwise.")
        c1, c2 = st.columns(2)
        margin = c1.slider("Assumed contribution margin", 0.0, 1.0, 0.40, 0.05)
        cost = c2.number_input("Assumed cost per email ($)", min_value=0.0, value=0.10)
        business = contribution_scenario(effects, margin=margin, contact_cost=cost)
        st.metric("Scenario profit per eligible customer", f"${business['estimate']:.3f}")
        st.write(f"95% interval at these fixed costs [{business['ci_low']:.3f}, {business['ci_high']:.3f}]. Break-even contact expense is ${business['break_even_contact_cost']:.3f} per email.")
        with st.expander("Assignment, pretreatment variables and source"):
            st.json(provenance)
        saved = Path(__file__).resolve().parent/"reports/hillstrom/row_analysis.json"
        if saved.is_file():
            with st.expander("Held-out targeting at 40% margin and $0.10 contact expense"):
                record = json.loads(saved.read_text())["held_out_policy_scenario"]
                st.write("Saved row-level evaluation at the stated fixed economics. The simple rule emails customers who were new in the prior year. A separate validation split chose the learned threshold. The last split supplies paired comparisons on independent arrival batches.")
                st.dataframe(pd.DataFrame([{"policy": r["method"], "value": r["estimate"], "ci_low": r["ci_low"],
                                            "ci_high": r["ci_high"], "selected": r["details"]["selected"]}
                                           for r in record["estimates"]]), hide_index=True)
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
                analysis.metadata["population"] = {"Discount campaign": "Eligible simulated customers in one campaign period",
                                                    "Job training benchmark": "The combined NSW treated and nonexperimental PSID comparison sample"}.get(source, "Eligible units represented by the uploaded rows")
                if sim is not None:
                    analysis.metadata.update(reference_quantities=references, simulation=sim.config)
                if source == "Job training benchmark":
                    analysis.metadata["provenance"] = provenance
                st.write(analysis.metadata["causal_question"], analysis.metadata["identification"])
                show_plot(effect_plot(analysis.estimates, truth))
                st.dataframe(analysis.table(), hide_index=True)
                if truth is not None:
                    st.caption(f"The plotted reference {truth:.3f} averages expected effects over this sample's covariates and latent motivation. The population reference is {references['population_quadrature']:.3f}. The realized paired counterfactual mean is {references['realized_sample_effect']:.3f}. Only simulation supplies these quantities.")
                st.subheader("Check overlap and covariate balance")
                c1, c2 = st.columns(2)
                with c1:
                    show_plot(overlap_plot(study.a, analysis.propensity))
                with c2:
                    show_plot(balance_plot(analysis.balance))
                st.dataframe(pd.DataFrame(analysis.overlap["arms"]).T)
                st.dataframe(pd.DataFrame(analysis.overlap["support_counts"]), hide_index=True)
                st.write(f"Weighted effective sample sizes are {analysis.overlap['ess_control']:.1f} controls and {analysis.overlap['ess_treated']:.1f} treated. The top 1% weight share measures how much each arm relies on its heaviest rows.")
                with st.expander("Clipping and trimming sensitivity"):
                    st.dataframe(analysis.sensitivity, hide_index=True)
                    st.dataframe(analysis.support, hide_index=True)
                    st.caption("Clipping keeps every eligible unit. Trimming describes the units inside the fitted support band. Both point comparisons use identical out-of-fold fits. Look for scarce comparison units, loss of reach, and changes in the effect.")
                st.caption(analysis.metadata["balance_propensities"])
                for warning in dict.fromkeys(w for r in analysis.estimates for w in r.warnings):
                    st.warning(warning)
                if known is None:
                    with st.expander("Hypothetical hidden-bias scenarios"):
                        st.write("Suppose a binary U has an additive outcome effect of zero, half or one observed outcome SD. Multiply by its assumed residual treated-minus-control prevalence gap to obtain bias. Measured balance leaves both inputs unknown.")
                        st.dataframe(analysis.hidden_bias, hide_index=True)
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
            try:
                st.json(sample_ratio_mismatch(study.a, expected_treated=known))
            except ValueError as exc:
                st.caption(str(exc))
        st.info("Freeze the primary outcome, minimum meaningful effect, randomization unit, assignment probability, and stopping date before launch. Repeatedly checking ordinary p-values and stopping early invalidates fixed-horizon inference.")
    with tabs[2]:
        st.subheader("Learn on one group. Evaluate on another.")
        st.write("Fit the profit model on training customers, choose its threshold on a validation group, and score all five policies on the same untouched test customers. The predefined rule offers to price-sensitive customers. Capacity limits the number of positive-score offers in each arrival batch of 25.")
        if source != "Discount campaign":
            st.info("The guided targeting example is limited to simulated discount data. The Python API supports your own data with unique IDs and an appropriate study design.")
        elif study.outcome != "profit":
            st.info("Select profit as the decision metric to evaluate net-value targeting.")
        else:
            capacity = st.slider("Maximum fraction per batch", 0.0, 1.0, 0.3, 0.05)
            if st.button("Evaluate frozen targeting policy"):
                try:
                    record = campaign_policy_report(sim, capacity=capacity, seed=seed, clip=clip)
                    st.dataframe(pd.DataFrame([{"policy": r["method"], "incremental_profit": r["estimate"],
                                                "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                                "selected_fraction": r["details"]["selection_rate"]} for r in record["estimates"]]), hide_index=True)
                    design = record["evaluation"]
                    st.caption(f"Fit / select / evaluate counts: {design['n_train']} / {design['n_validation']} / {design['n_test']}. Intervals use independently formed batch means and condition on the frozen policies. Profit includes all simulated expenses.")
                    st.write(design["assumptions"])
                    with st.expander("Threshold selection, paired comparison and simulation references"):
                        st.dataframe(pd.DataFrame(record["threshold_candidates"]), hide_index=True)
                        st.json(record["paired_learned_minus_predefined"])
                        st.dataframe(pd.DataFrame(record["simulation_only"]["policy_values"]), hide_index=True)
                        st.caption("Regret compares expected profit under the same information and capacity. The simulation integrates out unobserved motivation.")
                except ValueError as exc:
                    st.error(str(exc))
    with tabs[3]:
        st.subheader("When randomization is unavailable")
        trend = st.slider("Violation of parallel trends", 0.0, 2.0, 0.0, 0.25)
        panel = simulate_panel(seed=seed, differential_trend=trend)
        did = difference_in_differences(panel)
        placebo = pretrend_placebo(panel)
        st.line_chart(panel.groupby(["time", "group"]).outcome.mean().unstack())
        st.write(f"ATT averaged over post periods {did.estimate:.2f} [{did.ci_low:.2f}, {did.ci_high:.2f}]. Simulated ATT 4.00. Last pre-period differential change {placebo.estimate:.2f} [{placebo.ci_low:.2f}, {placebo.ci_high:.2f}].")
        with st.expander("How much untreated drift would change the ATT?"):
            st.write("Assume a constant treated-minus-control untreated slope gap per period. Subtract the slope times the distance between the average post and pre dates. Intervals condition on that assumed slope.")
            st.dataframe(did_trend_sensitivity(panel, [-1, 0, 0.5, 1, 1.5]), hide_index=True)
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
