"""LLM-as-Judge Evaluation Page - With Animations"""

import json
import hashlib
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


from components.branding import brand_icon
from components.models import init_session_state, ColumnMapping, DataSourceType
from components.model_catalog import DEFAULT_MODEL_BY_PROVIDER, get_model_ids, get_model_label
from components.evaluators.llm_judge import (
    CRITERIA_TEMPLATES,
    LLMJudgeEvaluator,
    estimate_cost,
    get_result_column,
    summarize_usage,
)
from components.eval_workflow import validate_evaluator_definition
from components.eval_workflow.promotion import approved_batch, evaluator_binding, project_batch, promoted_consent_key, result_evidence
from components.provider_ui import PROVIDERS, provider_credentials, provider_label
from components.ui import (
    inject_custom_css,
    animated_metric,
    feature_card,
    display_lottie,
    score_bar,
    section_header,
    get_current_theme,
    sidebar_logo,
)

st.set_page_config(page_title="LLM Judge | Vectory", page_icon=brand_icon(), layout="wide", initial_sidebar_state="expanded")
init_session_state(st)
inject_custom_css()

# Animated header with developer colors
theme = get_current_theme()
st.markdown(f"""
<h1 style="font-family: 'DM Sans', sans-serif; background: linear-gradient(135deg, {theme.gradient_start}, {theme.gradient_mid}, {theme.gradient_end}); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.5rem;">
    🤖 LLM-as-Judge Evaluation
</h1>
<p style="font-family: 'DM Sans', sans-serif; color: {theme.text_muted}; font-size: 1rem; margin-top: -10px;">
    <span style="color: {theme.terminal};">$</span> use current OpenAI, Anthropic, or Amazon Bedrock models to evaluate your outputs
</p>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Check prerequisites
if st.session_state.dataset is None:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if not display_lottie("robot", height=180):
            st.markdown("""
            <div style="text-align: center; padding: 40px;">
                <span style="font-size: 5rem; opacity: 0.5;">🤖</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background: linear-gradient(-45deg, #6366f1, #8b5cf6, #a855f7, #4f46e5); background-size: 400% 400%; border-radius: 12px; padding: 30px; color: white; text-align: center;">
            <h3 style="margin: 0; color: white; font-family: 'DM Sans', sans-serif;">📁 No Dataset Loaded</h3>
            <p style="margin: 10px 0 0 0; opacity: 0.9; color: white; font-family: 'DM Sans', sans-serif;">
                Please upload a dataset on the <strong>Dataset</strong> page first
            </p>
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# Get data source type
data_source_type = st.session_state.get("data_source_type", DataSourceType.TABULAR)
df = st.session_state.dataset

# For tabular data, check column mapping
mapping = st.session_state.get("column_mapping") or ColumnMapping()
if isinstance(mapping, dict):
    aliases = {"input": "input_col", "output": "output_col", "expected": "expected_col"}
    mapping = ColumnMapping(**{aliases.get(key, key): value for key, value in mapping.items() if value})

# Different handling based on data source type
if data_source_type == DataSourceType.TABULAR:
    mapping_dict = {
        "input": mapping.input_col,
        "output": mapping.output_col,
        "expected": mapping.expected_col,
    }
else:
    # For DOCUMENT and IMAGE types, we'll use the 'text' column or content directly
    mapping_dict = {
        "input": None,
        "output": "text" if "text" in df.columns else df.columns[0],
        "expected": None,
    }

# Show data source type indicator
source_type_labels = {
    DataSourceType.TABULAR: ("📊", "Tabular Data", "CSV/JSON with columns"),
    DataSourceType.DOCUMENT: ("📄", "Document", "PDF/Text content"),
    DataSourceType.IMAGE: ("🖼️", "Image", "Visual content"),
}
icon, label, desc = source_type_labels.get(data_source_type, ("📊", "Data", ""))
st.info(f"{icon} **{label}** - {desc}")

# Optional promoted evaluator from Error Analysis or a portable JSON artifact.
promoted_evaluator_options = {}
if data_source_type == DataSourceType.TABULAR:
    for stored_id, stored_definition in st.session_state.get("promoted_evaluators", {}).items():
        try:
            promoted_evaluator_options[stored_id] = validate_evaluator_definition(
                stored_definition, required_kind="llm_judge"
            )
        except (TypeError, ValueError) as error:
            st.warning(f"Ignoring incompatible promoted evaluator {stored_id!r}: {error}")
    uploaded_evaluator = st.file_uploader(
        "Optional promoted evaluator definition",
        type=["json"],
        help="Load a binary evaluator exported from the Error Analysis taxonomy dashboard.",
    )
    uploaded_evaluator_id = None
    if uploaded_evaluator is not None:
        try:
            uploaded_bytes = uploaded_evaluator.getvalue()
            uploaded_definition = validate_evaluator_definition(
                json.loads(uploaded_bytes), required_kind="llm_judge"
            )
            uploaded_evaluator_id = uploaded_definition["evaluator_id"]
            upload_digest = hashlib.sha256(uploaded_bytes).hexdigest()
            st.caption(f"Imported evaluator SHA-256: {upload_digest}")
            with st.expander("Imported prompt and examples"):
                st.code(uploaded_definition["prompt"], language=None)
                st.json(uploaded_definition.get("expert_examples", []))
            import_approved = st.checkbox(
                "I reviewed the imported evaluator and want it available for selection.",
                key=f"approve-imported-evaluator-{upload_digest}",
            )
            if import_approved:
                uploaded_definition["_imported_untrusted"] = True
                promoted_evaluator_options[uploaded_evaluator_id] = uploaded_definition
            else:
                st.info("The imported evaluator remains disabled until you explicitly approve its prompt.")
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            st.error(f"Could not load evaluator definition: {error}")

# Configuration section
section_header("⚙️ Configuration", style="primary")

col1, col2 = st.columns(2)

with col1:
    st.markdown(f"""
    <div class="feature-card" style="margin-bottom: 16px;">
        <h4 style="margin: 0 0 12px 0; color: {theme.text_primary};">🔑 API Settings</h4>
    </div>
    """, unsafe_allow_html=True)

    provider = st.selectbox(
        "Provider",
        PROVIDERS,
        format_func=provider_label,
        help="Select the LLM provider"
    )

    credentials = provider_credentials(st, provider, key_prefix="llm_judge")
    api_key = credentials.api_key

    model_options = get_model_ids(provider)
    if not model_options:
        st.warning(f"No public model catalog entries are configured for {provider_label(provider)}.")
        st.stop()

    default_model = DEFAULT_MODEL_BY_PROVIDER.get(provider, model_options[0])

    model = st.selectbox(
        "Model",
        model_options,
        index=model_options.index(default_model) if default_model in model_options else 0,
        format_func=lambda model_id: get_model_label(provider, model_id),
        help="Select the model for evaluation"
    )

with col2:
    st.markdown(f"""
    <div class="feature-card" style="margin-bottom: 16px;">
        <h4 style="margin: 0 0 12px 0; color: {theme.text_primary};">🎯 Evaluation Settings</h4>
    </div>
    """, unsafe_allow_html=True)

    selected_promoted_evaluator = None
    if promoted_evaluator_options:
        promoted_choice = st.selectbox(
            "Promoted evaluator",
            ["None", *promoted_evaluator_options],
            format_func=lambda value: (
                "None — configure an exploratory judge"
                if value == "None"
                else promoted_evaluator_options[value].get("name", value)
            ),
        )
        if promoted_choice != "None":
            selected_promoted_evaluator = promoted_evaluator_options[promoted_choice]

    if data_source_type == DataSourceType.TABULAR and not selected_promoted_evaluator and not mapping.output_col:
        st.warning("Select a promoted evaluator or configure an output column on the Dataset page.")
        st.stop()

    if selected_promoted_evaluator:
        decision_mode = "binary"
        criteria_type = "custom"
        custom_criteria = selected_promoted_evaluator["decision"]["pass_definition"]
        st.success(f"Using focused binary evaluator: {selected_promoted_evaluator['name']}")
        st.caption(
            "Running this judge sends the selected records and embedded expert examples to the chosen provider."
        )
        if selected_promoted_evaluator.get("_imported_untrusted"):
            st.warning(
                "This evaluator came from an uploaded file. Its claimed validation status is informational; "
                "verify it against your own held-out split before using its predictions for decisions."
            )
        if selected_promoted_evaluator.get("status") != "validated":
            st.warning("This evaluator is not validated. Its predictions must not be treated as ground truth.")
    else:
        decision_label = st.selectbox(
            "Decision format",
            ["Binary Pass/Fail (recommended)", "1–5 scale (exploratory only)"],
            help="Binary verdicts have clearer decision boundaries and can be validated as classifiers.",
        )
        decision_mode = "binary" if decision_label.startswith("Binary") else "scale_1_5"
        if decision_mode == "scale_1_5":
            st.warning("Numeric ratings are not suitable for release gating unless their boundaries are independently calibrated.")

        criteria_type = st.selectbox(
            "Evaluation Criteria",
            list(CRITERIA_TEMPLATES.keys()),
            help="What aspect to evaluate"
        )

        custom_criteria = None
        if criteria_type == "custom":
            custom_criteria = st.text_area(
                "Custom Criteria",
                placeholder="Describe what the LLM should evaluate...",
                help="Enter your custom evaluation criteria"
            )

    include_reference = st.checkbox(
        "Include the mapped reference from current rows" if selected_promoted_evaluator else "Include reference in prompt",
        value=True,
        help=("The stored prompt and expert examples remain intact." if selected_promoted_evaluator
              else "Whether to show the reference/expected output to the judge")
    )

    rate_limit = st.slider(
        "Rate limit (seconds between calls)",
        min_value=0.0,
        max_value=5.0,
        value=0.5,
        step=0.1,
        help="Delay between API calls to avoid rate limits"
    )

# Document/Image specific settings
if data_source_type in [DataSourceType.DOCUMENT, DataSourceType.IMAGE]:
    st.markdown("<br>", unsafe_allow_html=True)
    section_header("📝 Evaluation Prompt", style="accent", subtitle="Define what the LLM should evaluate about your content")

    if data_source_type == DataSourceType.DOCUMENT:
        eval_prompt = st.text_area(
            "Evaluation Prompt",
            value=(
                "Pass only when this document is clear, well organized, complete for its intended purpose, "
                "and written to a professional standard. Explain any material deficiency."
            ),
            height=150,
            help="Describe what the LLM should evaluate about the document"
        )
    else:  # IMAGE
        eval_prompt = st.text_area(
            "Evaluation Prompt",
            value=(
                "Pass only when the available image information is relevant, legible, and sufficient for "
                "the intended purpose. Explain any material deficiency."
            ),
            height=150,
            help="Describe what the LLM should evaluate about the image"
        )
else:
    eval_prompt = None

# Advanced settings
with st.expander("🔧 Advanced Settings"):
    if selected_promoted_evaluator:
        use_custom_prompt = True
        custom_prompt = selected_promoted_evaluator["prompt"]
        st.text("Evaluator fields: " + ", ".join(selected_promoted_evaluator["input_fields"]))
        if evaluator_binding(selected_promoted_evaluator) == "roles":
            st.caption("Input, output and reference use the Dataset page column mapping.")
        else:
            st.caption("Fields use exact column names from the evaluator.")
        st.caption("Prompt supplied by the promoted evaluator definition")
        st.code(custom_prompt, language=None)
    else:
        use_custom_prompt = st.checkbox("Use custom prompt template")
        custom_prompt = None

    if use_custom_prompt and not selected_promoted_evaluator:
        default_custom_prompt = (
            """Evaluate the following response:

Input: {input}
Response: {output}
Reference: {reference}

Return JSON only with exactly these fields:
{{"critique": "specific explanation", "result": "Pass" or "Fail"}}"""
            if decision_mode == "binary"
            else """Evaluate the following response:

Input: {input}
Response: {output}
Reference: {reference}

Rate the response on a scale of 1-5 and provide reasoning.

Format:
Score: [1-5]
Reasoning: [Your explanation]"""
        )
        custom_prompt = st.text_area(
            "Custom Prompt Template",
            value=default_custom_prompt,
            height=200,
            help="Use {input}, {output}, and {reference} as placeholders"
        )

    probability_weighted_scores = st.checkbox(
        "Probability-weighted scores (OpenAI only)",
        value=False,
        help=(
            "Records a continuous score beside each verdict: the expectation over the rubric "
            "labels, weighted by the candidate probabilities the model had at the verdict "
            "token. It separates items that share one discrete verdict and leaves the verdict "
            "and the pass rate unchanged. These are the model's own token probabilities, not "
            "probabilities calibrated against human labels. Only OpenAI returns logprobs."
        ),
    )
    if probability_weighted_scores and provider != "openai":
        st.caption(
            f"{provider_label(provider)} does not return logprobs, so rows will be flagged "
            "`logprobs_unavailable` and keep only their discrete verdict."
        )

    reuse_results = st.checkbox(
        "Reuse earlier verdicts for identical prompts",
        value=True,
        help=(
            "Rows whose prompt, model, and decision format exactly match an earlier successful judgment "
            "in this session are not sent to the provider again. Turn off to re-sample the judge."
        ),
    )

    sample_subset = st.checkbox("Evaluate a subset of samples")
    if sample_subset:
        max_samples = st.number_input(
            "Maximum samples to evaluate",
            min_value=1,
            max_value=len(df),
            value=min(10, len(df))
        )
    else:
        max_samples = len(df)

eval_df = approved_batch(df, max_samples)

if selected_promoted_evaluator:
    if not include_reference:
        st.info("The reference setting only filters current rows. The stored prompt and expert examples "
                "may still include references. Review them in Advanced Settings before sharing.")
    st.warning(f"Review the prompt in Advanced Settings. Selected fields and expert examples can include "
               f"private messages and tool arguments. Confirm you can share them with {provider} ({model}).")
    try:
        projected_inputs = project_batch(eval_df, selected_promoted_evaluator, mapping_dict, include_reference)
    except (ValueError, TypeError) as error:
        st.error(f"Cannot prepare judge evidence. {error}")
        st.stop()
    with st.expander("Preview selected evidence before sending"):
        st.code(selected_promoted_evaluator["prompt"], language=None)
        st.download_button("Inspect all selected rows locally", "\n".join(projected_inputs),
                           file_name="judge-evidence.jsonl", mime="application/x-ndjson")
        preview_index = st.number_input("Preview row", min_value=1, max_value=len(projected_inputs), value=1)
        st.code(projected_inputs[preview_index - 1], language="json")
    consent_key = promoted_consent_key(provider, model, selected_promoted_evaluator, mapping_dict,
                                       include_reference, projected_inputs)
    if not st.checkbox(f"Send selected fields from {len(eval_df)} rows and expert examples to this provider", key=consent_key):
        st.stop()


def judge_batch(frame):
    if selected_promoted_evaluator:
        return [""] * len(projected_inputs), None, projected_inputs
    return (
        frame[mapping_dict["output"]].astype(str).tolist(),
        frame[mapping_dict["expected"]].astype(str).tolist() if mapping_dict.get("expected") else None,
        frame[mapping_dict["input"]].astype(str).tolist() if mapping_dict.get("input") else None,
    )


# Cost estimation
st.markdown("<br>", unsafe_allow_html=True)
section_header("💰 Cost Estimate", style="warning")

num_samples = int(max_samples)
measure_key = (
    provider, model, decision_mode, criteria_type, custom_criteria, include_reference, custom_prompt,
    num_samples, tuple(mapping_dict.items()),
    hashlib.sha256(df.head(num_samples).to_json().encode()).hexdigest(),
    consent_key if selected_promoted_evaluator else None,
)
measured = st.session_state.get("llm_judge_measured_tokens")
measured_input = measured["input_tokens_per_sample"] if measured and measured["key"] == measure_key else None
cost_info = estimate_cost(num_samples, provider, model, input_tokens_per_sample=measured_input)

col1, col2, col3 = st.columns(3)
with col1:
    animated_metric("Samples", str(num_samples), "📊", delay=1)
with col2:
    animated_metric("Est. Tokens", f"{cost_info.get('total_tokens', 'N/A'):,}", "📝", delay=2)
with col3:
    animated_metric("Est. Cost", cost_info.get("estimated_cost", "Unknown"), "💵", delay=3)

if "warning" in cost_info:
    st.caption(cost_info["warning"])
elif measured_input is not None:
    st.caption(
        f"Input tokens measured with the Anthropic token counter: {measured_input:,.0f} per sample. "
        "Output assumes 300 tokens per sample; thinking can add more."
    )
else:
    st.caption("Rough estimate: 500 tokens per sample, split 70% input and 30% output.")

if (
    provider == "anthropic"
    and api_key
    and data_source_type == DataSourceType.TABULAR
    and measured_input is None
    and st.button("📏 Measure exact input tokens", help="Counts tokens for up to 20 sampled prompts. Token counting is free.")
):
    try:
        measuring_evaluator = LLMJudgeEvaluator(
            provider=provider,
            api_key=api_key,
            model=model,
            criteria=criteria_type,
            custom_criteria=custom_criteria,
            custom_prompt=custom_prompt if use_custom_prompt else None,
            include_reference=include_reference,
            decision_mode=decision_mode,
        )
        tokens_per_sample = measuring_evaluator.measure_input_tokens(*judge_batch(eval_df))
    except Exception as e:
        st.error(f"Token counting failed: {e}")
    else:
        st.session_state["llm_judge_measured_tokens"] = {
            "key": measure_key,
            "input_tokens_per_sample": tokens_per_sample,
        }
        st.rerun()

# Run evaluation
st.markdown("<br>", unsafe_allow_html=True)
section_header("⚡ Run Evaluation", style="info")

if not credentials.ready:
    st.markdown(f"""
    <div style="padding: 16px; background: {theme.bg_card}; border-radius: 12px; border-left: 4px solid {theme.error};">
        <p style="margin: 0; color: {theme.error};">
            <strong>🔑 API Key Required</strong><br>
            <span style="color: {theme.text_secondary};">Please enter your API key above to run evaluation.</span>
        </p>
    </div>
    """, unsafe_allow_html=True)
else:
    if st.button("🚀 Run LLM Evaluation", type="primary", width="stretch"):
        # Prepare data based on data source type

        if data_source_type == DataSourceType.TABULAR:
            # Standard tabular evaluation with column mapping
            try:
                outputs, references, inputs = judge_batch(eval_df)
            except ValueError as error:
                st.error(str(error))
                st.stop()
            effective_prompt = custom_prompt if use_custom_prompt else None

        elif data_source_type == DataSourceType.DOCUMENT:
            # Document evaluation - use text column with custom eval prompt
            text_col = "text" if "text" in eval_df.columns else eval_df.columns[0]
            outputs = eval_df[text_col].astype(str).tolist()
            references = None
            inputs = [eval_prompt] * len(outputs)  # Use eval_prompt as the instruction
            response_instruction = (
                'Return JSON only: {"critique": "detailed explanation", "result": "Pass" or "Fail"}.'
                if decision_mode == "binary"
                else "Provide your evaluation as Score: [1-5] and Reasoning: [detailed explanation]."
            )
            effective_prompt = f"""You are evaluating a document based on the following criteria:

{eval_prompt}

Document Content:
{{output}}

{response_instruction}"""

        elif data_source_type == DataSourceType.IMAGE:
            # Image evaluation - currently limited to metadata
            # Full image evaluation would require vision API
            text_col = "text" if "text" in eval_df.columns else eval_df.columns[0]
            outputs = eval_df[text_col].astype(str).tolist()
            references = None
            inputs = [eval_prompt] * len(outputs)
            response_instruction = (
                'Return JSON only: {"critique": "detailed explanation", "result": "Pass" or "Fail"}.'
                if decision_mode == "binary"
                else "Provide your evaluation as Score: [1-5] and Reasoning: [detailed explanation]."
            )
            effective_prompt = f"""You are evaluating image metadata based on the following criteria:

{eval_prompt}

Image Information:
{{output}}

Note: This evaluation is based on image metadata. For full visual analysis, vision-capable models are required.

{response_instruction}"""
            st.info("📝 Note: Image evaluation is currently based on metadata. Full visual analysis requires vision API integration.")

        # Initialize evaluator
        try:
            evaluator = LLMJudgeEvaluator(
                provider=provider,
                api_key=api_key,
                model=model,
                criteria=criteria_type if data_source_type == DataSourceType.TABULAR else "custom",
                custom_criteria=custom_criteria if data_source_type == DataSourceType.TABULAR else eval_prompt,
                custom_prompt=effective_prompt,
                include_reference=include_reference if data_source_type == DataSourceType.TABULAR else False,
                rate_limit_delay=rate_limit,
                decision_mode=decision_mode,
                aws_region=credentials.aws_region,
                result_cache=(
                    st.session_state.setdefault("llm_judge_result_cache", {}) if reuse_results else None
                ),
                probability_weighted_scores=probability_weighted_scores,
            )
        except Exception as e:
            st.error(f"Error initializing evaluator: {e}")
            st.stop()

        # Run evaluation with progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        status_text.markdown("**Starting evaluation...**")

        def update_progress(progress):
            progress_bar.progress(progress)
            status_text.markdown(f"**Evaluating... {int(progress * 100)}% complete**")

        try:
            results = evaluator.evaluate_batch(outputs, references, inputs, progress_callback=update_progress)

            status_text.empty()
            progress_bar.progress(1.0)

            if selected_promoted_evaluator:
                results["judge_evidence"] = inputs
            # Store results
            st.session_state.evaluation_results["llm_judge"] = results

            # Success banner
            st.markdown("""
            <div style="background: linear-gradient(-45deg, #6366f1, #8b5cf6, #a855f7, #4f46e5); background-size: 400% 400%; border-radius: 12px; padding: 30px; color: white; text-align: center;">
                <span style="font-size: 2rem;">✨</span>
                <h3 style="margin: 10px 0 5px 0; color: white;">Evaluation Complete!</h3>
                <p style="margin: 0; opacity: 0.9; color: white;">All samples have been evaluated by the LLM</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Summary metrics
            section_header(
                "📊 Verdict Summary" if decision_mode == "binary" else "📊 Score Summary",
                style="success",
            )

            valid_scores = results["score"].dropna()

            if len(valid_scores) > 0:
                if decision_mode == "binary":
                    verdicts = results["verdict"].dropna()
                    pass_count = int((verdicts == "Pass").sum())
                    fail_count = int((verdicts == "Fail").sum())
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    with metric_col1:
                        animated_metric("Pass", str(pass_count), "✅", delay=1)
                    with metric_col2:
                        animated_metric("Fail", str(fail_count), "❌", delay=2)
                    with metric_col3:
                        animated_metric("Pass Rate", f"{pass_count / len(verdicts) * 100:.1f}%", "📊", delay=3)
                    st.warning(
                        "These are unvalidated judge predictions, not ground truth. Compare them with held-out "
                        "domain-expert labels before making release decisions."
                    )
                else:
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        animated_metric("Average", f"{valid_scores.mean():.2f}", "📈", delay=1)
                    with col2:
                        animated_metric("Median", f"{valid_scores.median():.1f}", "📊", delay=2)
                    with col3:
                        animated_metric("Min", f"{valid_scores.min():.0f}", "📉", delay=3)
                    with col4:
                        animated_metric("Max", f"{valid_scores.max():.0f}", "📈", delay=4)

                    st.markdown("<br>", unsafe_allow_html=True)
                    section_header("📈 Score Distribution", style="warning")
                    fig = px.histogram(
                        results,
                        x="score",
                        nbins=5,
                        color_discrete_sequence=["#667eea"],
                        labels={"score": "Score (1-5)", "count": "Count"}
                    )
                    fig.update_xaxes(dtick=1)
                    fig.update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig, width="stretch")

            if probability_weighted_scores:
                section_header("🎯 Probability-Weighted Scores", style="info")
                continuous = get_result_column(results, "continuous_score").dropna()
                # Counted from the rows that carry a score, so rows that failed before the
                # weighting ran are reported as unweighted rather than dropped.
                unweighted = len(results) - len(continuous)
                if len(continuous) > 0:
                    animated_metric("Mean Expected Score", f"{continuous.mean():.3f}", "🎯", delay=1)
                st.caption(
                    f"Expectation over the rubric labels at the verdict token, for {len(continuous)} rows. "
                    f"{unweighted} rows carry no probability-weighted score and keep only the "
                    "discrete verdict they were able to produce. "
                    "The verdicts and the pass rate above are unchanged by this mode."
                )

            usage_summary = summarize_usage(results)
            if usage_summary:
                section_header("💵 Actual Usage", style="warning")
                usage_col1, usage_col2, usage_col3, usage_col4 = st.columns(4)
                with usage_col1:
                    actual_cost = usage_summary["cost_usd"]
                    animated_metric(
                        "Actual Cost",
                        f"${actual_cost:.4f}" if actual_cost is not None else "Unknown",
                        "💵",
                        delay=1,
                    )
                with usage_col2:
                    animated_metric(
                        "Input Tokens",
                        f"{usage_summary['input_tokens'] + usage_summary['cached_input_tokens'] + usage_summary['cache_write_tokens']:,}",
                        "📥",
                        delay=2,
                    )
                with usage_col3:
                    animated_metric("Output Tokens", f"{usage_summary['output_tokens']:,}", "📤", delay=3)
                with usage_col4:
                    animated_metric("Cache Hit Rate", f"{usage_summary['cache_hit_rate'] * 100:.0f}%", "♻️", delay=4)
                reused_note = (
                    f"{usage_summary['reused_results']} rows reused earlier verdicts at no cost. "
                    if usage_summary["reused_results"]
                    else ""
                )
                st.caption(
                    f"List-price cost for {usage_summary['billed_calls']} billed calls. "
                    f"Output includes {usage_summary['reasoning_tokens']:,} reasoning tokens. "
                    f"{reused_note}"
                    f"Estimate before the run was {cost_info.get('estimated_cost', 'Unknown')}."
                )

            # Detailed results
            section_header("📋 Detailed Results", style="primary")

            display_df = result_evidence(eval_df, mapping_dict, inputs if selected_promoted_evaluator else None)
            if decision_mode == "binary":
                display_df["Verdict"] = get_result_column(results, "verdict").values
                display_df["Critique"] = get_result_column(results, "reasoning").values
            else:
                display_df["Score"] = results["score"].values
                display_df["Reasoning"] = results["reasoning"].values
            if "continuous_score" in results.columns:
                display_df["Expected Score"] = results["continuous_score"].values
            if "cost_usd" in results.columns:
                display_df["Tokens In"] = (
                    results["input_tokens"] + results["cached_input_tokens"] + results["cache_write_tokens"]
                ).values
                display_df["Tokens Out"] = results["output_tokens"].values
                display_df["Cost (USD)"] = results["cost_usd"].values
            if "reused" in results.columns:
                display_df["Reused"] = results["reused"].fillna(False).astype(bool).values

            if "error" in results.columns:
                errors = results["error"].dropna()
                if len(errors) > 0:
                    st.warning(f"⚠️ {len(errors)} samples had errors during evaluation")
                    display_df["Error"] = results["error"].values

            st.dataframe(display_df, width="stretch")

            # Export
            section_header("💾 Export Results", style="info")

            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    "📄 Download CSV",
                    display_df.to_csv(index=False),
                    "llm_judge_results.csv",
                    "text/csv",
                    width="stretch",
                )
            with col2:
                st.download_button(
                    "📋 Download JSON",
                    display_df.to_json(orient="records", indent=2),
                    "llm_judge_results.json",
                    "application/json",
                    width="stretch",
                )

        except Exception as e:
            st.error(f"❌ Error during evaluation: {e}")

# Show previous results if available
if "llm_judge" in st.session_state.get("evaluation_results", {}):
    st.markdown(f"""
    <div style="padding: 16px; background: {theme.bg_card}; border-radius: 12px; margin-bottom: 20px; border-left: 4px solid {theme.info};">
        <p style="margin: 0; color: {theme.info};">
            📊 Previous LLM Judge results available. Configure settings and run to update.
        </p>
    </div>
    """, unsafe_allow_html=True)

    results = st.session_state.evaluation_results["llm_judge"]
    valid_scores = results["score"].dropna()

    if len(valid_scores) > 0:
        st.markdown("""
        <div class="feature-card">
            <h4 style="margin: 0 0 16px 0;">📊 Previous Results Summary</h4>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            if "verdict" in results.columns:
                score_bar(valid_scores.mean(), label="Predicted Pass Rate")
            else:
                score_bar(valid_scores.mean() / 5, label="Average Score")
        with col2:
            st.markdown(f"**Samples Evaluated:** {len(results)}")
