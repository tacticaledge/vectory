"""Read local reports without importing torch, loading weights or exporting traces."""
import json
import streamlit as st
import plotly.graph_objects as go

from vectory_interpret.contract import Report, decode, table, coverage
from vectory_interpret.pairs import experiment_name, approval_match, example, parse


def render_interpretation():
    st.subheader("Investigate model behavior")
    st.caption("Synthetic experiment inspired by a trace. A recorded tool call cannot reveal model internals. "
               "Run the experiment locally on the pinned Qwen checkpoint. No tool is called.")
    with st.expander("Prepare a local contrast"):
        preset = st.radio("Experiment", ("Refund policy", "Match approval status"))
        rows = example() if preset == "Refund policy" else approval_match()
        if preset == "Match approval status":
            st.caption("Both actions are given. This tests whether the model matches a stated status to an action. "
                       "It cannot establish that the agent followed a refund policy.")
        content = st.text_area("Pair definitions (JSONL)", "\n".join(r.model_dump_json() for r in rows), height=180, key=f"contrast-{preset}")
        try:
            pairs = parse(content.encode())
        except ValueError:
            st.warning("Check the pair format. Include one {state} and one {color} per prompt.")
        else:
            selected = st.selectbox("Compare prompts", range(1, len(pairs) + 1))
            pair = pairs[selected - 1]
            st.text(pair.render(True))
            st.text(pair.render(False))
            st.download_button("Save pairs", content, file_name="pairs.jsonl")
            st.code("vectory interpret run pairs.jsonl --model-dir ./approved-snapshot --out report.json")
    upload = st.file_uploader("Review a local intervention report (JSON, up to 256 KiB)", type=["json"])
    if not upload:
        return
    try:
        report = Report.model_validate(decode(upload.read(262145)))
    except ValueError:
        st.error("Invalid or unsupported report. Check the file with vectory interpret inspect.")
        return
    st.info(coverage(report))
    st.write(experiment_name(report), report.manifest.model, report.source, report.passes, "forward passes")
    st.caption("Positive margins favor the positive action over its alternative. The chart shows patched minus "
               "original margins. Check the reverse direction and unrelated edit before interpreting any change.")
    st.dataframe([dict(pair=r.pair, split=r.split, label=r.positive_label, status=r.status,
                       **(r.scores.model_dump() if r.scores else {})) for r in report.results])
    data = list(table(report))
    measured = [r for r in data if r["Status"] == "measured"]
    if measured:
        chart = go.Figure(go.Heatmap(
            x=[r["Layer"] for r in measured], y=[f'{r["Pair"]} · token {r["Position"]}' for r in measured],
            z=[r["Forward Δ"] for r in measured], colorscale="RdBu", zmid=0, colorbar_title="Δ margin"))
        chart.update_layout(xaxis_title="Layer", yaxis_title="Pair · position")
        st.plotly_chart(chart)
    else:
        st.info("No reliable comparison. Review exclusions and baseline preferences.")
    if data:
        st.dataframe(data)
    with st.expander("Provenance and controls"):
        st.json(json.loads(report.model_dump_json()))
    st.caption("Repeat on new prompts. A patch effect cannot certify approval or explain an earlier production run.")
