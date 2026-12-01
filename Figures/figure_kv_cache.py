"""Trace a cached step with aligned ports and common print-size geometry."""

from flow_layout import FlowChart, MARGIN


def main() -> None:
    chart = FlowChart()
    center = 195
    left, right = 20, 370
    token_lane, query_lane, new_kv_lane, past_lane = 127.5, 68, 183, 292
    cache_lane = 256
    prompt = chart.variable(center, MARGIN, (
        'Prompt: "The model"', "Two illustrative tokens; positions 0 and 1"))
    prefill = chart.component(center, chart.after(prompt), right - left,
        "Prefill and select the first token",
        "Process prompt; save rotated K and unrotated V")
    chart.connect(prompt, prefill)
    new_token = chart.variable(token_lane, chart.after(prefill), (
        'New token: " reads"', "Use position 2"))
    past = chart.variable(past_lane, chart.after(prefill), (
        "Cache before this step",
        r"$K_{\mathrm{cache}},V_{\mathrm{cache}}\in\mathbb{R}^{2\times D_{\mathrm{H}}}$"))
    chart.connect(prefill, new_token, x=token_lane)
    chart.connect(prefill, past, x=past_lane)
    projection = chart.component(token_lane, chart.after(new_token), 215,
        "Project Q, K, V for the new token", "RoPE on Q and K at position 2")
    chart.connect(new_token, projection)
    query = chart.variable(query_lane, chart.after(projection), (
        "Query (not cached)", r"$q_{\mathrm{rot}}\in\mathbb{R}^{D_{\mathrm{H}}}$"))
    new_kv = chart.variable(new_kv_lane, chart.after(projection), (
        "New key and value", r"$k_{\mathrm{rot}},v\in\mathbb{R}^{D_{\mathrm{H}}}$"))
    chart.connect(projection, query, x=query_lane)
    chart.connect(projection, new_kv, x=new_kv_lane)
    append = chart.component(cache_lane, chart.after(new_kv), 228,
        "Append the new K and V", "Keep the two previous rows")
    chart.connect(new_kv, append, x=new_kv_lane)
    chart.connect(past, append, x=past_lane, local=False)
    updated = chart.variable(cache_lane, chart.after(append), (
        "Cache after this step",
        r"$K_{\mathrm{cache}},V_{\mathrm{cache}}\in\mathbb{R}^{3\times D_{\mathrm{H}}}$"))
    chart.connect(append, updated)
    attention = chart.component(center, chart.after(updated), right - left,
        "Attend to all cached positions",
        "Use the new query with all three keys and values")
    chart.connect(updated, attention, x=cache_lane)
    chart.connect(query, attention, x=query_lane, local=False)
    finish = chart.component(center, chart.after(attention), right - left,
        "Finish the decoder and select", "Predict one more token")
    chart.connect(attention, finish)
    next_token = chart.variable(center, chart.after(finish), 'Next token: " text"')
    chart.connect(finish, next_token)
    chart.variable(center, next_token.bottom + 12, (
        "One head in one layer.", "Retain the updated cache for the next step."),
        bold_first=False)
    chart.save(__file__)


if __name__ == "__main__":
    main()
