import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from charts import reliability, slope_and_heatmap
from model_view import model_tab
from scipy import stats
from signals import signals_tab
from theme import (BLUE, DARK_BLUE, DARK_TEXT, LIGHT_TEXT, PINK, TEAL, apply,
                   style)

HERE = Path(__file__).parent
NAMES = {'eegnet': 'EEGNet', 'deepconvnet': 'DeepConvNet',
         'conformer': 'Conformer', 'proposed': 'EEGNet-Attention-DANN',
         'eegnet_attention': 'EEGNet + Attention',
         'eegnet_dann': 'EEGNet + DANN', 'gru': 'GRU', 'lstm': 'LSTM',
         'vanilla_transformer': 'Vanilla Transformer', 'ccnn': 'CCNN'}
OURS = {'EEGNet-Attention-DANN', 'EEGNet + Attention', 'EEGNet + DANN'}
METRICS = {'Macro F1': 'macro_f1', 'Accuracy': 'accuracy',
           'ROC-AUC': 'roc_auc', 'Macro precision': 'macro_precision',
           'Macro recall': 'macro_recall'}
KEYS = ['model', 'subject', 'protocol', 'label', 'seed']


def read_results(files):
    frames = [pd.read_csv(f) for f in files]
    if not frames:
        return None
    data = pd.concat(frames, ignore_index=True)
    missing = set(KEYS + list(METRICS.values())) - set(data.columns)
    if missing:
        st.error(f'These CSVs lack: {", ".join(sorted(missing))}. '
                 'Re-run eval_loso.py and load the new output.')
        return None
    data['model'] = data['model'].map(NAMES).fillna(data['model'])
    if 'weight_domain' in data:
        data.loc[data['weight_domain'] == 0, 'model'] += ' (BN control)'
    unique = data.drop_duplicates(KEYS, keep='last')
    if len(unique) < len(data):
        st.warning(f'{len(data) - len(unique)} repeated rows found; '
                   'the last copy of each is used.')
    return unique


def palette_color(model, dark=True):
    ours = DARK_BLUE if dark else BLUE
    return ours if model.split(' (')[0] in OURS else TEAL


def strip_plot(wide, title, dark=True):
    order = wide.mean().sort_values().index
    fig = go.Figure()
    for model in order:
        values = wide[model].dropna()
        fig.add_box(x=values, name=model, boxpoints='all', pointpos=0,
                    jitter=0.5, fillcolor='rgba(0,0,0,0)',
                    line=dict(color='rgba(0,0,0,0)'),
                    marker=dict(color=palette_color(model, dark), size=6,
                                opacity=0.75),
                    text=values.index, hoveron='points')
        fig.add_scatter(x=[values.mean()], y=[model], mode='markers',
                        marker=dict(symbol='line-ns-open', size=22,
                                    color=PINK if dark else BLUE, line_width=3),
                        hovertemplate='Mean %{x:.3f}<extra></extra>')
    fig.update_xaxes(title=title)
    return style(fig, 90 + 46 * len(order), dark)


def summary(wide):
    rows = []
    for model in wide.mean().sort_values(ascending=False).index:
        v = wide[model].dropna()
        half = (stats.t.ppf(0.975, len(v) - 1) * v.sem()
                if len(v) > 1 else np.nan)
        rows.append({'Model': model, 'Subjects': len(v), 'Mean': v.mean(),
                     'SD': v.std(), '95% CI low': v.mean() - half,
                     '95% CI high': v.mean() + half})
    return pd.DataFrame(rows)


def comparisons(wide, ref):
    rows = []
    for model in wide.columns.drop(ref):
        pair = wide[[ref, model]].dropna()
        diff = pair[ref] - pair[model]
        if len(diff) < 2:
            continue
        p = stats.wilcoxon(diff).pvalue if diff.any() else 1.0
        rows.append({'Compared with': model, 'Pairs': len(diff),
                     'Mean difference': diff.mean(),
                     'Effect size (dz)': diff.mean() / diff.std()
                     if diff.std() else np.nan, 'p': p})
    out = pd.DataFrame(rows)
    if len(out):  # Holm step-down correction
        order = out['p'].sort_values().index
        scaled = out.loc[order, 'p'] * np.arange(len(out), 0, -1)
        out.loc[order, 'Holm-adjusted p'] = scaled.cummax().clip(upper=1)
    return out


def show(table):
    numbers = {c: st.column_config.NumberColumn(format='%.3f')
               for c in table.select_dtypes('float')}
    st.dataframe(table, hide_index=True, width='stretch',
                 column_config=numbers)


def results_tab(data, dark):
    if data is None:
        st.info('No results loaded. Run eval_loso.py, then add its CSV files '
                'in the sidebar. No placeholder scores are shown.')
        return None
    a, b, c = st.columns(3)
    protocol = a.selectbox('Protocol', sorted(data['protocol'].unique()))
    label = b.selectbox('Emotion label', sorted(data['label'].unique(),
                                                reverse=True))
    metric = c.selectbox('Metric', list(METRICS))
    view = data[(data['protocol'] == protocol) & (data['label'] == label)]
    if view.empty:
        st.info('No runs for this protocol and label. Load the matching CSV.')
        return None
    # Average seeds first, so each subject counts once.
    wide = view.pivot_table(index='subject', columns='model',
                            values=METRICS[metric])
    if wide.empty:
        st.info('This metric has no values in these runs.')
        return None
    seeds = view.groupby('model')['seed'].nunique()
    st.caption(f'{len(wide)} held-out subjects, {seeds.min()} to '
               f'{seeds.max()} seeds per model. Each dot is one subject; '
               'the bar is the mean.')
    st.plotly_chart(strip_plot(wide, metric, dark), width='stretch')
    table = summary(wide)
    show(table)
    st.download_button('Download summary CSV', table.to_csv(index=False),
                       f'{protocol}_{label}_{METRICS[metric]}.csv')
    if wide.shape[1] > 1:
        st.subheader('Paired comparisons')
        models = list(wide.columns)
        default = next((i for i, m in enumerate(models) if m in OURS), 0)
        ref = st.selectbox('Reference model', models, index=default)
        show(comparisons(wide, ref))
        st.caption('Wilcoxon signed-rank test on matched subjects, Holm '
                   'corrected within this view. A positive difference favours '
                   'the reference.')
    return wide


def efficiency_tab(wide, dark):
    payload = json.loads((HERE / 'benchmarks.json').read_text())
    bench = pd.DataFrame(payload['models'])
    x_name = st.radio('Cost measure', ['Latency (ms per batch)', 'Parameters',
                                       'GFLOPs'], horizontal=True)
    column = {'Latency (ms per batch)': 'ms_per_batch',
              'Parameters': 'params', 'GFLOPs': 'gflops'}[x_name]
    scored = wide is not None and bench['model'].isin(wide.columns).any()
    if scored:
        bench['score'] = bench['model'].map(wide.mean())
        plot = bench.dropna(subset=['score'])
        fig = go.Figure(go.Scatter(
            x=plot[column], y=plot['score'], text=plot['model'],
            mode='markers+text', textposition='top center',
            marker=dict(size=11, color=[palette_color(m, dark)
                                        for m in plot['model']])))
        fig.update_yaxes(title='Mean of selected metric')
        fig.update_xaxes(title=x_name, type='log')
        st.plotly_chart(style(fig, 420, dark), width='stretch')
    else:
        plot = bench.sort_values(column, ascending=False)
        fig = go.Figure(go.Bar(
            x=plot[column], y=plot['model'], orientation='h',
            marker_color=[palette_color(m, dark) for m in plot['model']]))
        fig.update_xaxes(title=f'{x_name}, log scale', type='log')
        st.plotly_chart(style(fig, 360, dark), width='stretch')
    show(bench[['model', 'params', 'gflops', 'ms_per_batch']].rename(
        columns={'model': 'Model', 'params': 'Parameters', 'gflops': 'GFLOPs',
                 'ms_per_batch': 'ms per batch'}))
    st.caption(f'Forward pass on random tensors, {payload["device"]}, batch '
               f'{payload["batch_size"]}. The proposed model\'s parameter '
               'count includes its domain head, unused at inference. CCNN '
               'cost excludes feature extraction.')


def method_tab(dark):
    bg = '#0D0A16' if dark else '#FFF9FF'
    node_fill = '#2A2140' if dark else '#FFFFFF'
    node_border = PINK if dark else BLUE
    font_color = '#FFFFFF' if dark else '#1A1426'
    edge_color = TEAL if dark else BLUE
    st.graphviz_chart(f'''digraph {{
        bgcolor="{bg}"; rankdir=LR; pad=0.2; nodesep=0.35; ranksep=0.6;
        node [shape=box, style=filled, fillcolor="{node_fill}",
        color="{node_border}", fontcolor="{font_color}",
        fontname="Didot", fontsize=13, penwidth=2, margin="0.18,0.12"];
        edge [color="{edge_color}", fontcolor="{font_color}",
        penwidth=2, arrowsize=0.9];
        "EEG window\\n32 x 128" -> "EEGNet\\n4 steps x 16"
        -> "Temporal\\nattention" -> "Emotion\\nclassifier";
        "Temporal\\nattention" -> "Domain classifier\\n(gradient reversal)"
        [style=dashed]; }}''')
    st.markdown('''
**Strict:** the held-out subject is never used in training. DANN models are
not run.

**Transductive:** DANN models also train on the held-out subject's unlabelled
EEG. Do not compare these scores with strict ones as like for like.

**Control:** `--weight-domain 0` keeps BatchNorm exposure to target data
without adversarial training.''')


def main():
    st.set_page_config(page_title='NeuroAffect', layout='wide')
    dark = st.sidebar.toggle('Dark mode', value=True, key='dark_mode')
    apply(dark)
    st.title('NeuroAffect')
    st.write('Cross-subject EEG emotion recognition on DEAP, evaluated one '
             'held-out subject at a time.')
    files = st.sidebar.file_uploader('Result CSV files', type='csv',
                                     accept_multiple_files=True)
    data = read_results(files)
    results, efficiency, signals, analysis, method = st.tabs(
        ['Results', 'Efficiency', 'Signals', 'Model analysis', 'Method'])
    with results:
        wide = results_tab(data, dark)
        if data is not None:
            slope_and_heatmap(data, dark)
        reliability(dark)
    with efficiency:
        efficiency_tab(wide, dark)
    with signals:
        signals_tab(dark)
    with analysis:
        model_tab(dark)
    with method:
        method_tab(dark)
    st.markdown(
        '<div class="na-footer">Built by '
        '<a href="https://github.com/anoushkapant" target="_blank">'
        'Anoushka Pant</a> &middot; '
        '<a href="https://github.com/anoushkapant/NeuroAffect-Dashboard" '
        'target="_blank">GitHub repository</a></div>',
        unsafe_allow_html=True)


main()
