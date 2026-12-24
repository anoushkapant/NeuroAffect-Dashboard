"""Subject-level comparison charts and confidence reliability."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from theme import (BLUE, DARK_BLUE, DARK_GRID, DARK_TEXT, FONT, LIGHT_GRID,
                   LIGHT_TEXT, PINK, TEAL, style)


def slope_and_heatmap(data, dark=True):
    st.subheader('Who gains and who loses')
    a, b = st.columns(2)
    label = a.selectbox('Label', sorted(data['label'].unique()), key='s_label')
    metric = b.selectbox('Score', ['macro_f1', 'accuracy', 'roc_auc'],
                         key='s_metric')
    view = data[data['label'] == label]
    view = view.assign(run=view['model'] + ', ' + view['protocol'])
    wide = view.pivot_table(index='subject', columns='run', values=metric)
    if wide.shape[1] < 2:
        st.info('Load at least two models or protocols to compare.')
        return
    runs = list(wide.columns)
    before = a.selectbox('Before', runs)
    after = b.selectbox('After', runs, index=1)
    pair = wide[list(dict.fromkeys([before, after]))].dropna()
    up = DARK_BLUE if dark else BLUE
    down = '#F4A261'
    if before != after and len(pair):
        change = pair[after] - pair[before]
        st.write(f'{(change > 0).sum()} of {len(pair)} subjects improve, '
                 f'{(change < 0).sum()} get worse. Median change '
                 f'{change.median():+.3f}.')
        fig = go.Figure([go.Scatter(
            x=['Before', 'After'], y=[row[before], row[after]],
            name=str(subject), mode='lines+markers',
            line=dict(color=up if row[after] >= row[before] else down,
                      width=1.5))
            for subject, row in pair.iterrows()])
        style(fig, 420, dark)
        fig.update_layout(margin=dict(t=10), yaxis_title=metric)
        st.plotly_chart(fig, width='stretch')
        st.caption('Blue: same or better. Orange: worse. If the protocols '
                   'differ, the two runs had different access to the subject.')
    st.subheader('Difficulty by subject')
    ordered = wide.loc[wide.mean(axis=1).sort_values().index,
                       wide.mean().sort_values(ascending=False).index]
    text = DARK_TEXT if dark else LIGHT_TEXT
    grid = DARK_GRID if dark else LIGHT_GRID
    heat = go.Figure(go.Heatmap(
        z=ordered.values, x=ordered.columns,
        y=[str(s) for s in ordered.index], colorscale='Viridis',
        colorbar=dict(title=dict(text=metric, font=dict(family=FONT,
                                                        color=text)))))
    style(heat, max(360, 18 * len(ordered)), dark)
    heat.update_layout(margin=dict(t=10),
                       xaxis=dict(gridcolor=grid, tickfont=dict(color=text)),
                       yaxis=dict(gridcolor=grid, tickfont=dict(color=text)))
    st.plotly_chart(heat, width='stretch')
    st.caption('Hardest subjects are at the bottom. Seeds are averaged.')


def reliability_table(prob, target):
    confidence = np.maximum(prob, 1 - prob)
    correct = (prob > 0.5) == target
    bins = np.minimum(((confidence - 0.5) * 20).astype(int), 9)
    return pd.DataFrame({'bin': bins, 'confidence': confidence,
                         'accuracy': correct}).groupby('bin').agg(
        confidence=('confidence', 'mean'), accuracy=('accuracy', 'mean'),
        windows=('accuracy', 'size'))


def reliability(dark=True):
    st.subheader('Can the confidence be trusted?')
    files = st.file_uploader('Prediction CSVs (*_predictions.csv)',
                             type='csv', accept_multiple_files=True)
    if not files:
        st.info('Load the prediction files written by eval_loso.py.')
        return
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    data = data.dropna(subset=['prob', 'target'])
    if data.empty:
        st.info('Load the prediction files written by eval_loso.py.')
        return
    data['run'] = (data['model'] + ', ' + data['protocol'] + ', '
                   + data['label'] + ', domain weight '
                   + data['weight_domain'].fillna('none').astype(str))
    run = st.selectbox('Run', sorted(data['run'].unique()))
    view = data[data['run'] == run]
    table = reliability_table(view['prob'].to_numpy(),
                              view['target'].to_numpy())
    gap = (table['accuracy'] - table['confidence']).abs()
    ece = (gap * table['windows']).sum() / table['windows'].sum()
    st.metric('Expected calibration error (lower is better)', f'{ece:.3f}')
    fig = go.Figure([
        go.Scatter(x=[0.5, 1], y=[0.5, 1], mode='lines', name='Ideal',
                   line=dict(dash='dot', color=PINK if dark else TEAL)),
        go.Scatter(x=table['confidence'], y=table['accuracy'],
                   mode='lines+markers', name='Model',
                   text=[f'{n} windows' for n in table['windows']],
                   line=dict(color=DARK_BLUE if dark else BLUE))])
    style(fig, 420, dark)
    fig.update_layout(margin=dict(t=10), xaxis_title='Model confidence',
                      yaxis_title='Fraction correct', yaxis_range=[0, 1])
    st.plotly_chart(fig, width='stretch')
    st.caption('Below the dotted line means overconfident. Windows from all '
               'subjects and seeds are pooled.')
