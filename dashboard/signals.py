"""Sensor-level views of preprocessed DEAP trials (128 Hz, 4-45 Hz)."""
import pickle
from pathlib import Path

import mne
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal
from scipy.interpolate import RBFInterpolator
from theme import (BLUE, DARK_BLUE, DARK_TEXT, FONT, LIGHT_TEXT, PINK, TEAL,
                   style)

FS, BASE = 128, 3 * 128
CHANNELS = ('Fp1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 Oz Pz Fp2 AF4 '
            'Fz F4 F8 FC6 FC2 Cz C4 T8 CP6 CP2 P4 P8 PO4 O2').split()
BANDS = {'Theta': (4, 8), 'Alpha': (8, 13), 'Beta': (13, 30),
         'Gamma': (30, 45)}


def positions():
    """Unit vectors for the 32 electrodes (template 10-20, not measured)."""
    pos = mne.channels.make_standard_montage(
        'standard_1020').get_positions()['ch_pos']
    xyz = np.array([pos[c] for c in CHANNELS])
    xyz -= [0, 0, xyz[:, 2].min() * 0.5]
    return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)


def flatten(xyz):
    """Azimuthal equidistant projection; the vertex is at the centre."""
    angle = np.arccos(np.clip(xyz[:, 2], -1, 1))
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    return np.c_[angle * np.cos(azimuth), angle * np.sin(azimuth)]


def band_power(x, band):
    f, p = signal.welch(x, FS, nperseg=FS)
    low, high = BANDS[band]
    return p[..., (f >= low) & (f < high)].mean(-1)


def change_db(trial, band, width):
    """[windows, channels] power relative to the 3 s baseline."""
    base = band_power(trial[:, :BASE], band)
    stim = trial[:, BASE:]
    n = stim.shape[1] // (width * FS)
    parts = stim[:, :n * width * FS].reshape(32, n, width * FS)
    return 10 * np.log10(band_power(parts, band) / base[:, None]).T


def topomap(values, width, unit='dB', dark=True):
    xyz = positions()
    xy = flatten(xyz)
    r = np.linalg.norm(xy, axis=1).max() * 1.05
    axis = np.linspace(-r, r, 70)
    gx, gy = np.meshgrid(axis, axis)
    grid = np.c_[gx.ravel(), gy.ravel()]
    z = RBFInterpolator(xy, values.T, smoothing=1e-3)(grid).T
    z[:, np.hypot(*grid.T) > r] = np.nan
    limit = np.abs(values).max() or 1
    text = DARK_TEXT if dark else LIGHT_TEXT

    def heat(i):
        return go.Heatmap(x=axis, y=axis, z=z[i].reshape(gx.shape),
                          zmin=-limit, zmax=limit, colorscale='RdBu_r',
                          colorbar=dict(title=dict(text=unit, font=dict(
                              family=FONT, color=text))), hoverinfo='skip')

    names = [f'{i * width}-{(i + 1) * width} s' for i in range(len(values))]
    fig = go.Figure(
        [heat(0), go.Scatter(x=xy[:, 0], y=xy[:, 1], mode='markers',
                             text=CHANNELS, hoverinfo='text',
                             marker=dict(color=PINK if dark else BLUE, size=5))],
        frames=[go.Frame(data=[heat(i)], traces=[0], name=n)
                for i, n in enumerate(names)])
    step = dict(mode='immediate', frame=dict(duration=350, redraw=True),
                transition=dict(duration=0))
    fig.add_shape(type='circle', x0=-r, y0=-r, x1=r, y1=r, line_color=TEAL)
    fig.add_annotation(x=0, y=r, text='Front', showarrow=False, yshift=10,
                       font=dict(family=FONT, color=text))
    style(fig, 520, dark)
    fig.update_layout(
        margin=dict(t=30, b=0),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor='x'),
        updatemenus=[dict(type='buttons', x=0, y=0, buttons=[
            dict(label='Play', method='animate', args=[None, step])])],
        sliders=[dict(x=0.12, len=0.88, steps=[
            dict(label=n, method='animate', args=[[n], step])
            for n in names])])
    return fig


def scalp_3d(values, dark=True):
    xyz = positions()
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60),
                       np.linspace(0, np.arccos(xyz[:, 2].min()), 30))
    s = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1)
    z = RBFInterpolator(xyz, values, smoothing=1e-3)(s.reshape(-1, 3))
    limit = np.abs(values).max() or 1
    text = DARK_TEXT if dark else LIGHT_TEXT
    fig = go.Figure([
        go.Surface(x=s[..., 0], y=s[..., 1], z=s[..., 2],
                   surfacecolor=z.reshape(u.shape), cmin=-limit, cmax=limit,
                   colorscale='RdBu_r', colorbar=dict(title=dict(
                       text='dB', font=dict(family=FONT, color=text)))),
        go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode='markers',
                     text=CHANNELS, hoverinfo='text',
                     marker=dict(size=3, color=PINK if dark else BLUE))])
    style(fig, 520, dark)
    fig.update_layout(margin=dict(t=0, b=0),
                      scene=dict(xaxis_visible=False, yaxis_visible=False,
                                 zaxis_visible=False, aspectmode='data'))
    return fig


def spectrogram(x, dark=True):
    f, t, p = signal.spectrogram(x, FS, nperseg=2 * FS, noverlap=FS)
    base = signal.welch(x[:BASE], FS, nperseg=2 * FS)[1]
    keep = (f >= 4) & (f <= 45)
    db = 10 * np.log10(p[keep] / base[keep, None])
    text = DARK_TEXT if dark else LIGHT_TEXT
    fig = go.Figure(go.Heatmap(x=t - 3, y=f[keep], z=db, zmid=0,
                               colorscale='RdBu_r', colorbar=dict(title=dict(
                                   text='dB', font=dict(family=FONT,
                                                        color=text)))))
    fig.add_vline(x=0, line_dash='dot', line_color=TEAL)
    style(fig, 360, dark)
    fig.update_layout(xaxis_title='Seconds from video onset',
                      yaxis_title='Frequency (Hz)')
    return fig


def spectrum(x, dark=True):
    fig = go.Figure()
    for (name, part), color in zip((('Baseline', x[:BASE]),
                                    ('Video', x[BASE:])),
                                   (DARK_BLUE if dark else BLUE, TEAL)):
        f, p = signal.welch(part, FS, nperseg=2 * FS)
        keep = (f >= 4) & (f <= 45)
        fig.add_scatter(x=f[keep], y=10 * np.log10(p[keep]), name=name,
                        line=dict(color=color))
    for i, (name, (low, high)) in enumerate(BANDS.items()):
        fig.add_vrect(x0=low, x1=high, line_width=0, annotation_text=name,
                      annotation_font=dict(family=FONT),
                      fillcolor=PINK, opacity=0.12 + 0.08 * (i % 2))
    style(fig, 360, dark)
    fig.update_layout(xaxis_title='Frequency (Hz)', yaxis_title='Power (dB)')
    return fig


@st.cache_data(max_entries=3)
def load_subject(path):
    with open(path, 'rb') as handle:  # pickle: open only official DEAP files
        return pickle.load(handle, encoding='latin1')['data'][:, :32]


def demo_trials():
    rng = np.random.default_rng(0)
    t = np.arange(63 * FS) / FS
    x = rng.normal(size=(1, 32, t.size))
    for name in ('O1', 'Oz', 'O2'):
        x[0, CHANNELS.index(name)] += 2 * np.sin(20 * np.pi * t) * (t > 33)
    return x


def signals_tab(dark=True):
    folder = st.text_input('Folder with DEAP s01.dat to s32.dat')
    files = sorted(Path(folder).glob('s[0-9][0-9].dat')) if folder else []
    if files:
        path = st.selectbox('Subject', files, format_func=lambda p: p.stem)
        trials = load_subject(str(path))
    elif st.toggle('Use a synthetic test signal'):
        st.warning('Synthetic data: not brain activity.')
        trials = demo_trials()
    else:
        st.info('Enter your DEAP folder, or switch on the test signal.')
        return
    a, b, c = st.columns(3)
    index = a.number_input('Trial', 1, len(trials), 1) - 1
    band = b.selectbox('Band', list(BANDS), index=1)
    width = c.selectbox('Window (seconds)', [2, 5, 10], index=1)
    trial = trials[index]
    values = change_db(trial, band, width)
    st.caption('Power change from the pre-video baseline. Electrode positions '
               'are a template and colour between them is interpolated. These '
               'are scalp measurements, not brain sources.')
    flat, solid = st.tabs(['Topomap over time', '3D scalp (trial mean)'])
    flat.plotly_chart(topomap(values, width, dark=dark), width='stretch')
    solid.plotly_chart(scalp_3d(values.mean(0), dark), width='stretch')
    channel = st.selectbox('Electrode', CHANNELS, index=CHANNELS.index('Oz'))
    x = trial[CHANNELS.index(channel)]
    st.subheader('Time-frequency')
    st.plotly_chart(spectrogram(x, dark), width='stretch')
    st.subheader('Power spectrum')
    st.plotly_chart(spectrum(x, dark), width='stretch')
