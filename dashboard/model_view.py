"""What a trained EEGNet-Attention model does on its held-out subject."""
import importlib.util
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from scipy import signal

from signals import BANDS, BASE, CHANNELS, FS, topomap
from theme import BLUE, DARK_BLUE, PINK, style

ROOT = Path(__file__).parent.parent


def _load_module(name, relpath, parent=None):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if parent:
        setattr(sys.modules[parent], name.rsplit('.', 1)[-1], module)
    spec.loader.exec_module(module)
    return module


def model_class():
    target = 'torcheeg.models.domain_adaption.eegnet_attention_dann'
    if target not in sys.modules:
        for pkg in ('torcheeg', 'torcheeg.models', 'torcheeg.models.cnn',
                    'torcheeg.models.domain_adaption'):
            if pkg not in sys.modules:
                stub = types.ModuleType(pkg)
                stub.__path__ = []
                sys.modules[pkg] = stub
        _load_module('torcheeg.models.cnn.eegnet',
                     'torcheeg/models/cnn/eegnet.py', 'torcheeg.models.cnn')
        _load_module(target,
                     'torcheeg/models/domain_adaption/eegnet_attention_dann.py',
                     'torcheeg.models.domain_adaption')
    return sys.modules[target].EEGNetAttentionDANN


def load_model(checkpoint):
    switches = {'proposed': (True, True), 'eegnet_attention': (True, False),
                'eegnet_dann': (False, True)}
    attention, dann = switches[checkpoint['model']]
    model = model_class()(chunk_size=128, num_electrodes=32, num_classes=2,
                          use_attention=attention, use_dann=dann)
    model.load_state_dict(checkpoint['state'])
    return model.eval()


def windows(trial):
    """Same preprocessing as training: minus the 3 s baseline mean."""
    x = trial[:, BASE:] - trial[:, :BASE].mean(-1, keepdims=True)
    n = x.shape[1] // FS
    return x[:, :n * FS].reshape(32, n, FS).transpose(1, 0, 2)


def probability(model, x):
    with torch.no_grad():
        inputs = torch.tensor(x.copy(), dtype=torch.float32)[:, None]
        return model(inputs).softmax(-1)[:, 1].numpy()


def saliency(model, x):
    """Mean |gradient x input| per electrode, scaled to sum to 100%."""
    inputs = torch.tensor(x, dtype=torch.float32)[:, None].requires_grad_()
    out = model(inputs)
    score = (out[:, 1] - out[:, 0]).sum()
    grad, = torch.autograd.grad(score, inputs)
    value = (grad * inputs.detach()).abs().mean((0, 1, 3)).numpy()
    return 100 * value / (value.sum() or 1)


def band_effect(model, x, base):
    """Mean change in class-1 probability after removing each band."""
    out = {}
    for name, edges in BANDS.items():
        sos = signal.butter(4, edges, 'bandstop', fs=FS, output='sos')
        joined = x.transpose(1, 0, 2).reshape(32, -1)
        cut = signal.sosfiltfilt(sos, joined)
        cut = cut.reshape(32, len(x), FS).transpose(1, 0, 2)
        out[name] = np.abs(probability(model, cut) - base).mean()
    return out


def attention_weights(model, x):
    layer = next((m for m in model.modules()
                  if isinstance(m, torch.nn.MultiheadAttention)), None)
    if layer is None:
        return None
    seen = []
    hook = layer.register_forward_pre_hook(lambda m, i: seen.append(i))
    probability(model, x)
    hook.remove()
    with torch.no_grad():
        weights = layer(*seen[0], need_weights=True)[1]
    return weights.mean((0, 1)).numpy()


def bar(x, y, title, dark=True):
    fig = go.Figure(go.Bar(x=x, y=y,
                           marker_color=DARK_BLUE if dark else BLUE,
                           marker_line_color=PINK if dark else BLUE,
                           marker_line_width=1))
    style(fig, 300, dark)
    fig.update_layout(margin=dict(t=10), yaxis_title=title)
    return fig


def model_tab(dark=True):
    upload = st.file_uploader('Checkpoint from eval_loso.py --save-dir',
                              type='pt')
    folder = st.text_input('DEAP folder', key='model_folder')
    if not upload or not folder:
        st.info('Add a trained checkpoint and your DEAP folder.')
        return
    checkpoint = torch.load(upload, weights_only=True, map_location='cpu')
    subject = Path(checkpoint['subject']).stem
    path = Path(folder) / f'{subject}.dat'
    if not path.exists():
        st.error(f'Held-out subject file {subject}.dat was not found.')
        return
    with open(path, 'rb') as handle:  # pickle: official DEAP files only
        data = pickle.load(handle, encoding='latin1')
    st.caption(f'{checkpoint["model"]}, {checkpoint["protocol"]}, '
               f'{checkpoint["label"]}. Held-out subject: {subject}.')
    index = st.number_input('Trial', 1, len(data['data']), 1,
                            key='model_trial') - 1
    x = windows(data['data'][index, :32]).astype('float32')
    model = load_model(checkpoint)
    p = probability(model, x)
    column = {'valence': 0, 'arousal': 1}[checkpoint['label']]
    truth = int(data['labels'][index, column] >= 5)
    st.subheader('Prediction over the trial')
    st.write(f'True class: {"high" if truth else "low"}. Windows predicted '
             f'correctly: {np.mean((p > 0.5) == truth):.0%}.')
    fig = go.Figure(go.Scatter(x=np.arange(len(p)), y=p,
                               line=dict(color=DARK_BLUE if dark else BLUE)))
    fig.add_hline(y=0.5, line_dash='dot', line_color=PINK)
    style(fig, 300, dark)
    fig.update_layout(margin=dict(t=10), yaxis_range=[0, 1],
                      xaxis_title='Seconds', yaxis_title='P(high)')
    st.plotly_chart(fig, width='stretch')
    st.subheader('Electrode sensitivity')
    importance = saliency(model, x)
    st.plotly_chart(topomap(importance[None], len(x), '%', dark),
                    width='stretch')
    st.write('Highest: ' + ', '.join(
        CHANNELS[i] for i in importance.argsort()[::-1][:5]))
    st.subheader('Band removal')
    effect = band_effect(model, x, p)
    st.plotly_chart(bar(list(effect), list(effect.values()),
                        'Mean change in P(high)', dark), width='stretch')
    weights = attention_weights(model, x)
    if weights is not None:
        st.subheader('Temporal attention')
        labels = [f'{i * 250}-{(i + 1) * 250} ms' for i in range(len(weights))]
        st.plotly_chart(bar(labels, weights, 'Mean attention received', dark),
                        width='stretch')
    st.caption('These describe model sensitivity for one trial. They do not '
               'show that a region or band causes an emotion.')
