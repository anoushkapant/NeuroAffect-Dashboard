from string import Template

import streamlit as st

PINK, TEAL, BLUE = '#FFD8FF', '#2EC4B6', '#4361EE'
FONT = 'Didot, "Bodoni MT", "Times New Roman", serif'
LIGHT_TEXT, DARK_TEXT = '#2B2440', '#F3ECF8'
LIGHT_MUTED, DARK_MUTED = '#7B6F8E', '#B8ACD0'
LIGHT_GRID, DARK_GRID = '#F1E0F7', '#3A3450'
CSS = Template(f'''
<style>
* {{ font-family: {FONT} !important; }}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"] {{
    background: $bg !important;
    color: $text !important;
}}
[data-testid="stSidebar"] {{
    background: $sidebar !important;
    border-right: 1px solid $border !important;
}}
[data-testid="stSidebar"] * {{ color: $text !important; }}
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"], [data-testid="stMetricValue"],
[data-testid="stMetricDelta"], .stMarkdown, .stCaption, label, p, span, li {{
    color: $text;
}}
[data-testid="stCaptionContainer"] p, .stCaption {{ color: $muted !important; }}
[data-testid="stDataFrame"], [data-testid="stDataFrame"] div,
[data-testid="stTable"], [data-testid="stTable"] th,
[data-testid="stTable"] td {{
    background: $card !important;
    color: $text !important;
    border-color: $border !important;
}}
[data-testid="stDataFrame"] th, [data-testid="stTable"] th {{
    color: $muted !important;
}}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
input, textarea {{
    background: $card !important;
    color: $text !important;
    border-color: $border !important;
}}
[data-baseweb="select"] span, [data-baseweb="select"] div {{ color: $text !important; }}
ul[data-baseweb="menu"], li[data-baseweb="menu-item"] {{
    background: $card !important;
    color: $text !important;
}}
button[kind="secondary"], [data-testid="stDownloadButton"] button,
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploader"] button {{
    background: $card !important;
    color: $text !important;
    border: 1px solid $border !important;
}}
button[kind="primary"] {{
    background: {BLUE} !important;
    color: {PINK} !important;
    border: 1px solid {BLUE} !important;
}}
[data-testid="stFileUploaderDropzone"] * {{ color: $muted !important; }}
[data-testid="stTabs"] button[role="tab"] {{ color: $muted !important; }}
[data-testid="stTabs"] button[aria-selected="true"] {{
    color: $active !important;
    border-color: {TEAL} !important;
}}
[data-testid="stMetricValue"] {{ color: {BLUE} !important; }}
[data-testid="stAlert"] {{
    background: $card !important;
    color: $text !important;
    border-color: $border !important;
}}
hr {{ border-color: $border !important; }}
</style>
''')
LIGHT_CSS = CSS.substitute(bg='#FFF9FF', sidebar='#FFF0FF', card='#FFFFFF',
                           border=PINK, text=LIGHT_TEXT, muted=LIGHT_MUTED,
                           active=BLUE)
DARK_CSS = CSS.substitute(bg='#141020', sidebar='#1A152B', card='#1F1933',
                          border='#3A3450', text=DARK_TEXT, muted=DARK_MUTED,
                          active=PINK)


def apply(dark=False):
    st.markdown(DARK_CSS if dark else LIGHT_CSS, unsafe_allow_html=True)


def style(fig, height, dark=False):
    text = DARK_TEXT if dark else LIGHT_TEXT
    grid = DARK_GRID if dark else LIGHT_GRID
    fig.update_layout(height=height, showlegend=False,
                      margin=dict(l=0, r=10, t=10, b=0),
                      paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(family=FONT, color=text),
                      hoverlabel=dict(bgcolor='#1F1933' if dark else '#FFFFFF',
                                      font=dict(family=FONT, color=text)))
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid)
    return fig
