"""Dark-navy theme (blue / cyan accents)."""
import streamlit as st

CSS = """
<style>
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #12284d 0%, #0B1426 55%); }
section[data-testid="stSidebar"] { background: #0A1224; border-right: 1px solid #1B2C4D; }
h1, h2, h3, h4 { letter-spacing: .2px; }
.hero { padding: 26px 30px; border-radius: 16px; margin-bottom: 18px;
        background: linear-gradient(135deg, #0F2A54 0%, #0B1F3F 60%, #0E3550 100%);
        border: 1px solid #1F3A66; }
.hero h1 { margin: 0; font-size: 1.9rem; color: #F1F7FF; letter-spacing: 1.2px; }
.hero p  { margin: 6px 0 0 0; color: #7DD3FC; font-size: 1.02rem; }
.card { background: #111E36; border: 1px solid #1F3358; border-radius: 14px; padding: 14px 16px; margin-bottom: 10px; }
.card .lbl { color: #8FA6C8; font-size: .78rem; text-transform: uppercase; letter-spacing: .8px; }
.card .val { color: #F1F7FF; font-size: 1.7rem; font-weight: 700; line-height: 1.25; }
.card .sub { color: #22D3EE; font-size: .8rem; }
.tag { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700;
       letter-spacing: .6px; background:#0E2A4F; color:#7DD3FC; border:1px solid #1F4E8A; margin-bottom: 6px; }
.legend { display:flex; gap:18px; flex-wrap:wrap; padding:10px 14px; border-radius:12px;
          background:#0E1A31; border:1px solid #1F3358; margin: 8px 0 14px 0; }
.legend span.sw { display:inline-block; width:16px; height:16px; border-radius:3px; margin-right:8px;
                  vertical-align:middle; border:1px solid #ffffff55; }
.legend div { color:#E6EEF8; font-weight:600; font-size:.88rem; }
.step { background:#0E1A31; border:1px solid #1F3358; border-radius:12px; padding:12px 14px; height:100%; }
.step b { color:#22D3EE; }
.note { color:#8FA6C8; font-size:.85rem; }
div[data-testid="stDownloadButton"] button, div.stButton > button { border-radius: 10px; font-weight: 600; }
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
