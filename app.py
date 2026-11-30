"""Aplikasi Streamlit SPK Pemilihan Kos-Kosan menggunakan Fuzzy Inference System
Metode Tsukamoto (Project 2 - Sistem Pendukung Keputusan).

Tampilan: gaya "Warta Kos" — koran / papan iklan kos-kosan
(kertas krem, tinta hitam, stempel merah).
"""

import html
from datetime import date
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fuzzy_tsukamoto import (
    DEFAULT_DOMAINS,
    DEFAULT_KOS_DATA,
    AMBANG_DEFAULT,
    FuzzyDomain,
    domain_dari_data,
    generate_rules,
    inferensi_dan_defuzzifikasi,
    linear_naik,
    linear_turun,
)

# ----------------------------------------------------------------------
# Palet "kertas & tinta"
# ----------------------------------------------------------------------
PAPER = "#F3EEE3"
PAPER_2 = "#E9E2D3"
INK = "#1B1A17"
INK_SOFT = "#6B655A"
RED = "#D9481C"
MOSS = "#2F5D50"

plt.rcParams.update(
    {
        "font.family": "monospace",
        "font.monospace": ["IBM Plex Mono", "DejaVu Sans Mono", "monospace"],
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.1,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)

st.set_page_config(
    page_title="Warta Kos — SPK Fuzzy Tsukamoto",
    page_icon="🗝️",
    layout="wide",
)

# ----------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;0,9..144,900;1,9..144,400;1,9..144,600&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root{
  --paper:#F3EEE3; --paper2:#E9E2D3; --ink:#1B1A17; --ink2:#6B655A;
  --red:#D9481C; --moss:#2F5D50;
  --serif:'Fraunces', Georgia, serif;
  --mono:'IBM Plex Mono', ui-monospace, monospace;
  --sans:'IBM Plex Sans', system-ui, sans-serif;
}

.stApp{ background:var(--paper); color:var(--ink); font-family:var(--sans); }
/* butiran kertas */
.stApp::after{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:999; opacity:.18;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 0.1 0 0 0 0 0.09 0 0 0 0 0.08 0 0 0 .55 0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  mix-blend-mode:multiply;
}
[data-testid="stHeader"]{ background:transparent; }
#MainMenu, footer{ visibility:hidden; }
.block-container{ max-width:1240px; padding-top:2.2rem; padding-bottom:4rem; }
.stApp h1, .stApp h2, .stApp h3{ font-family:var(--serif); color:var(--ink); letter-spacing:-.01em; }

/* ---------- MASTHEAD ---------- */
.mast{ border-top:6px double var(--ink); border-bottom:2px solid var(--ink); padding:.55rem 0 .9rem; margin-bottom:1.6rem; }
.mast-meta{ display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  font-family:var(--mono); font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; color:var(--ink2);
  border-bottom:1px solid var(--ink); padding-bottom:.45rem; }
.mast-title{ font-family:var(--serif); font-weight:900; font-size:clamp(3rem, 8vw, 6.4rem);
  line-height:.88; letter-spacing:-.045em; margin:.9rem 0 .4rem; color:var(--ink); }
.mast-title em{ font-weight:400; font-style:italic; color:var(--red); }
.mast-row{ display:flex; justify-content:space-between; align-items:flex-end; gap:1.5rem; flex-wrap:wrap; }
.mast-deck{ font-family:var(--serif); font-size:1.12rem; font-style:italic; max-width:620px; line-height:1.4; color:var(--ink); }
.mast-tag{ font-family:var(--mono); font-size:.72rem; text-transform:uppercase; letter-spacing:.1em;
  border:1.5px solid var(--ink); padding:.35rem .6rem; background:var(--ink); color:var(--paper); }

/* ---------- SECTION HEAD ---------- */
.sec{ display:flex; align-items:baseline; gap:.8rem; margin:1.4rem 0 .8rem; border-bottom:1px solid var(--ink); padding-bottom:.35rem; }
.sec-no{ font-family:var(--mono); font-size:.78rem; color:var(--red); font-weight:600; letter-spacing:.06em; }
.sec-title{ font-family:var(--serif); font-size:1.55rem; font-weight:600; letter-spacing:-.015em; }
.sec-kick{ margin-left:auto; font-family:var(--mono); font-size:.7rem; text-transform:uppercase; letter-spacing:.1em; color:var(--ink2); }
.note{ font-family:var(--serif); font-style:italic; color:var(--ink2); font-size:.98rem; margin:-.2rem 0 .8rem; }

/* ---------- TABS (selektor lama baseweb + baru react-aria) ---------- */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"]{ gap:0 !important; border-bottom:2px solid var(--ink) !important; box-shadow:none !important; }
.stTabs [data-baseweb="tab"], .stTabs [role="tab"]{ padding:.65rem 1.1rem !important; margin:0 !important; background:transparent; border-radius:0 !important; height:auto; }
.stTabs [role="tab"] p, .stTabs [role="tab"] div{ font-family:var(--mono) !important; text-transform:uppercase; font-size:.76rem !important; letter-spacing:.09em; font-weight:500; color:var(--ink); }
.stTabs [role="tab"]:hover p{ color:var(--red); }
.stTabs [role="tab"][aria-selected="true"]{ background:var(--ink) !important; }
.stTabs [role="tab"][aria-selected="true"] p, .stTabs [role="tab"][aria-selected="true"] div{ color:var(--paper) !important; }
.stTabs [role="tab"]::after, .stTabs [role="tab"]::before{ display:none !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none; }
.stTabs [role="tablist"] > :not([role="tab"]){ display:none; }

/* ---------- WIDGETS ---------- */
.stButton>button{ border-radius:0; border:1.5px solid var(--ink); background:var(--paper); color:var(--ink);
  font-family:var(--mono); text-transform:uppercase; font-size:.75rem; letter-spacing:.08em;
  box-shadow:3px 3px 0 var(--ink); transition:transform .08s, box-shadow .08s; }
.stButton>button:hover{ transform:translate(-1px,-1px); box-shadow:4px 4px 0 var(--red); border-color:var(--ink); color:var(--ink); }
.stButton>button:active{ transform:translate(2px,2px); box-shadow:1px 1px 0 var(--ink); }
[data-testid="stSidebar"]{ background:var(--paper2); border-right:2px solid var(--ink); }
[data-testid="stSidebar"] h2{ font-family:var(--serif); }
[data-testid="stExpander"] details{ border-radius:0; border:1.5px solid var(--ink); background:transparent; }
[data-testid="stExpander"] summary p{ font-family:var(--mono); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"]{ border:1.5px solid var(--ink); }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"]{ border-radius:0 !important; }
[data-testid="stWidgetLabel"] p{ font-family:var(--mono); font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; }
[data-testid="stSlider"] [data-testid="stThumbValue"]{ font-family:var(--mono); }
[data-testid="stCheckbox"] p{ font-family:var(--mono); font-size:.78rem; text-transform:none; letter-spacing:0; }
.katex{ font-size:1.18em; }

/* ---------- LEDGER RANKING ---------- */
.ledger{ border-top:2px solid var(--ink); }
.lrow{ display:grid; grid-template-columns:64px minmax(0,1.5fr) minmax(0,1fr) 84px; align-items:center; gap:1rem;
  padding:.85rem .2rem; border-bottom:1px dashed var(--ink2); }
.lrow.win{ background:repeating-linear-gradient(135deg, transparent 0 9px, rgba(217,72,28,.06) 9px 10px); }
.lrank{ font-family:var(--serif); font-weight:900; font-size:2.4rem; line-height:1; letter-spacing:-.04em; color:var(--ink); }
.lrow.win .lrank{ color:var(--red); }
.lcode{ font-family:var(--mono); font-size:.68rem; letter-spacing:.12em; color:var(--ink2); }
.ltitle{ font-family:var(--serif); font-size:1.22rem; font-weight:600; line-height:1.15; }
.lspec{ font-family:var(--mono); font-size:.72rem; color:var(--ink2); margin-top:.15rem; }
.lbar{ height:14px; border:1.5px solid var(--ink); position:relative;
  background:repeating-linear-gradient(90deg, transparent 0 calc(10% - 1px), rgba(27,26,23,.25) calc(10% - 1px) 10%); }
.lfill{ position:absolute; inset:0 auto 0 0; background:var(--ink); }
.lrow.win .lfill{ background:var(--red); }
.lcat{ font-family:var(--mono); font-size:.64rem; text-transform:uppercase; letter-spacing:.08em; margin-top:.3rem; color:var(--ink2); }
.lscore{ font-family:var(--mono); font-weight:600; font-size:1.25rem; text-align:right; }
@media (max-width:760px){ .lrow{ grid-template-columns:48px 1fr 64px; } .lrow .lbarwrap{ grid-column:2 / 4; } .lrank{font-size:1.8rem;} }

/* ---------- WINNER CLIPPING ---------- */
.clip{ position:relative; border:2px solid var(--ink); background:#FBF8F1; padding:1.3rem 1.4rem 1.2rem;
  box-shadow:6px 6px 0 var(--ink); margin:.4rem 0 1.4rem; }
.clip-kick{ font-family:var(--mono); font-size:.7rem; text-transform:uppercase; letter-spacing:.14em; color:var(--red); }
.clip-name{ font-family:var(--serif); font-weight:900; font-size:2.3rem; line-height:1; letter-spacing:-.03em; margin:.35rem 0 .6rem; padding-right:120px; }
.clip-kick{ padding-right:120px; }
.clip-body{ font-family:var(--serif); font-size:1.02rem; line-height:1.5; padding-right:110px; }
@media (max-width:760px){ .clip-body,.clip-name,.clip-kick{padding-right:0;} .stamp{position:static; display:inline-block; margin-bottom:.6rem;} }
.clip-facts{ display:grid; grid-template-columns:repeat(4, 1fr); border-top:1px solid var(--ink); margin-top:1rem; }
.clip-facts div{ padding:.5rem .5rem 0 0; font-family:var(--mono); font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2); }
.clip-facts b{ display:block; white-space:nowrap; font-size:.95rem; color:var(--ink); text-transform:none; letter-spacing:0; font-weight:600; }
.stamp{ position:absolute; top:.9rem; right:1rem; transform:rotate(-9deg); border:3px double var(--red); color:var(--red);
  padding:.45rem .7rem; text-align:center; font-family:var(--mono); text-transform:uppercase; letter-spacing:.1em; font-size:.66rem;
  line-height:1.2; background:rgba(243,238,227,.6); }
.stamp b{ display:block; font-family:var(--serif); font-size:1.9rem; letter-spacing:-.02em; font-weight:900; }

/* ---------- FUZZIFIKASI CARDS ---------- */
.fzgrid{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); border:2px solid var(--ink); margin-bottom:1rem; }
.fz{ padding:.9rem 1rem 1rem; border-right:1px solid var(--ink); }
.fz:last-child{ border-right:none; }
.fz-l{ font-family:var(--mono); font-size:.68rem; text-transform:uppercase; letter-spacing:.12em; color:var(--ink2); }
.fz-v{ font-family:var(--serif); font-weight:600; font-size:1.55rem; margin:.15rem 0 .6rem; letter-spacing:-.02em; }
.fz-r{ display:grid; grid-template-columns:86px 1fr 44px; gap:.45rem; align-items:center; font-family:var(--mono); font-size:.7rem; margin-top:.3rem; }
.mini{ height:8px; border:1px solid var(--ink); position:relative; }
.mini i{ position:absolute; inset:0 auto 0 0; background:var(--ink); }
.mini.r i{ background:var(--red); }
.fz-r b{ text-align:right; font-weight:600; }
@media (max-width:900px){ .fzgrid{ grid-template-columns:repeat(2, 1fr);} .fz:nth-child(2){border-right:none;} .fz:nth-child(-n+2){border-bottom:1px solid var(--ink);} }

/* ---------- PENGGARIS SKOR ---------- */
.ruler{ margin:.6rem 0 1rem; }
.ruler-head{ display:flex; align-items:baseline; gap:1rem; margin-bottom:.6rem; }
.ruler-score{ font-family:var(--serif); font-weight:900; font-size:4.2rem; line-height:.9; letter-spacing:-.05em; }
.ruler-score small{ font-size:1.2rem; color:var(--ink2); font-weight:400; letter-spacing:0; }
.ruler-cat{ font-family:var(--mono); text-transform:uppercase; letter-spacing:.1em; font-size:.78rem; border:1.5px solid var(--ink); padding:.3rem .55rem; }
.ruler-cat.good{ background:var(--moss); color:var(--paper); border-color:var(--moss); }
.ruler-cat.bad{ color:var(--red); border-color:var(--red); }
.track{ position:relative; height:46px; border:2px solid var(--ink); display:flex; }
.zone{ height:100%; border-right:1px solid var(--ink); font-family:var(--mono); font-size:.6rem; text-transform:uppercase;
  letter-spacing:.06em; padding:.3rem .35rem; color:var(--ink2); overflow:hidden; white-space:nowrap; }
.zone:last-child{ border-right:none; }
.z1{ background:repeating-linear-gradient(45deg, transparent 0 5px, rgba(217,72,28,.14) 5px 6px); }
.z2{ background:rgba(27,26,23,.04); }
.z3{ background:rgba(47,93,80,.10); }
.z4{ background:rgba(47,93,80,.22); }
.pin{ position:absolute; top:-10px; bottom:-10px; width:3px; background:var(--red); transform:translateX(-1.5px); }
.pin::before{ content:""; position:absolute; top:-2px; left:50%; transform:translateX(-50%);
  border-left:7px solid transparent; border-right:7px solid transparent; border-top:9px solid var(--red); }
.ticks{ display:flex; justify-content:space-between; font-family:var(--mono); font-size:.62rem; color:var(--ink2); margin-top:.3rem; }

/* ---------- RULE CARDS ---------- */
.rgrid{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:0; border-top:2px solid var(--ink); border-left:1px solid var(--ink); }
.rc{ border-right:1px solid var(--ink); border-bottom:1px solid var(--ink); padding:.75rem .8rem .8rem; position:relative; }
.rc-no{ font-family:var(--serif); font-weight:900; font-size:1.6rem; letter-spacing:-.03em; line-height:1; }
.rc-w{ position:absolute; top:.8rem; right:.8rem; font-family:var(--mono); font-size:.62rem; color:var(--ink2); }
.rc ul{ list-style:none; padding:0; margin:.55rem 0 .65rem; }
.rc li{ font-family:var(--mono); font-size:.7rem; padding:.12rem 0; display:flex; justify-content:space-between; border-bottom:1px dotted rgba(27,26,23,.3); }
.rc li span{ color:var(--ink2); }
.rc li b.pos{ color:var(--ink); } .rc li b.neg{ color:var(--red); font-weight:500; }
.rc-out{ display:inline-block; font-family:var(--mono); text-transform:uppercase; font-size:.66rem; letter-spacing:.1em; padding:.22rem .45rem; }
.rc-out.good{ background:var(--moss); color:var(--paper); }
.rc-out.bad{ border:1.5px solid var(--red); color:var(--red); }
@media (max-width:900px){ .rgrid{ grid-template-columns:repeat(2, 1fr);} }

/* ---------- SIDEBAR NOTE ---------- */
.sb-note{ font-family:var(--serif); font-size:.92rem; line-height:1.5; border-top:2px solid var(--ink); padding-top:.7rem; }
.sb-note ol{ padding-left:1.1rem; margin:.4rem 0; }
.sb-note .k{ font-family:var(--mono); font-size:.68rem; text-transform:uppercase; letter-spacing:.12em; color:var(--red); }

.colophon{ margin-top:3rem; border-top:6px double var(--ink); padding-top:.6rem; display:flex; justify-content:space-between;
  font-family:var(--mono); font-size:.68rem; text-transform:uppercase; letter-spacing:.1em; color:var(--ink2); flex-wrap:wrap; gap:.6rem; }

/* ---------- SLIDE (format materi) ---------- */
.sb-k{ font-family:var(--mono); font-size:.68rem; text-transform:uppercase; letter-spacing:.12em; color:var(--red); margin:1rem 0 .35rem; }
.sb-dom{ width:100%; border-collapse:collapse; font-family:var(--mono); font-size:.7rem; margin:.3rem 0 .4rem; }
.sb-dom td{ border-bottom:1px dotted rgba(27,26,23,.35); padding:.22rem 0; }
.sb-dom td:nth-child(n+2){ text-align:right; }
.slgrid{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:.8rem; margin:.4rem 0 1rem; }
.slide{ background:#FBF8F1; border:1.5px solid var(--ink); padding:.8rem .95rem; font-family:var(--mono); font-size:.76rem;
  line-height:1.75; overflow-wrap:anywhere; }
.slide b{ font-weight:600; }
.slide i{ color:var(--ink2); }
.slide .sl-h{ font-family:var(--serif); font-weight:600; font-size:1.05rem; text-decoration:underline; text-underline-offset:3px; margin-bottom:.2rem; }
.slide .sl-if{ background:var(--paper2); padding:.2rem .45rem; margin:.1rem 0 .35rem; font-size:.72rem; }
.slide .in{ padding-left:1.4rem; }
.slide .g{ color:var(--moss); font-weight:600; } .slide .r{ color:var(--red); font-weight:600; }
.slide .zi{ background:var(--ink); color:var(--paper); padding:0 .35rem; }
.slide.off{ opacity:.45; }
.defz .frac{ display:flex; align-items:center; gap:.6rem; margin:.35rem 0; }
.defz .frac > div{ text-align:center; }
.defz .nu{ border-bottom:1.5px solid var(--ink); padding:0 .3rem .1rem; }
.defz .sl-foot{ font-family:var(--serif); font-style:italic; font-size:.95rem; margin-top:.5rem; }
@media (max-width:900px){ .slgrid{ grid-template-columns:1fr; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Helper HTML (ditulis tanpa indentasi agar tidak dibaca sebagai code block)
# ----------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def rupiah(x: float) -> str:
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


def section(no: str, title: str, kicker: str = ""):
    html_block(
        f'<div class="sec"><span class="sec-no">§ {esc(no)}</span>'
        f'<span class="sec-title">{esc(title)}</span>'
        f'<span class="sec-kick">{esc(kicker)}</span></div>'
    )


def tanggal_indo(d: date) -> str:
    hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"][d.weekday()]
    bulan = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
             "Agustus", "September", "Oktober", "November", "Desember"][d.month - 1]
    return f"{hari}, {d.day} {bulan} {d.year}"


def is_good(kategori: str) -> bool:
    return kategori in ("Sangat Direkomendasikan", "Direkomendasikan")


def masthead():
    html_block(
        '<div class="mast">'
        '<div class="mast-meta"><span>Edisi No. 02 · Project SPK</span>'
        '<span>UPN "Veteran" Yogyakarta</span>'
        f'<span>{tanggal_indo(date.today())}</span></div>'
        '<div class="mast-title">Warta <em>Kos</em></div>'
        '<div class="mast-row">'
        '<div class="mast-deck">Rubrik penilaian hunian mahasiswa: harga, jarak, fasilitas, dan keamanan '
        'ditimbang dengan logika samar, lalu dipadatkan jadi satu angka.</div>'
        '<div class="mast-tag">Fuzzy · Tsukamoto · 16 Aturan</div>'
        '</div></div>'
    )


def winner_clip(top: pd.Series, runner_up_score=None):
    selisih = ""
    if runner_up_score is not None:
        selisih = f" Unggul <b>{top['Skor Kelayakan'] - runner_up_score:.2f}</b> poin dari peringkat kedua."
    html_block(
        '<div class="clip">'
        f'<div class="stamp">Pilihan<b>No.1</b>Redaksi</div>'
        '<div class="clip-kick">Rekomendasi Utama</div>'
        f'<div class="clip-name">{esc(top["Nama Kos"])}</div>'
        f'<div class="clip-body">Kode {esc(top["Kode"])} meraih skor kelayakan '
        f'<b>{top["Skor Kelayakan"]:.2f}</b> dari 100 dan masuk kategori '
        f'<i>{esc(top["Kategori"]).lower()}</i>.{selisih}</div>'
        '<div class="clip-facts">'
        f'<div>Harga<b>{rupiah(top["Harga (Rp)"])}</b></div>'
        f'<div>Jarak<b>{top["Jarak (km)"]:.1f} km</b></div>'
        f'<div>Fasilitas<b>{top["Fasilitas"]:g} / 5</b></div>'
        f'<div>Keamanan<b>{top["Keamanan"]:g} / 5</b></div>'
        '</div></div>'
    )


def ledger(df_hasil: pd.DataFrame):
    rows = []
    for _, r in df_hasil.iterrows():
        win = " win" if r["Peringkat"] == 1 else ""
        rows.append(
            f'<div class="lrow{win}">'
            f'<div class="lrank">{int(r["Peringkat"]):02d}</div>'
            f'<div><div class="lcode">{esc(r["Kode"])}</div>'
            f'<div class="ltitle">{esc(r["Nama Kos"])}</div>'
            f'<div class="lspec">{rupiah(r["Harga (Rp)"])} · {r["Jarak (km)"]:.1f} km · '
            f'F {r["Fasilitas"]:g} · K {r["Keamanan"]:g}</div></div>'
            f'<div class="lbarwrap"><div class="lbar"><div class="lfill" style="width:{max(0, min(100, r["Skor Kelayakan"])):.1f}%"></div></div>'
            f'<div class="lcat">{esc(r["Kategori"])}</div></div>'
            f'<div class="lscore">{r["Skor Kelayakan"]:.2f}</div>'
            '</div>'
        )
    html_block('<div class="ledger">' + "".join(rows) + "</div>")


def fuzz_cards(mu, h_val, j_val, f_val, k_val):
    def card(label, value, pairs):
        rows = "".join(
            f'<div class="fz-r"><span>{esc(n)}</span>'
            f'<div class="mini{" r" if i == 1 else ""}"><i style="width:{v * 100:.1f}%"></i></div>'
            f'<b>{v:.3f}</b></div>'
            for i, (n, v) in enumerate(pairs)
        )
        return f'<div class="fz"><div class="fz-l">{esc(label)}</div><div class="fz-v">{esc(value)}</div>{rows}</div>'

    html_block(
        '<div class="fzgrid">'
        + card("Harga", rupiah(h_val), [("Murah", mu["harga"]["Murah"]), ("Mahal", mu["harga"]["Mahal"])])
        + card("Jarak", f"{j_val:.1f} km", [("Dekat", mu["jarak"]["Dekat"]), ("Jauh", mu["jarak"]["Jauh"])])
        + card("Fasilitas", f"{f_val:g} / 5", [("Lengkap", mu["fasilitas"]["Lengkap"]), ("Kurang", mu["fasilitas"]["Kurang"])])
        + card("Keamanan", f"{k_val:g} / 5", [("Sgt. Aman", mu["keamanan"]["Sangat Aman"]), ("Krg. Aman", mu["keamanan"]["Kurang Aman"])])
        + "</div>"
    )


def score_ruler(skor: float, kategori: str):
    cls = "good" if is_good(kategori) else ("bad" if kategori == "Kurang Direkomendasikan" else "")
    pos = max(0.0, min(100.0, skor))
    html_block(
        '<div class="ruler">'
        f'<div class="ruler-head"><div class="ruler-score">{skor:.2f}<small> / 100</small></div>'
        f'<div class="ruler-cat {cls}">{esc(kategori)}</div></div>'
        '<div class="track">'
        '<div class="zone z1" style="width:35%">Kurang · &lt;35</div>'
        '<div class="zone z2" style="width:15%">Timbang</div>'
        '<div class="zone z3" style="width:20%">Rekomen</div>'
        '<div class="zone z4" style="width:30%">Sangat rekomen · ≥70</div>'
        f'<div class="pin" style="left:{pos:.2f}%"></div>'
        '</div>'
        '<div class="ticks">' + "".join(f"<span>{t}</span>" for t in range(0, 101, 10)) + "</div>"
        "</div>"
    )


def rule_cards(rules: List[Dict[str, str]]):
    positif = {"Murah", "Dekat", "Lengkap", "Sangat Aman"}
    cards = []
    for r in rules:
        items = "".join(
            f'<li><span>{lbl}</span><b class="{"pos" if r[key] in positif else "neg"}">{esc(r[key])}</b></li>'
            for lbl, key in (("Harga", "Harga"), ("Jarak", "Jarak"), ("Fasilitas", "Fasilitas"), ("Keamanan", "Keamanan"))
        )
        good = r["Output"] == "Layak"
        cards.append(
            '<div class="rc">'
            f'<div class="rc-no">{esc(r["Rule"])}</div>'
            f'<div class="rc-w">bobot {angka(r["Bobot"], 2)}</div>'
            f'<ul>{items}</ul>'
            f'<span class="rc-out {"good" if good else "bad"}">→ {esc(r["Output"])}</span>'
            '</div>'
        )
    html_block('<div class="rgrid">' + "".join(cards) + "</div>")


def angka(x: float, d: int = 2) -> str:
    """Format angka gaya Indonesia: titik ribuan, koma desimal."""
    t = f"{x:,.{d}f}"
    return t.replace(",", "_").replace(".", ",").replace("_", ".")


def nilai_var(var: str, x: float) -> str:
    return angka(x, 0) if var == "harga" else angka(x, 1)


VAR_INFO = [
    # key, nama tampilan, (himpunan turun, himpunan naik)
    ("harga", "Harga", ("Murah", "Mahal")),
    ("jarak", "Jarak", ("Dekat", "Jauh")),
    ("fasilitas", "Fasilitas", ("Kurang", "Lengkap")),
    ("keamanan", "Keamanan", ("Kurang Aman", "Sangat Aman")),
]


def mu_label(nama: str, himp: str) -> str:
    return f"μ{nama}<b>{esc(himp.upper())}</b>"


def slide_fuzzifikasi(mu, nilai: Dict[str, float], domains: Dict[str, FuzzyDomain]):
    """Rumus derajat keanggotaan per himpunan, format seperti slide materi."""
    blocks = []
    for key, nama, (h_turun, h_naik) in VAR_INFO:
        x = nilai[key]
        a, b = domains[key].min_val, domains[key].max_val
        fx, fa, fb = nilai_var(key, x), nilai_var(key, a), nilai_var(key, b)
        lines = [f'<div class="sl-h">{esc(nama)} = {fx}</div>']
        for himp, naik in ((h_turun, False), (h_naik, True)):
            m = mu[key][himp]
            head = f"{mu_label(nama, himp)}[{fx}]"
            if x <= a:
                body = f"= {0 if naik else 1}  <i>(karena {fx} ≤ {fa})</i>"
            elif x >= b:
                body = f"= {1 if naik else 0}  <i>(karena {fx} ≥ {fb})</i>"
            elif naik:
                body = f"= ({fx} − {fa}) / ({fb} − {fa}) = <b>{angka(m, 4)}</b>"
            else:
                body = f"= ({fb} − {fx}) / ({fb} − {fa}) = <b>{angka(m, 4)}</b>"
            lines.append(f"<div>{head} {body}</div>")
        blocks.append('<div class="slide">' + "".join(lines) + "</div>")
    html_block('<div class="slgrid">' + "".join(blocks) + "</div>")


def slide_aturan(rule: Dict, mu, nilai: Dict[str, float], dz: FuzzyDomain, alpha: float, z_i: float):
    """Satu aturan: α-predikat = min(...) lalu cari z_i, format seperti slide 262 materi."""
    i = rule["Rule"][1:]
    himp = {"harga": rule["Harga"], "jarak": rule["Jarak"], "fasilitas": rule["Fasilitas"], "keamanan": rule["Keamanan"]}
    out = rule["Output"]
    labels = [mu_label(nama, himp[key]) for key, nama, _ in VAR_INFO]
    with_x = [f"{mu_label(nama, himp[key])}[{nilai_var(key, nilai[key])}]" for key, nama, _ in VAR_INFO]
    vals = [angka(mu[key][himp[key]], 4) for key, _, _ in VAR_INFO]
    zmin, zmax = angka(dz.min_val, 0), angka(dz.max_val, 0)
    if out == "Layak":
        persamaan = f"(z − {zmin}) / ({zmax} − {zmin}) = {angka(alpha, 4)}"
    else:
        persamaan = f"({zmax} − z) / ({zmax} − {zmin}) = {angka(alpha, 4)}"
    mati = " off" if alpha <= 0 else ""
    html = (
        f'<div class="slide rule{mati}">'
        f'<div class="sl-h">Aturan {i}</div>'
        f'<div class="sl-if">R{i} : IF harga {esc(himp["harga"].lower())} AND jarak {esc(himp["jarak"].lower())} '
        f'AND fasilitas {esc(himp["fasilitas"].lower())} AND keamanan {esc(himp["keamanan"].lower())} '
        f'THEN kelayakan <span class="{"g" if out == "Layak" else "r"}">{esc(out.lower())}</span></div>'
        f"<div>α-predikat{i} = " + " ∩ ".join(labels) + "</div>"
        f"<div class='in'>= min(" + "; ".join(with_x) + ")</div>"
        f"<div class='in'>= min(" + "; ".join(vals) + f") = <b>{angka(alpha, 4)}</b></div>"
        f"<div>Untuk α-predikat{i} = {angka(alpha, 4)} pada himpunan kelayakan <b>{esc(out.upper())}</b></div>"
        f"<div class='in'>⇒ {persamaan}</div>"
        f"<div class='in'>⇒ <b class='zi'>z{i} = {angka(z_i, 2)}</b></div>"
        "</div>"
    )
    return html


def slide_defuzz(detail: List[Dict], skor: float):
    aktif = [r for r in detail if r["Alpha-Predikat"] > 0]
    if not aktif:
        html_block('<div class="slide">Tidak ada aturan aktif (Σα = 0), skor = 0.</div>')
        return
    sym_num = " + ".join(f"α{r['Rule'][1:]}·z{r['Rule'][1:]}" for r in aktif)
    sym_den = " + ".join(f"α{r['Rule'][1:]}" for r in aktif)
    num = " + ".join(f"{angka(r['Alpha-Predikat'], 4)} × {angka(r['z_i'], 2)}" for r in aktif)
    den = " + ".join(angka(r["Alpha-Predikat"], 4) for r in aktif)
    s_az = sum(r["Alpha * z_i"] for r in aktif)
    s_a = sum(r["Alpha-Predikat"] for r in aktif)
    html_block(
        '<div class="slide defz">'
        '<div class="sl-h">Penegasan (Defuzzy)</div>'
        f'<div class="frac"><span>z =</span><div><div class="nu">{sym_num}</div><div>{sym_den}</div></div></div>'
        f'<div class="frac"><span>&nbsp;&nbsp;=</span><div><div class="nu">{num}</div><div>{den}</div></div></div>'
        f'<div class="frac"><span>&nbsp;&nbsp;=</span><div><div class="nu">{angka(s_az, 4)}</div><div>{angka(s_a, 4)}</div></div>'
        f'<span>= <b class="zi">{angka(skor, 2)}</b></span></div>'
        f'<div class="sl-foot">Jadi skor kelayakan kos = {angka(skor, 2)} dari 100.</div>'
        "</div>"
    )


# ----------------------------------------------------------------------
# Grafik matplotlib (gaya cetak)
# ----------------------------------------------------------------------
def plot_membership_input(
    judul: str,
    satuan: str,
    domain: FuzzyDomain,
    label_turun: str,
    label_naik: str,
    nilai_input: float,
    mu_turun: float,
    mu_naik: float,
):
    """Kurva fungsi keanggotaan linear turun & naik beserta titik input."""
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    pad = (domain.max_val - domain.min_val) * 0.12
    xs = np.linspace(domain.min_val - pad, domain.max_val + pad, 300)
    y_turun = np.array([linear_turun(x, domain.min_val, domain.max_val) for x in xs])
    y_naik = np.array([linear_naik(x, domain.min_val, domain.max_val) for x in xs])

    ax.fill_between(xs, y_naik, color=INK, alpha=0.06, linewidth=0)
    ax.fill_between(xs, y_turun, facecolor="none", edgecolor=RED, hatch="////", linewidth=0, alpha=0.35)
    ax.plot(xs, y_turun, color=RED, linewidth=2.0, label=label_turun)
    ax.plot(xs, y_naik, color=INK, linewidth=2.0, label=label_naik)

    ax.axvline(nilai_input, color=INK, linestyle=(0, (2, 2)), linewidth=1.1)
    for mu_val, col in ((mu_turun, RED), (mu_naik, INK)):
        ax.scatter([nilai_input], [mu_val], s=46, facecolor=PAPER, edgecolor=col, linewidth=1.8, zorder=5)
        ax.annotate(f"{mu_val:.2f}", (nilai_input, mu_val), xytext=(6, 4), textcoords="offset points",
                    fontsize=7.5, color=col, fontweight="bold")

    if domain.max_val >= 100_000:
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e6:.1f}jt"))
    ax.set_title(f"{judul.upper()}  ·  {satuan}", fontsize=8.5, loc="left", color=INK, pad=8, fontweight="bold")
    ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("μ", fontsize=10, rotation=0, labelpad=10)
    ax.grid(axis="y", color=INK, alpha=0.12, linewidth=0.6)
    leg = ax.legend(fontsize=7.5, loc="center right", frameon=True, fancybox=False, edgecolor=INK)
    leg.get_frame().set_facecolor(PAPER)
    leg.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    return fig


def plot_membership_output(domain: FuzzyDomain, skor_akhir: float, detail=None):
    """Fungsi keanggotaan output monoton + posisi z_i aturan aktif."""
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    xs = np.linspace(domain.min_val, domain.max_val, 300)
    y_turun = [linear_turun(x, domain.min_val, domain.max_val) for x in xs]
    y_naik = [linear_naik(x, domain.min_val, domain.max_val) for x in xs]

    ax.plot(xs, y_turun, color=RED, linewidth=2.0, label="Kurang Layak")
    ax.plot(xs, y_naik, color=MOSS, linewidth=2.0, label="Layak")

    if detail:
        for r in detail:
            if r["Alpha-Predikat"] > 0:
                col = MOSS if r["Output"] == "Layak" else RED
                ax.vlines(r["z_i"], 0, r["Alpha-Predikat"], color=col, linewidth=1.0, alpha=0.7)
                ax.scatter([r["z_i"]], [r["Alpha-Predikat"]], s=14, color=col, zorder=4)

    ax.axvline(skor_akhir, color=INK, linewidth=2.2)
    ax.annotate(f"z* = {skor_akhir:.2f}", (skor_akhir, 1.06), xytext=(6, 0), textcoords="offset points",
                fontsize=8.5, fontweight="bold", color=INK, va="center")

    ax.set_title("OUTPUT · SKOR KELAYAKAN", fontsize=8.5, loc="left", fontweight="bold", pad=8)
    ax.set_xlabel("z", fontsize=9)
    ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.grid(axis="y", color=INK, alpha=0.12, linewidth=0.6)
    leg = ax.legend(fontsize=7.5, loc="center left", frameon=True, fancybox=False, edgecolor=INK)
    leg.get_frame().set_facecolor(PAPER)
    leg.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    return fig


def show_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
def build_sidebar(valid_df: pd.DataFrame):
    """Sidebar: sumber batas domain (otomatis dari data / manual) + ambang basis aturan."""
    st.sidebar.markdown("## Meja Redaksi")

    st.sidebar.markdown('<div class="sb-k">Batas domain himpunan</div>', unsafe_allow_html=True)
    mode = st.sidebar.radio(
        "Sumber batas domain",
        ["Default (500 rb–2,5 jt, 0,5–4 km, 1–5)", "Otomatis dari data (min–max)", "Manual"],
        label_visibility="collapsed",
        help="Seperti contoh kasus di materi: batas himpunan = nilai terkecil & terbesar pada data.",
    )

    if mode.startswith("Default"):
        domains = {k: DEFAULT_DOMAINS[k] for k in ("harga", "jarak", "fasilitas", "keamanan")}
    elif mode.startswith("Otomatis"):
        domains = {
            "harga": domain_dari_data(valid_df, "Harga (Rp)", DEFAULT_DOMAINS["harga"]),
            "jarak": domain_dari_data(valid_df, "Jarak (km)", DEFAULT_DOMAINS["jarak"]),
            "fasilitas": domain_dari_data(valid_df, "Fasilitas (1-5)", DEFAULT_DOMAINS["fasilitas"]),
            "keamanan": domain_dari_data(valid_df, "Keamanan (1-5)", DEFAULT_DOMAINS["keamanan"]),
        }
    else:
        with st.sidebar.expander("Atur batas manual", expanded=True):
            h_min = st.number_input("Harga Murah (Rp)", min_value=200_000, max_value=2_000_000, value=500_000, step=50_000)
            h_max = st.number_input("Harga Mahal (Rp)", min_value=h_min + 100_000, max_value=5_000_000, value=2_500_000, step=100_000)
            j_min = st.number_input("Jarak Dekat (km)", min_value=0.1, max_value=3.0, value=0.5, step=0.1)
            j_max = st.number_input("Jarak Jauh (km)", min_value=j_min + 0.5, max_value=15.0, value=4.0, step=0.5)
            f_min = st.number_input("Fasilitas Kurang (1–5)", min_value=1.0, max_value=4.0, value=1.0, step=0.5)
            f_max = st.number_input("Fasilitas Lengkap (1–5)", min_value=f_min + 0.5, max_value=5.0, value=5.0, step=0.5)
            k_min = st.number_input("Keamanan Kurang (1–5)", min_value=1.0, max_value=4.0, value=1.0, step=0.5)
            k_max = st.number_input("Keamanan Sangat Aman (1–5)", min_value=k_min + 0.5, max_value=5.0, value=5.0, step=0.5)
        domains = {
            "harga": FuzzyDomain(float(h_min), float(h_max)),
            "jarak": FuzzyDomain(float(j_min), float(j_max)),
            "fasilitas": FuzzyDomain(float(f_min), float(f_max)),
            "keamanan": FuzzyDomain(float(k_min), float(k_max)),
        }
    domains["kelayakan"] = DEFAULT_DOMAINS["kelayakan"]

    st.sidebar.markdown(
        '<table class="sb-dom">'
        f'<tr><td>Harga</td><td>{rupiah(domains["harga"].min_val)}</td><td>{rupiah(domains["harga"].max_val)}</td></tr>'
        f'<tr><td>Jarak</td><td>{angka(domains["jarak"].min_val, 1)} km</td><td>{angka(domains["jarak"].max_val, 1)} km</td></tr>'
        f'<tr><td>Fasilitas</td><td>{angka(domains["fasilitas"].min_val, 1)}</td><td>{angka(domains["fasilitas"].max_val, 1)}</td></tr>'
        f'<tr><td>Keamanan</td><td>{angka(domains["keamanan"].min_val, 1)}</td><td>{angka(domains["keamanan"].max_val, 1)}</td></tr>'
        '<tr><td>Kelayakan</td><td>0</td><td>100</td></tr>'
        "</table>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="sb-k">Basis aturan</div>', unsafe_allow_html=True)
    ambang = st.sidebar.select_slider(
        "Ambang bobot agar aturan = Layak",
        options=[0.5, 0.6, 0.7, 0.8],
        value=AMBANG_DEFAULT,
        format_func=lambda v: angka(v, 2),
        help="Bobot = jumlah bobot SAW dari kondisi positif (Murah 0,30 · Dekat 0,30 · Lengkap 0,20 · Sangat Aman 0,20).",
    )
    rules = generate_rules(ambang)

    st.sidebar.markdown(
        '<div class="sb-note"><div class="k">Cara kerja Tsukamoto</div><ol>'
        "<li><b>Fuzzifikasi</b>: nilai <i>crisp</i> diubah jadi derajat keanggotaan μ ∈ [0, 1].</li>"
        "<li><b>Inferensi</b>: 16 aturan dievaluasi dengan operator Zadeh <code>min</code> (α-predikat), lalu dicari z<sub>i</sub>.</li>"
        "<li><b>Defuzzifikasi</b>: rata-rata terbobot Σ(α<sub>i</sub>·z<sub>i</sub>) / Σα<sub>i</sub>.</li>"
        "</ol></div>",
        unsafe_allow_html=True,
    )
    return domains, ambang, rules


RULE_FMT = {"Alpha-Predikat": "{:.4f}", "z_i": "{:.2f}", "Alpha * z_i": "{:.4f}"}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    masthead()

    if "kos_df" not in st.session_state:
        st.session_state["kos_df"] = pd.DataFrame(DEFAULT_KOS_DATA)

    tab_rank, tab_detail, tab_sim, tab_rules = st.tabs(
        ["Halaman 1 · Peringkat", "Halaman 2 · Bedah Hitungan", "Halaman 3 · Simulasi", "Halaman 4 · Basis Aturan"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Data & Perangkingan
    # ------------------------------------------------------------------
    with tab_rank:
        col_left, col_right = st.columns([1.05, 1], gap="large")

        with col_left:
            section("01", "Daftar Iklan Kos", "data alternatif")
            html_block('<div class="note">Data awal dari Project 1 (SAW). Klik sel untuk mengubah, atau tambah baris di bawah tabel.</div>')
            edited_df = st.data_editor(
                st.session_state["kos_df"],
                num_rows="dynamic",
                use_container_width=True,
                column_config={
                    "Harga (Rp)": st.column_config.NumberColumn(min_value=100_000, max_value=10_000_000, step=50_000, format="Rp %d"),
                    "Jarak (km)": st.column_config.NumberColumn(min_value=0.0, max_value=20.0, step=0.1, format="%.1f km"),
                    "Fasilitas (1-5)": st.column_config.NumberColumn(min_value=1.0, max_value=5.0, step=0.5),
                    "Keamanan (1-5)": st.column_config.NumberColumn(min_value=1.0, max_value=5.0, step=0.5),
                },
                key="editor_kos",
            )
            st.session_state["kos_df"] = edited_df

            if st.button("↺ Kembalikan 4 kos awal"):
                st.session_state["kos_df"] = pd.DataFrame(DEFAULT_KOS_DATA)
                st.rerun()

        valid_df = edited_df.dropna(subset=["Nama Kos", "Harga (Rp)", "Jarak (km)", "Fasilitas (1-5)", "Keamanan (1-5)"]).copy()
        if "Kode" not in valid_df.columns:
            valid_df["Kode"] = "-"
        valid_df["Kode"] = valid_df["Kode"].fillna("-").astype(str)
        valid_df = valid_df.reset_index(drop=True)

        # Sidebar dibangun SETELAH data dibaca, agar domain otomatis ikut data terbaru
        domains, ambang, rules = build_sidebar(valid_df)

        if valid_df.empty:
            st.warning("Masukkan minimal 1 data kos yang lengkap untuk dihitung.")
            return

        hasil_rows = []
        for _, row in valid_df.iterrows():
            _, _, skor, kategori = inferensi_dan_defuzzifikasi(
                harga=float(row["Harga (Rp)"]),
                jarak=float(row["Jarak (km)"]),
                fasilitas=float(row["Fasilitas (1-5)"]),
                keamanan=float(row["Keamanan (1-5)"]),
                domains=domains,
                rules=rules,
            )
            hasil_rows.append(
                {
                    "Kode": row["Kode"],
                    "Nama Kos": row["Nama Kos"],
                    "Harga (Rp)": float(row["Harga (Rp)"]),
                    "Jarak (km)": float(row["Jarak (km)"]),
                    "Fasilitas": float(row["Fasilitas (1-5)"]),
                    "Keamanan": float(row["Keamanan (1-5)"]),
                    "Skor Kelayakan": round(skor, 2),
                    "Kategori": kategori,
                }
            )

        df_hasil = pd.DataFrame(hasil_rows).sort_values("Skor Kelayakan", ascending=False).reset_index(drop=True)
        df_hasil.insert(0, "Peringkat", range(1, len(df_hasil) + 1))

        with col_right:
            section("02", "Berita Utama", "hasil tsukamoto")
            runner = df_hasil.iloc[1]["Skor Kelayakan"] if len(df_hasil) > 1 else None
            winner_clip(df_hasil.iloc[0], runner)

        section("03", "Papan Peringkat", f"{len(df_hasil)} kos dinilai · ambang {angka(ambang, 2)}")
        ledger(df_hasil)

        with st.expander("Lihat sebagai tabel"):
            st.dataframe(
                df_hasil.style.format({"Harga (Rp)": "Rp {:,.0f}", "Jarak (km)": "{:.1f}", "Skor Kelayakan": "{:.2f}"}),
                use_container_width=True,
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 2: Detail Perhitungan Step-by-Step (format slide materi)
    # ------------------------------------------------------------------
    with tab_detail:
        pilihan_list = [f"{r['Kode']} — {r['Nama Kos']}" for _, r in valid_df.iterrows()]
        cA, _ = st.columns([1, 1.4])
        with cA:
            idx_pilih = st.selectbox(
                "Pilih kos yang mau dibedah",
                range(len(pilihan_list)),
                format_func=lambda i: pilihan_list[i],
            )
        row_pilih = valid_df.iloc[idx_pilih]
        pilihan = pilihan_list[idx_pilih]

        nilai = {
            "harga": float(row_pilih["Harga (Rp)"]),
            "jarak": float(row_pilih["Jarak (km)"]),
            "fasilitas": float(row_pilih["Fasilitas (1-5)"]),
            "keamanan": float(row_pilih["Keamanan (1-5)"]),
        }
        h_val, j_val, f_val, k_val = nilai["harga"], nilai["jarak"], nilai["fasilitas"], nilai["keamanan"]

        mu, detail_aturan, skor_akhir, kategori = inferensi_dan_defuzzifikasi(
            h_val, j_val, f_val, k_val, domains=domains, rules=rules
        )

        # Langkah 1
        section("Langkah 1", "Fuzzifikasi", "derajat keanggotaan")
        fuzz_cards(mu, h_val, j_val, f_val, k_val)
        html_block('<div class="note">Rumus derajat keanggotaan tiap himpunan:</div>')
        slide_fuzzifikasi(mu, nilai, domains)

        with st.expander("Grafik fungsi keanggotaan input"):
            g1, g2 = st.columns(2)
            with g1:
                show_fig(plot_membership_input("Harga Sewa", "Rp/bulan", domains["harga"], "Murah", "Mahal", h_val, mu["harga"]["Murah"], mu["harga"]["Mahal"]))
                show_fig(plot_membership_input("Fasilitas", "skala 1–5", domains["fasilitas"], "Kurang", "Lengkap", f_val, mu["fasilitas"]["Kurang"], mu["fasilitas"]["Lengkap"]))
            with g2:
                show_fig(plot_membership_input("Jarak ke Kampus", "km", domains["jarak"], "Dekat", "Jauh", j_val, mu["jarak"]["Dekat"], mu["jarak"]["Jauh"]))
                show_fig(plot_membership_input("Keamanan", "skala 1–5", domains["keamanan"], "Kurang Aman", "Sangat Aman", k_val, mu["keamanan"]["Kurang Aman"], mu["keamanan"]["Sangat Aman"]))

        # Langkah 2
        df_aturan = pd.DataFrame(detail_aturan)
        n_aktif = int((df_aturan["Alpha-Predikat"] > 0).sum())
        section("Langkah 2", "Inferensi", f"{n_aktif} dari {len(df_aturan)} aturan menyala")
        html_block('<div class="note">Evaluasi aturan dengan operator Zadeh (min) untuk mendapat α-predikat, lalu tentukan z.</div>')
        hanya_aktif = st.checkbox("Tampilkan hanya aturan aktif (α > 0)", value=True)

        kartu = []
        for rule, d in zip(rules, detail_aturan):
            if hanya_aktif and d["Alpha-Predikat"] <= 0:
                continue
            kartu.append(slide_aturan(rule, mu, nilai, domains["kelayakan"], d["Alpha-Predikat"], d["z_i"]))
        html_block('<div class="slgrid">' + "".join(kartu) + "</div>")

        with st.expander("Ringkasan dalam tabel"):
            df_tampil = df_aturan[df_aturan["Alpha-Predikat"] > 0].copy() if hanya_aktif else df_aturan.copy()
            st.dataframe(df_tampil.style.format(RULE_FMT), use_container_width=True, hide_index=True)

        # Langkah 3
        section("Langkah 3", "Defuzzifikasi", "rata-rata terbobot")
        col_def1, col_def2 = st.columns([1.15, 1], gap="large")
        with col_def1:
            slide_defuzz(detail_aturan, skor_akhir)
            html_block(f'<div class="note">Hasil akhir untuk {esc(pilihan)}:</div>')
            score_ruler(skor_akhir, kategori)
        with col_def2:
            show_fig(plot_membership_output(domains["kelayakan"], skor_akhir, detail_aturan))
            html_block('<div class="note">Garis tipis = posisi z<sub>i</sub> tiap aturan aktif, tingginya = α. Garis tebal = hasil akhir.</div>')

    # ------------------------------------------------------------------
    # TAB 3: Simulasi Input Custom
    # ------------------------------------------------------------------
    with tab_sim:
        section("Simulasi", "Pasang Iklan Kos Fiktif", "geser & lihat skornya")
        html_block('<div class="note">Cocok buat demo presentasi: ubah satu kriteria, lihat bagaimana skornya bergeser.</div>')

        left, right = st.columns([1, 1.15], gap="large")
        with left:
            s_harga = st.slider("Harga sewa per bulan (Rp)", 300_000, 3_000_000, 1_000_000, step=50_000)
            s_jarak = st.slider("Jarak ke kampus (km)", 0.1, 6.0, 1.5, step=0.1)
            s_fasilitas = st.slider("Fasilitas · 1 dasar · 3 +WiFi · 5 +AC", 1.0, 5.0, 4.0, step=0.5)
            s_keamanan = st.slider("Keamanan · 1 tanpa CCTV · 3 CCTV · 5 +penjaga", 1.0, 5.0, 4.0, step=0.5)

        mu_s, detail_s, skor_s, kat_s = inferensi_dan_defuzzifikasi(
            float(s_harga), float(s_jarak), float(s_fasilitas), float(s_keamanan), domains=domains, rules=rules
        )
        aktif_count = sum(1 for r in detail_s if r["Alpha-Predikat"] > 0)

        with right:
            score_ruler(skor_s, kat_s)
            html_block(
                f'<div class="note">{rupiah(s_harga)} · {s_jarak:.1f} km · fasilitas {s_fasilitas:g} · '
                f'keamanan {s_keamanan:g} — {aktif_count} dari {len(detail_s)} aturan aktif.</div>'
            )

        gc, _ = st.columns([1.3, 1])
        with gc:
            show_fig(plot_membership_output(domains["kelayakan"], skor_s, detail_s))

        with st.expander("Rincian perhitungan simulasi ini"):
            nilai_s = {"harga": float(s_harga), "jarak": float(s_jarak), "fasilitas": float(s_fasilitas), "keamanan": float(s_keamanan)}
            kartu_s = [
                slide_aturan(rule, mu_s, nilai_s, domains["kelayakan"], d["Alpha-Predikat"], d["z_i"])
                for rule, d in zip(rules, detail_s)
                if d["Alpha-Predikat"] > 0
            ]
            html_block('<div class="slgrid">' + "".join(kartu_s) + "</div>")
            slide_defuzz(detail_s, skor_s)

    # ------------------------------------------------------------------
    # TAB 4: Basis Aturan
    # ------------------------------------------------------------------
    with tab_rules:
        n_layak = sum(1 for r in rules if r["Output"] == "Layak")
        section("Arsip", "16 Aturan Fuzzy", f"{n_layak} layak · {len(rules) - n_layak} kurang layak")
        html_block(
            '<div class="note">Konsekuen ditentukan dari bobot Project 1: Harga & Jarak 0,30, Fasilitas & Keamanan 0,20. '
            f'Jika total bobot kondisi positif ≥ {angka(ambang, 2)} → Layak, selain itu Kurang Layak. '
            'Teks merah = kondisi negatif. Ambang bisa diubah di sidebar.</div>'
        )
        rule_cards(rules)

    html_block(
        '<div class="colophon"><span>Warta Kos · Sistem Pendukung Keputusan</span>'
        "<span>Dicetak dengan Streamlit & logika samar</span></div>"
    )


if __name__ == "__main__":
    main()
