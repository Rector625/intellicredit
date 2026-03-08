# ============================================
# app_new.py — IntelliCredit Main Application
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os
import base64

# ── Page Config ──────────────────────────────
st.set_page_config(
    page_title="IntelliCredit — AI Credit Appraisal",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F8FAFC; }
    .main-header {
        background: linear-gradient(135deg, #0A2647 0%, #0D9488 100%);
        padding: 2rem; border-radius: 12px;
        text-align: center; margin-bottom: 2rem; color: white;
    }
    .decision-approved {
        background: #DCFCE7; border: 2px solid #16A34A;
        border-radius: 10px; padding: 1.5rem; text-align: center;
    }
    .decision-rejected {
        background: #FEE2E2; border: 2px solid #DC2626;
        border-radius: 10px; padding: 1.5rem; text-align: center;
    }
    .section-title {
        background: #0A2647; color: white;
        padding: 0.5rem 1rem; border-radius: 6px;
        font-weight: bold; margin: 1rem 0 0.5rem 0;
    }
    .ic-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border: 1px solid #E2E8F0;
        margin-bottom: 0.5rem;
    }
    .ic-metric {
        background: white;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border: 1px solid #E2E8F0;
        border-top: 3px solid #0A2647;
        text-align: center;
    }
    .ic-metric .label { font-size: 11px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.8px; }
    .ic-metric .value { font-size: 1.6rem; font-weight: 700; color: #0A2647; }
    .ic-metric .sub   { font-size: 11px; color: #94A3B8; margin-top: 2px; }
    .ic-section {
        display: flex; align-items: center; gap: 10px;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #E2E8F0;
    }
    .ic-section h3 { margin: 0 !important; color: #0A2647 !important; font-size: 1rem !important; font-weight: 700 !important; }
    .ic-section .dot { width: 8px; height: 8px; background: #DC2626; border-radius: 50%; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================
# Chart Theme
# ============================================

CHART_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='sans-serif', color='#1A202C'),
    margin=dict(t=40, b=30, l=30, r=30)
)


# ============================================
# Module Loaders
# ============================================

@st.cache_resource
def load_model():
    from ml_model_new import predict_loan, get_feature_importance, get_model_accuracy
    return predict_loan, get_feature_importance, get_model_accuracy

def load_advanced():
    from advanced_analysis import run_advanced_analysis
    return run_advanced_analysis

@st.cache_resource
def load_research():
    from research import research_company
    return research_company

@st.cache_resource
def load_cam():
    from cam_generator_new import generate_cam
    return generate_cam


# ============================================
# Session State
# ============================================

for key, default in [
    ('ml_result',       None),
    ('research_result', None),
    ('advanced_result', None),
    ('company_name',    None),
    ('cam_file',        None),
    ('analysis_done',   False),
    ('officer_notes',   ''),
    ('demo',            None),
    ('form_inputs',     {}),
    ('scenario_result', None),
    ('ingestor_result', None),
    ('extracted_fields',{}),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ============================================
# Demo Data
# ============================================

DEMO_DATA = {
    'tata': {
        'company_name':     'Tata Steel',
        'sector':           'manufacturing',
        'gst_mismatch':     5.2,
        'litigation':       0,
        'factory_util':     82.0,
        'ebitda':           12000.0,
        'revenue':          80000.0,
        'collateral_ratio': 2.1,
        'od_frequency':     3.0,
        'debt_to_equity':   1.4,
        'current_ratio':    1.9,
        'cibil_rank':       2,
        'pledge_pct':       0.0,
        'total_assets':     150000.0,
        'debt':             45000.0,
    },
    'construction': {
        'company_name':     'Skyline Builders Pvt Ltd',
        'sector':           'construction',
        'gst_mismatch':     28.5,
        'litigation':       4,
        'factory_util':     35.0,
        'ebitda':           800.0,
        'revenue':          5000.0,
        'collateral_ratio': 0.8,
        'od_frequency':     32.0,
        'debt_to_equity':   3.8,
        'current_ratio':    0.7,
        'cibil_rank':       8,
        'pledge_pct':       65.0,
        'total_assets':     8000.0,
        'debt':             6500.0,
    },
    'textile': {
        'company_name':     'Sunrise Textiles Ltd',
        'sector':           'textiles',
        'gst_mismatch':     14.0,
        'litigation':       1,
        'factory_util':     58.0,
        'ebitda':           2200.0,
        'revenue':          15000.0,
        'collateral_ratio': 1.3,
        'od_frequency':     18.0,
        'debt_to_equity':   2.1,
        'current_ratio':    1.2,
        'cibil_rank':       5,
        'pledge_pct':       22.0,
        'total_assets':     20000.0,
        'debt':             12000.0,
    },
    'nbfc': {
        'company_name':     'CapFirst Finance Ltd',
        'sector':           'nbfc',
        'gst_mismatch':     8.0,
        'litigation':       1,
        'factory_util':     75.0,
        'ebitda':           3500.0,
        'revenue':          12000.0,
        'collateral_ratio': 1.6,
        'od_frequency':     12.0,
        'debt_to_equity':   3.2,
        'current_ratio':    1.4,
        'cibil_rank':       4,
        'pledge_pct':       15.0,
        'total_assets':     35000.0,
        'debt':             28000.0,
    }
}


# ============================================
# Helper Functions
# ============================================

def score_color(score):
    if score >= 75: return "#16A34A"
    if score >= 60: return "#F59E0B"
    if score >= 40: return "#EA580C"
    return "#DC2626"

def score_gauge(score, title="Credit Score"):
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = score,
        title = {'text': title, 'font': {'size': 14}},
        number= {'font': {'size': 36, 'color': score_color(score)}},
        gauge = {
            'axis':  {'range': [0, 100]},
            'bar':   {'color': score_color(score)},
            'steps': [
                {'range': [0,  40], 'color': '#FEE2E2'},
                {'range': [40, 60], 'color': '#FEF9C3'},
                {'range': [60, 75], 'color': '#FEF3C7'},
                {'range': [75,100], 'color': '#DCFCE7'},
            ],
            'threshold': {
                'line':      {'color': '#0A2647', 'width': 4},
                'thickness': 0.75,
                'value':     score
            }
        }
    ))
    fig.update_layout(height=260, **CHART_THEME)
    return fig

def five_cs_radar(five_cs):
    categories = ['Character','Capacity','Capital','Collateral','Conditions']
    values     = [
        five_cs['character']['score'],
        five_cs['capacity']['score'],
        five_cs['capital']['score'],
        five_cs['collateral']['score'],
        five_cs['conditions']['score'],
    ]
    fig = go.Figure(go.Scatterpolar(
        r         = values + [values[0]],
        theta     = categories + [categories[0]],
        fill      = 'toself',
        line      = dict(color='#0A2647', width=2.5),
        fillcolor = 'rgba(10,38,71,0.12)',
        marker    = dict(size=6, color='#DC2626')
    ))
    fig.update_layout(
        polar  = dict(radialaxis=dict(visible=True, range=[0,100], gridcolor='#E2E8F0')),
        height = 320,
        title  = dict(text="Five Cs Radar", font=dict(size=13)),
        **CHART_THEME
    )
    return fig

def shap_bar_chart(shap_values):
    data     = sorted(shap_values[:8], key=lambda x: x['impact'])
    features = [s['feature'] for s in data]
    impacts  = [s['impact']  for s in data]
    colors   = ['#16A34A' if i > 0 else '#DC2626' for i in impacts]
    fig = go.Figure(go.Bar(
        x            = impacts,
        y            = features,
        orientation  = 'h',
        marker       = dict(color=colors, line=dict(width=0)),
        text         = [f"{i:+.3f}" for i in impacts],
        textposition = 'outside'
    ))
    fig.update_layout(
        title  = dict(text="SHAP Feature Impact", font=dict(size=13)),
        xaxis  = dict(title="Impact on Approval", zeroline=True, zerolinecolor='#E2E8F0', gridcolor='#F1F5F9'),
        yaxis  = dict(gridcolor='#F1F5F9'),
        height = 320,
        **CHART_THEME
    )
    return fig

def interest_waterfall(interest):
    if not interest: return None
    fig = go.Figure(go.Waterfall(
        orientation  = "v",
        measure      = ["absolute", "relative", "relative", "total"],
        x            = ["RBI Repo Rate", "Risk Premium", "Sector Premium", "Final Rate"],
        y            = [interest['base_rate'], interest['risk_premium'],
                        interest['sector_premium'], 0],
        text         = [f"{interest['base_rate']}%",
                        f"+{interest['risk_premium']}%",
                        f"+{interest['sector_premium']}%" if interest['sector_premium'] >= 0 else f"{interest['sector_premium']}%",
                        f"{interest['final_rate']}%"],
        textposition = "outside",
        connector    = {"line": {"color": "#E2E8F0"}},
        increasing   = {"marker": {"color": "#DC2626"}},
        decreasing   = {"marker": {"color": "#16A34A"}},
        totals       = {"marker": {"color": "#0A2647"}},
    ))
    fig.update_layout(
        title  = dict(text="Interest Rate Breakdown", font=dict(size=13)),
        yaxis  = dict(title="Rate %", gridcolor='#F1F5F9'),
        height = 300,
        **CHART_THEME
    )
    return fig

def loan_limit_bar(loan_limit):
    if not loan_limit: return None
    fig = go.Figure(go.Bar(
        x            = ['EBITDA Method', 'Collateral Method', 'Recommended'],
        y            = [loan_limit['ebitda_based'], loan_limit['collateral_based'], loan_limit['recommended']],
        marker       = dict(color=['#2452A0', '#6B8FD4', '#0A2647'], line=dict(width=0)),
        text         = [f"₹{v:.0f}Cr" for v in [loan_limit['ebitda_based'], loan_limit['collateral_based'], loan_limit['recommended']]],
        textposition = 'outside'
    ))
    fig.update_layout(
        title  = dict(text="Loan Limit Calculation", font=dict(size=13)),
        yaxis  = dict(title="₹ Crores", gridcolor='#F1F5F9'),
        height = 280,
        **CHART_THEME
    )
    return fig

def sentiment_donut(pos, neg, neu):
    fig = go.Figure(go.Pie(
        labels    = ['Positive', 'Negative', 'Neutral'],
        values    = [max(pos, 0.01), max(neg, 0.01), max(neu, 0.01)],
        hole      = 0.65,
        marker    = dict(colors=['#16A34A', '#DC2626', '#64748B'],
                         line=dict(color='white', width=2)),
        textinfo  = 'label+percent',
        textfont  = dict(size=11)
    ))
    fig.update_layout(
        title      = dict(text="News Sentiment", font=dict(size=13)),
        height     = 280,
        showlegend = False,
        **CHART_THEME
    )
    return fig

def peer_comparison_bar(peers):
    if not peers: return None
    metrics  = [c['metric']  for c in peers['comparisons']]
    company  = []
    industry = []
    for c in peers['comparisons']:
        try:    company.append(float(c['company'].replace('%','').replace('x','')))
        except: company.append(0)
        try:    industry.append(float(c['industry'].replace('%','').replace('x','')))
        except: industry.append(0)

    fig = go.Figure()
    fig.add_trace(go.Bar(name='Company',  x=metrics, y=company,  marker_color='#0A2647',
                         text=[f"{v:.1f}" for v in company],  textposition='outside'))
    fig.add_trace(go.Bar(name='Industry', x=metrics, y=industry, marker_color='#DC2626',
                         text=[f"{v:.1f}" for v in industry], textposition='outside'))
    fig.update_layout(
        barmode = 'group',
        title   = dict(text="Company vs Industry Benchmarks", font=dict(size=13)),
        yaxis   = dict(gridcolor='#F1F5F9'),
        legend  = dict(orientation='h', y=1.1),
        height  = 320,
        **CHART_THEME
    )
    return fig

def esg_radar(esg):
    if not esg: return None
    fig = go.Figure(go.Scatterpolar(
        r     = [esg['E_score'], esg['S_score'], esg['G_score'], esg['E_score']],
        theta = ['Environmental', 'Social', 'Governance', 'Environmental'],
        fill  = 'toself',
        fillcolor = 'rgba(192,57,43,0.15)',
        line  = dict(color='#DC2626', width=2.5),
        name  = 'ESG Risk'
    ))
    fig.update_layout(
        polar  = dict(radialaxis=dict(visible=True, range=[0,100], gridcolor='#E2E8F0')),
        height = 280,
        title  = dict(text="ESG Risk Profile (Higher = More Risk)", font=dict(size=13)),
        **CHART_THEME
    )
    return fig

def get_pdf_download_link(filename):
    with open(filename, 'rb') as f:
        pdf_data = f.read()
    b64      = base64.b64encode(pdf_data).decode()
    basename = os.path.basename(filename)
    return (
        f'<a href="data:application/pdf;base64,{b64}" '
        f'download="{basename}" '
        f'style="display:inline-block;padding:0.75rem 2rem;'
        f'background:#0A2647;color:white;border-radius:8px;'
        f'text-decoration:none;font-weight:bold;font-size:16px;">'
        f'📥 Download CAM PDF</a>'
    )


# ============================================
# Sidebar
# ============================================

with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.2rem 1rem;
                background:linear-gradient(135deg,#0A2647,#0D9488);
                border-radius:10px;color:white;margin-bottom:1rem;'>
        <div style='font-size:2rem;'>🏦</div>
        <div style='font-size:1.3rem;font-weight:700;'>IntelliCredit</div>
        <div style='font-size:11px;opacity:0.7;'>AI Credit Appraisal System</div>
        <div style='font-size:10px;opacity:0.6;'>Vivriti Capital Hackathon 2026</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**📋 Quick Demo**")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("✅ Tata Steel",   use_container_width=True): st.session_state.demo = 'tata'
        if st.button("⚠️ Textiles",     use_container_width=True): st.session_state.demo = 'textile'
    with c2:
        if st.button("❌ Construction", use_container_width=True): st.session_state.demo = 'construction'
        if st.button("🟡 NBFC",         use_container_width=True): st.session_state.demo = 'nbfc'

    st.markdown("---")
    st.markdown("**📊 Model Stats**")
    try:
        _, get_fi, get_acc = load_model()
        st.metric("Accuracy",  f"{get_acc()*100:.1f}%")
        st.metric("Algorithm", "RandomForest")
        st.metric("Samples",   "5,000")
        st.metric("Features",  "8 + SHAP")
    except:
        st.info("Loading...")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:11px;color:#6B7280;line-height:1.8;'>
    📁 Document Intelligence (OCR)<br>
    🤖 ML + SHAP Explainability<br>
    📊 Five Cs Framework<br>
    🔍 BSE · RBI · IBBI · MCA<br>
    📐 Altman Z-Score<br>
    🌱 ESG Risk Scoring<br>
    ⚠️ Early Warning System<br>
    🎲 5-Scenario Stress Test<br>
    📄 Professional CAM PDF
    </div>
    """, unsafe_allow_html=True)


# ============================================
# Main Header
# ============================================

st.markdown("""
<div class='main-header'>
    <h1 style='margin:0;font-size:2.2rem;'>🏦 IntelliCredit</h1>
    <h3 style='margin:0.3rem 0 0 0;font-size:1.1rem;font-weight:400;'>
        Next-Gen Corporate Credit Appraisal System
    </h3>
    <p style='margin:0.5rem 0 0 0;font-size:13px;opacity:0.85;'>
        AI-Powered · SHAP Explainable · Five Cs Framework · India-Specific Intelligence
    </p>
    <p style='margin:0.3rem 0 0 0;font-size:11px;opacity:0.7;'>
        Vivriti Capital National AI/ML Hackathon 2026 · IIT Hyderabad
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================
# Tabs
# ============================================

tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📁  Document Intelligence",
    "📋  Company Input",
    "🤖  ML Decision",
    "🔍  Research",
    "📊  Advanced",
    "🎲  Stress Test",
    "📄  CAM Report"
])


# ============================================
# TAB 0 — DOCUMENT INTELLIGENCE
# ============================================

with tab0:
    st.markdown("<div class='ic-section'><div class='dot'></div><h3>Document Intelligence Engine</h3></div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='ic-card' style='border-left:4px solid #0A2647;margin-bottom:1.5rem;'>
        Upload financial documents in any format — PDFs, CSVs, scanned images, handwritten notes.
        The engine uses <b>OCR + Gemini AI</b> to extract key financial data, detect fraud signals,
        and auto-populate the credit form. Covers all three document types from RBI's credit assessment framework.
    </div>
    """, unsafe_allow_html=True)

    # Upload section
    st.markdown("<div class='ic-section'><div class='dot'></div><h3>Upload Documents</h3></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style='font-size:12px;font-weight:600;color:#0A2647;margin-bottom:6px;'>
            📄 Annual Report / Financials (PDF)
        </div>
        <div style='font-size:11px;color:#64748B;margin-bottom:8px;'>
            Extracts: Revenue · EBITDA · Debt · Auditor flags · Contingent liabilities
        </div>
        """, unsafe_allow_html=True)
        pdf_file = st.file_uploader("Annual Report PDF", type=['pdf'], key='pdf_upload', label_visibility='collapsed')

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        st.markdown("""
        <div style='font-size:12px;font-weight:600;color:#0A2647;margin-bottom:6px;'>
            📊 GST Returns (CSV)
        </div>
        <div style='font-size:11px;color:#64748B;margin-bottom:8px;'>
            Extracts: Monthly sales · Spike detection · GSTR-3B vs 2A reconciliation
        </div>
        """, unsafe_allow_html=True)
        gst_file = st.file_uploader("GST CSV", type=['csv'], key='gst_upload', label_visibility='collapsed')

    with col2:
        st.markdown("""
        <div style='font-size:12px;font-weight:600;color:#0A2647;margin-bottom:6px;'>
            🏦 Bank Statement (CSV or PDF)
        </div>
        <div style='font-size:11px;color:#64748B;margin-bottom:8px;'>
            Extracts: OD frequency · Round-tripping · Cash flow patterns · Avg balance
        </div>
        """, unsafe_allow_html=True)
        bank_file = st.file_uploader("Bank Statement", type=['csv','pdf'], key='bank_upload', label_visibility='collapsed')

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        st.markdown("""
        <div style='font-size:12px;font-weight:600;color:#0A2647;margin-bottom:6px;'>
            🖊️ Handwritten / Scanned Document (Image)
        </div>
        <div style='font-size:11px;color:#64748B;margin-bottom:8px;'>
            OCR engine reads messy handwriting, scanned PDFs, site visit notes, factory reports
        </div>
        """, unsafe_allow_html=True)
        image_file = st.file_uploader("Scanned Image", type=['png','jpg','jpeg'], key='img_upload', label_visibility='collapsed')

    # GST Reconciliation inputs
    st.markdown("<div class='ic-section'><div class='dot'></div><h3>GSTR-2A vs GSTR-3B Reconciliation</h3></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:12px;color:#64748B;margin-bottom:10px;'>
        India's #1 fraud detection signal — enter figures from GST portal to detect circular trading or ITC manipulation
    </div>
    """, unsafe_allow_html=True)

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        gstr3b_val = st.number_input("GSTR-3B Sales Declared (₹ Cr)", min_value=0.0, step=10.0, value=0.0, key='gstr3b')
    with rc2:
        gstr2a_val = st.number_input("GSTR-2A Supplier Reported (₹ Cr)", min_value=0.0, step=10.0, value=0.0, key='gstr2a')
    with rc3:
        cibil_doc  = st.number_input("CIBIL CMR Rank from Report (1-10)", min_value=1, max_value=10, value=3, key='cibil_doc')

    # Analyze button
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    run_ingestor = st.button("🔍 Extract & Analyze All Documents", type="primary", use_container_width=True)

    if run_ingestor:
        any_input = any([pdf_file, gst_file, bank_file, image_file, gstr3b_val > 0])
        if not any_input:
            st.warning("Please upload at least one document or enter GST figures.")
        else:
            with st.spinner("🤖 Running Document Intelligence Engine..."):
                try:
                    from ingestor import (
                        extract_pdf_text, extract_text_ocr,
                        process_gst_file, reconcile_gst,
                        process_bank_statement, parse_cibil_score,
                        analyze_document_with_gemini
                    )
                    import tempfile, os

                    results  = {}
                    all_text = ""
                    progress = st.progress(0)

                    # PDF
                    if pdf_file:
                        st.info("📄 Reading PDF...")
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
                            tmp.write(pdf_file.read())
                            tmp_path = tmp.name
                        pdf_res = extract_pdf_text(tmp_path)
                        results['pdf'] = pdf_res
                        if pdf_res['success']:
                            all_text += pdf_res['text']
                        os.unlink(tmp_path)
                    progress.progress(20)

                    # Image OCR
                    if image_file:
                        st.info("🖊️ Running OCR on scanned document...")
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                            tmp.write(image_file.read())
                            tmp_path = tmp.name
                        ocr_res = extract_text_ocr(tmp_path)
                        results['ocr'] = ocr_res
                        if ocr_res['success']:
                            all_text += ocr_res['text']
                        os.unlink(tmp_path)
                    progress.progress(40)

                    # GST CSV
                    if gst_file:
                        st.info("📊 Processing GST data...")
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp:
                            tmp.write(gst_file.read())
                            tmp_path = tmp.name
                        gst_res = process_gst_file(tmp_path)
                        results['gst'] = gst_res
                        os.unlink(tmp_path)
                    progress.progress(55)

                    # Bank statement
                    if bank_file:
                        st.info("🏦 Analyzing bank statement...")
                        suffix = '.pdf' if bank_file.name.endswith('.pdf') else '.csv'
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(bank_file.read())
                            tmp_path = tmp.name
                        if suffix == '.csv':
                            bank_res = process_bank_statement(tmp_path)
                        else:
                            bank_pdf = extract_pdf_text(tmp_path)
                            bank_res = {'success': bank_pdf['success'],
                                       'text_extracted': bank_pdf.get('length', 0),
                                       'note': 'PDF bank statement — text extracted for AI analysis'}
                            if bank_pdf['success']:
                                all_text += bank_pdf['text']
                        results['bank'] = bank_res
                        os.unlink(tmp_path)
                    progress.progress(70)

                    # GST reconciliation
                    if gstr3b_val > 0 and gstr2a_val > 0:
                        recon = reconcile_gst(gstr3b_val, gstr2a_val)
                        results['gst_recon'] = recon
                    progress.progress(80)

                    # CIBIL
                    results['cibil'] = parse_cibil_score(cibil_doc)
                    progress.progress(88)

                    # Gemini AI analysis
                    if all_text:
                        st.info("🤖 Running Gemini AI document analysis...")
                        ai_res = analyze_document_with_gemini(all_text)
                        results['ai_analysis'] = ai_res
                    progress.progress(100)

                    st.session_state.ingestor_result = results

                    # Auto-populate extracted fields
                    extracted = {}
                    if results.get('gst_recon'):
                        extracted['gst_mismatch'] = results['gst_recon']['mismatch_pct']
                    if results.get('bank', {}).get('od_frequency'):
                        extracted['od_frequency'] = results['bank']['od_frequency']
                    if results.get('gst', {}).get('total_sales'):
                        extracted['revenue_hint'] = results['gst']['total_sales']
                    st.session_state.extracted_fields = extracted

                    st.success("✅ Document Intelligence complete!")

                except Exception as e:
                    st.error(f"Ingestor error: {e}")

    # ── Display Results ───────────────────────────
    res = st.session_state.get('ingestor_result')
    if res:
        st.markdown("<div class='ic-section'><div class='dot'></div><h3>Extraction Results</h3></div>", unsafe_allow_html=True)

        # Summary pills
        pills = []
        if res.get('pdf',    {}).get('success'): pills.append(('📄 PDF Read',      '#16A34A', f"{res['pdf'].get('pages','?')} pages · {res['pdf'].get('length',0):,} chars"))
        if res.get('ocr',    {}).get('success'): pills.append(('🖊️ OCR Complete',  '#0D9488', f"{res['ocr'].get('word_count',0):,} words extracted"))
        if res.get('gst',    {}).get('success'): pills.append(('📊 GST Processed', '#2452A0', f"{res['gst'].get('rows',0)} rows"))
        if res.get('bank',   {}).get('success'): pills.append(('🏦 Bank Analyzed', '#6B21A8', f"{res['bank'].get('rows',0)} transactions"))
        if res.get('cibil'):                      pills.append(('📋 CIBIL Parsed',  '#C05621', f"Rank {cibil_doc} · {res['cibil']['rating']}"))

        pill_html = ""
        for label, color, sub in pills:
            pill_html += f"""
            <div style='display:inline-block;background:{color}18;border:1px solid {color};
                        border-radius:20px;padding:6px 14px;margin:4px;'>
                <span style='color:{color};font-weight:700;font-size:12px;'>{label}</span>
                <span style='color:#64748B;font-size:11px;margin-left:6px;'>{sub}</span>
            </div>"""
        if pill_html:
            st.markdown(f"<div style='margin-bottom:1rem;'>{pill_html}</div>", unsafe_allow_html=True)

        # GST Reconciliation result
        if res.get('gst_recon'):
            recon = res['gst_recon']
            rc    = '#DC2626' if recon['risk'] == 'HIGH' else '#F59E0B' if recon['risk'] == 'MODERATE' else '#16A34A'
            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid {rc};'>
                <div style='font-weight:700;font-size:14px;color:{rc};margin-bottom:8px;'>
                    🔍 GSTR-2A vs GSTR-3B Reconciliation
                </div>
                <div style='display:flex;gap:2rem;flex-wrap:wrap;margin-bottom:10px;'>
                    <div><span style='font-size:11px;color:#64748B;'>GSTR-3B Declared</span><br>
                         <span style='font-weight:700;'>₹{recon['gstr3b_sales']} Cr</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>GSTR-2A Reported</span><br>
                         <span style='font-weight:700;'>₹{recon['gstr2a_purchases']} Cr</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>Mismatch</span><br>
                         <span style='font-weight:700;color:{rc};'>₹{recon['mismatch_amt']} Cr ({recon['mismatch_pct']}%)</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>Risk Level</span><br>
                         <span style='font-weight:700;color:{rc};'>{recon['risk']}</span></div>
                </div>
                <div style='background:{rc}11;border-radius:6px;padding:8px 12px;font-size:12px;'>
                    {recon['flag']}
                </div>
                <div style='font-size:11px;color:#64748B;margin-top:6px;'>
                    Score penalty: <b style='color:{rc};'>{recon['score_penalty']}</b> points &nbsp;·&nbsp;
                    ITC Risk: <b>{'Yes ⚠️' if recon['itc_risk'] else 'No ✅'}</b>
                </div>
            </div>""", unsafe_allow_html=True)

        # GST spike detection
        if res.get('gst', {}).get('success'):
            gst = res['gst']
            sc  = '#DC2626' if gst.get('spike_detected') else '#16A34A'
            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid {sc};'>
                <div style='font-weight:700;font-size:13px;margin-bottom:6px;'>📊 GST Filing Analysis</div>
                <div style='display:flex;gap:2rem;flex-wrap:wrap;'>
                    <div><span style='font-size:11px;color:#64748B;'>Total Sales</span><br>
                         <span style='font-weight:700;'>₹{gst.get('total_sales',0)} Cr</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>Avg Monthly</span><br>
                         <span style='font-weight:700;'>₹{gst.get('avg_monthly',0)} Cr</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>Peak Month</span><br>
                         <span style='font-weight:700;color:{sc};'>₹{gst.get('max_monthly',0)} Cr</span></div>
                </div>
                <div style='margin-top:8px;font-size:12px;'>{gst.get('spike_flag','')}</div>
            </div>""", unsafe_allow_html=True)

        # Bank statement results
        if res.get('bank', {}).get('success') and res['bank'].get('od_frequency') is not None:
            bank  = res['bank']
            od    = bank.get('od_frequency', 0)
            odc   = '#DC2626' if od > 25 else '#F59E0B' if od > 10 else '#16A34A'
            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid {odc};'>
                <div style='font-weight:700;font-size:13px;margin-bottom:6px;'>🏦 Bank Statement Analysis</div>
                <div style='display:flex;gap:2rem;flex-wrap:wrap;margin-bottom:8px;'>
                    <div><span style='font-size:11px;color:#64748B;'>Total Credits</span><br>
                         <span style='font-weight:700;'>₹{bank.get('total_credits',0)} Cr</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>Avg Balance</span><br>
                         <span style='font-weight:700;'>₹{bank.get('avg_balance',0)} Cr</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>Min Balance</span><br>
                         <span style='font-weight:700;color:{odc};'>₹{bank.get('min_balance',0)} Cr</span></div>
                    <div><span style='font-size:11px;color:#64748B;'>OD Days</span><br>
                         <span style='font-weight:700;color:{odc};'>{bank.get('od_days',0)} days</span></div>
                </div>
                <div style='display:flex;align-items:center;gap:10px;margin-bottom:6px;'>
                    <span style='font-size:12px;font-weight:600;min-width:100px;'>OD Frequency</span>
                    <div style='flex:1;background:#EEF2F7;border-radius:6px;height:10px;overflow:hidden;'>
                        <div style='width:{min(od,100)}%;background:{odc};height:100%;border-radius:6px;'></div>
                    </div>
                    <span style='font-size:13px;font-weight:700;color:{odc};min-width:45px;'>{od}%</span>
                </div>
                <div style='font-size:12px;'>{bank.get('od_flag','')}</div>
                {f"<div style='font-size:12px;margin-top:4px;'>{bank.get('round_trip_flag','')}</div>" if bank.get('round_trip_flag') else ''}
            </div>""", unsafe_allow_html=True)

        # OCR result
        if res.get('ocr', {}).get('success'):
            ocr = res['ocr']
            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid #0D9488;'>
                <div style='font-weight:700;font-size:13px;margin-bottom:6px;'>🖊️ OCR Extraction Result</div>
                <div style='font-size:12px;color:#64748B;margin-bottom:8px;'>
                    Method: {ocr['method']} &nbsp;·&nbsp; Words extracted: {ocr.get('word_count',0):,}
                </div>
                <div style='background:#F8FAFC;border-radius:6px;padding:10px;
                            font-family:monospace;font-size:11px;color:#374151;
                            max-height:150px;overflow-y:auto;white-space:pre-wrap;'>
                    {ocr['text'][:1000]}{'...' if len(ocr['text']) > 1000 else ''}
                </div>
            </div>""", unsafe_allow_html=True)

        # CIBIL
        if res.get('cibil'):
            cibil = res['cibil']
            cc    = '#16A34A' if cibil['rating'] in ['EXCELLENT','GOOD'] else \
                    '#F59E0B' if cibil['rating'] == 'AVERAGE' else '#DC2626'
            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid {cc};'>
                <div style='font-weight:700;font-size:13px;margin-bottom:6px;'>📋 CIBIL CMR Analysis</div>
                <div style='display:flex;gap:2rem;align-items:center;'>
                    <div style='text-align:center;'>
                        <div style='font-size:2.5rem;font-weight:700;color:{cc};'>{cibil['cibil_rank']}</div>
                        <div style='font-size:10px;color:#64748B;'>CMR Rank</div>
                    </div>
                    <div>
                        <div style='font-weight:700;color:{cc};font-size:1.1rem;'>
                            {cibil['flag']} {cibil['rating']}
                        </div>
                        <div style='font-size:12px;color:#64748B;margin-top:4px;'>{cibil['meaning']}</div>
                        <div style='font-size:12px;margin-top:4px;'>
                            Score Impact: <b style='color:{cc};'>{cibil['score_impact']:+d}</b> &nbsp;·&nbsp;
                            Recommendation: <b style='color:{cc};'>{cibil['recommendation']}</b>
                        </div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

        # Gemini AI Analysis
        if res.get('ai_analysis', {}).get('success'):
            st.markdown("<div class='ic-section'><div class='dot'></div><h3>Gemini AI Document Analysis</h3></div>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid #4F46E5;'>
                <div style='font-size:12px;color:#64748B;margin-bottom:8px;'>
                    🤖 AI extracted the following credit risk indicators from your documents:
                </div>
                {res['ai_analysis']['analysis']}
            </div>""", unsafe_allow_html=True)

        # Auto-populate notice
        ef = st.session_state.get('extracted_fields', {})
        if ef:
            st.markdown("""
            <div class='ic-card' style='border-left:4px solid #16A34A;background:#F0FDF4;'>
                <div style='font-weight:700;color:#16A34A;margin-bottom:6px;'>
                    ✅ Fields Auto-Extracted — Go to Company Input tab
                </div>
                <div style='font-size:12px;color:#64748B;'>
                    The following values were extracted from your documents and are ready to use in the credit form.
                    Navigate to the <b>Company Input</b> tab and the form will reflect these values.
                </div>
            </div>""", unsafe_allow_html=True)

            for field, value in ef.items():
                label = field.replace('_', ' ').title()
                st.markdown(f"""
                <div style='display:flex;justify-content:space-between;padding:6px 12px;
                            background:white;border-radius:6px;margin:3px 0;
                            border:1px solid #E2E8F0;font-size:12px;'>
                    <span style='color:#64748B;'>{label}</span>
                    <span style='font-weight:700;color:#0A2647;'>{value}</span>
                </div>""", unsafe_allow_html=True)


# ============================================
# TAB 1 — INPUT FORM
# ============================================

with tab1:
    st.markdown("### 📋 Company Credit Application")
    st.markdown("Fill in the financial details or select a demo company from the sidebar.")

    demo_vals = DEMO_DATA.get(st.session_state.demo, {}) if st.session_state.demo else {}

    with st.form("credit_form"):

        st.markdown('<div class="section-title">🏢 Company Information</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            company_name = st.text_input(
                "Company Name",
                value       = demo_vals.get('company_name', ''),
                placeholder = "e.g. Tata Steel Ltd"
            )
        with col2:
            sector_options = ['manufacturing','it_services','pharma','fmcg','textiles',
                              'construction','real_estate','nbfc','infrastructure',
                              'automobiles','trading','other']
            sector = st.selectbox(
                "Industry Sector",
                sector_options,
                index = sector_options.index(demo_vals.get('sector','manufacturing')) if demo_vals else 0
            )

        st.markdown('<div class="section-title">📊 GST & Compliance</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            gst_mismatch = st.number_input(
                "GST Mismatch % (GSTR-3B vs 2A)",
                min_value=0.0, max_value=100.0, step=0.1,
                value=float(demo_vals.get('gst_mismatch', 10.0)),
                help="% difference between self-declared and supplier-reported GST"
            )
        with col2:
            litigation = st.number_input(
                "Pending Litigation Cases",
                min_value=0, max_value=50, step=1,
                value=int(demo_vals.get('litigation', 0))
            )
        with col3:
            cibil_rank = st.number_input(
                "CIBIL CMR Rank (1-10)",
                min_value=1, max_value=10, step=1,
                value=int(demo_vals.get('cibil_rank', 3)),
                help="1=Excellent, 10=Very Poor"
            )

        st.markdown('<div class="section-title">🏭 Operations & Revenue</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            factory_util = st.slider(
                "Factory Utilization %",
                min_value=20, max_value=100, step=1,
                value=int(demo_vals.get('factory_util', 70))
            )
        with col2:
            ebitda = st.number_input(
                "EBITDA (₹ Crores)",
                min_value=0.0, step=100.0,
                value=float(demo_vals.get('ebitda', 500.0))
            )
        with col3:
            revenue = st.number_input(
                "Annual Revenue (₹ Crores)",
                min_value=0.0, step=100.0,
                value=float(demo_vals.get('revenue', 3000.0))
            )

        st.markdown('<div class="section-title">💰 Financial Ratios</div>', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            collateral_ratio = st.number_input(
                "Collateral Ratio",
                min_value=0.0, max_value=10.0, step=0.1,
                value=float(demo_vals.get('collateral_ratio', 1.5))
            )
        with col2:
            od_frequency = st.number_input(
                "OD Frequency %",
                min_value=0.0, max_value=100.0, step=0.5,
                value=float(demo_vals.get('od_frequency', 10.0))
            )
        with col3:
            debt_to_equity = st.number_input(
                "Debt to Equity Ratio",
                min_value=0.0, max_value=20.0, step=0.1,
                value=float(demo_vals.get('debt_to_equity', 1.5))
            )
        with col4:
            current_ratio = st.number_input(
                "Current Ratio",
                min_value=0.0, max_value=10.0, step=0.1,
                value=float(demo_vals.get('current_ratio', 1.5))
            )

        st.markdown('<div class="section-title">📈 Advanced Inputs</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            total_assets = st.number_input(
                "Total Assets (₹ Crores)",
                min_value=0.0, step=100.0,
                value=float(demo_vals.get('total_assets', 5000.0))
            )
        with col2:
            debt = st.number_input(
                "Total Debt (₹ Crores)",
                min_value=0.0, step=100.0,
                value=float(demo_vals.get('debt', 2000.0))
            )
        with col3:
            pledge_pct = st.number_input(
                "Promoter Pledge %",
                min_value=0.0, max_value=100.0, step=0.5,
                value=float(demo_vals.get('pledge_pct', 0.0))
            )

        col1, col2 = st.columns(2)
        with col1:
            run_research = st.checkbox(
                "🔍 Run Research Engine (BSE · RBI · IBBI · News)",
                value=True,
                help="Searches Wikipedia, Google News, BSE, RBI, IBBI — takes ~30-60s"
            )
        with col2:
            officer_notes_input = st.text_area(
                "Credit Officer Notes (Optional)",
                placeholder="Add any manual observations...",
                height=80
            )

        submitted = st.form_submit_button(
            "🚀 Run Full Credit Analysis",
            use_container_width=True,
            type="primary"
        )

    # ── On Submit ────────────────────────────
    if submitted:
        if not company_name.strip():
            st.error("Please enter a company name!")
        else:
            st.session_state.company_name   = company_name
            st.session_state.officer_notes  = officer_notes_input
            st.session_state.cam_file       = None
            st.session_state.scenario_result= None

            # Safe conversions
            _ebitda       = float(ebitda)           if ebitda           else 500.0
            _revenue      = float(revenue)           if revenue          else 3000.0
            _total_assets = float(total_assets)      if total_assets     else 5000.0
            _debt         = float(debt)              if debt             else 2000.0
            _collateral   = float(collateral_ratio)  if collateral_ratio else 1.5
            _od           = float(od_frequency)      if od_frequency     else 10.0
            _de           = float(debt_to_equity)    if debt_to_equity   else 1.5
            _cr           = float(current_ratio)     if current_ratio    else 1.5
            _pledge       = float(pledge_pct)        if pledge_pct       else 0.0
            _gst          = float(gst_mismatch)      if gst_mismatch     else 0.0
            _factory      = float(factory_util)      if factory_util     else 70.0
            _litigation   = int(litigation)          if litigation       else 0
            _ebitda_margin= (_ebitda / max(_revenue, 1)) * 100

            # 1 — ML Model
            with st.spinner("🤖 Running ML Model + SHAP..."):
                try:
                    predict_loan, _, _ = load_model()
                    ml_result = predict_loan(
                        gst_mismatch     = _gst,
                        litigation       = _litigation,
                        factory_util     = _factory,
                        ebitda           = _ebitda,
                        collateral_ratio = _collateral,
                        od_frequency     = _od,
                        debt_to_equity   = _de,
                        current_ratio    = _cr,
                        sector           = sector,
                        revenue          = _revenue,
                        pledge_pct       = _pledge
                    )
                    st.session_state.ml_result = ml_result
                    st.success("✅ ML Model complete!")
                except Exception as e:
                    st.error(f"ML Model error: {e}")
                    st.stop()

            # 2 — Advanced Analysis
            with st.spinner("📐 Running Advanced Analysis..."):
                try:
                    advanced_result = load_advanced()(
                        company_name     = company_name,
                        sector           = sector,
                        ebitda           = _ebitda,
                        revenue          = _revenue,
                        total_assets     = _total_assets,
                        debt             = _debt,
                        current_ratio    = _cr,
                        debt_to_equity   = _de,
                        ebitda_margin    = _ebitda_margin,
                        pledge_pct       = _pledge,
                        promoter_holding = 50.0
                    )
                    st.session_state.advanced_result = advanced_result
                    st.success("✅ Advanced Analysis complete!")
                except Exception as e:
                    st.error(f"Advanced Analysis error: {e}")
                    st.session_state.advanced_result = None

            # 3 — Research Engine
            if run_research:
                with st.spinner(f"🔍 Researching {company_name}... (30-60 seconds)"):
                    try:
                        research_result = load_research()(company_name)
                        st.session_state.research_result = research_result
                        st.success("✅ Research complete!")
                    except Exception as e:
                        st.error(f"Research error: {e}")
                        st.session_state.research_result = None
            else:
                st.session_state.research_result = None

            # Save form inputs for stress test
            st.session_state.form_inputs = {
                'gst_mismatch':     _gst,
                'litigation':       _litigation,
                'factory_util':     _factory,
                'ebitda':           _ebitda,
                'collateral_ratio': _collateral,
                'od_frequency':     _od,
                'debt_to_equity':   _de,
                'current_ratio':    _cr,
            }

            st.session_state.analysis_done = True
            st.session_state.demo          = None
            st.success("🎉 Full analysis complete! Navigate to other tabs to see results.")
            st.balloons()


# ============================================
# TAB 2 — ML DECISION
# ============================================

with tab2:
    if not st.session_state.analysis_done:
        st.info("👈 Fill in the Company Input form and click Analyze to see results.")
    else:
        ml         = st.session_state.ml_result
        interest   = ml.get('interest',   {}) or {}
        loan_limit = ml.get('loan_limit', {}) or {}

        # Decision banner
        if ml['approved']:
            st.markdown(f"""
            <div class='decision-approved'>
                <h1 style='color:#16A34A;margin:0;'>✅ APPROVED</h1>
                <p style='margin:0.5rem 0 0 0;'>{ml.get('decision_reason','')}</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='decision-rejected'>
                <h1 style='color:#DC2626;margin:0;'>❌ REJECTED</h1>
                <p style='margin:0.5rem 0 0 0;'>{ml.get('decision_reason','')}</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Metric strip
        c1,c2,c3,c4,c5 = st.columns(5)
        for col, label, value, sub in [
            (c1, "Credit Score",   f"{ml['score']}/100",                    ml['grade'].split('—')[0].strip()),
            (c2, "Confidence",     f"{ml['confidence']}%",                  "Model certainty"),
            (c3, "Interest Rate",  interest.get('display','N/A'),           "RBI Repo + premium"),
            (c4, "Loan Limit",     loan_limit.get('display','N/A'),         f"Method: {loan_limit.get('method_used','N/A')}"),
            (c5, "Sector Risk",    f"{ml.get('sector_multiplier',1.0):.2f}x", ml.get('sector','N/A').title()),
        ]:
            col.markdown(f"""
            <div class='ic-metric'>
                <div class='label'>{label}</div>
                <div class='value'>{value}</div>
                <div class='sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Gauge + SHAP
        st.markdown("<div class='ic-section'><div class='dot'></div><h3>ML Model Analysis</h3></div>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(score_gauge(ml['score']), use_container_width=True)
        with col2:
            if ml.get('shap'):
                st.plotly_chart(shap_bar_chart(ml['shap']), use_container_width=True)

        # Interest + Loan Limit charts
        col1, col2 = st.columns(2)
        with col1:
            wf = interest_waterfall(interest)
            if wf: st.plotly_chart(wf, use_container_width=True)
        with col2:
            lb = loan_limit_bar(loan_limit)
            if lb: st.plotly_chart(lb, use_container_width=True)

        # Five Cs
        five_cs = ml.get('five_cs', {})
        if five_cs:
            st.markdown("<div class='ic-section'><div class='dot'></div><h3>Five Cs of Credit</h3></div>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(five_cs_radar(five_cs), use_container_width=True)
            with col2:
                st.markdown("<br>", unsafe_allow_html=True)
                for c_name, c_key, weight in [
                    ('Character',  'character',  '25%'),
                    ('Capacity',   'capacity',   '25%'),
                    ('Capital',    'capital',    '20%'),
                    ('Collateral', 'collateral', '20%'),
                    ('Conditions', 'conditions', '10%'),
                ]:
                    c_score = five_cs[c_key]['score']
                    c_color = score_color(c_score)
                    st.markdown(f"""
                    <div style='display:flex;align-items:center;gap:10px;
                                padding:8px 12px;margin:5px 0;background:white;
                                border-radius:8px;border-left:4px solid {c_color};
                                box-shadow:0 1px 4px rgba(0,0,0,0.05);'>
                        <span style='font-weight:600;min-width:90px;font-size:13px;'>{c_name}</span>
                        <span style='font-size:11px;color:#94A3B8;min-width:30px;'>{weight}</span>
                        <div style='flex:1;background:#EEF2F7;border-radius:4px;height:8px;'>
                            <div style='width:{c_score}%;background:{c_color};height:100%;border-radius:4px;'></div>
                        </div>
                        <span style='font-weight:700;color:{c_color};min-width:50px;text-align:right;font-size:13px;'>{c_score}/100</span>
                    </div>""", unsafe_allow_html=True)

                total = five_cs.get('total_five_cs', 0)
                st.markdown(f"""
                <div style='text-align:center;padding:12px;margin-top:8px;
                            background:#0A2647;color:white;border-radius:8px;'>
                    <b>Total Five Cs Score: {total}/100</b>
                </div>""", unsafe_allow_html=True)

        # Risk factors
        st.markdown("<div class='ic-section'><div class='dot'></div><h3>Risk Factors & Strengths</h3></div>", unsafe_allow_html=True)
        explanations = ml.get('explanations', [])
        critical = [e for e in explanations if e.get('type') == 'critical']
        warnings = [e for e in explanations if e.get('type') == 'warning']
        positive = [e for e in explanations if e.get('type') == 'positive']

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**🔴 Critical Risks**")
            for e in critical: st.error(f"**{e['factor']}** ({e['value']})\n{e['detail']}")
            if not critical:   st.success("No critical risks!")
        with col2:
            st.markdown("**🟡 Warnings**")
            for e in warnings: st.warning(f"**{e['factor']}** ({e['value']})\n{e['detail']}")
            if not warnings:   st.success("No warnings!")
        with col3:
            st.markdown("**✅ Strengths**")
            for e in positive: st.success(f"**{e['factor']}** ({e['value']})\n{e['detail']}")

        # EWS
        ews = ml.get('ews', {})
        if ews:
            st.markdown("<div class='ic-section'><div class='dot'></div><h3>Early Warning System</h3></div>", unsafe_allow_html=True)
            lvl   = ews.get('risk_level', 'LOW')
            icons = {'HIGH':'🔴','MODERATE':'🟡','LOW':'🟢'}
            st.markdown(f"**{icons.get(lvl,'🟢')} Portfolio Risk: {lvl}** &nbsp;|&nbsp; Active Warnings: {ews.get('warning_count',0)}")
            col1, col2 = st.columns(2)
            with col1:
                for w in ews.get('warnings', []): st.warning(f"{w['flag']} **[{w['area']}]** {w['message']}")
            with col2:
                for g in ews.get('green_flags', []): st.success(g)


# ============================================
# TAB 3 — RESEARCH
# ============================================

with tab3:
    if not st.session_state.analysis_done:
        st.info("👈 Run analysis first.")
    elif not st.session_state.research_result:
        st.warning("Research was not run. Go to Tab 1 and enable the Research Engine.")
    else:
        r = st.session_state.research_result
        st.markdown(f"<div class='ic-section'><div class='dot'></div><h3>Research Intelligence — {st.session_state.company_name}</h3></div>", unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("Research Score", f"{r['research_score']}/100")
        with col2: st.metric("Sentiment",      r['overall_sentiment'].upper())
        with col3: st.metric("Articles",        r['news_count'])
        with col4: st.metric("Risk Flags",      len(r['risk_flags']))

        st.markdown("")

        # Sentiment donut + regulatory
        col1, col2 = st.columns([1, 2])
        with col1:
            news = r.get('news', [])
            pos  = len([a for a in news if a.get('tone') == 'positive'])
            neg  = len([a for a in news if a.get('tone') == 'negative'])
            neu  = len([a for a in news if a.get('tone') == 'neutral'])
            st.plotly_chart(sentiment_donut(pos, neg, neu), use_container_width=True)

        with col2:
            st.markdown("**🏛️ Regulatory Sources**")
            rc1, rc2, rc3, rc4 = st.columns(4)
            bse  = r.get('bse',  {})
            rbi  = r.get('rbi',  {})
            ibbi = r.get('ibbi', {})
            mca  = r.get('mca',  {})

            with rc1:
                if rbi.get('found'): st.error(f"**BSE**\n{bse.get('note','N/A')[:80]}")
                else:                st.info(f"**📢 BSE**\n{bse.get('note','N/A')[:80]}")
            with rc2:
                if rbi.get('found'): st.error(f"**🏦 RBI**\n{rbi.get('note','N/A')[:80]}")
                else:                st.success(f"**🏦 RBI**\n{rbi.get('note','N/A')[:80]}")
            with rc3:
                if ibbi.get('cirp_active'): st.error(f"**⚖️ IBBI**\n{ibbi.get('note','N/A')[:80]}")
                else:                       st.success(f"**⚖️ IBBI**\n{ibbi.get('note','N/A')[:80]}")
            with rc4:
                st.info(f"**🏛️ MCA**\n{mca.get('note','N/A')[:80]}")

        # News
        st.markdown("<div class='ic-section'><div class='dot'></div><h3>Latest News Headlines</h3></div>", unsafe_allow_html=True)
        for article in r.get('news', [])[:8]:
            tone = article.get('tone', 'neutral')
            icon = '🟢' if tone == 'positive' else '🔴' if tone == 'negative' else '⚪'
            border = '#16A34A' if tone == 'positive' else '#DC2626' if tone == 'negative' else '#94A3B8'
            st.markdown(f"""
            <div style='background:white;border-radius:8px;padding:12px 16px;margin:6px 0;
                        border-left:4px solid {border};box-shadow:0 1px 4px rgba(0,0,0,0.05);'>
                <div style='font-weight:600;font-size:13px;'>{icon} {article['title']}</div>
                <div style='font-size:11px;color:#64748B;margin-top:4px;'>
                    {article['source']} &nbsp;·&nbsp; Sentiment: {article.get('sentiment',0):+.2f}
                </div>
            </div>""", unsafe_allow_html=True)

        # Risk flags
        flags = r.get('risk_flags', [])
        if flags:
            st.markdown("<div class='ic-section'><div class='dot'></div><h3>Risk Signals</h3></div>", unsafe_allow_html=True)
            for flag in flags:
                st.error(f"**[{flag['keyword'].upper()}]** {flag['headline']} — _{flag['source']}_")

        # Gemini
        st.markdown("<div class='ic-section'><div class='dot'></div><h3>AI Research Narrative</h3></div>", unsafe_allow_html=True)
        gemini = r.get('gemini_analysis', '')
        if gemini:
            st.markdown(f"<div class='ic-card'>{gemini}</div>", unsafe_allow_html=True)
        else:
            st.info("No AI analysis available.")


# ============================================
# TAB 4 — ADVANCED ANALYSIS
# ============================================

with tab4:
    if not st.session_state.analysis_done:
        st.info("👈 Run analysis first.")
    else:
        adv = st.session_state.advanced_result
        if not adv:
            st.error("Advanced analysis failed. Check advanced_analysis.py.")
        else:
            st.markdown(f"<div class='ic-section'><div class='dot'></div><h3>Advanced Analysis — {st.session_state.company_name}</h3></div>", unsafe_allow_html=True)

            adv_score = adv.get('advanced_score', 0)
            sc_color  = score_color(adv_score)
            st.markdown(f"""
            <div class='ic-metric' style='border-top:3px solid {sc_color};margin-bottom:1.5rem;'>
                <div class='label'>Advanced Score</div>
                <div class='value' style='color:{sc_color};font-size:2rem;'>{adv_score}/100</div>
                <div class='sub'>Altman Z · Pledge · Peers · ESG Combined</div>
            </div>""", unsafe_allow_html=True)

            col1, col2 = st.columns(2)

            # Altman
            with col1:
                st.markdown("#### 📐 Altman Z-Score")
                altman = adv.get('altman', {})
                if altman:
                    z     = altman.get('z_score', 0)
                    zone  = altman.get('zone', 'N/A')
                    zc    = {'SAFE':'#16A34A','GREY':'#F59E0B','DISTRESS':'#DC2626'}.get(zone,'#6B7280')
                    st.markdown(f"""
                    <div class='ic-card' style='text-align:center;border-top:3px solid {zc};'>
                        <div style='font-size:3rem;font-weight:700;color:{zc};'>{z}</div>
                        <div style='font-weight:700;color:{zc};'>{zone} ZONE</div>
                        <div style='font-size:12px;color:#64748B;margin-top:6px;'>{altman.get("meaning","")}</div>
                    </div>""", unsafe_allow_html=True)
                    ratios = altman.get('ratios', {})
                    if ratios:
                        st.markdown("**Component Ratios:**")
                        for k, v in ratios.items():
                            pct = min(abs(float(v)) * 100, 100)
                            st.markdown(f"""
                            <div style='display:flex;align-items:center;gap:8px;margin:4px 0;'>
                                <span style='font-size:11px;color:#64748B;min-width:150px;'>{k.replace('_',' ').title()}</span>
                                <div style='flex:1;background:#EEF2F7;border-radius:4px;height:6px;'>
                                    <div style='width:{pct}%;background:{zc};height:100%;border-radius:4px;'></div>
                                </div>
                                <span style='font-size:11px;font-weight:600;min-width:40px;text-align:right;'>{v}</span>
                            </div>""", unsafe_allow_html=True)

            # Pledge
            with col2:
                st.markdown("#### 📊 Promoter Pledge")
                pledge = adv.get('pledge', {})
                if pledge:
                    pc   = {'CLEAN':'#16A34A','LOW':'#F59E0B','MODERATE':'#EA580C',
                            'HIGH':'#DC2626','CRITICAL':'#7F1D1D'}.get(pledge.get('risk_level','CLEAN'),'#6B7280')
                    ppct = pledge.get('pledge_pct', 0)
                    st.markdown(f"""
                    <div class='ic-card' style='text-align:center;border-top:3px solid {pc};'>
                        <div style='font-size:2.5rem;font-weight:700;color:{pc};'>{ppct}%</div>
                        <div style='font-weight:700;color:{pc};'>{pledge.get('flag','')} {pledge.get('risk_level','')}</div>
                        <div style='font-size:12px;color:#64748B;margin-top:6px;'>{pledge.get('message','')}</div>
                        <div style='margin-top:10px;background:#EEF2F7;border-radius:6px;height:10px;overflow:hidden;'>
                            <div style='width:{ppct}%;background:{pc};height:100%;'></div>
                        </div>
                        <div style='margin-top:6px;font-size:12px;color:#64748B;'>
                            Score Impact: <b style="color:{pc};">{pledge.get("score_impact",0):+d}</b>
                        </div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("")

            # Peer benchmarking
            st.markdown("#### 🏭 Peer Benchmarking")
            peers = adv.get('peers', {})
            if peers:
                pv  = peers.get('peer_verdict', 'N/A')
                pvc = {'ABOVE PEERS':'#16A34A','IN LINE WITH PEERS':'#F59E0B',
                       'BELOW PEERS':'#DC2626'}.get(pv,'#6B7280')
                st.markdown(f"""
                <div style='display:inline-block;background:{pvc}22;color:{pvc};
                            border:1px solid {pvc};border-radius:20px;
                            padding:4px 16px;font-size:12px;font-weight:700;margin-bottom:0.5rem;'>
                    {peers.get('peer_flag','')} {pv} &nbsp;·&nbsp; Sector NPA: {peers.get('sector_npa','N/A')}%
                </div>""", unsafe_allow_html=True)
                pcb = peer_comparison_bar(peers)
                if pcb: st.plotly_chart(pcb, use_container_width=True)

            # ESG
            st.markdown("#### 🌱 ESG Risk Score")
            esg = adv.get('esg', {})
            if esg:
                col1, col2 = st.columns(2)
                with col1:
                    er = esg_radar(esg)
                    if er: st.plotly_chart(er, use_container_width=True)
                with col2:
                    ec = '#16A34A' if 'AAA' in esg.get('rating','') or 'AA' in esg.get('rating','') else \
                         '#F59E0B' if 'A' in esg.get('rating','') else '#DC2626'
                    st.markdown(f"""
                    <div class='ic-card'>
                        <div style='text-align:center;margin-bottom:1rem;'>
                            <div style='font-size:1.8rem;font-weight:700;color:{ec};'>
                                {esg.get('flag','')} {esg.get('rating','').split('—')[0].strip()}
                            </div>
                            <div style='font-size:12px;color:#64748B;'>
                                {esg.get('rating','').split('—')[1].strip() if '—' in esg.get('rating','') else ''}
                            </div>
                        </div>
                        <div style='font-size:12px;margin-bottom:6px;'><b>Rate Premium:</b> +{esg.get('rate_premium',0)}%</div>
                        <div style='font-size:12px;margin-bottom:6px;'><b>Profile:</b> {esg.get('sector_profile','')}</div>
                        <div style='font-size:11px;color:#94A3B8;font-style:italic;'>{esg.get('rbi_note','')}</div>
                    </div>""", unsafe_allow_html=True)
                    for comp, val in [('🌿 Environmental', esg.get('E_score',0)),
                                      ('👥 Social',        esg.get('S_score',0)),
                                      ('🏛️ Governance',   esg.get('G_score',0))]:
                        cc = '#DC2626' if val > 60 else '#F59E0B' if val > 40 else '#16A34A'
                        st.markdown(f"""
                        <div style='display:flex;align-items:center;gap:10px;margin:6px 0;'>
                            <span style='font-size:12px;min-width:130px;'>{comp}</span>
                            <div style='flex:1;background:#EEF2F7;border-radius:4px;height:8px;'>
                                <div style='width:{val}%;background:{cc};height:100%;border-radius:4px;'></div>
                            </div>
                            <span style='font-size:12px;font-weight:700;color:{cc};min-width:35px;'>{val}</span>
                        </div>""", unsafe_allow_html=True)


# ============================================
# TAB 5 — STRESS TEST
# ============================================

with tab5:
    if not st.session_state.analysis_done:
        st.info("👈 Run analysis first.")
    else:
        st.markdown(f"<div class='ic-section'><div class='dot'></div><h3>India Scenario Stress Test — {st.session_state.company_name}</h3></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class='ic-card' style='border-left:4px solid #0A2647;margin-bottom:1rem;'>
            Runs <b>1000 simulations</b> across <b>5 India-specific macro stress scenarios</b> —
            calibrated to real events like RBI rate cycles, GST enforcement waves,
            sector NPA crises (2018-style), and promoter pledge cascades.
            Produces a <b>stress-tested conservative loan limit</b> that holds up even in adverse conditions.
        </div>
        """, unsafe_allow_html=True)

        ml = st.session_state.ml_result

        if st.button("▶️ Run 5-Scenario Stress Test (1000 Simulations)", type="primary", use_container_width=True):
            with st.spinner("Running 1000 simulations across 5 India macro stress scenarios..."):
                try:
                    from ml_model_new import scenario_stress_test

                    fi = st.session_state.get('form_inputs', {})
                    sc = scenario_stress_test(
                        gst_mismatch     = fi.get('gst_mismatch',     10),
                        litigation       = fi.get('litigation',         0),
                        factory_util     = fi.get('factory_util',      70),
                        ebitda           = fi.get('ebitda',            500),
                        collateral_ratio = fi.get('collateral_ratio',  1.5),
                        od_frequency     = fi.get('od_frequency',      10),
                        debt_to_equity   = fi.get('debt_to_equity',    1.5),
                        current_ratio    = fi.get('current_ratio',     1.5),
                        sector           = ml.get('sector',          'other'),
                        sims_per_scenario= 200
                    )
                    st.session_state.scenario_result = sc

                except Exception as ex:
                    st.error(f"Stress test error: {ex}")

        # ── Display Results ───────────────────────
        sc = st.session_state.get('scenario_result')
        if sc:
            ov = sc['overall_verdict']
            oc = sc['overall_color']

            # Overall verdict
            st.markdown(f"""
            <div style='text-align:center;padding:1.5rem;border-radius:14px;
                        border:2px solid {oc};background:{oc}18;margin:1rem 0;'>
                <div style='font-size:2rem;font-weight:700;color:{oc};'>
                    Portfolio is {ov}
                </div>
                <div style='color:#64748B;margin-top:4px;font-size:13px;'>
                    Robust in {sc['robust_count']}/5 scenarios
                    &nbsp;·&nbsp;
                    {sc['total_simulations']} total simulations
                </div>
            </div>""", unsafe_allow_html=True)

            # Limit strip
            c1,c2,c3 = st.columns(3)
            for col, label, val, sub in [
                (c1, "Conservative Limit", f"₹{sc['conservative_limit']} Cr", "10th percentile — all scenarios"),
                (c2, "Expected Limit",     f"₹{sc['expected_limit']} Cr",     "Median — all scenarios"),
                (c3, "Optimistic Limit",   f"₹{sc['optimistic_limit']} Cr",   "90th percentile — all scenarios"),
            ]:
                col.markdown(f"""
                <div class='ic-metric'>
                    <div class='label'>{label}</div>
                    <div class='value' style='font-size:1.3rem;'>{val}</div>
                    <div class='sub'>{sub}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid {oc};margin-top:0.8rem;'>
                <b>Recommendation:</b> {sc['recommendation']}
            </div>""", unsafe_allow_html=True)

            st.markdown("")

            # Scenario breakdown cards
            st.markdown("<div class='ic-section'><div class='dot'></div><h3>Scenario Breakdown</h3></div>", unsafe_allow_html=True)

            for name, res in sc['scenarios'].items():
                vc    = {'ROBUST':'#16A34A','SENSITIVE':'#F59E0B','FRAGILE':'#DC2626'}.get(res['verdict'],'#6B7280')
                bar_w = res['approval_rate']
                st.markdown(f"""
                <div class='ic-card' style='border-left:4px solid {res["color"]};padding:1rem 1.2rem;margin-bottom:0.5rem;'>
                    <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>
                        <div>
                            <span style='font-size:1rem;font-weight:700;'>{res["icon"]} {name}</span>
                            <span style='font-size:11px;color:#64748B;margin-left:10px;'>{res["description"]}</span>
                        </div>
                        <span style='background:{vc}22;color:{vc};border:1px solid {vc};
                                     padding:2px 12px;border-radius:20px;font-size:11px;font-weight:700;'>
                            {res["verdict"]}
                        </span>
                    </div>
                    <div style='display:flex;align-items:center;gap:12px;'>
                        <div style='flex:1;background:#EEF2F7;border-radius:6px;height:10px;overflow:hidden;'>
                            <div style='width:{bar_w}%;background:{res["color"]};height:100%;border-radius:6px;'></div>
                        </div>
                        <span style='font-size:13px;font-weight:700;color:{res["color"]};min-width:50px;'>{res["approval_rate"]}%</span>
                        <span style='font-size:12px;color:#64748B;min-width:90px;'>Score: {res["avg_score"]}/100</span>
                        <span style='font-size:12px;color:#64748B;min-width:110px;'>Limit: ₹{res["avg_limit"]} Cr</span>
                    </div>
                </div>""", unsafe_allow_html=True)

            # Chart 1 — Approval rate + score dual axis
            names          = list(sc['scenarios'].keys())
            approval_rates = [sc['scenarios'][n]['approval_rate'] for n in names]
            avg_scores     = [sc['scenarios'][n]['avg_score']     for n in names]
            colors         = [sc['scenarios'][n]['color']         for n in names]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Approval Rate %', x=names, y=approval_rates,
                marker=dict(color=colors, line=dict(width=0)),
                text=[f"{v}%" for v in approval_rates], textposition='outside',
                yaxis='y'
            ))
            fig.add_trace(go.Scatter(
                name='Avg Credit Score', x=names, y=avg_scores,
                mode='lines+markers',
                line=dict(color='#0A2647', width=2.5, dash='dot'),
                marker=dict(size=8, color='#0A2647'),
                yaxis='y2'
            ))
            fig.update_layout(
                title  = dict(text="Approval Rate & Credit Score Across Stress Scenarios", font=dict(size=13)),
                yaxis  = dict(title="Approval Rate %", range=[0,120], gridcolor='#F1F5F9'),
                yaxis2 = dict(title="Credit Score", range=[0,110], overlaying='y', side='right'),
                legend = dict(orientation='h', y=1.12),
                bargap = 0.3,
                height = 360,
                **CHART_THEME
            )
            st.plotly_chart(fig, use_container_width=True)

            # Chart 2 — Loan limit range
            avg_limits = [sc['scenarios'][n]['avg_limit']   for n in names]
            wst_limits = [sc['scenarios'][n]['worst_limit'] for n in names]

            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                name='Expected Limit', x=names, y=avg_limits,
                marker=dict(color=colors, line=dict(width=0)),
                text=[f"₹{v}Cr" for v in avg_limits], textposition='outside',
            ))
            fig2.add_trace(go.Bar(
                name='Conservative Limit', x=names, y=wst_limits,
                marker=dict(color='rgba(10,38,71,0.25)', line=dict(width=0)),
                text=[f"₹{v}Cr" for v in wst_limits], textposition='outside',
            ))
            fig2.add_hline(
                y=sc['conservative_limit'], line_dash="dash", line_color="#DC2626",
                annotation_text=f"Recommended: ₹{sc['conservative_limit']}Cr",
                annotation_position="top left"
            )
            fig2.update_layout(
                title   = dict(text="Loan Limit Range Across Scenarios", font=dict(size=13)),
                yaxis   = dict(title="₹ Crores", gridcolor='#F1F5F9'),
                barmode = 'group',
                height  = 360,
                **CHART_THEME
            )
            st.plotly_chart(fig2, use_container_width=True)

            # Explanation card
            st.markdown(f"""
            <div class='ic-card' style='border-left:4px solid {oc};'>
                <b>How to read this:</b><br><br>
                🟢 <b>Base Case</b> — current market conditions<br>
                🟡 <b>RBI Rate Hike</b> — repo rate rises 100bps, debt servicing pressure increases<br>
                🟠 <b>Sector NPA Cycle</b> — 2018-style industry stress, revenue compression<br>
                🔴 <b>GST Crackdown</b> — regulatory enforcement exposes revenue inflation<br>
                🔴 <b>Promoter Stress</b> — pledge calls triggered, emergency borrowing cascade<br><br>
                The <b>Conservative Limit of ₹{sc['conservative_limit']} Cr</b> is the recommended
                sanctioned amount — it holds up even if 2 out of 5 adverse scenarios materialise simultaneously.
                <b>This is the number your credit committee should sanction.</b>
            </div>""", unsafe_allow_html=True)


# ============================================
# TAB 6 — CAM REPORT
# ============================================

with tab6:
    if not st.session_state.analysis_done:
        st.info("👈 Run analysis first.")
    else:
        ml = st.session_state.ml_result
        st.markdown("<div class='ic-section'><div class='dot'></div><h3>Credit Appraisal Memo (CAM)</h3></div>", unsafe_allow_html=True)

        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown("""
            <div class='ic-card'>
            <b>Report includes:</b><br><br>
            ✅ &nbsp;Company overview & Wikipedia background<br>
            ✅ &nbsp;Credit score breakdown (ML + Research + Advanced)<br>
            ✅ &nbsp;Five Cs of Credit with individual scores<br>
            ✅ &nbsp;SHAP explainability table<br>
            ✅ &nbsp;Key risk factors & strengths<br>
            ✅ &nbsp;BSE · RBI · IBBI research intelligence<br>
            ✅ &nbsp;Altman Z-Score · ESG · Peer Benchmarking<br>
            ✅ &nbsp;Early Warning System flags<br>
            ✅ &nbsp;AI Research Narrative (Gemini)<br>
            ✅ &nbsp;Final recommendation with decision reason
            </div>""", unsafe_allow_html=True)

        with col2:
            sc_col = score_color(ml.get('score', 0))
            st.markdown(f"""
            <div class='ic-card' style='text-align:center;border-top:3px solid {sc_col};'>
                <div style='font-size:1.1rem;font-weight:700;color:#0A2647;margin-bottom:0.5rem;'>
                    {st.session_state.company_name}
                </div>
                <div style='font-size:2rem;font-weight:700;color:{sc_col};'>{ml.get('score',0)}/100</div>
                <div style='font-size:13px;color:#64748B;'>{ml.get('grade','N/A')}</div>
                <div style='margin-top:0.5rem;font-size:1.1rem;'>
                    {'✅ APPROVED' if ml.get('approved') else '❌ REJECTED'}
                </div>
                <div style='margin-top:0.3rem;font-size:11px;color:#94A3B8;'>
                    {datetime.now().strftime('%d %B %Y')}
                </div>
            </div>""", unsafe_allow_html=True)

        notes = st.text_area(
            "Credit Officer Notes:",
            value  = st.session_state.get('officer_notes', ''),
            height = 100
        )

        if st.button("📄 Generate CAM PDF", type="primary", use_container_width=True):
            with st.spinner("Generating professional CAM PDF..."):
                try:
                    cam_file = load_cam()(
                        company_name    = st.session_state.company_name,
                        ml_result       = st.session_state.ml_result,
                        research_result = st.session_state.research_result,
                        advanced_result = st.session_state.advanced_result,
                        officer_notes   = notes
                    )
                    st.session_state.cam_file = cam_file
                    st.success("✅ CAM Generated!")
                except Exception as e:
                    st.error(f"CAM generation error: {e}")

        if st.session_state.cam_file and os.path.exists(st.session_state.cam_file):
            st.markdown("---")
            st.markdown(get_pdf_download_link(st.session_state.cam_file), unsafe_allow_html=True)
            st.markdown("")
            st.markdown("""
            <div class='ic-card' style='border-left:4px solid #0A2647;font-size:12px;color:#64748B;'>
                💡 Professional banking format PDF ready for submission.
                Contains complete credit analysis with all supporting data and explainability.
            </div>""", unsafe_allow_html=True)