# ============================================
# cam_generator_new.py — Professional CAM Report
# Credit Appraisal Memo Generator
# ============================================

import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


# ============================================
# Color Scheme
# ============================================

NAVY     = colors.HexColor('#0A2647')
TEAL     = colors.HexColor('#0D9488')
GOLD     = colors.HexColor('#F59E0B')
LIGHT_BG = colors.HexColor('#F8FAFC')
RED      = colors.HexColor('#DC2626')
GREEN    = colors.HexColor('#16A34A')
GREY     = colors.HexColor('#6B7280')
WHITE    = colors.white
BLACK    = colors.black


# ============================================
# Styles
# ============================================

def get_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name='CAMTitle',
        fontSize=22,
        textColor=WHITE,
        fontName='Helvetica-Bold',
        alignment=TA_CENTER,
        spaceAfter=6
    ))
    styles.add(ParagraphStyle(
        name='CAMSubtitle',
        fontSize=11,
        textColor=WHITE,
        fontName='Helvetica',
        alignment=TA_CENTER,
        spaceAfter=4
    ))
    styles.add(ParagraphStyle(
        name='SectionHeader',
        fontSize=13,
        textColor=WHITE,
        fontName='Helvetica-Bold',
        alignment=TA_LEFT,
        spaceBefore=12,
        spaceAfter=8,
        leftIndent=8
    ))
    styles.add(ParagraphStyle(
        name='CAMBody',
        fontSize=10,
        textColor=BLACK,
        fontName='Helvetica',
        spaceBefore=4,
        spaceAfter=4,
        leftIndent=8
    ))
    styles.add(ParagraphStyle(
        name='BoldBody',
        fontSize=10,
        textColor=BLACK,
        fontName='Helvetica',
        spaceBefore=4,
        spaceAfter=4,
        leftIndent=8
    ))
    styles.add(ParagraphStyle(
        name='SmallText',
        fontSize=8,
        textColor=GREY,
        fontName='Helvetica',
        alignment=TA_CENTER
    ))
    styles.add(ParagraphStyle(
        name='DecisionApproved',
        fontSize=16,
        textColor=GREEN,
        fontName='Helvetica-Bold',
        alignment=TA_CENTER,
        spaceBefore=8,
        spaceAfter=8
    ))
    styles.add(ParagraphStyle(
        name='DecisionRejected',
        fontSize=16,
        textColor=RED,
        fontName='Helvetica-Bold',
        alignment=TA_CENTER,
        spaceBefore=8,
        spaceAfter=8
    ))

    return styles


# ============================================
# Section Header Builder
# ============================================

def section_header(title, styles):
    data  = [[Paragraph(title, styles['SectionHeader'])]]
    table = Table(data, colWidths=[7.0 * inch])
    table.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0), (-1, -1), NAVY),
        ('TOPPADDING',    (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))
    return table


# ============================================
# Main CAM Generator
# ============================================

def generate_cam(
    company_name,
    ml_result,
    research_result=None,
    advanced_result=None,
    ingestor_result=None,
    officer_notes=""
):
    filename = f"{company_name.replace(' ', '_')}_CAM_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"

    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm
    )

    styles   = get_styles()
    elements = []

    # ── HEADER ───────────────────────────────
    header_data = [
        [Paragraph("INTELLI-CREDIT", styles['CAMTitle'])],
        [Paragraph("Credit Appraisal Memorandum (CAM)", styles['CAMSubtitle'])],
        [Paragraph(
            f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')} | "
            f"Ref: IC-{datetime.now().strftime('%Y%m%d%H%M')}",
            styles['CAMSubtitle']
        )]
    ]
    header_table = Table(header_data, colWidths=[7.0 * inch])
    header_table.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0), (-1, -1), NAVY),
        ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
        ('TOPPADDING',    (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
    ]))
    elements.append(header_table)
    elements.append(Spacer(1, 0.3 * inch))

    # ── DECISION BOX ─────────────────────────
    decision   = 'APPROVED' if ml_result.get('approved') else 'REJECTED'
    score      = ml_result.get('score', 0)
    grade      = ml_result.get('grade', 'N/A')
    confidence = ml_result.get('confidence', 0)
    loan_limit = ml_result.get('loan_limit', {})
    interest   = ml_result.get('interest', {})

    loan_display     = loan_limit.get('display', 'N/A') if loan_limit else 'N/A'
    interest_display = interest.get('display', 'N/A')   if interest  else 'N/A'
    dec_style        = 'DecisionApproved' if decision == 'APPROVED' else 'DecisionRejected'
    dec_color        = GREEN              if decision == 'APPROVED' else RED

    decision_data = [
        [Paragraph(f"{'✅' if decision == 'APPROVED' else '❌'} {decision}", styles[dec_style])],
        [Paragraph(f"Credit Score: <b>{score}/100</b> | Grade: <b>{grade}</b> | Confidence: <b>{confidence}%</b>", styles['BodyText'])],
        [Paragraph(f"Recommended Limit: <b>{loan_display}</b> | Interest Rate: <b>{interest_display}</b>", styles['BodyText'])]
    ]
    decision_table = Table(decision_data, colWidths=[7.0 * inch])
    decision_table.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0), (-1, -1), LIGHT_BG),
        ('BOX',           (0, 0), (-1, -1), 2, dec_color),
        ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
        ('TOPPADDING',    (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))
    elements.append(decision_table)
    elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 1 — COMPANY OVERVIEW ─────────
    elements.append(section_header("1. COMPANY OVERVIEW", styles))
    elements.append(Spacer(1, 0.1 * inch))

    wiki            = research_result.get('wiki', {}) if research_result else {}
    company_summary = wiki.get('summary', 'No company background available.')[:500]

    overview_data = [
        ['Company Name',  company_name],
        ['Analysis Date', datetime.now().strftime('%d %B %Y')],
        ['Report Type',   'AI-Assisted Credit Appraisal'],
        ['System',        'IntelliCredit v2.0 — Vivriti Capital Hackathon'],
    ]
    overview_table = Table(overview_data, colWidths=[2.5*inch, 4.5*inch])
    overview_table.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0), (0, -1), LIGHT_BG),
        ('FONTNAME',      (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE',      (0, 0), (-1, -1), 10),
        ('GRID',          (0, 0), (-1, -1), 0.5, GREY),
        ('TOPPADDING',    (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING',   (0, 0), (-1, -1), 8),
    ]))
    elements.append(overview_table)
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph(company_summary, styles['BodyText']))
    elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 2 — CREDIT SCORE BREAKDOWN ───
    elements.append(section_header("2. CREDIT SCORE BREAKDOWN", styles))
    elements.append(Spacer(1, 0.1 * inch))

    score_data = [
        ['Component',              'Score',                                                                              'Weight', 'Contribution'],
        ['ML Model (RandomForest)', f"{ml_result.get('score', 0)}/100",                                                  '70%',   'Primary Decision'],
        ['Research Score',          f"{research_result.get('research_score', 'N/A')}/100" if research_result else 'N/A', '15%',   'External Intelligence'],
        ['Advanced Analysis',       f"{advanced_result.get('advanced_score', 'N/A')}/100" if advanced_result else 'N/A', '15%',   'Deep Financial Analysis'],
        ['FINAL SCORE',             f"{score}/100",                                                                       '100%',  grade],
    ]
    score_table = Table(score_data, colWidths=[2.8*inch, 1.2*inch, 1.0*inch, 2.0*inch])
    score_table.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0),  (-1, 0),  TEAL),
        ('TEXTCOLOR',     (0, 0),  (-1, 0),  WHITE),
        ('BACKGROUND',    (0, -1), (-1, -1), NAVY),
        ('TEXTCOLOR',     (0, -1), (-1, -1), WHITE),
        ('FONTNAME',      (0, 0),  (-1, 0),  'Helvetica-Bold'),
        ('FONTNAME',      (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('FONTSIZE',      (0, 0),  (-1, -1), 10),
        ('GRID',          (0, 0),  (-1, -1), 0.5, GREY),
        ('ALIGN',         (1, 0),  (-1, -1), 'CENTER'),
        ('TOPPADDING',    (0, 0),  (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0),  (-1, -1), 6),
        ('LEFTPADDING',   (0, 0),  (-1, -1), 8),
    ]))
    elements.append(score_table)
    elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 3 — FIVE Cs ──────────────────
    five_cs = ml_result.get('five_cs', {})
    if five_cs:
        elements.append(section_header("3. FIVE Cs OF CREDIT ASSESSMENT", styles))
        elements.append(Spacer(1, 0.1 * inch))
        elements.append(Paragraph(
            f"<b>Decision Reason:</b> {five_cs.get('decision_reason', 'N/A')}",
            styles['BoldBody']
        ))
        elements.append(Spacer(1, 0.1 * inch))

        cs_data = [
            ['C', 'Score', 'Weight', 'Key Findings'],
            ['Character\n(Promoter & History)',
             f"{five_cs.get('character',{}).get('score','N/A')}/100", '25%',
             ' | '.join(five_cs.get('character',{}).get('flags',['No issues'])[:2])],
            ['Capacity\n(Repayment Ability)',
             f"{five_cs.get('capacity',{}).get('score','N/A')}/100",  '25%',
             ' | '.join(five_cs.get('capacity',{}).get('flags',['No issues'])[:2])],
            ['Capital\n(Net Worth)',
             f"{five_cs.get('capital',{}).get('score','N/A')}/100",   '20%',
             ' | '.join(five_cs.get('capital',{}).get('flags',['No issues'])[:2])],
            ['Collateral\n(Security)',
             f"{five_cs.get('collateral',{}).get('score','N/A')}/100",'20%',
             ' | '.join(five_cs.get('collateral',{}).get('flags',['No issues'])[:2])],
            ['Conditions\n(Sector & Macro)',
             f"{five_cs.get('conditions',{}).get('score','N/A')}/100",'10%',
             ' | '.join(five_cs.get('conditions',{}).get('flags',['No issues'])[:2])],
            ['TOTAL FIVE Cs',
             f"{five_cs.get('total_five_cs','N/A')}/100", '100%', ''],
        ]
        cs_table = Table(cs_data, colWidths=[1.6*inch, 0.9*inch, 0.7*inch, 3.8*inch])
        cs_table.setStyle(TableStyle([
            ('BACKGROUND',     (0, 0),  (-1, 0),  TEAL),
            ('TEXTCOLOR',      (0, 0),  (-1, 0),  WHITE),
            ('BACKGROUND',     (0, -1), (-1, -1), NAVY),
            ('TEXTCOLOR',      (0, -1), (-1, -1), WHITE),
            ('FONTNAME',       (0, 0),  (-1, 0),  'Helvetica-Bold'),
            ('FONTNAME',       (0, -1), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE',       (0, 0),  (-1, -1), 9),
            ('GRID',           (0, 0),  (-1, -1), 0.5, GREY),
            ('ROWBACKGROUNDS', (0, 1),  (-1, -2), [WHITE, LIGHT_BG]),
            ('TOPPADDING',     (0, 0),  (-1, -1), 6),
            ('BOTTOMPADDING',  (0, 0),  (-1, -1), 6),
            ('LEFTPADDING',    (0, 0),  (-1, -1), 6),
            ('VALIGN',         (0, 0),  (-1, -1), 'MIDDLE'),
        ]))
        elements.append(cs_table)
        elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 4 — AI EXPLAINABILITY (SHAP) ─
    elements.append(section_header("4. AI DECISION EXPLANATION (SHAP)", styles))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph(
        "Factors ranked by their mathematical impact on the decision (SHAP values):",
        styles['BodyText']
    ))
    elements.append(Spacer(1, 0.1 * inch))

    shap_data = [['Factor', 'Value', 'Direction', 'Strength']]
    for s in ml_result.get('shap', [])[:6]:
        shap_data.append([
            s.get('feature', ''),
            str(s.get('value', '')),
            s.get('direction', ''),
            s.get('strength', '')
        ])

    if len(shap_data) > 1:
        shap_table = Table(shap_data, colWidths=[2.0*inch, 1.2*inch, 2.3*inch, 1.5*inch])
        shap_table.setStyle(TableStyle([
            ('BACKGROUND',     (0, 0), (-1, 0),  TEAL),
            ('TEXTCOLOR',      (0, 0), (-1, 0),  WHITE),
            ('FONTNAME',       (0, 0), (-1, 0),  'Helvetica-Bold'),
            ('FONTSIZE',       (0, 0), (-1, -1), 9),
            ('GRID',           (0, 0), (-1, -1), 0.5, GREY),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
            ('TOPPADDING',     (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING',  (0, 0), (-1, -1), 5),
            ('LEFTPADDING',    (0, 0), (-1, -1), 6),
        ]))
        elements.append(shap_table)
    elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 5 — KEY RISK FACTORS ─────────
    elements.append(section_header("5. KEY RISK FACTORS & STRENGTHS", styles))
    elements.append(Spacer(1, 0.1 * inch))

    explanations = ml_result.get('explanations', [])
    critical     = [e for e in explanations if e.get('type') == 'critical']
    warnings     = [e for e in explanations if e.get('type') == 'warning']
    positive     = [e for e in explanations if e.get('type') == 'positive']

    if critical:
        elements.append(Paragraph("🔴 Critical Risks:", styles['BoldBody']))
        for e in critical:
            elements.append(Paragraph(f"• {e.get('factor','')} ({e.get('value','')}): {e.get('detail','')}", styles['BodyText']))

    if warnings:
        elements.append(Paragraph("🟡 Warnings:", styles['BoldBody']))
        for e in warnings:
            elements.append(Paragraph(f"• {e.get('factor','')} ({e.get('value','')}): {e.get('detail','')}", styles['BodyText']))

    if positive:
        elements.append(Paragraph("✅ Strengths:", styles['BoldBody']))
        for e in positive:
            elements.append(Paragraph(f"• {e.get('factor','')} ({e.get('value','')}): {e.get('detail','')}", styles['BodyText']))

    elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 6 — RESEARCH INTELLIGENCE ────
    if research_result:
        elements.append(section_header("6. EXTERNAL RESEARCH INTELLIGENCE", styles))
        elements.append(Spacer(1, 0.1 * inch))

        research_data = [
            ['Research Score',  f"{research_result.get('research_score', 'N/A')}/100"],
            ['News Sentiment',  research_result.get('overall_sentiment', 'N/A').upper()],
            ['News Articles',   str(research_result.get('news_count', 0))],
            ['Risk Flags',      str(len(research_result.get('risk_flags', [])))],
            ['BSE Filings',     research_result.get('bse', {}).get('note', 'N/A')],
            ['RBI Actions',     research_result.get('rbi', {}).get('note', 'N/A')],
            ['IBBI Status',     research_result.get('ibbi', {}).get('note', 'N/A')],
        ]
        research_table = Table(research_data, colWidths=[2.5*inch, 4.5*inch])
        research_table.setStyle(TableStyle([
            ('BACKGROUND',    (0, 0), (0, -1), LIGHT_BG),
            ('FONTNAME',      (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE',      (0, 0), (-1, -1), 9),
            ('GRID',          (0, 0), (-1, -1), 0.5, GREY),
            ('TOPPADDING',    (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('LEFTPADDING',   (0, 0), (-1, -1), 8),
        ]))
        elements.append(research_table)
        elements.append(Spacer(1, 0.1 * inch))

        flags = research_result.get('risk_flags', [])
        if flags:
            elements.append(Paragraph("⚠️ Risk Signals Detected:", styles['BoldBody']))
            for flag in flags[:5]:
                elements.append(Paragraph(
                    f"• [{flag.get('keyword','').upper()}] {flag.get('headline','')} — {flag.get('source','')}",
                    styles['BodyText']
                ))
        elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 7 — ADVANCED ANALYSIS ────────
    if advanced_result:
        elements.append(section_header("7. ADVANCED FINANCIAL ANALYSIS", styles))
        elements.append(Spacer(1, 0.1 * inch))

        altman = advanced_result.get('altman', {})
        pledge = advanced_result.get('pledge', {})
        peers  = advanced_result.get('peers',  {})
        esg    = advanced_result.get('esg',    {})

        adv_data = [
            ['Analysis',         'Result',                        'Interpretation'],
            ['Altman Z-Score',    str(altman.get('z_score','N/A')), altman.get('interpretation','N/A')[:60]],
            ['Promoter Pledge',   f"{pledge.get('pledge_pct',0)}%", pledge.get('message','N/A')[:60]],
            ['Peer Benchmarking', peers.get('peer_verdict','N/A'),  f"Sector NPA: {peers.get('sector_npa','N/A')}%"],
            ['ESG Rating',        esg.get('rating','N/A'),          f"Rate premium: +{esg.get('rate_premium',0)}%"],
        ]
        adv_table = Table(adv_data, colWidths=[1.8*inch, 1.5*inch, 3.7*inch])
        adv_table.setStyle(TableStyle([
            ('BACKGROUND',     (0, 0), (-1, 0),  TEAL),
            ('TEXTCOLOR',      (0, 0), (-1, 0),  WHITE),
            ('FONTNAME',       (0, 0), (-1, 0),  'Helvetica-Bold'),
            ('FONTSIZE',       (0, 0), (-1, -1), 9),
            ('GRID',           (0, 0), (-1, -1), 0.5, GREY),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
            ('TOPPADDING',     (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING',  (0, 0), (-1, -1), 5),
            ('LEFTPADDING',    (0, 0), (-1, -1), 6),
        ]))
        elements.append(adv_table)
        elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 8 — EARLY WARNING SYSTEM ─────
    ews = ml_result.get('ews', {})
    if ews:
        elements.append(section_header("8. EARLY WARNING SYSTEM (EWS)", styles))
        elements.append(Spacer(1, 0.1 * inch))

        ews_level = ews.get('risk_level', 'LOW')
        elements.append(Paragraph(
            f"Portfolio Risk Level: <b>{ews_level}</b> | Active Warnings: <b>{ews.get('warning_count', 0)}</b>",
            styles['BoldBody']
        ))
        for w in ews.get('warnings', []):
            elements.append(Paragraph(f"• {w.get('flag','')} [{w.get('area','')}]: {w.get('message','')}", styles['BodyText']))
        for g in ews.get('green_flags', []):
            elements.append(Paragraph(f"• {g}", styles['BodyText']))
        elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 9 — OFFICER NOTES ────────────
    if officer_notes:
        elements.append(section_header("9. PRIMARY DUE DILIGENCE NOTES", styles))
        elements.append(Spacer(1, 0.1 * inch))
        elements.append(Paragraph("<i>Credit Officer Observations:</i>", styles['BoldBody']))
        elements.append(Paragraph(officer_notes, styles['BodyText']))
        elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 10 — AI RESEARCH NARRATIVE ───
    if research_result and research_result.get('gemini_analysis'):
        elements.append(section_header("10. AI RESEARCH NARRATIVE", styles))
        elements.append(Spacer(1, 0.1 * inch))
        for line in research_result['gemini_analysis'][:2000].split('\n'):
            if line.strip():
                elements.append(Paragraph(line.strip(), styles['BodyText']))
        elements.append(Spacer(1, 0.2 * inch))

    # ── SECTION 11 — FINAL RECOMMENDATION ────
    elements.append(section_header("11. FINAL RECOMMENDATION", styles))
    elements.append(Spacer(1, 0.1 * inch))

    rec_data = [
        ['DECISION',          str(decision)],
        ['CREDIT SCORE',      f"{score}/100"],
        ['RISK GRADE',        str(grade)],
        ['RECOMMENDED LIMIT', str(loan_display)],
        ['INTEREST RATE',     str(interest_display)],
        ['ML CONFIDENCE',     f"{confidence}%"],
        ['DECISION REASON',   ml_result.get('decision_reason', 'N/A')],
    ]
    rec_table = Table(rec_data, colWidths=[2.5*inch, 4.5*inch])
    rec_table.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0),  (0, -1), NAVY),
        ('TEXTCOLOR',     (0, 0),  (0, -1), WHITE),
        ('FONTNAME',      (0, 0),  (-1, -1), 'Helvetica-Bold'),
        ('FONTSIZE',      (0, 0),  (-1, -1), 11),
        ('GRID',          (0, 0),  (-1, -1), 0.5, GREY),
        ('TOPPADDING',    (0, 0),  (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0),  (-1, -1), 8),
        ('LEFTPADDING',   (0, 0),  (-1, -1), 10),
        ('BACKGROUND',    (1, 0),  (1, 0),   GREEN if decision == 'APPROVED' else RED),
        ('TEXTCOLOR',     (1, 0),  (1, 0),   WHITE),
        ('FONTSIZE',      (0, -1), (-1, -1), 9),
    ]))
    elements.append(rec_table)
    elements.append(Spacer(1, 0.3 * inch))

    # ── FOOTER ───────────────────────────────
    footer_data = [[Paragraph(
        "This CAM was generated by IntelliCredit AI System | "
        "Vivriti Capital AI/ML Hackathon 2026 | "
        "For evaluation purposes only — not a substitute for human credit judgment",
        styles['SmallText']
    )]]
    footer_table = Table(footer_data, colWidths=[7.0 * inch])
    footer_table.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0), (-1, -1), NAVY),
        ('TOPPADDING',    (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TEXTCOLOR',     (0, 0), (-1, -1), WHITE),
    ]))
    elements.append(footer_table)

    # ── BUILD ─────────────────────────────────
    doc.build(elements)
    print(f"✅ CAM generated: {filename}")
    return filename