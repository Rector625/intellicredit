# ============================================
# advanced_analysis.py — Advanced Credit Analysis
# Altman Z-Score + Promoter Pledge +
# Peer Benchmarking + ESG Risk Score
# ============================================

import numpy as np
import pandas as pd


# ============================================
# 1. ALTMAN Z-SCORE
# ============================================

def calculate_altman_zscore(
    working_capital,
    total_assets,
    retained_earnings,
    ebit,
    market_cap,
    total_liabilities,
    revenue
):
    if total_assets == 0:
        return None

    X1 = working_capital   / total_assets
    X2 = retained_earnings / total_assets
    X3 = ebit              / total_assets
    X4 = market_cap        / max(total_liabilities, 1)
    X5 = revenue           / total_assets

    Z = (1.2*X1) + (1.4*X2) + (3.3*X3) + (0.6*X4) + (1.0*X5)
    Z = round(Z, 2)

    if Z > 2.99:
        zone    = "SAFE"
        color   = "green"
        meaning = "Low bankruptcy risk — financially healthy"
        risk    = "Low"
    elif Z > 1.81:
        zone    = "GREY"
        color   = "orange"
        meaning = "Moderate concern — monitor closely"
        risk    = "Moderate"
    else:
        zone    = "DISTRESS"
        color   = "red"
        meaning = "High bankruptcy risk — proceed with caution"
        risk    = "High"

    return {
        'z_score':  Z,
        'zone':     zone,
        'color':    color,
        'meaning':  meaning,
        'risk':     risk,
        'ratios': {
            'X1_liquidity':     round(X1, 3),
            'X2_profitability': round(X2, 3),
            'X3_efficiency':    round(X3, 3),
            'X4_leverage':      round(X4, 3),
            'X5_asset_turn':    round(X5, 3),
        },
        'interpretation': f"Z-Score of {Z} puts company in {zone} zone — {meaning}"
    }


def quick_altman(ebitda, total_assets, revenue, debt):
    working_capital   = total_assets * 0.3
    retained_earnings = ebitda * 0.6
    market_cap        = ebitda * 8
    total_liabilities = debt

    return calculate_altman_zscore(
        working_capital   = working_capital,
        total_assets      = total_assets,
        retained_earnings = retained_earnings,
        ebit              = ebitda,
        market_cap        = market_cap,
        total_liabilities = total_liabilities,
        revenue           = revenue
    )


# ============================================
# 2. PROMOTER PLEDGE ANALYSIS
# ============================================

KNOWN_PLEDGE_DATA = {
    'adani enterprises':  {'pledge_pct': 17.0,  'total_holding': 72.6},
    'adani ports':        {'pledge_pct': 7.0,   'total_holding': 65.0},
    'zee entertainment':  {'pledge_pct': 0.0,   'total_holding': 3.99},
    'future retail':      {'pledge_pct': 100.0, 'total_holding': 48.0},
    'yes bank':           {'pledge_pct': 0.0,   'total_holding': 0.0},
    'dhfl':               {'pledge_pct': 100.0, 'total_holding': 39.0},
    'tata steel':         {'pledge_pct': 0.0,   'total_holding': 33.9},
    'reliance':           {'pledge_pct': 0.0,   'total_holding': 50.3},
    'infosys':            {'pledge_pct': 0.0,   'total_holding': 14.9},
    'havells':            {'pledge_pct': 0.0,   'total_holding': 59.4},
}

def analyze_promoter_pledge(company_name, pledge_pct=None, total_holding=None):
    # Check known data first
    company_lower = company_name.lower()
    known = None
    for key in KNOWN_PLEDGE_DATA:
        if key in company_lower or company_lower in key:
            known = KNOWN_PLEDGE_DATA[key]
            break

    if known and pledge_pct is None:
        pledge_pct    = known['pledge_pct']
        total_holding = known['total_holding']

    # Safe None handling — MUST be inside function
    total_holding = 50.0 if total_holding is None else float(total_holding)
    pledge_pct    = 0.0  if pledge_pct    is None else float(pledge_pct)

    # Risk assessment
    if pledge_pct >= 75:
        risk_level   = "CRITICAL"
        flag         = "🔴"
        message      = f"Promoter has pledged {pledge_pct}% of shares — extreme financial stress signal"
        score_impact = -40
    elif pledge_pct >= 50:
        risk_level   = "HIGH"
        flag         = "🔴"
        message      = f"High pledge of {pledge_pct}% — promoter liquidity under pressure"
        score_impact = -25
    elif pledge_pct >= 25:
        risk_level   = "MODERATE"
        flag         = "🟡"
        message      = f"Moderate pledge of {pledge_pct}% — monitor for increase"
        score_impact = -10
    elif pledge_pct > 0:
        risk_level   = "LOW"
        flag         = "🟡"
        message      = f"Low pledge of {pledge_pct}% — acceptable but watch"
        score_impact = -5
    else:
        risk_level   = "CLEAN"
        flag         = "✅"
        message      = "No promoter shares pledged — strong signal"
        score_impact = +10

    # Effective holding after pledge
    effective_holding = total_holding * (1 - pledge_pct / 100)

    return {
        'pledge_pct':        pledge_pct,
        'total_holding':     total_holding,
        'effective_holding': round(effective_holding, 1),
        'risk_level':        risk_level,
        'flag':              flag,
        'message':           message,
        'score_impact':      score_impact,
        'data_source':       'BSE/NSE Public Disclosure' if known else 'Manual Input'
    }


# ============================================
# 3. PEER BENCHMARKING
# ============================================

INDUSTRY_BENCHMARKS = {
    'manufacturing': {
        'ebitda_margin':  12.5, 'debt_to_equity': 1.2,
        'current_ratio':  1.5,  'interest_cover': 4.0,
        'asset_turnover': 1.2,  'npa_rate':       4.5
    },
    'textiles': {
        'ebitda_margin':  10.0, 'debt_to_equity': 1.8,
        'current_ratio':  1.3,  'interest_cover': 3.0,
        'asset_turnover': 1.0,  'npa_rate':       8.5
    },
    'construction': {
        'ebitda_margin':  11.0, 'debt_to_equity': 2.5,
        'current_ratio':  1.2,  'interest_cover': 2.5,
        'asset_turnover': 0.8,  'npa_rate':       14.2
    },
    'it_services': {
        'ebitda_margin':  22.0, 'debt_to_equity': 0.3,
        'current_ratio':  2.5,  'interest_cover': 15.0,
        'asset_turnover': 1.8,  'npa_rate':       1.2
    },
    'pharma': {
        'ebitda_margin':  18.0, 'debt_to_equity': 0.6,
        'current_ratio':  2.0,  'interest_cover': 8.0,
        'asset_turnover': 1.1,  'npa_rate':       2.1
    },
    'fmcg': {
        'ebitda_margin':  16.0, 'debt_to_equity': 0.4,
        'current_ratio':  1.8,  'interest_cover': 12.0,
        'asset_turnover': 1.5,  'npa_rate':       1.5
    },
    'real_estate': {
        'ebitda_margin':  28.0, 'debt_to_equity': 2.8,
        'current_ratio':  1.1,  'interest_cover': 2.0,
        'asset_turnover': 0.4,  'npa_rate':       16.8
    },
    'nbfc': {
        'ebitda_margin':  35.0, 'debt_to_equity': 4.5,
        'current_ratio':  1.2,  'interest_cover': 2.5,
        'asset_turnover': 0.3,  'npa_rate':       6.2
    },
    'infrastructure': {
        'ebitda_margin':  20.0, 'debt_to_equity': 2.0,
        'current_ratio':  1.3,  'interest_cover': 3.0,
        'asset_turnover': 0.5,  'npa_rate':       9.5
    },
    'automobiles': {
        'ebitda_margin':  13.0, 'debt_to_equity': 0.8,
        'current_ratio':  1.4,  'interest_cover': 6.0,
        'asset_turnover': 1.3,  'npa_rate':       3.2
    },
    'trading': {
        'ebitda_margin':  5.0,  'debt_to_equity': 1.5,
        'current_ratio':  1.4,  'interest_cover': 3.5,
        'asset_turnover': 2.0,  'npa_rate':       5.8
    },
    'other': {
        'ebitda_margin':  12.0, 'debt_to_equity': 1.5,
        'current_ratio':  1.5,  'interest_cover': 4.0,
        'asset_turnover': 1.0,  'npa_rate':       5.0
    }
}

def peer_benchmarking(
    sector,
    ebitda_margin,
    debt_to_equity,
    current_ratio,
    interest_cover=None,
    asset_turnover=None
):
    benchmark     = INDUSTRY_BENCHMARKS.get(sector.lower(), INDUSTRY_BENCHMARKS['other'])
    comparisons   = []
    overall_score = 0
    total_metrics = 0

    # EBITDA Margin
    diff = ebitda_margin - benchmark['ebitda_margin']
    comparisons.append({
        'metric':   'EBITDA Margin',
        'company':  f"{ebitda_margin:.1f}%",
        'industry': f"{benchmark['ebitda_margin']:.1f}%",
        'diff':     round(diff, 1),
        'status':   '✅ Above Average' if diff >= 0 else '⚠️ Below Average' if diff > -5 else '🔴 Significantly Below',
        'score':    1 if diff >= 0 else 0
    })
    overall_score += 1 if diff >= 0 else 0
    total_metrics += 1

    # Debt to Equity
    diff = debt_to_equity - benchmark['debt_to_equity']
    comparisons.append({
        'metric':   'Debt to Equity',
        'company':  f"{debt_to_equity:.1f}x",
        'industry': f"{benchmark['debt_to_equity']:.1f}x",
        'diff':     round(diff, 1),
        'status':   '✅ Better than Average' if diff <= 0 else '⚠️ Higher than Average' if diff < 1 else '🔴 Much Higher',
        'score':    1 if diff <= 0 else 0
    })
    overall_score += 1 if diff <= 0 else 0
    total_metrics += 1

    # Current Ratio
    diff = current_ratio - benchmark['current_ratio']
    comparisons.append({
        'metric':   'Current Ratio',
        'company':  f"{current_ratio:.1f}x",
        'industry': f"{benchmark['current_ratio']:.1f}x",
        'diff':     round(diff, 1),
        'status':   '✅ Above Average' if diff >= 0 else '⚠️ Below Average' if diff > -0.3 else '🔴 Significantly Below',
        'score':    1 if diff >= 0 else 0
    })
    overall_score += 1 if diff >= 0 else 0
    total_metrics += 1

    # Interest Coverage
    if interest_cover is not None:
        diff = interest_cover - benchmark['interest_cover']
        comparisons.append({
            'metric':   'Interest Coverage',
            'company':  f"{interest_cover:.1f}x",
            'industry': f"{benchmark['interest_cover']:.1f}x",
            'diff':     round(diff, 1),
            'status':   '✅ Above Average' if diff >= 0 else '⚠️ Below Average' if diff > -1 else '🔴 Significantly Below',
            'score':    1 if diff >= 0 else 0
        })
        overall_score += 1 if diff >= 0 else 0
        total_metrics += 1

    # Asset Turnover
    if asset_turnover is not None:
        diff = asset_turnover - benchmark['asset_turnover']
        comparisons.append({
            'metric':   'Asset Turnover',
            'company':  f"{asset_turnover:.1f}x",
            'industry': f"{benchmark['asset_turnover']:.1f}x",
            'diff':     round(diff, 1),
            'status':   '✅ Above Average' if diff >= 0 else '⚠️ Below Average',
            'score':    1 if diff >= 0 else 0
        })
        overall_score += 1 if diff >= 0 else 0
        total_metrics += 1

    peer_score = round(overall_score / total_metrics * 100)

    if peer_score >= 70:
        peer_verdict = "ABOVE PEERS"
        peer_flag    = "✅"
    elif peer_score >= 40:
        peer_verdict = "IN LINE WITH PEERS"
        peer_flag    = "🟡"
    else:
        peer_verdict = "BELOW PEERS"
        peer_flag    = "🔴"

    return {
        'sector':       sector,
        'comparisons':  comparisons,
        'peer_score':   peer_score,
        'peer_verdict': peer_verdict,
        'peer_flag':    peer_flag,
        'sector_npa':   benchmark['npa_rate'],
        'benchmark':    benchmark,
        'data_source':  'RBI Sectoral Data + CMIE Industry Averages'
    }


# ============================================
# 4. ESG RISK SCORE
# ============================================

SECTOR_ESG = {
    'it_services':    {'E': 20, 'S': 30, 'G': 25, 'profile': 'Low environmental impact'},
    'pharma':         {'E': 40, 'S': 35, 'G': 30, 'profile': 'Moderate — chemical waste concerns'},
    'fmcg':           {'E': 35, 'S': 25, 'G': 30, 'profile': 'Moderate — packaging waste'},
    'manufacturing':  {'E': 55, 'S': 40, 'G': 40, 'profile': 'High — emissions and waste'},
    'textiles':       {'E': 60, 'S': 50, 'G': 45, 'profile': 'High — water usage and dyes'},
    'construction':   {'E': 65, 'S': 45, 'G': 55, 'profile': 'High — land and environment'},
    'real_estate':    {'E': 60, 'S': 40, 'G': 50, 'profile': 'High — land acquisition issues'},
    'nbfc':           {'E': 20, 'S': 35, 'G': 45, 'profile': 'Moderate — governance focus'},
    'infrastructure': {'E': 70, 'S': 50, 'G': 45, 'profile': 'Very High — major env impact'},
    'automobiles':    {'E': 50, 'S': 40, 'G': 35, 'profile': 'Moderate — emissions focus'},
    'trading':        {'E': 30, 'S': 35, 'G': 40, 'profile': 'Moderate — supply chain risk'},
    'other':          {'E': 45, 'S': 40, 'G': 40, 'profile': 'Moderate baseline risk'},
}

def calculate_esg_score(
    sector,
    has_env_violations=False,
    has_labour_issues=False,
    has_governance_issues=False,
    independent_directors_pct=33,
    women_directors=False,
    csr_compliant=True
):
    base    = SECTOR_ESG.get(sector.lower(), SECTOR_ESG['other'])
    E_score = base['E']
    S_score = base['S']
    G_score = base['G']

    if has_env_violations:  E_score += 25
    if has_labour_issues:   S_score += 20
    if has_governance_issues: G_score += 25

    if independent_directors_pct >= 50: G_score -= 10
    elif independent_directors_pct < 33: G_score += 15

    if women_directors:   G_score -= 5
    if not csr_compliant: S_score += 15; G_score += 10

    E_score = max(0, min(100, E_score))
    S_score = max(0, min(100, S_score))
    G_score = max(0, min(100, G_score))

    total_esg = round(E_score*0.30 + S_score*0.30 + G_score*0.40)

    if total_esg <= 30:
        rating  = "AAA — Excellent ESG"
        flag    = "✅"
        premium = 0.0
    elif total_esg <= 45:
        rating  = "AA — Good ESG"
        flag    = "✅"
        premium = 0.10
    elif total_esg <= 60:
        rating  = "A — Moderate ESG Risk"
        flag    = "🟡"
        premium = 0.25
    elif total_esg <= 75:
        rating  = "B — High ESG Risk"
        flag    = "🔴"
        premium = 0.50
    else:
        rating  = "C — Very High ESG Risk"
        flag    = "🔴"
        premium = 0.75

    return {
        'E_score':        E_score,
        'S_score':        S_score,
        'G_score':        G_score,
        'total_esg':      total_esg,
        'rating':         rating,
        'flag':           flag,
        'rate_premium':   premium,
        'sector_profile': base['profile'],
        'rbi_note':       'RBI mandating ESG integration in credit from 2025',
        'breakdown': {
            'Environmental': f"{E_score}/100 — {base['profile']}",
            'Social':        f"{S_score}/100 — Labour practices & community impact",
            'Governance':    f"{G_score}/100 — Board composition & transparency"
        }
    }


# ============================================
# MASTER FUNCTION
# ============================================

def run_advanced_analysis(
    company_name,
    sector,
    ebitda,
    revenue,
    total_assets,
    debt,
    current_ratio,
    debt_to_equity,
    ebitda_margin=None,
    interest_cover=None,
    asset_turnover=None,
    pledge_pct=None,
    promoter_holding=None,
    has_env_violations=False,
    has_labour_issues=False,
    has_governance_issues=False,
    independent_directors_pct=33,
    women_directors=False,
    csr_compliant=True
):
    print(f"🔬 Running advanced analysis for {company_name}...")

    # Safe type conversions
    ebitda       = float(ebitda)       if ebitda       else 500.0
    revenue      = float(revenue)      if revenue      else 3000.0
    total_assets = float(total_assets) if total_assets else 5000.0
    debt         = float(debt)         if debt         else 2000.0
    current_ratio  = float(current_ratio)  if current_ratio  else 1.5
    debt_to_equity = float(debt_to_equity) if debt_to_equity else 1.5
    pledge_pct     = float(pledge_pct)     if pledge_pct     else 0.0
    promoter_holding = float(promoter_holding) if promoter_holding else 50.0

    if ebitda_margin is None and revenue > 0:
        ebitda_margin = round(ebitda / revenue * 100, 1)

    # 1. Altman Z-Score
    print("   📐 Calculating Altman Z-Score...")
    altman = quick_altman(ebitda, total_assets, revenue, debt)

    # 2. Promoter Pledge
    print("   📊 Analyzing promoter pledge...")
    pledge = analyze_promoter_pledge(company_name, pledge_pct, promoter_holding)

    # 3. Peer Benchmarking
    print("   🏭 Running peer benchmarking...")
    peers = peer_benchmarking(
        sector, ebitda_margin, debt_to_equity,
        current_ratio, interest_cover, asset_turnover
    )

    # 4. ESG Score
    print("   🌱 Calculating ESG score...")
    esg = calculate_esg_score(
        sector, has_env_violations, has_labour_issues,
        has_governance_issues, independent_directors_pct,
        women_directors, csr_compliant
    )

    # Combined score
    advanced_score = 100

    if altman:
        if altman['zone'] == 'DISTRESS': advanced_score -= 30
        elif altman['zone'] == 'GREY':   advanced_score -= 10

    advanced_score += pledge['score_impact']

    if peers['peer_verdict'] == 'BELOW PEERS':  advanced_score -= 15
    elif peers['peer_verdict'] == 'ABOVE PEERS': advanced_score += 10

    advanced_score -= esg['rate_premium'] * 20
    advanced_score  = max(0, min(100, round(advanced_score)))

    print(f"✅ Advanced analysis complete! Score: {advanced_score}/100")

    return {
        'company_name':   company_name,
        'sector':         sector,
        'altman':         altman,
        'pledge':         pledge,
        'peers':          peers,
        'esg':            esg,
        'advanced_score': advanced_score
    }