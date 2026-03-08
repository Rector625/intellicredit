# ============================================
# ml_model_new.py — The Brain of Intelli-Credit
# ============================================

import shap
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ============================================
# Sector Risk Multipliers
# Based on RBI NPA data by sector
# ============================================

SECTOR_RISK = {
    'it_services':    0.82,
    'pharma':         0.88,
    'fmcg':           0.90,
    'automobiles':    0.95,
    'manufacturing':  1.00,
    'textiles':       1.15,
    'real_estate':    1.20,
    'nbfc':           1.10,
    'construction':   1.25,
    'infrastructure': 1.18,
    'trading':        1.12,
    'other':          1.00,
}

def get_sector_multiplier(sector):
    return SECTOR_RISK.get(sector.lower(), 1.00)


# ============================================
# RBI Repo Rate
# ============================================

RBI_REPO_RATE = 6.50  # As of March 2026


# ============================================
# Generate Training Data
# ============================================

def generate_training_data(n_samples=5000):
    np.random.seed(42)

    data = pd.DataFrame({
        'gst_mismatch':     np.random.uniform(0, 40, n_samples),
        'litigation':       np.random.poisson(1, n_samples),
        'factory_util':     np.random.normal(65, 15, n_samples).clip(20, 100),
        'ebitda':           np.random.lognormal(3, 1, n_samples) * 10,
        'collateral_ratio': np.random.uniform(0.5, 3, n_samples),
        'od_frequency':     np.random.uniform(0, 40, n_samples),
        'debt_to_equity':   np.random.uniform(0.5, 4, n_samples),
        'current_ratio':    np.random.uniform(0.5, 3, n_samples),
    })

    score = (
        100
        - data['gst_mismatch'] * 1.5
        - data['litigation'] * 10
        + data['factory_util'] * 0.5
        + np.log1p(data['ebitda']) * 3
        + data['collateral_ratio'] * 8
        - data['od_frequency'] * 0.8
        - data['debt_to_equity'] * 5
        + data['current_ratio'] * 4
    )

    probability = 1 / (1 + np.exp(-(score - 50) / 15))
    data['approved'] = (np.random.random(n_samples) < probability).astype(int)

    return data


# ============================================
# Early Warning System — COMPLETE
# ============================================

def early_warning_system(gst_mismatch, litigation, factory_util,
                          od_frequency, debt_to_equity, current_ratio,
                          sector='other'):
    warnings    = []
    green_flags = []

    # GST warnings
    if gst_mismatch > 15:
        warnings.append({
            'flag':    '🔴 HIGH',
            'area':    'GST Compliance',
            'message': f'GST mismatch at {gst_mismatch}% — approaching critical threshold of 20%'
        })
    elif gst_mismatch > 8:
        warnings.append({
            'flag':    '🟡 WATCH',
            'area':    'GST Compliance',
            'message': f'GST mismatch at {gst_mismatch}% — monitor next 2 quarters'
        })
    else:
        green_flags.append('✅ GST compliance healthy')

    # Litigation warnings
    if litigation > 1:
        warnings.append({
            'flag':    '🔴 HIGH',
            'area':    'Legal Risk',
            'message': f'{litigation} active litigation cases — monitor for escalation'
        })
    elif litigation == 1:
        warnings.append({
            'flag':    '🟡 WATCH',
            'area':    'Legal Risk',
            'message': '1 litigation case — track resolution timeline'
        })
    else:
        green_flags.append('✅ No legal disputes')

    # Operations warnings
    if factory_util < 50:
        warnings.append({
            'flag':    '🔴 HIGH',
            'area':    'Operations',
            'message': f'Factory at {factory_util}% — significant underutilization'
        })
    elif factory_util < 65:
        warnings.append({
            'flag':    '🟡 WATCH',
            'area':    'Operations',
            'message': f'Factory at {factory_util}% — below optimal utilization'
        })
    else:
        green_flags.append(f'✅ Operations healthy at {factory_util}%')

    # OD frequency warnings
    if od_frequency > 25:
        warnings.append({
            'flag':    '🔴 HIGH',
            'area':    'Cash Flow',
            'message': f'Overdraft frequency {od_frequency}% — severe liquidity stress'
        })
    elif od_frequency > 15:
        warnings.append({
            'flag':    '🟡 WATCH',
            'area':    'Cash Flow',
            'message': f'Overdraft frequency {od_frequency}% — monitor cash flows'
        })
    else:
        green_flags.append('✅ Cash flow stable')

    # Leverage warnings
    if debt_to_equity > 2.5:
        warnings.append({
            'flag':    '🔴 HIGH',
            'area':    'Leverage',
            'message': f'D/E ratio {debt_to_equity:.1f}x — highly leveraged'
        })
    elif debt_to_equity > 1.8:
        warnings.append({
            'flag':    '🟡 WATCH',
            'area':    'Leverage',
            'message': f'D/E ratio {debt_to_equity:.1f}x — moderate leverage'
        })
    else:
        green_flags.append(f'✅ Leverage healthy at {debt_to_equity:.1f}x')

    # Liquidity warnings
    if current_ratio < 1.2:
        warnings.append({
            'flag':    '🔴 HIGH',
            'area':    'Liquidity',
            'message': f'Current ratio {current_ratio:.1f}x — tight liquidity'
        })
    elif current_ratio < 1.5:
        warnings.append({
            'flag':    '🟡 WATCH',
            'area':    'Liquidity',
            'message': f'Current ratio {current_ratio:.1f}x — monitor working capital'
        })
    else:
        green_flags.append(f'✅ Liquidity strong at {current_ratio:.1f}x')

    # Sector specific warnings
    high_risk_sectors = ['construction', 'real_estate', 'textiles', 'infrastructure']
    if sector.lower() in high_risk_sectors:
        warnings.append({
            'flag':    '🟡 WATCH',
            'area':    'Sector Risk',
            'message': f'{sector.title()} sector has elevated NPA history — monitor closely'
        })

    return {
        'warnings':      warnings,
        'green_flags':   green_flags,
        'warning_count': len(warnings),
        'risk_level':    'HIGH' if len(warnings) >= 3 else 'MODERATE' if len(warnings) >= 1 else 'LOW'
    }


# ============================================
# Five Cs of Credit Framework
# ============================================

def calculate_five_cs(
    litigation=0,
    research_score=75,
    pledge_pct=0,
    ebitda=50,
    revenue=200,
    od_frequency=10,
    debt_to_equity=1.5,
    current_ratio=1.5,
    retained_earnings_ratio=0.3,
    collateral_ratio=1.5,
    sector='other',
    gst_mismatch=10
):
    # ── CHARACTER ────────────────────────────
    char_score = 100
    char_flags = []

    if litigation > 3:
        char_score -= 35
        char_flags.append(f"Critical: {litigation} active litigation cases")
    elif litigation > 1:
        char_score -= 20
        char_flags.append(f"Warning: {litigation} litigation cases pending")
    elif litigation > 0:
        char_score -= 10
        char_flags.append(f"Note: {litigation} litigation case — monitor")

    if pledge_pct > 50:
        char_score -= 25
        char_flags.append(f"Critical: {pledge_pct}% promoter shares pledged")
    elif pledge_pct > 25:
        char_score -= 15
        char_flags.append(f"Warning: {pledge_pct}% promoter pledge")

    if research_score < 40:
        char_score -= 20
        char_flags.append("Negative media sentiment detected")
    elif research_score < 60:
        char_score -= 10
        char_flags.append("Moderate media concerns")

    char_score = max(0, min(100, char_score))

    # ── CAPACITY ─────────────────────────────
    cap_score  = 100
    cap_flags  = []

    ebitda_margin = (ebitda / max(revenue, 1)) * 100
    if ebitda_margin < 5:
        cap_score -= 35
        cap_flags.append(f"Critical: EBITDA margin only {ebitda_margin:.1f}%")
    elif ebitda_margin < 10:
        cap_score -= 20
        cap_flags.append(f"Warning: Low EBITDA margin of {ebitda_margin:.1f}%")
    elif ebitda_margin > 20:
        cap_flags.append(f"Strong EBITDA margin of {ebitda_margin:.1f}%")

    if od_frequency > 25:
        cap_score -= 25
        cap_flags.append(f"Critical: {od_frequency}% OD frequency — cash stress")
    elif od_frequency > 10:
        cap_score -= 10
        cap_flags.append(f"Moderate OD frequency: {od_frequency}%")

    cap_score = max(0, min(100, cap_score))

    # ── CAPITAL ──────────────────────────────
    capital_score = 100
    capital_flags = []

    if debt_to_equity > 3:
        capital_score -= 35
        capital_flags.append(f"Critical: D/E ratio {debt_to_equity:.1f}x — highly leveraged")
    elif debt_to_equity > 2:
        capital_score -= 20
        capital_flags.append(f"Warning: D/E ratio {debt_to_equity:.1f}x")
    else:
        capital_flags.append(f"Healthy D/E ratio of {debt_to_equity:.1f}x")

    if current_ratio < 1:
        capital_score -= 30
        capital_flags.append("Critical: Current ratio below 1 — cannot meet obligations")
    elif current_ratio < 1.5:
        capital_score -= 15
        capital_flags.append(f"Warning: Tight liquidity at {current_ratio:.1f}x")
    else:
        capital_flags.append(f"Strong liquidity at {current_ratio:.1f}x")

    capital_score = max(0, min(100, capital_score))

    # ── COLLATERAL ───────────────────────────
    coll_score = 100
    coll_flags = []

    if collateral_ratio < 0.75:
        coll_score -= 40
        coll_flags.append(f"Critical: Collateral cover only {collateral_ratio:.1f}x — insufficient")
    elif collateral_ratio < 1.0:
        coll_score -= 25
        coll_flags.append(f"Warning: Low collateral cover of {collateral_ratio:.1f}x")
    elif collateral_ratio < 1.5:
        coll_score -= 10
        coll_flags.append(f"Adequate collateral at {collateral_ratio:.1f}x")
    else:
        coll_flags.append(f"Strong collateral cover of {collateral_ratio:.1f}x")

    coll_score = max(0, min(100, coll_score))

    # ── CONDITIONS ───────────────────────────
    cond_score = 100
    cond_flags = []

    sector_multiplier = get_sector_multiplier(sector)
    if sector_multiplier > 1.15:
        cond_score -= 25
        cond_flags.append(f"High risk sector: {sector} (NPA rate elevated)")
    elif sector_multiplier > 1.05:
        cond_score -= 10
        cond_flags.append(f"Moderate sector risk: {sector}")
    else:
        cond_flags.append(f"Favorable sector conditions: {sector}")

    if gst_mismatch > 20:
        cond_score -= 20
        cond_flags.append(f"Critical: {gst_mismatch}% GST mismatch — regulatory risk")
    elif gst_mismatch > 10:
        cond_score -= 10
        cond_flags.append(f"Warning: {gst_mismatch}% GST mismatch")
    else:
        cond_flags.append(f"GST compliance healthy at {gst_mismatch}% mismatch")

    cond_score = max(0, min(100, cond_score))

    # ── WEIGHTED TOTAL ────────────────────────
    total = (
        char_score    * 0.25 +
        cap_score     * 0.25 +
        capital_score * 0.20 +
        coll_score    * 0.20 +
        cond_score    * 0.10
    )

    # Decision reason
    all_flags = []
    if char_score    < 50: all_flags.append("high litigation/promoter risk")
    if cap_score     < 50: all_flags.append("insufficient repayment capacity")
    if capital_score < 50: all_flags.append("weak capital structure")
    if coll_score    < 50: all_flags.append("inadequate collateral cover")
    if cond_score    < 50: all_flags.append("adverse sector conditions")

    if total >= 70:
        decision_reason = f"Approved — strong Five Cs profile with score {round(total,1)}/100"
    elif total >= 50:
        decision_reason = f"Conditional approval — concerns in: {', '.join(all_flags)}" if all_flags else "Conditional approval — moderate risk profile"
    else:
        decision_reason = f"Rejected due to {' and '.join(all_flags)}" if all_flags else f"Rejected — insufficient Five Cs score of {round(total,1)}/100"

    return {
        'character':       {'score': round(char_score),    'flags': char_flags},
        'capacity':        {'score': round(cap_score),     'flags': cap_flags},
        'capital':         {'score': round(capital_score), 'flags': capital_flags},
        'collateral':      {'score': round(coll_score),    'flags': coll_flags},
        'conditions':      {'score': round(cond_score),    'flags': cond_flags},
        'total_five_cs':   round(total, 1),
        'decision_reason': decision_reason,
        'weights': {
            'Character':  '25%',
            'Capacity':   '25%',
            'Capital':    '20%',
            'Collateral': '20%',
            'Conditions': '10%'
        }
    }


# ============================================
# Interest Rate Calculator
# ============================================

def calculate_interest_rate(grade, sector='other'):
    sector_multiplier = get_sector_multiplier(sector)

    if grade.startswith('A'):
        risk_premium = 1.75
    elif grade.startswith('B'):
        risk_premium = 2.75
    elif grade.startswith('C'):
        risk_premium = 4.00
    else:
        return None

    if sector_multiplier > 1.15:
        sector_premium = 0.75
    elif sector_multiplier > 1.05:
        sector_premium = 0.50
    elif sector_multiplier < 0.90:
        sector_premium = -0.25
    else:
        sector_premium = 0.00

    final_rate = RBI_REPO_RATE + risk_premium + sector_premium

    return {
        'base_rate':      RBI_REPO_RATE,
        'risk_premium':   risk_premium,
        'sector_premium': sector_premium,
        'final_rate':     round(final_rate, 2),
        'display':        f"{final_rate:.2f}% (Repo + {risk_premium + sector_premium:.2f}%)"
    }


# ============================================
# Loan Limit Calculator
# ============================================

def calculate_loan_limit(ebitda, collateral_ratio, grade, sector='other'):
    if grade.startswith('A'):
        ebitda_multiple = 4.5
    elif grade.startswith('B'):
        ebitda_multiple = 3.5
    elif grade.startswith('C'):
        ebitda_multiple = 2.5
    else:
        return None

    sector_multiplier  = get_sector_multiplier(sector)
    collateral_cover   = 0.75 / sector_multiplier
    collateral_value   = collateral_ratio * ebitda
    ebitda_based       = ebitda * ebitda_multiple
    collateral_based   = collateral_value * collateral_cover
    recommended        = min(ebitda_based, collateral_based)

    return {
        'ebitda_based':    round(ebitda_based, 2),
        'collateral_based': round(collateral_based, 2),
        'recommended':     round(recommended, 2),
        'method_used':     'EBITDA' if ebitda_based < collateral_based else 'Collateral',
        'display':         f"₹{recommended:.1f} Cr"
    }


# ============================================
# Monte Carlo Stress Test
# ============================================

def monte_carlo_stress_test(gst_mismatch, litigation, factory_util,
                             ebitda, collateral_ratio, od_frequency,
                             debt_to_equity, current_ratio,
                             sector='other', simulations=1000):
    np.random.seed(123)
    approved_count = 0
    scores         = []
    loan_limits    = []

    for _ in range(simulations):
        s_gst  = np.clip(gst_mismatch  + np.random.normal(0, 3),   0,   40)
        s_lit  = max(0, litigation     + np.random.choice([0, 0, 0, 1, -1]))
        s_util = np.clip(factory_util  + np.random.normal(0, 8),   20,  100)
        s_ebit = ebitda                * np.random.uniform(0.75, 1.25)
        s_col  = np.clip(collateral_ratio + np.random.normal(0, 0.2), 0.3, 4)
        s_od   = np.clip(od_frequency  + np.random.normal(0, 5),    0,   40)
        s_de   = debt_to_equity        + np.random.normal(0, 0.3)
        s_cr   = np.clip(current_ratio + np.random.normal(0, 0.2),  0.3, 4)

        result = credit_model.predict(
            s_gst, s_lit, s_util,
            s_ebit, s_col, s_od,
            s_de, s_cr, sector
        )

        scores.append(result['score'])

        if result['approved']:
            approved_count += 1
            limit = calculate_loan_limit(s_ebit, s_col, result['grade'], sector)
            if limit:
                loan_limits.append(limit['recommended'])

    approval_rate = approved_count / simulations * 100

    return {
        'simulations':   simulations,
        'approval_rate': round(approval_rate, 1),
        'avg_score':     round(float(np.mean(scores)), 1),
        'worst_score':   round(float(np.percentile(scores, 5)), 1),
        'best_score':    round(float(np.percentile(scores, 95)), 1),
        'avg_limit':     round(float(np.mean(loan_limits)),          2) if loan_limits else 0,
        'worst_limit':   round(float(np.percentile(loan_limits, 5)), 2) if loan_limits else 0,
        'best_limit':    round(float(np.percentile(loan_limits, 95)),2) if loan_limits else 0,
        'verdict':       'ROBUST' if approval_rate > 75 else 'SENSITIVE' if approval_rate > 40 else 'FRAGILE'
    }
# ============================================
# SCENARIO-BASED STRESS TESTING
# India-specific macro stress scenarios
# ============================================

STRESS_SCENARIOS = {
    'Base Case': {
        'description':      'Current market conditions',
        'ebitda_shock':     1.00,
        'rate_shock':       0.00,
        'gst_shock':        0.00,
        'collateral_shock': 1.00,
        'od_shock':         0.00,
        'de_shock':         0.00,
        'color':            '#1A7A4A',
        'icon':             '🟢'
    },
    'RBI Rate Hike': {
        'description':      'RBI hikes repo rate by 100bps — debt servicing pressure',
        'ebitda_shock':     0.92,   # Finance costs eat into EBITDA
        'rate_shock':       1.00,   # +1% to interest rate
        'gst_shock':        0.00,
        'collateral_shock': 0.95,   # Asset values compress
        'od_shock':         3.00,   # More overdraft usage
        'de_shock':         0.20,   # Debt rises relative to equity
        'color':            '#D97706',
        'icon':             '🟡'
    },
    'Sector NPA Cycle': {
        'description':      '2018-style sector stress — elevated NPAs across industry',
        'ebitda_shock':     0.80,   # Revenue compression
        'rate_shock':       0.50,
        'gst_shock':        2.00,   # GST compliance slips
        'collateral_shock': 0.85,   # Collateral values fall
        'od_shock':         5.00,   # Cash flow stress
        'de_shock':         0.30,
        'color':            '#EA580C',
        'icon':             '🟠'
    },
    'GST Crackdown': {
        'description':      'Regulatory GST enforcement wave — revenue inflation exposed',
        'ebitda_shock':     0.88,
        'rate_shock':       0.00,
        'gst_shock':        8.00,   # Mismatch widens under scrutiny
        'collateral_shock': 1.00,
        'od_shock':         2.00,
        'de_shock':         0.10,
        'color':            '#C0392B',
        'icon':             '🔴'
    },
    'Promoter Stress': {
        'description':      'Pledge calls triggered — promoter liquidity crisis',
        'ebitda_shock':     0.85,
        'rate_shock':       0.25,
        'gst_shock':        1.00,
        'collateral_shock': 0.80,   # Pledged shares sold — collateral drops
        'od_shock':         8.00,   # Emergency overdraft usage
        'de_shock':         0.40,   # Emergency borrowing
        'color':            '#7F1D1D',
        'icon':             '🔴'
    },
}


def scenario_stress_test(
    gst_mismatch,
    litigation,
    factory_util,
    ebitda,
    collateral_ratio,
    od_frequency,
    debt_to_equity,
    current_ratio,
    sector='other',
    sims_per_scenario=200
):
    """
    Runs Monte Carlo across 5 India-specific stress scenarios.
    200 simulations per scenario = 1000 total.
    Returns scenario comparison table + conservative limit recommendation.
    """

    results        = {}
    all_limits     = []
    overall_robust = 0

    for scenario_name, params in STRESS_SCENARIOS.items():

        np.random.seed(42)
        approved_count = 0
        scores         = []
        loan_limits    = []

        # Apply scenario shocks to base inputs
        sc_ebitda    = ebitda           * params['ebitda_shock']
        sc_gst       = min(gst_mismatch + params['gst_shock'], 40)
        sc_col       = max(collateral_ratio * params['collateral_shock'], 0.3)
        sc_od        = min(od_frequency  + params['od_shock'],  40)
        sc_de        = debt_to_equity   + params['de_shock']
        sc_cr        = current_ratio

        for _ in range(sims_per_scenario):
            # Add random noise on top of scenario shock
            s_gst  = np.clip(sc_gst  + np.random.normal(0, 2),   0,  40)
            s_lit  = max(0, litigation + np.random.choice([0,0,0,1,-1]))
            s_util = np.clip(factory_util + np.random.normal(0, 6), 20, 100)
            s_ebit = sc_ebitda * np.random.uniform(0.90, 1.10)
            s_col  = np.clip(sc_col  + np.random.normal(0, 0.15), 0.3, 4)
            s_od   = np.clip(sc_od   + np.random.normal(0, 3),    0,  40)
            s_de   = sc_de + np.random.normal(0, 0.2)
            s_cr   = np.clip(sc_cr   + np.random.normal(0, 0.15), 0.3, 4)

            result = credit_model.predict(
                s_gst, s_lit, s_util,
                s_ebit, s_col, s_od,
                s_de, s_cr, sector
            )

            scores.append(result['score'])

            if result['approved']:
                approved_count += 1
                limit = calculate_loan_limit(s_ebit, s_col, result['grade'], sector)
                if limit:
                    loan_limits.append(limit['recommended'])
                    all_limits.append(limit['recommended'])

        approval_rate = round(approved_count / sims_per_scenario * 100, 1)
        avg_score     = round(float(np.mean(scores)), 1)
        worst_score   = round(float(np.percentile(scores, 5)), 1)

        if approval_rate > 75:
            verdict       = 'ROBUST'
            overall_robust += 1
        elif approval_rate > 40:
            verdict       = 'SENSITIVE'
        else:
            verdict       = 'FRAGILE'

        avg_limit   = round(float(np.mean(loan_limits)),           1) if loan_limits else 0
        worst_limit = round(float(np.percentile(loan_limits, 10)), 1) if loan_limits else 0

        results[scenario_name] = {
            'description':   params['description'],
            'approval_rate': approval_rate,
            'avg_score':     avg_score,
            'worst_score':   worst_score,
            'avg_limit':     avg_limit,
            'worst_limit':   worst_limit,
            'verdict':       verdict,
            'color':         params['color'],
            'icon':          params['icon'],
            'sims':          sims_per_scenario,
        }

    # Conservative limit = 10th percentile across ALL scenarios
    conservative_limit = round(float(np.percentile(all_limits, 10)), 1) if all_limits else 0
    expected_limit     = round(float(np.percentile(all_limits, 50)), 1) if all_limits else 0
    optimistic_limit   = round(float(np.percentile(all_limits, 90)), 1) if all_limits else 0

    # Overall verdict
    if overall_robust >= 4:
        overall_verdict = 'ROBUST'
        overall_color   = '#1A7A4A'
    elif overall_robust >= 2:
        overall_verdict = 'SENSITIVE'
        overall_color   = '#D97706'
    else:
        overall_verdict = 'FRAGILE'
        overall_color   = '#C0392B'

    return {
        'scenarios':           results,
        'total_simulations':   len(STRESS_SCENARIOS) * sims_per_scenario,
        'overall_verdict':     overall_verdict,
        'overall_color':       overall_color,
        'robust_count':        overall_robust,
        'conservative_limit':  conservative_limit,
        'expected_limit':      expected_limit,
        'optimistic_limit':    optimistic_limit,
        'recommendation':      (
            f"Based on {len(STRESS_SCENARIOS)} stress scenarios, "
            f"recommended limit is ₹{conservative_limit} Cr "
            f"(conservative — holds up even in adverse conditions)"
        )
    }

# ============================================
# Credit Model Class
# ============================================

class CreditModel:

    def __init__(self):
        self.model        = None
        self.accuracy     = None
        self.explainer    = None
        self.feature_names = [
            'gst_mismatch',
            'litigation',
            'factory_util',
            'ebitda',
            'collateral_ratio',
            'od_frequency',
            'debt_to_equity',
            'current_ratio'
        ]

    def train(self):
        data = generate_training_data()
        X    = data[self.feature_names]
        y    = data['approved']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=42
        )
        self.model.fit(X_train, y_train)

        y_pred        = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)

        print(f"✅ Model trained successfully!")
        print(f"📊 Accuracy: {self.accuracy:.1%}")

        self.explainer = shap.TreeExplainer(self.model)
        print("✅ SHAP explainer ready!")

        return self

    def predict(self, gst_mismatch, litigation, factory_util,
                ebitda, collateral_ratio, od_frequency,
                debt_to_equity, current_ratio, sector='other'):

        input_data = pd.DataFrame([{
            'gst_mismatch':     gst_mismatch,
            'litigation':       litigation,
            'factory_util':     factory_util,
            'ebitda':           ebitda,
            'collateral_ratio': collateral_ratio,
            'od_frequency':     od_frequency,
            'debt_to_equity':   debt_to_equity,
            'current_ratio':    current_ratio
        }])

        prediction   = self.model.predict(input_data)[0]
        probability  = self.model.predict_proba(input_data)[0]
        explanations = self._explain(input_data)
        shap_values  = self._shap_explain(input_data)
        score        = round(probability[1] * 100, 1)

        sector_multiplier = get_sector_multiplier(sector)
        adjusted_score    = round(score / sector_multiplier, 1)

        if adjusted_score >= 75:
            grade = "A — Low Risk"
        elif adjusted_score >= 60:
            grade = "B — Moderate Risk"
        elif adjusted_score >= 40:
            grade = "C — High Risk"
        else:
            grade = "D — Very High Risk"

        ews        = early_warning_system(
            gst_mismatch, litigation, factory_util,
            od_frequency, debt_to_equity, current_ratio, sector
        )
        interest   = calculate_interest_rate(grade, sector)
        loan_limit = calculate_loan_limit(ebitda, collateral_ratio, grade, sector)

        return {
            'approved':          bool(prediction == 1),
            'score':             adjusted_score,
            'raw_score':         score,
            'grade':             grade,
            'confidence':        round(max(probability) * 100, 1),
            'explanations':      explanations,
            'shap':              shap_values,
            'sector':            sector,
            'sector_multiplier': sector_multiplier,
            'ews':               ews,
            'interest':          interest,
            'loan_limit':        loan_limit
        }

    def _explain(self, input_data):
        explanations = []

        for feature in self.feature_names:
            value = input_data[feature].values[0]

            if feature == 'gst_mismatch':
                if value > 20:
                    explanations.append({'factor': 'GST Mismatch',        'value': f'{value:.1f}%',      'impact': 'HIGH RISK', 'detail': f'Revenue inflation suspected — {value:.1f}% mismatch between GSTR-2A and 3B', 'type': 'critical'})
                elif value > 10:
                    explanations.append({'factor': 'GST Mismatch',        'value': f'{value:.1f}%',      'impact': 'MODERATE',  'detail': f'Moderate mismatch of {value:.1f}% needs verification',                        'type': 'warning'})
                else:
                    explanations.append({'factor': 'GST Mismatch',        'value': f'{value:.1f}%',      'impact': 'GOOD',      'detail': f'GST returns consistent at {value:.1f}% mismatch',                             'type': 'positive'})

            elif feature == 'litigation':
                if value > 2:
                    explanations.append({'factor': 'Litigation',          'value': f'{int(value)} cases','impact': 'CRITICAL',  'detail': f'{int(value)} pending cases severely impact creditworthiness',                  'type': 'critical'})
                elif value > 0:
                    explanations.append({'factor': 'Litigation',          'value': f'{int(value)} case', 'impact': 'CONCERN',   'detail': f'{int(value)} litigation case needs monitoring',                                'type': 'warning'})
                else:
                    explanations.append({'factor': 'Litigation',          'value': 'None',               'impact': 'GOOD',      'detail': 'No pending litigation cases found',                                             'type': 'positive'})

            elif feature == 'factory_util':
                if value < 40:
                    explanations.append({'factor': 'Factory Utilization', 'value': f'{value:.0f}%',      'impact': 'CRITICAL',  'detail': f'Only {value:.0f}% capacity — severe operational concern',                     'type': 'critical'})
                elif value < 60:
                    explanations.append({'factor': 'Factory Utilization', 'value': f'{value:.0f}%',      'impact': 'WARNING',   'detail': f'Below average utilization at {value:.0f}%',                                   'type': 'warning'})
                else:
                    explanations.append({'factor': 'Factory Utilization', 'value': f'{value:.0f}%',      'impact': 'GOOD',      'detail': f'Healthy operations at {value:.0f}% capacity',                                 'type': 'positive'})

            elif feature == 'debt_to_equity':
                if value > 3:
                    explanations.append({'factor': 'Debt to Equity',      'value': f'{value:.1f}x',      'impact': 'HIGH RISK', 'detail': f'Very high leverage at {value:.1f}x — company heavily debt funded',            'type': 'critical'})
                elif value > 2:
                    explanations.append({'factor': 'Debt to Equity',      'value': f'{value:.1f}x',      'impact': 'MODERATE',  'detail': f'Moderate leverage at {value:.1f}x',                                           'type': 'warning'})
                else:
                    explanations.append({'factor': 'Debt to Equity',      'value': f'{value:.1f}x',      'impact': 'GOOD',      'detail': f'Healthy leverage ratio at {value:.1f}x',                                      'type': 'positive'})

            elif feature == 'current_ratio':
                if value < 1:
                    explanations.append({'factor': 'Current Ratio',       'value': f'{value:.1f}x',      'impact': 'CRITICAL',  'detail': 'Current ratio below 1 — cannot cover short term obligations',                  'type': 'critical'})
                elif value < 1.5:
                    explanations.append({'factor': 'Current Ratio',       'value': f'{value:.1f}x',      'impact': 'WARNING',   'detail': f'Tight liquidity at {value:.1f}x current ratio',                               'type': 'warning'})
                else:
                    explanations.append({'factor': 'Current Ratio',       'value': f'{value:.1f}x',      'impact': 'GOOD',      'detail': f'Strong liquidity at {value:.1f}x current ratio',                              'type': 'positive'})

        return explanations

    def _shap_explain(self, input_data):
        shap_vals = self.explainer.shap_values(input_data)

        if isinstance(shap_vals, list):
            vals = shap_vals[1][0]
        else:
            vals = shap_vals[0]

        shap_explanation = []
        for i, feature in enumerate(self.feature_names):
            value       = input_data[feature].values[0]
            # Fix — convert to plain float FIRST before any comparison
            impact      = float(np.array(vals[i]).flatten()[0])

            shap_explanation.append({
                'feature':   feature.replace('_', ' ').title(),
                'value':     round(float(value), 2),
                'impact':    round(impact, 3),
                'direction': 'increases approval' if impact > 0 else 'decreases approval',
                'strength':  'strong' if abs(impact) > 0.1 else 'moderate' if abs(impact) > 0.05 else 'weak'
            })

        shap_explanation.sort(key=lambda x: abs(x['impact']), reverse=True)
        return shap_explanation

    def get_feature_importance(self):
        importance = self.model.feature_importances_
        return dict(zip(self.feature_names, [round(i, 3) for i in importance]))

    def get_accuracy(self):
        return round(self.accuracy, 2)


# ============================================
# Train model when file loads
# ============================================

print("🔄 Training Credit Model...")
credit_model = CreditModel()
credit_model.train()


# ============================================
# Public functions for app.py to use
# ============================================

def predict_loan(gst_mismatch, litigation, factory_util,
                 ebitda=50, collateral_ratio=1.5,
                 od_frequency=10, debt_to_equity=1.5,
                 current_ratio=1.5, sector='other',
                 revenue=200, research_score=75, pledge_pct=0):

    result = credit_model.predict(
        gst_mismatch, litigation, factory_util,
        ebitda, collateral_ratio, od_frequency,
        debt_to_equity, current_ratio, sector
    )

    five_cs = calculate_five_cs(
        litigation=litigation,
        research_score=research_score,
        pledge_pct=pledge_pct,
        ebitda=ebitda,
        revenue=revenue,
        od_frequency=od_frequency,
        debt_to_equity=debt_to_equity,
        current_ratio=current_ratio,
        collateral_ratio=collateral_ratio,
        sector=sector,
        gst_mismatch=gst_mismatch
    )

    result['five_cs']         = five_cs
    result['decision_reason'] = five_cs['decision_reason']

    return result

def get_feature_importance():
    return credit_model.get_feature_importance()

def get_model_accuracy():
    return credit_model.get_accuracy()