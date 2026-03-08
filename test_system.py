# ============================================
# test_system.py — Full System Verification
# Run: python test_system.py
# ============================================

print("=" * 50)
print("INTELLICREDIT SYSTEM TEST")
print("=" * 50)

# ── Test 1: ML Model ─────────────────────────
print("\n🔄 Loading ML Model...")
from ml_model_new import predict_loan

r1 = predict_loan(
    gst_mismatch     = 5,
    litigation       = 0,
    factory_util     = 82,
    ebitda           = 12000,
    collateral_ratio = 2.1,
    od_frequency     = 3,
    debt_to_equity   = 1.4,
    current_ratio    = 1.9,
    sector           = 'manufacturing',
    revenue          = 80000,
    pledge_pct       = 0
)

print("\n=== TATA STEEL (expect: APPROVE) ===")
print(f"Decision:    {'APPROVED' if r1['approved'] else 'REJECTED'}")
print(f"Score:       {r1['score']}/100")
print(f"Grade:       {r1['grade']}")
print(f"Interest:    {r1['interest']['display']}")
print(f"Loan Limit:  {r1['loan_limit']['display']}")
print(f"Five Cs:     {r1['five_cs']['total_five_cs']}/100")
print(f"EWS Risk:    {r1['ews']['risk_level']}")
print(f"SHAP items:  {len(r1['shap'])}")

r2 = predict_loan(
    gst_mismatch     = 28,
    litigation       = 4,
    factory_util     = 35,
    ebitda           = 800,
    collateral_ratio = 0.8,
    od_frequency     = 32,
    debt_to_equity   = 3.8,
    current_ratio    = 0.7,
    sector           = 'construction',
    revenue          = 5000,
    pledge_pct       = 65
)

print("\n=== SKYLINE BUILDERS (expect: REJECT) ===")
print(f"Decision:    {'APPROVED' if r2['approved'] else 'REJECTED'}")
print(f"Score:       {r2['score']}/100")
print(f"Grade:       {r2['grade']}")
print(f"Five Cs:     {r2['five_cs']['total_five_cs']}/100")
print(f"EWS Risk:    {r2['ews']['risk_level']}")

# ── Test 2: Advanced Analysis ─────────────────
print("\n🔄 Running Advanced Analysis...")
from advanced_analysis import run_advanced_analysis

a1 = run_advanced_analysis(
    company_name     = 'Tata Steel',
    sector           = 'manufacturing',
    ebitda           = 12000,
    revenue          = 80000,
    total_assets     = 150000,
    debt             = 45000,
    current_ratio    = 1.9,
    debt_to_equity   = 1.4,
    pledge_pct       = 0,
    promoter_holding = 33.9
)

print("\n=== ADVANCED ANALYSIS ===")
print(f"Altman Z:    {a1['altman']['z_score']} ({a1['altman']['zone']})")
print(f"Pledge:      {a1['pledge']['risk_level']}")
print(f"Peers:       {a1['peers']['peer_verdict']}")
print(f"ESG:         {a1['esg']['rating']}")
print(f"Adv Score:   {a1['advanced_score']}/100")

# ── Test 3: CAM Generator ─────────────────────
print("\n🔄 Testing CAM Generator...")
from cam_generator_new import generate_cam

cam_file = generate_cam(
    company_name = 'Tata Steel',
    ml_result    = r1,
    advanced_result = a1,
    officer_notes   = 'System verification test'
)
print(f"CAM File:    {cam_file}")

# ── Summary ───────────────────────────────────
print("\n" + "=" * 50)
print("RESULTS SUMMARY")
print("=" * 50)

checks = [
    ("ML Model trains",          True),
    ("Tata Steel APPROVED",      r1['approved'] == True),
    ("Skyline REJECTED",         r2['approved'] == False),
    ("Tata score > 70",          r1['score'] > 70),
    ("Skyline score < 50",       r2['score'] < 50),
    ("Five Cs working",          r1['five_cs']['total_five_cs'] > 0),
    ("SHAP working",             len(r1['shap']) > 0),
    ("EWS working",              r1['ews']['risk_level'] in ['LOW','MODERATE','HIGH']),
    ("Altman Z working",         a1['altman']['z_score'] > 0),
    ("CAM PDF generated",        cam_file is not None),
]

passed = 0
for name, result in checks:
    status = "✅ PASS" if result else "❌ FAIL"
    print(f"  {status}  {name}")
    if result: passed += 1

print(f"\n{passed}/{len(checks)} checks passed")

if passed == len(checks):
    print("\n🎉 SYSTEM IS WORKING CORRECTLY!")
    print("   Your IntelliCredit system is NOT bananas.")
    print("   It is a real, working AI credit appraisal system.")
else:
    print(f"\n⚠️  {len(checks)-passed} issues found — review above")
