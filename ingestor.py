# ============================================
# ingestor.py — Document Intelligence Engine
# PDF + Gemini Vision OCR + CSV + GST + Bank
# ============================================
# UPGRADE: Scanned PDFs and handwritten images
# now use Gemini Vision directly instead of
# Tesseract — far more accurate on messy Indian
# financial documents, Hindi text, Tally PDFs
# ============================================

import os
import io
import base64
import tempfile
import pandas as pd
import pdfplumber
import PyPDF2
from PIL import Image, ImageEnhance
from dotenv import load_dotenv

# ── Load API key ─────────────────────────────
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    api_key = "PASTE_YOUR_KEY_HERE"

# ── Gemini client ─────────────────────────────
try:
    from google import genai
    client = genai.Client(api_key=api_key)
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False
    client = None

# ── Tesseract (fallback only) ─────────────────
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False


# ============================================
# CORE UTILITY — Image to Base64
# ============================================

def image_to_base64(image: Image.Image, fmt='PNG') -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def pdf_page_to_image(pdf_path: str, page_num: int = 0, dpi: int = 200) -> Image.Image:
    """Convert a PDF page to a PIL Image for vision processing."""
    try:
        import fitz  # PyMuPDF
        doc  = fitz.open(pdf_path)
        page = doc[page_num]
        mat  = fitz.Matrix(dpi / 72, dpi / 72)
        pix  = page.get_pixmap(matrix=mat)
        img  = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img
    except ImportError:
        # Fallback: pdf2image if PyMuPDF not installed
        try:
            from pdf2image import convert_from_path
            pages = convert_from_path(pdf_path, dpi=dpi, first_page=page_num+1, last_page=page_num+1)
            return pages[0] if pages else None
        except Exception:
            return None
    except Exception:
        return None


# ============================================
# GEMINI VISION OCR
# The main upgrade — replaces Tesseract for
# scanned/handwritten Indian documents
# ============================================

def extract_text_gemini_vision(image: Image.Image, doc_context: str = "financial document") -> dict:
    """
    Use Gemini Vision to extract text from any image.
    Handles: scanned PDFs, handwritten notes, Tally exports,
    Hindi/Marathi mixed text, stamped documents, messy photocopies.
    """
    if not GEMINI_AVAILABLE:
        return {
            'success': False,
            'text':    '',
            'error':   'Gemini not available',
            'method':  'gemini_vision'
        }

    try:
        # Convert image to base64
        img_b64    = image_to_base64(image)
        media_type = "image/png"

        prompt = f"""You are an expert document reader specializing in Indian financial documents.

This is a scanned {doc_context}. Extract ALL text from this image with maximum accuracy.

Special instructions:
- Handle mixed Hindi/English text — transliterate Hindi if needed
- Handle stamped or watermarked text — extract underlying content
- Handle low quality photocopies — infer unclear characters from context
- Handle Tally accounting software printouts — these are common in India
- Preserve table structure using spaces or | separators
- For financial figures: preserve commas, decimals, ₹ symbols
- If a number is unclear, mark it as [unclear] rather than guessing

After extracting all text, also identify:
- Document type (Annual Report / Balance Sheet / Bank Statement / GST Return / Legal Notice / Other)
- Key financial figures found (Revenue, EBITDA, Debt, etc.)
- Any red flags visible (auditor qualifications, overdue amounts, legal notices)

Return format:
EXTRACTED TEXT:
[full text here]

DOCUMENT TYPE: [type]

KEY FIGURES:
[list of financial figures]

RED FLAGS:
[any concerns or none]
"""

        response = client.models.generate_content(
            model    = "gemini-2.0-flash",
            contents = [
                {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": media_type,
                                "data":      img_b64
                            }
                        },
                        {"text": prompt}
                    ]
                }
            ]
        )

        full_text = response.text

        # Parse sections
        extracted_text = full_text
        doc_type       = "Unknown"
        key_figures    = ""
        red_flags      = ""

        if "EXTRACTED TEXT:" in full_text:
            parts          = full_text.split("EXTRACTED TEXT:")
            extracted_text = parts[1].split("DOCUMENT TYPE:")[0].strip() if "DOCUMENT TYPE:" in parts[1] else parts[1].strip()

        if "DOCUMENT TYPE:" in full_text:
            dt_part  = full_text.split("DOCUMENT TYPE:")[1]
            doc_type = dt_part.split("\n")[0].strip()

        if "KEY FIGURES:" in full_text:
            kf_part    = full_text.split("KEY FIGURES:")[1]
            key_figures= kf_part.split("RED FLAGS:")[0].strip() if "RED FLAGS:" in kf_part else kf_part.split("\n\n")[0].strip()

        if "RED FLAGS:" in full_text:
            red_flags = full_text.split("RED FLAGS:")[1].strip()

        return {
            'success':      True,
            'text':         extracted_text,
            'full_response':full_text,
            'doc_type':     doc_type,
            'key_figures':  key_figures,
            'red_flags':    red_flags,
            'word_count':   len(extracted_text.split()),
            'method':       'Gemini Vision (AI-powered OCR)',
            'confidence':   'HIGH — Gemini Vision handles messy Indian documents natively'
        }

    except Exception as e:
        return {
            'success': False,
            'text':    '',
            'error':   str(e),
            'method':  'gemini_vision'
        }


def extract_text_gemini_vision_pdf(pdf_path: str, max_pages: int = 5) -> dict:
    """
    Extract text from scanned PDF using Gemini Vision.
    Converts each page to image and sends to Gemini.
    """
    all_text    = ""
    all_figures = []
    all_flags   = []
    pages_done  = 0
    doc_type    = "Unknown"

    try:
        # Try to get page count
        try:
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)
        except Exception:
            total_pages = max_pages

        pages_to_process = min(total_pages, max_pages)

        for page_num in range(pages_to_process):
            img = pdf_page_to_image(pdf_path, page_num)
            if img is None:
                continue

            result = extract_text_gemini_vision(img, "Indian financial document page")
            if result['success']:
                all_text    += f"\n--- PAGE {page_num + 1} ---\n{result['text']}\n"
                pages_done  += 1
                if result.get('key_figures'):
                    all_figures.append(f"Page {page_num+1}: {result['key_figures']}")
                if result.get('red_flags') and result['red_flags'].lower() not in ['none', 'no red flags', '']:
                    all_flags.append(f"Page {page_num+1}: {result['red_flags']}")
                if doc_type == "Unknown" and result.get('doc_type') != "Unknown":
                    doc_type = result['doc_type']

        return {
            'success':    pages_done > 0,
            'text':       all_text,
            'length':     len(all_text),
            'pages':      pages_done,
            'doc_type':   doc_type,
            'key_figures':'\n'.join(all_figures),
            'red_flags':  '\n'.join(all_flags),
            'method':     'Gemini Vision OCR (scanned PDF)',
            'word_count': len(all_text.split())
        }

    except Exception as e:
        return {
            'success': False,
            'text':    '',
            'error':   str(e),
            'method':  'gemini_vision_pdf'
        }


# ============================================
# PDF TEXT EXTRACTION
# Smart routing: digital PDF → pdfplumber
#                scanned PDF → Gemini Vision
# ============================================

def extract_pdf_text(pdf_file, use_vision_for_scanned: bool = True) -> dict:
    """
    Smart PDF extraction:
    1. Try pdfplumber (best for digital PDFs)
    2. If text is sparse → it's a scanned PDF → use Gemini Vision
    3. Fallback to PyPDF2
    """
    text        = ""
    pages_count = 0

    # Step 1 — Try pdfplumber
    try:
        with pdfplumber.open(pdf_file) as pdf:
            pages_count = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

        # Check if we got meaningful text
        words = len(text.split())
        chars_per_page = len(text) / max(pages_count, 1)

        if words > 50 and chars_per_page > 100:
            # Good digital PDF — pdfplumber worked
            return {
                'success':    True,
                'text':       text,
                'length':     len(text),
                'method':     'pdfplumber (digital PDF)',
                'pages':      pages_count,
                'word_count': words,
                'is_scanned': False
            }
        else:
            # Sparse text — likely scanned PDF
            if use_vision_for_scanned and GEMINI_AVAILABLE:
                vision_result = extract_text_gemini_vision_pdf(pdf_file)
                if vision_result['success']:
                    vision_result['is_scanned']      = True
                    vision_result['fallback_used']    = 'gemini_vision'
                    vision_result['pdfplumber_chars'] = len(text)
                    return vision_result

    except Exception:
        pass

    # Step 2 — PyPDF2 fallback
    try:
        reader = PyPDF2.PdfReader(pdf_file)
        for page in reader.pages:
            pt = page.extract_text()
            if pt:
                text += pt + "\n"

        words = len(text.split())
        if words > 20:
            return {
                'success':    True,
                'text':       text,
                'length':     len(text),
                'method':     'PyPDF2',
                'pages':      len(reader.pages),
                'word_count': words,
                'is_scanned': False
            }
    except Exception:
        pass

    # Step 3 — Last resort: Gemini Vision on full PDF
    if GEMINI_AVAILABLE:
        return extract_text_gemini_vision_pdf(pdf_file)

    return {
        'success': False,
        'text':    '',
        'error':   'All extraction methods failed'
    }


# ============================================
# OCR — Images & Handwritten Documents
# Primary: Gemini Vision
# Fallback: Tesseract
# ============================================

def extract_text_ocr(image_file: str) -> dict:
    """
    Extract text from image files.
    Uses Gemini Vision as primary (handles handwriting well).
    Falls back to Tesseract for simple printed text.
    """

    # Primary — Gemini Vision
    if GEMINI_AVAILABLE:
        try:
            img    = Image.open(image_file)
            result = extract_text_gemini_vision(img, "handwritten or scanned financial document")
            if result['success'] and result.get('word_count', 0) > 3:
                result['primary_method'] = 'Gemini Vision'
                return result
        except Exception:
            pass

    # Fallback — Tesseract
    if TESSERACT_AVAILABLE:
        try:
            import pytesseract
            image = Image.open(image_file)
            if image.mode != 'L':
                image = image.convert('L')

            enhancer = ImageEnhance.Contrast(image)
            image    = enhancer.enhance(2.0)
            sharpener= ImageEnhance.Sharpness(image)
            image    = sharpener.enhance(2.0)

            text = pytesseract.image_to_string(image, config='--psm 6 --oem 3')
            return {
                'success':    True,
                'text':       text,
                'word_count': len(text.split()),
                'method':     'Tesseract OCR (fallback)',
                'confidence': 'MEDIUM — Tesseract, may struggle with handwriting',
                'primary_method': 'Tesseract'
            }
        except Exception as e:
            return {
                'success': False,
                'text':    '',
                'error':   str(e),
                'note':    'Both Gemini Vision and Tesseract failed'
            }

    return {
        'success': False,
        'text':    '',
        'error':   'No OCR engine available',
        'note':    'Ensure GEMINI_API_KEY is set in .env'
    }


# ============================================
# GST DATA PROCESSING
# GSTR-2A vs GSTR-3B Reconciliation
# ============================================

def process_gst_file(gst_file: str) -> dict:
    """Process GST CSV — detect circular trading and revenue inflation."""
    try:
        df = pd.read_csv(gst_file)

        result = {
            'success': True,
            'rows':    len(df),
            'columns': list(df.columns)
        }

        sales_col = None
        for col in ['sales', 'Sales', 'SALES', 'taxable_value', 'TaxableValue',
                    'turnover', 'Turnover', 'amount', 'Amount']:
            if col in df.columns:
                sales_col = col
                break

        if sales_col:
            result['total_sales']  = round(float(df[sales_col].sum()), 2)
            result['avg_monthly']  = round(float(df[sales_col].mean()), 2)
            result['max_monthly']  = round(float(df[sales_col].max()), 2)
            result['min_monthly']  = round(float(df[sales_col].min()), 2)
            result['std_dev']      = round(float(df[sales_col].std()), 2)

            # Circular trading signal — sudden spikes
            if result['max_monthly'] > result['avg_monthly'] * 3:
                result['spike_detected'] = True
                result['spike_flag']     = f"⚠️ Sales spike detected — peak month {result['max_monthly']} is {round(result['max_monthly']/max(result['avg_monthly'],1),1)}x average — possible circular trading"
            else:
                result['spike_detected'] = False
                result['spike_flag']     = "✅ No unusual sales spikes detected"

            # Volatility check
            cv = result['std_dev'] / max(result['avg_monthly'], 1)
            if cv > 0.5:
                result['volatility_flag'] = f"⚠️ High revenue volatility (CV: {round(cv,2)}) — inconsistent business"
            else:
                result['volatility_flag'] = f"✅ Stable revenue pattern (CV: {round(cv,2)})"

        return result

    except Exception as e:
        return {'success': False, 'error': str(e)}


def reconcile_gst(gstr3b_sales: float, gstr2a_purchases: float) -> dict:
    """
    GSTR-3B = self-declared by company
    GSTR-2A = reported by suppliers to GST portal
    Mismatch = ITC fraud or circular trading
    """
    mismatch     = abs(gstr3b_sales - gstr2a_purchases)
    mismatch_pct = mismatch / max(gstr3b_sales, 1) * 100

    if mismatch_pct > 20:
        flag    = "🔴 CRITICAL — Possible circular trading or ITC fraud"
        risk    = "HIGH"
        penalty = -30
    elif mismatch_pct > 10:
        flag    = "🟡 WARNING — Verify with GST portal"
        risk    = "MODERATE"
        penalty = -15
    else:
        flag    = "✅ CLEAN — GST returns consistent"
        risk    = "LOW"
        penalty = 0

    return {
        'gstr3b_sales':     gstr3b_sales,
        'gstr2a_purchases': gstr2a_purchases,
        'mismatch_amt':     round(mismatch, 2),
        'mismatch_pct':     round(mismatch_pct, 1),
        'flag':             flag,
        'risk':             risk,
        'score_penalty':    penalty,
        'itc_risk':         mismatch_pct > 15,
        'explanation':      f"GSTR-3B declared ₹{gstr3b_sales}Cr vs supplier-reported ₹{gstr2a_purchases}Cr — {round(mismatch_pct,1)}% mismatch"
    }


# ============================================
# BANK STATEMENT PROCESSING
# ============================================

def process_bank_statement(bank_file: str) -> dict:
    """Detect OD frequency, round-tripping, cash flow patterns."""
    try:
        df = pd.read_csv(bank_file)

        result = {
            'success': True,
            'rows':    len(df),
            'columns': list(df.columns)
        }

        credit_col = next((c for c in ['credit','Credit','CREDIT','deposits','Deposits'] if c in df.columns), None)
        debit_col  = next((c for c in ['debit', 'Debit', 'DEBIT', 'withdrawals']         if c in df.columns), None)
        bal_col    = next((c for c in ['balance','Balance','BALANCE','closing_balance']   if c in df.columns), None)

        if credit_col:
            result['total_credits'] = round(float(df[credit_col].sum()), 2)
            result['avg_credit']    = round(float(df[credit_col].mean()), 2)

        if bal_col:
            result['avg_balance']  = round(float(df[bal_col].mean()), 2)
            result['min_balance']  = round(float(df[bal_col].min()), 2)
            od_days                = int((df[bal_col] < 0).sum())
            result['od_days']      = od_days
            result['od_frequency'] = round(float(od_days / len(df) * 100), 1)

            if result['od_frequency'] > 25:
                result['od_flag'] = "🔴 HIGH — Frequent overdraft indicates cash flow stress"
            elif result['od_frequency'] > 10:
                result['od_flag'] = "🟡 MODERATE — Some overdraft instances"
            else:
                result['od_flag'] = "✅ LOW — Healthy cash balance maintained"

        # Round-tripping detection
        if credit_col and debit_col:
            ratio = (abs(df[credit_col] - df[debit_col]) / (df[credit_col] + 0.01)).mean()
            if ratio < 0.1:
                result['round_trip_flag'] = "🔴 SUSPICIOUS — Credits and debits nearly identical (round-tripping)"
            elif ratio < 0.3:
                result['round_trip_flag'] = "🟡 MONITOR — Moderate credit/debit symmetry"
            else:
                result['round_trip_flag'] = "✅ Normal transaction patterns"

        return result

    except Exception as e:
        return {'success': False, 'error': str(e)}


# ============================================
# CIBIL CMR PARSER
# ============================================

def parse_cibil_score(cibil_rank: int, overdue_amount: float = 0, dpd_months: int = 0) -> dict:
    """CIBIL CMR Rank 1-10. Rank 1 = Best, Rank 10 = Worst."""
    if cibil_rank <= 2:
        rating, flag, impact = "EXCELLENT", "✅", +15
        meaning = "Top tier borrower — minimal credit risk"
    elif cibil_rank <= 4:
        rating, flag, impact = "GOOD", "✅", +5
        meaning = "Good credit history — low risk"
    elif cibil_rank <= 6:
        rating, flag, impact = "AVERAGE", "🟡", 0
        meaning = "Average credit profile — standard monitoring"
    elif cibil_rank <= 8:
        rating, flag, impact = "POOR", "🔴", -20
        meaning = "Poor credit history — high risk borrower"
    else:
        rating, flag, impact = "CRITICAL", "🔴", -40
        meaning = "Very poor credit — likely NPA history"

    if dpd_months > 90:
        impact  -= 20
        meaning += " — 90+ DPD detected (NPA territory)"
    elif dpd_months > 30:
        impact  -= 10
        meaning += f" — {dpd_months} days past due"

    return {
        'cibil_rank':     cibil_rank,
        'rating':         rating,
        'flag':           flag,
        'score_impact':   impact,
        'overdue_amount': overdue_amount,
        'dpd_months':     dpd_months,
        'npa_risk':       cibil_rank >= 8 or dpd_months > 90,
        'meaning':        meaning,
        'recommendation': 'APPROVE' if cibil_rank <= 6 and dpd_months <= 30
                          else 'REVIEW' if cibil_rank <= 8
                          else 'REJECT'
    }


# ============================================
# GEMINI AI DOCUMENT ANALYSIS
# Deep credit risk extraction from text
# ============================================

def analyze_document_with_gemini(text: str, doc_type: str = "Annual Report") -> dict:
    """Deep credit risk analysis using Gemini AI on extracted text."""
    if not GEMINI_AVAILABLE:
        return {'success': False, 'error': 'Gemini not available', 'analysis': ''}

    try:
        prompt = f"""You are a senior credit analyst at Vivriti Capital, an Indian NBFC.

Analyze this {doc_type} for credit risk indicators.

Extract and identify:

1. DEBT OBLIGATIONS
   - Total debt, repayment schedule
   - Working capital loans, term loans

2. CONTINGENT LIABILITIES
   - Guarantees given, disputed taxes
   - Pending legal cases with amounts

3. AUDITOR FLAGS
   - Qualifications, emphasis of matter
   - Going concern issues

4. FINANCIAL RED FLAGS
   - Revenue trends (growing/declining)
   - Profitability trends
   - Cash flow from operations

5. RELATED PARTY TRANSACTIONS
   - Loans to related parties
   - Unusual related party deals

6. REGULATORY COMPLIANCE
   - RBI/SEBI compliance status
   - GST/Tax compliance issues

7. INDIA SPECIFIC CHECKS
   - Schedule III compliance
   - Ind-AS disclosure quality
   - GSTR-2A vs 3B consistency

Document Content:
{text[:6000]}

Return structured bullet points with actual numbers where available.
Flag anything needing credit officer attention.
"""
        response = client.models.generate_content(
            model    = "gemini-2.0-flash",
            contents = prompt
        )
        return {
            'success':  True,
            'analysis': response.text,
            'doc_type': doc_type
        }

    except Exception as e:
        return {
            'success':  False,
            'error':    str(e),
            'analysis': f"Analysis unavailable: {str(e)}"
        }


# ============================================
# MASTER INGESTOR
# ============================================

def ingest_all_documents(
    pdf_file=None, image_file=None, gst_file=None, bank_file=None,
    gstr3b_sales=None, gstr2a_purchases=None, cibil_rank=None
) -> dict:
    """Master function — processes all uploaded documents."""
    results  = {
        'pdf': None, 'ocr': None, 'gst': None,
        'gst_recon': None, 'bank': None,
        'cibil': None, 'ai_analysis': None, 'summary': {}
    }
    all_text = ""

    if pdf_file:
        pdf_result      = extract_pdf_text(pdf_file)
        results['pdf']  = pdf_result
        if pdf_result['success']:
            all_text += pdf_result['text']

    if image_file:
        ocr_result      = extract_text_ocr(image_file)
        results['ocr']  = ocr_result
        if ocr_result['success']:
            all_text += ocr_result['text']

    if gst_file:
        results['gst'] = process_gst_file(gst_file)

    if gstr3b_sales and gstr2a_purchases:
        results['gst_recon'] = reconcile_gst(gstr3b_sales, gstr2a_purchases)

    if bank_file:
        results['bank'] = process_bank_statement(bank_file)

    if cibil_rank:
        results['cibil'] = parse_cibil_score(cibil_rank)

    if all_text:
        results['ai_analysis'] = analyze_document_with_gemini(all_text)

    results['summary'] = {
        'documents_processed': sum([1 for x in [pdf_file, image_file, gst_file, bank_file] if x]),
        'total_text_length':   len(all_text),
        'has_gst_recon':       results['gst_recon'] is not None,
        'has_cibil':           results['cibil'] is not None,
        'has_ai_analysis':     results['ai_analysis'] is not None,
        'ocr_method':          results['ocr'].get('method','N/A') if results.get('ocr') else 'N/A'
    }

    return results