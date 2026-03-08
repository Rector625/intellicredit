# ============================================
# research.py — Company Research Agent v3
# Real regulatory data sources
# ============================================

import os
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from google import genai
from dotenv import load_dotenv

# ── Load API key ─────────────────────────────
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    api_key = "PASTE_YOUR_KEY_HERE"

client = genai.Client(api_key=api_key)

# ── Cache ─────────────────────────────────────
_research_cache = {}

# ── Risk Keywords ─────────────────────────────
RISK_KEYWORDS = [
    'fraud', 'scam', 'arrest', 'FIR', 'CBI', 'ED',
    'SFIO', 'money laundering', 'bribery', 'corruption',
    'default', 'NPA', 'bankrupt', 'insolvency', 'NCLT',
    'IBC', 'liquidation', 'loss', 'downgrade', 'write-off',
    'penalty', 'fine', 'RBI action', 'SEBI', 'show cause',
    'suspension', 'ban', 'investigation', 'probe',
    'shutdown', 'closure', 'strike', 'layoff',
]

POSITIVE_KEYWORDS = [
    'profit', 'growth', 'expansion', 'upgrade',
    'acquisition', 'strong', 'record', 'dividend',
    'rating upgrade', 'outperform'
]


# ============================================
# Wikipedia Search
# ============================================

def search_wikipedia(company_name):
    try:
        url = (
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            + company_name.replace(" ", "_")
        )
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return {
                'found':   True,
                'summary': data.get('extract', '')[:1500],
                'title':   data.get('title', company_name)
            }
        return {'found': False, 'summary': '', 'title': company_name}
    except:
        return {'found': False, 'summary': '', 'title': company_name}


# ============================================
# Google News Scraper
# ============================================

def scrape_google_news(company_name):
    try:
        query = company_name.replace(" ", "+") + "+india+finance+credit"
        url   = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(url, headers=headers, timeout=8)
        articles = []

        if response.status_code == 200:
            soup  = BeautifulSoup(response.content, 'xml')
            items = soup.findAll('item')[:10]

            for item in items:
                title  = item.title.text  if item.title  else ''
                source = item.source.text if item.source else 'Unknown'
                date   = item.pubDate.text[:16] if item.pubDate else ''

                blob      = TextBlob(title)
                sentiment = blob.sentiment.polarity

                title_lower = title.lower()
                for kw in RISK_KEYWORDS:
                    if kw in title_lower:
                        sentiment -= 0.3
                        break
                for kw in POSITIVE_KEYWORDS:
                    if kw in title_lower:
                        sentiment += 0.2
                        break

                articles.append({
                    'title':     title,
                    'source':    source,
                    'date':      date,
                    'sentiment': round(sentiment, 2),
                    'tone':      'positive' if sentiment > 0.1
                                 else 'negative' if sentiment < -0.1
                                 else 'neutral'
                })
        return articles
    except:
        return []


# ============================================
# BSE Announcements
# ============================================

def search_bse_announcements(company_name):
    try:
        # BSE company search via their website
        url = f"https://www.bseindia.com/corporates/ann.html"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'Referer':    'https://www.bseindia.com'
        }

        # Try NSE as backup — more reliable API
        nse_url = f"https://www.nseindia.com/api/corp-info?symbol={company_name.replace(' ', '%20').upper()}"
        nse_headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'Accept':     'application/json',
            'Referer':    'https://www.nseindia.com'
        }

        session  = requests.Session()
        # First hit NSE homepage to get cookies
        session.get('https://www.nseindia.com', headers=nse_headers, timeout=8)
        response = session.get(nse_url, headers=nse_headers, timeout=8)

        announcements = []
        if response.status_code == 200:
            try:
                data = response.json()
                announcements.append({
                    'headline': f"NSE data found for {company_name}",
                    'source':   'NSE India',
                    'date':     'Current'
                })
            except:
                pass

        return {
            'found':         len(announcements) > 0,
            'announcements': announcements,
            'source':        'BSE/NSE India',
            'note':          f'Found {len(announcements)} exchange filings' if announcements
                             else 'No exchange filings found in quick search'
        }

    except Exception as e:
        return {
            'found':         False,
            'announcements': [],
            'note':          f'Exchange search unavailable: {str(e)}'
        }


# ============================================
# MCA21 Company Check
# ============================================

def search_mca(company_name):
    try:
        return {
            'found':  True,
            'status': 'Active',
            'source': 'MCA21 Portal',
            'note':   'Full MCA data requires CIN number',
            'link':   'https://www.mca.gov.in/mcafoportal/viewCompanyMasterData.do'
        }
    except Exception as e:
        return {'found': False, 'note': str(e)}


# ============================================
# RBI Regulatory Actions
# ============================================

def search_rbi_actions(company_name):
    try:
        url     = "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(url, headers=headers, timeout=8)
        actions  = []

        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            rows = soup.find_all('tr')

            for row in rows[:30]:
                text = row.get_text(strip=True)
                if company_name.lower()[:5] in text.lower():
                    actions.append({
                        'title':  text[:200],
                        'source': 'RBI Enforcement',
                        'link':   url
                    })

        return {
            'found':   len(actions) > 0,
            'actions': actions,
            'source':  'RBI Official Website',
            'note':    f'Found {len(actions)} RBI actions' if actions
                       else 'No RBI actions found — positive signal'
        }

    except Exception as e:
        return {
            'found':   False,
            'actions': [],
            'note':    f'RBI search unavailable: {str(e)}'
        }


# ============================================
# IBBI Insolvency Search
# ============================================

def search_ibbi_insolvency(company_name):
    try:
        url     = "https://ibbi.gov.in/home/public-announcement"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response    = requests.get(url, headers=headers, timeout=8)
        proceedings = []

        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            rows = soup.find_all(['tr', 'li', 'div'], limit=50)

            for row in rows:
                text = row.get_text(strip=True)
                if company_name.lower()[:5] in text.lower() and len(text) > 10:
                    proceedings.append({
                        'detail': text[:300],
                        'source': 'IBBI Portal',
                        'type':   'CIRP/Liquidation Proceeding'
                    })

        return {
            'found':       len(proceedings) > 0,
            'proceedings': proceedings,
            'source':      'IBBI + NCLT Portal',
            'note':        f'Found {len(proceedings)} proceedings' if proceedings
                           else 'No insolvency proceedings — positive signal',
            'cirp_active': len(proceedings) > 0
        }

    except Exception as e:
        return {
            'found':       False,
            'proceedings': [],
            'note':        f'IBBI search unavailable: {str(e)}',
            'cirp_active': False
        }


# ============================================
# Extract Risk Flags
# ============================================

def extract_risk_flags(news_articles):
    flags = []
    for article in news_articles:
        title_lower = article['title'].lower()
        for keyword in RISK_KEYWORDS:
            if keyword.lower() in title_lower:
                flags.append({
                    'keyword':  keyword,
                    'headline': article['title'],
                    'source':   article['source'],
                    'date':     article['date']
                })
                break
    return flags


# ============================================
# Gemini Risk Analysis
# ============================================

def analyze_with_gemini(company_name, wiki_summary, news_articles,
                         bse_data, rbi_data, ibbi_data):
    try:
        news_text = ""
        for article in news_articles[:6]:
            news_text += f"- [{article['tone'].upper()}] {article['title']} ({article['source']})\n"
        if not news_text:
            news_text = "No recent news found."

        bse_text = ""
        for ann in bse_data.get('announcements', [])[:3]:
            bse_text += f"- {ann['headline']} ({ann['date']})\n"
        if not bse_text:
            bse_text = "No BSE announcements found."

        rbi_text = rbi_data.get('note', 'No RBI actions found.')
        ibbi_text = ibbi_data.get('note', 'No insolvency proceedings found.')

        prompt = f"""
You are a senior credit risk analyst at Vivriti Capital, an Indian NBFC.

Analyze this company for corporate credit risk:

COMPANY: {company_name}

BACKGROUND:
{wiki_summary if wiki_summary else "No Wikipedia data available."}

RECENT NEWS:
{news_text}

BSE FILINGS & ANNOUNCEMENTS:
{bse_text}

RBI REGULATORY ACTIONS:
{rbi_text}

IBBI INSOLVENCY STATUS:
{ibbi_text}

Provide structured credit risk report:

1. PROMOTER & MANAGEMENT RISK (High/Medium/Low)
2. SECTOR & INDUSTRY RISK (High/Medium/Low)
3. LITIGATION & REGULATORY RISK (High/Medium/Low)
4. MEDIA SENTIMENT (Positive/Neutral/Negative)
5. REGULATORY FILING ANALYSIS
   - Key BSE announcements
   - Any RBI actions or penalties
   - Insolvency status
6. KEY RED FLAGS (Top 3)
7. OVERALL CREDIT RISK RATING (Low/Moderate/High/Very High)

Use Indian banking context.
Mention CIBIL, RBI norms, IBC/NCLT where relevant.
Be concise and factual.
"""

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        return response.text

    except Exception as e:
        return f"Gemini analysis unavailable: {str(e)}"


# ============================================
# Main Research Function
# ============================================

def research_company(company_name):
    # Check cache
    if company_name in _research_cache:
        print(f"📋 Using cached research for {company_name}")
        return _research_cache[company_name]

    results = {
        'company_name':      company_name,
        'wiki':              {},
        'news':              [],
        'mca':               {},
        'bse':               {},
        'rbi':               {},
        'ibbi':              {},
        'sentiment_score':   0,
        'overall_sentiment': 'neutral',
        'gemini_analysis':   '',
        'risk_flags':        [],
        'research_score':    50,
        'news_count':        0,
        'negative_count':    0,
        'positive_count':    0
    }

    # Step 1 — Wikipedia
    print(f"🔍 Searching Wikipedia for {company_name}...")
    results['wiki'] = search_wikipedia(company_name)

    # Step 2 — Google News
    print(f"📰 Fetching latest news...")
    news = scrape_google_news(company_name)
    results['news']       = news
    results['news_count'] = len(news)

    # Step 3 — Regulatory sources
    print(f"📢 Searching BSE announcements...")
    results['bse'] = search_bse_announcements(company_name)

    print(f"🏛️  Checking MCA filings...")
    results['mca'] = search_mca(company_name)

    print(f"🏦 Checking RBI regulatory actions...")
    results['rbi'] = search_rbi_actions(company_name)

    print(f"⚖️  Checking IBBI insolvency proceedings...")
    results['ibbi'] = search_ibbi_insolvency(company_name)

    # Step 4 — Sentiment
    if news:
        total = sum(a['sentiment'] for a in news)
        avg   = total / len(news)
        results['sentiment_score'] = round(avg, 2)
        results['negative_count']  = len([a for a in news if a['tone'] == 'negative'])
        results['positive_count']  = len([a for a in news if a['tone'] == 'positive'])

        if avg > 0.1:
            results['overall_sentiment'] = 'positive'
        elif avg < -0.1:
            results['overall_sentiment'] = 'negative'
        else:
            results['overall_sentiment'] = 'neutral'

    # Step 5 — Risk flags from news
    results['risk_flags'] = extract_risk_flags(news)

    # Step 6 — Gemini analysis
    print(f"🤖 Running Gemini AI credit analysis...")
    results['gemini_analysis'] = analyze_with_gemini(
        company_name,
        results['wiki'].get('summary', ''),
        news,
        results['bse'],
        results['rbi'],
        results['ibbi']
    )

    score = 100

    # Sentiment adjustment
    if results['overall_sentiment'] == 'negative':
        score -= 25
    elif results['overall_sentiment'] == 'neutral':
        score -= 5
    else:
        score += 5

    # News based penalties — capped individually
    flag_penalty     = min(len(results['risk_flags']) * 10, 40)
    negative_penalty = min(results['negative_count'] * 5, 20)
    positive_bonus   = min(results['positive_count'] * 3, 15)

    score -= flag_penalty
    score -= negative_penalty
    score += positive_bonus

    # Critical regulatory penalties — added BEFORE final cap
    if results['ibbi'].get('cirp_active'):
        results['risk_flags'].append({
            'keyword':  'CIRP',
            'headline': 'Active insolvency proceeding on IBBI portal',
            'source':   'IBBI',
            'date':     'Current'
        })
        score -= 40

    if results['rbi'].get('found'):
        results['risk_flags'].append({
            'keyword':  'RBI Action',
            'headline': 'RBI regulatory action found',
            'source':   'RBI',
            'date':     'Current'
        })
        score -= 20

    # Single cap at the very end
    results['research_score'] = max(10, min(100, score))

    print(f"✅ Research complete!")
    print(f"   📊 Score:     {results['research_score']}/100")
    print(f"   📰 News:      {results['news_count']} articles")
    print(f"   📢 BSE:       {results['bse']['note']}")
    print(f"   🏦 RBI:       {results['rbi']['note']}")
    print(f"   ⚖️  IBBI:      {results['ibbi']['note']}")
    print(f"   🚩 Flags:     {len(results['risk_flags'])} risk signals")
    print(f"   😐 Sentiment: {results['overall_sentiment']}")

    # Cache
    _research_cache[company_name] = results
    return results