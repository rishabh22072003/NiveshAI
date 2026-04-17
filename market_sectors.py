# market_sectors.py — Commodity / Sector → Indian Stocks mapping + Broker links

# ── Sector / Commodity map ────────────────────────────────────────────────────
# key   = what the user types (lowercase, also checked as a prefix)
# value = list of (display_name, NSE_ticker) tuples

SECTOR_MAP: dict[str, list[tuple[str, str]]] = {
    # ── Metals & Commodities ──────────────────────────────────────────────────
    "gold": [
        ("Muthoot Finance",  "MUTHOOTFIN.NS"),
        ("Manappuram Fin",   "MANAPPURAM.NS"),
        ("Titan Company",    "TITAN.NS"),
        ("Rajesh Exports",   "RAJESHEXPO.NS"),
        ("Goldiam Intl",     "GOLDIAM.NS"),
        ("HDFC Gold ETF",    "HDFCMFGETF.NS"),
    ],
    "silver": [
        ("Hindustan Silver", "HINDSILV.NS"),
        ("Silver ETF ICICI", "SILVERIETF.NS"),
        ("Silver ETF SBI",   "SILVERBEES.NS"),
        ("Mirae Silver ETF", "SILVERETF.NS"),
    ],
    "steel": [
        ("Tata Steel",       "TATASTEEL.NS"),
        ("JSW Steel",        "JSWSTEEL.NS"),
        ("SAIL",             "SAIL.NS"),
        ("Jindal Steel",     "JINDALSTEL.NS"),
        ("NMDC",             "NMDC.NS"),
        ("JSPL",             "JSPL.NS"),
    ],
    "copper": [
        ("Hindalco",         "HINDALCO.NS"),
        ("Hindustan Copper", "HINDCOPPER.NS"),
        ("Sterlite Tech",    "STLTECH.NS"),
    ],
    "aluminium": [
        ("Hindalco",         "HINDALCO.NS"),
        ("National Aluminium","NATIONALUM.NS"),
        ("Vedanta",          "VEDL.NS"),
    ],
    "diamond": [
        ("Titan",            "TITAN.NS"),
        ("Goldiam Intl",     "GOLDIAM.NS"),
        ("Asian Star",       "ASIANSTAR.NS"),
        ("Kalyan Jewellers", "KALYANKJIL.NS"),
    ],
    "jewellery": [
        ("Titan",            "TITAN.NS"),
        ("Kalyan Jewellers", "KALYANKJIL.NS"),
        ("Rajesh Exports",   "RAJESHEXPO.NS"),
        ("Thangamayil",      "THANGAMAYL.NS"),
        ("PC Jeweller",      "PCJEWELLER.NS"),
    ],

    # ── Energy & Oil ─────────────────────────────────────────────────────────
    "oil": [
        ("ONGC",             "ONGC.NS"),
        ("BPCL",             "BPCL.NS"),
        ("Indian Oil",       "IOC.NS"),
        ("Reliance Ind.",    "RELIANCE.NS"),
        ("Hindustan Petro",  "HINDPETRO.NS"),
    ],
    "gas": [
        ("GAIL",             "GAIL.NS"),
        ("IGL",              "IGL.NS"),
        ("MGL",              "MGL.NS"),
        ("Gujarat Gas",      "GUJGASLTD.NS"),
        ("GSPL",             "GSPL.NS"),
    ],
    "energy": [
        ("NTPC",             "NTPC.NS"),
        ("Power Grid",       "POWERGRID.NS"),
        ("Adani Green",      "ADANIGREEN.NS"),
        ("Tata Power",       "TATAPOWER.NS"),
        ("ONGC",             "ONGC.NS"),
    ],
    "solar": [
        ("Adani Green",      "ADANIGREEN.NS"),
        ("Websol Energy",    "WESOLENER.NS"),
        ("Premier Energies", "PREMIERENE.NS"),
        ("Waaree Energy",    "WAAREEENER.NS"),
        ("Indosolar",        "INDOSOLAR.NS"),
    ],
    "power": [
        ("NTPC",             "NTPC.NS"),
        ("Power Grid",       "POWERGRID.NS"),
        ("Adani Power",      "ADANIPOWER.NS"),
        ("Tata Power",       "TATAPOWER.NS"),
        ("CESC",             "CESC.NS"),
        ("NHPC",             "NHPC.NS"),
    ],

    # ── Banking & Finance ─────────────────────────────────────────────────────
    "bank": [
        ("HDFC Bank",        "HDFCBANK.NS"),
        ("ICICI Bank",       "ICICIBANK.NS"),
        ("SBI",              "SBIN.NS"),
        ("Kotak Bank",       "KOTAKBANK.NS"),
        ("Axis Bank",        "AXISBANK.NS"),
        ("IndusInd Bank",    "INDUSINDBK.NS"),
        ("Yes Bank",         "YESBANK.NS"),
        ("Bank of Baroda",   "BANKBARODA.NS"),
    ],
    "nbfc": [
        ("Bajaj Finance",    "BAJFINANCE.NS"),
        ("Shriram Finance",  "SHRIRAMFIN.NS"),
        ("Muthoot Finance",  "MUTHOOTFIN.NS"),
        ("Cholamandalam",    "CHOLAFIN.NS"),
        ("HDFC Ltd",         "HDFC.NS"),
    ],
    "insurance": [
        ("HDFC Life",        "HDFCLIFE.NS"),
        ("SBI Life",         "SBILIFE.NS"),
        ("ICICI Pru Life",   "ICICIPRULI.NS"),
        ("LIC",              "LICI.NS"),
        ("New India Assur.", "NIACL.NS"),
    ],

    # ── IT & Tech ─────────────────────────────────────────────────────────────
    "it": [
        ("TCS",              "TCS.NS"),
        ("Infosys",          "INFY.NS"),
        ("Wipro",            "WIPRO.NS"),
        ("HCL Tech",         "HCLTECH.NS"),
        ("Tech Mahindra",    "TECHM.NS"),
        ("LTIMindtree",      "LTIM.NS"),
        ("Mphasis",          "MPHASIS.NS"),
    ],
    "software": [
        ("TCS",              "TCS.NS"),
        ("Infosys",          "INFY.NS"),
        ("Wipro",            "WIPRO.NS"),
        ("HCL Tech",         "HCLTECH.NS"),
        ("Persistent Sys",   "PERSISTENT.NS"),
        ("Coforge",          "COFORGE.NS"),
    ],
    "ai": [
        ("TCS",              "TCS.NS"),
        ("Infosys",          "INFY.NS"),
        ("Wipro",            "WIPRO.NS"),
        ("Persistent Sys",   "PERSISTENT.NS"),
        ("Coforge",          "COFORGE.NS"),
        ("Happiest Minds",   "HAPPSTMNDS.NS"),
    ],

    # ── Pharma & Healthcare ───────────────────────────────────────────────────
    "pharma": [
        ("Sun Pharma",       "SUNPHARMA.NS"),
        ("Dr Reddy's",       "DRREDDY.NS"),
        ("Cipla",            "CIPLA.NS"),
        ("Divi's Lab",       "DIVISLAB.NS"),
        ("Lupin",            "LUPIN.NS"),
        ("Aurobindo Pharma", "AUROPHARMA.NS"),
        ("Alkem Lab",        "ALKEM.NS"),
    ],
    "hospital": [
        ("Apollo Hospitals",  "APOLLOHOSP.NS"),
        ("Fortis Health",     "FORTIS.NS"),
        ("Narayana Health",   "NH.NS"),
        ("Max Healthcare",    "MAXHEALTH.NS"),
        ("Aster DM Health",   "ASTERDM.NS"),
    ],
    "healthcare": [
        ("Apollo Hospitals",  "APOLLOHOSP.NS"),
        ("Sun Pharma",        "SUNPHARMA.NS"),
        ("Cipla",             "CIPLA.NS"),
        ("Fortis Health",     "FORTIS.NS"),
        ("Max Healthcare",    "MAXHEALTH.NS"),
    ],

    # ── Auto ─────────────────────────────────────────────────────────────────
    "auto": [
        ("Maruti Suzuki",    "MARUTI.NS"),
        ("Tata Motors",      "TATAMOTORS.NS"),
        ("M&M",              "M&M.NS"),
        ("Bajaj Auto",       "BAJAJ-AUTO.NS"),
        ("Eicher Motors",    "EICHERMOT.NS"),
        ("Hero MotoCorp",    "HEROMOTOCO.NS"),
        ("Hyundai India",    "HYUNDAI.NS"),
    ],
    "ev": [
        ("Tata Motors",      "TATAMOTORS.NS"),
        ("Olectra Green",    "OLECTRA.NS"),
        ("Greaves Cotton",   "GREAVESCOT.NS"),
        ("Exide Ind.",       "EXIDEIND.NS"),
        ("Amara Raja",       "AMARAJABAT.NS"),
    ],

    # ── FMCG ─────────────────────────────────────────────────────────────────
    "fmcg": [
        ("HUL",              "HINDUNILVR.NS"),
        ("ITC",              "ITC.NS"),
        ("Nestle India",     "NESTLEIND.NS"),
        ("Britannia",        "BRITANNIA.NS"),
        ("Dabur",            "DABUR.NS"),
        ("Marico",           "MARICO.NS"),
        ("Godrej Consumer",  "GODREJCP.NS"),
    ],
    "food": [
        ("Nestle India",     "NESTLEIND.NS"),
        ("Britannia",        "BRITANNIA.NS"),
        ("Jubilant Food",    "JUBLFOOD.NS"),
        ("Varun Beverages",  "VBL.NS"),
        ("Patanjali Foods",  "PATANJALI.NS"),
    ],

    # ── Real Estate ───────────────────────────────────────────────────────────
    "realty": [
        ("DLF",              "DLF.NS"),
        ("Godrej Prop.",     "GODREJPROP.NS"),
        ("Oberoi Realty",    "OBEROIRLTY.NS"),
        ("Prestige Estates", "PRESTIGE.NS"),
        ("Brigade Ent.",     "BRIGADE.NS"),
        ("Macrotech Dev.",   "LODHA.NS"),
    ],
    "real estate": [
        ("DLF",              "DLF.NS"),
        ("Godrej Prop.",     "GODREJPROP.NS"),
        ("Oberoi Realty",    "OBEROIRLTY.NS"),
        ("Prestige Estates", "PRESTIGE.NS"),
        ("Brigade Ent.",     "BRIGADE.NS"),
    ],

    # ── Cement ───────────────────────────────────────────────────────────────
    "cement": [
        ("UltraTech",        "ULTRACEMCO.NS"),
        ("Grasim",           "GRASIM.NS"),
        ("Shree Cement",     "SHREECEM.NS"),
        ("ACC",              "ACC.NS"),
        ("Ambuja Cements",   "AMBUJACEM.NS"),
        ("Dalmia Bharat",    "DALBHARAT.NS"),
    ],

    # ── Infrastructure ───────────────────────────────────────────────────────
    "infra": [
        ("L&T",              "LT.NS"),
        ("Adani Ports",      "ADANIPORTS.NS"),
        ("IRCON Intl",       "IRCON.NS"),
        ("RVNL",             "RVNL.NS"),
        ("IRFC",             "IRFC.NS"),
        ("GMR Infra",        "GMRINFRA.NS"),
    ],
    "railway": [
        ("IRCTC",            "IRCTC.NS"),
        ("IRFC",             "IRFC.NS"),
        ("RVNL",             "RVNL.NS"),
        ("IRCON",            "IRCON.NS"),
        ("Rail Vikas",       "RVNL.NS"),
        ("Titagarh Rail",    "TITAGARH.NS"),
    ],

    # ── Defence ───────────────────────────────────────────────────────────────
    "defence": [
        ("HAL",              "HAL.NS"),
        ("BEL",              "BEL.NS"),
        ("BHEL",             "BHEL.NS"),
        ("Cochin Shipyard",  "COCHINSHIP.NS"),
        ("Mazagon Dock",     "MAZDOCK.NS"),
        ("Data Patterns",    "DATAPATTNS.NS"),
    ],

    # ── Telecom ───────────────────────────────────────────────────────────────
    "telecom": [
        ("Bharti Airtel",    "BHARTIARTL.NS"),
        ("Vodafone Idea",    "IDEA.NS"),
        ("MTNL",             "MTNL.NS"),
        ("Sterlite Tech",    "STLTECH.NS"),
        ("Tejas Networks",   "TEJASNET.NS"),
    ],

    # ── Media & Retail ────────────────────────────────────────────────────────
    "media": [
        ("Zee Ent.",         "ZEEL.NS"),
        ("Sun TV",           "SUNTV.NS"),
        ("PVR Inox",         "PVRINOX.NS"),
        ("Tips Music",       "TIPSMUSIC.NS"),
        ("Network18",        "NETWORK18.NS"),
    ],
    "retail": [
        ("Avenue Supermarts","DMART.NS"),
        ("Trent",            "TRENT.NS"),
        ("V-Mart Retail",    "VMART.NS"),
        ("Shoppers Stop",    "SHOPERSTOP.NS"),
        ("Bata India",       "BATAINDIA.NS"),
    ],
}

# Aliases for common alternate spellings / abbreviations
_ALIASES: dict[str, str] = {
    "petroleum":   "oil",
    "petrol":      "oil",
    "crude":       "oil",
    "natural gas": "gas",
    "lng":         "gas",
    "metals":      "steel",
    "iron":        "steel",
    "information technology": "it",
    "tech":        "it",
    "technology":  "it",
    "medicine":    "pharma",
    "drug":        "pharma",
    "drugs":       "pharma",
    "automobile":  "auto",
    "automobile":  "auto",
    "cars":        "auto",
    "electric vehicle": "ev",
    "electric":    "ev",
    "property":    "real estate",
    "housing":     "real estate",
    "bank":        "bank",
    "banking":     "bank",
    "psu":         "bank",
    "defense":     "defence",
    "army":        "defence",
    "railroad":    "railway",
    "rail":        "railway",
    "train":       "railway",
    "consumer":    "fmcg",
    "fmcg":        "fmcg",
}


def resolve_sector(query: str) -> str | None:
    """Return the canonical sector key for a user query, or None if not found.

    Stock symbols (all-uppercase, no spaces, ≤10 chars) are never matched
    as sectors — e.g. 'ITC', 'TCS', 'RELIANCE' return None immediately.
    """
    raw = query.strip()

    # Looks like a stock symbol → skip sector matching entirely
    if raw.replace("&", "").replace("-", "").replace(".", "").isupper() and " " not in raw:
        return None

    q = raw.lower()

    # Exact match
    if q in SECTOR_MAP:
        return q
    # Alias match
    if q in _ALIASES:
        return _ALIASES[q]
    # Prefix: sector key starts with query (min 3 chars to avoid false hits)
    if len(q) >= 3:
        for key in SECTOR_MAP:
            if key.startswith(q):
                return key
    return None


def get_sector_stocks(query: str) -> list[tuple[str, str]] | None:
    """Return [(display_name, ticker)] list for a sector query, or None."""
    key = resolve_sector(query)
    return SECTOR_MAP.get(key) if key else None


# ── Broker links ──────────────────────────────────────────────────────────────
_BROKERS: list[dict] = [
    {
        "name":  "Zerodha",
        "color": "#387ED1",
        "logo":  "https://www.livemint.com/lm-img/img/2025/06/04/optimize/zerodha_1642783956834_1749026956193.png",
        "url":   "https://zerodha.com/markets/stocks/NSE/{sym}/",
    },
    {
        "name":  "Groww",
        "color": "#00D09C",
        "logo":  "https://bsmedia.business-standard.com/_media/bs/img/article/2025-01/13/full/1736759653-7764.png",
        "url":   "",  # built dynamically
    },
    {
        "name":  "Upstox",
        "color": "#5367FF",
        "logo":  "https://img-cdn.publive.online/fit-in/1200x675/entrackr/media/post_attachments/wp-content/uploads/2022/04/upstox.jpg",
        "url":   "",  # built dynamically
    },
    {
        "name":  "Angel One",
        "color": "#E74C3C",
        "logo":  "https://etimg.etb2bimg.com/photo/85027775.cms",
        "url":   "",  # built dynamically
    },
    {
        "name":  "5paisa",
        "color": "#F39C12",
        "logo":  "https://cdn.quantiply.tech/2Frw0-2CBLDjud3pzT9B6.png",
        "url":   "https://www.5paisa.com/stocks/{sym}-share-price",
    },
]


import re as _re


_ETF_TICKER_PATTERNS = (
    "ETF", "BEES", "GETF", "IETF",   # common NSE ETF suffixes
)

def _is_etf(ticker: str, company_name: str = "") -> bool:
    """Return True if this looks like an ETF rather than a regular equity."""
    t = ticker.upper().replace(".NS", "").replace(".BO", "")
    n = company_name.upper()
    if any(p in t for p in _ETF_TICKER_PATTERNS):
        return True
    if "ETF" in n or "EXCHANGE TRADED FUND" in n or " FUND" in n:
        return True
    return False


def _groww_slug(company_name: str) -> str:
    """Convert a company long name to Groww URL slug.
    e.g. 'Tata Consultancy Services Limited' → 'tata-consultancy-services-ltd'
    """
    s = company_name.strip()
    s = _re.sub(r'\bLimited\b', 'Ltd', s, flags=_re.IGNORECASE)
    s = _re.sub(r'\(.*?\)', '', s)
    s = _re.sub(r'[^a-zA-Z0-9\s\-]', '', s)
    s = _re.sub(r'\s+', '-', s.lower().strip())
    s = _re.sub(r'-+', '-', s)
    return s.strip('-')


def _upstox_slug(company_name: str) -> str:
    """Upstox uses the same URL slug format as Groww — full name, Limited → Ltd."""
    return _groww_slug(company_name)


def broker_links_html(ticker: str, company_name: str = "") -> str:
    """Return a styled HTML block of broker buy buttons.
    Uses CSS classes + a <style> tag — no JS event handlers.
    company_name: stock.info['longName'] — for Groww, Upstox & Angel One slugs.
    """
    sym        = ticker.replace(".NS", "").replace(".BO", "").upper()
    slug       = _groww_slug(company_name) if company_name else sym.lower()
    is_etf     = _is_etf(ticker, company_name)

    # For ETFs: Upstox & Angel One don't have predictable per-ETF URLs,
    # so we land them on the broker's ETF search/listing page instead,
    # and show a note explaining this.
    _ETF_FALLBACK = {
        "Upstox":    "https://upstox.com/etfs/",
        "Angel One": "https://www.angelone.in",
    }
    _etf_no_direct = []   # collect broker names that use fallback

    # Build one <a> per broker
    badges = ""
    style_entries = ""
    for btn_idx, b in enumerate(_BROKERS):
        if b["name"] == "Groww":
            section = "etfs" if is_etf else "stocks"
            url = f"https://groww.in/{section}/{slug}"
        elif b["name"] == "Zerodha":
            section = "etf" if is_etf else "stocks"
            url = f"https://zerodha.com/markets/{section}/NSE/{sym.lower()}/"
        elif b["name"] == "Upstox":
            if is_etf:
                url = _ETF_FALLBACK["Upstox"]
                _etf_no_direct.append("Upstox")
            else:
                url = f"https://upstox.com/stocks/{slug}-share-price"
        elif b["name"] == "Angel One":
            if is_etf:
                url = _ETF_FALLBACK["Angel One"]
                _etf_no_direct.append("Angel One")
            else:
                url = f"https://www.angelone.in/stocks/{slug}"
        else:
            url = b["url"].format(sym=sym.lower())

        logo_img = (
            f'<img src="{b["logo"]}" '
            f'style="height:44px;width:120px;object-fit:cover;display:block;" '
            f'onerror="this.style.display=\'none\'" />'
        )
        bname  = b["name"]
        badges += (f'<a href="{url}" target="_blank" class="nbtn nbtn{btn_idx}" '
                   f'title="{bname}">{logo_img}</a>')
        style_entries += f".nbtn{btn_idx}{{border-color:{b['color']}88!important;}}"

    if _etf_no_direct:
        names = " &amp; ".join(_etf_no_direct)
        etf_note = (
            f'<div style="font-size:11px;color:#e6a817;margin-top:8px;'
            f'background:#fff9e6;border-radius:6px;padding:6px 10px;'
            f'border-left:3px solid #e6a817;">'
            f'⚠️ <b>{names}</b> do not support direct ETF page links — '
            f'clicking their button opens their ETF search section. '
            f'Search for <b>{sym}</b> once there.</div>'
        )
    else:
        etf_note = ""

    return f"""
<style>
.nbtn{{
    display:inline-flex;align-items:center;justify-content:center;
    border-radius:12px;padding:0;overflow:hidden;
    text-decoration:none;border:1.5px solid;margin:4px;
    transition:opacity .2s;
}}
.nbtn:hover{{opacity:0.8;}}
{style_entries}
</style>
<div style="margin:14px 0 4px 0;">
  <div style="font-size:11px;color:#999;font-weight:700;letter-spacing:.8px;
              text-transform:uppercase;margin-bottom:8px;">
    🛒 {"Invest in ETF" if is_etf else "Trade"} <b style="color:#555">{sym}</b> on your broker
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:2px;">
    {badges}
  </div>
  {etf_note}
</div>
    """
