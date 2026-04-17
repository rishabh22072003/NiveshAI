# app.py ── Nivesh AI Dashboard v6
# Changes from v4:
#   • Dark/light toggle REMOVED (was unreliable — use .streamlit/config.toml)
#   • Unified "Nivesh AI Consensus" signal — reconciles conflicting Technical/Prediction
#   • Conflict explainer shown whenever Technical ≠ Prediction direction
#   • Technical tab now clearly labelled as "individual signals only"
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime, timedelta
from stock_agent import MasterAgent, calculate_investment

# ── All classes inlined here — fixes circular import (main→stock_agent→main) ──
import json as _json
import yfinance as _yf
from typing import Dict, Any, Optional
from dataclasses import dataclass
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

try:
    from competitor_helper import get_competitors, format_competitor_suggestion
    _COMP_OK = True
except ImportError:
    _COMP_OK = False

@dataclass
class _StockData:
    ticker: str
    analysis_result: Dict[str, Any]
    company_info: Dict[str, Any]
    error: Optional[str] = None

class _Collector:
    @staticmethod
    def analysis(ticker):
        try:
            return MasterAgent(ticker).get_final_verdict()
        except Exception as e:
            return {"ticker": ticker, "error": str(e),
                    "verdict": {"short_term": "Hold", "long_term": "Hold"},
                    "rationale": {"technical": [], "fundamental": []}}

    @staticmethod
    def company_info(ticker):
        try:
            info = _yf.Ticker(ticker).info
            return {
                "basicInfo": {
                    "companyName": info.get("longName","N/A"),
                    "sector":      info.get("sector","N/A"),
                    "industry":    info.get("industry","N/A"),
                    "country":     info.get("country","N/A"),
                    "marketCap":   info.get("marketCap"),
                },
                "tradingInfo": {
                    "currentPrice":     info.get("currentPrice"),
                    "fiftyTwoWeekLow":  info.get("fiftyTwoWeekLow"),
                    "fiftyTwoWeekHigh": info.get("fiftyTwoWeekHigh"),
                    "volume":           info.get("volume"),
                },
                "financialMetrics": {
                    "trailingPE":    info.get("trailingPE"),
                    "profitMargins": info.get("profitMargins"),
                    "returnOnEquity":info.get("returnOnEquity"),
                    "debtToEquity":  info.get("debtToEquity"),
                },
                "businessSummary": (info.get("longBusinessSummary","")[:500]
                                    if info.get("longBusinessSummary") else "N/A"),
            }
        except Exception as e:
            return {"error": str(e)}

    @classmethod
    def collect(cls, ticker):
        return _StockData(
            ticker=ticker,
            analysis_result=cls.analysis(ticker),
            company_info=cls.company_info(ticker),
        )

class _FinBot:
    def __init__(self, api_key, model="gemini-2.5-flash"):
        self.llm = ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key,
            temperature=0.3, max_tokens=2000)
        self._setup()

    def _setup(self):
        SYS_FULL = ("You are a senior financial advisor. Provide comprehensive investment "
                    "recommendations covering technical, fundamental, risks, and opportunities.")
        SYS_QA   = ("You are a knowledgeable financial advisor. Answer questions directly. "
                    "For competitor questions, list known sector peers and suggest comparison metrics.")
        SYS_SUM  = "Provide a concise 2-3 paragraph investment summary with a clear recommendation."

        P_FULL = ChatPromptTemplate.from_messages([
            ("system", SYS_FULL),
            ("human",  "Analyse {ticker}:\nANALYSIS:\n{aj}\nCOMPANY:\n{cj}\n"
                       "Provide: 1)Summary 2)Technical 3)Fundamental 4)Risks 5)Recommendation"),
        ])
        P_QA = ChatPromptTemplate.from_messages([
            ("system", SYS_QA),
            ("human",  "Stock:{ticker}\nData:\n{aj}\nCompany:\n{cj}\nQuestion:{q}"),
        ])
        P_SUM = ChatPromptTemplate.from_messages([
            ("system", SYS_SUM),
            ("human",  "Summarise {ticker}:\n{aj}\n{cj}"),
        ])
        out = StrOutputParser()
        self._full = RunnablePassthrough() | P_FULL | self.llm | out
        self._qa   = P_QA  | self.llm | out
        self._sum  = P_SUM | self.llm | out

    def _prep(self, ticker):
        sd = _Collector.collect(ticker)
        return _json.dumps(sd.analysis_result, indent=2), _json.dumps(sd.company_info, indent=2)

    def comprehensive(self, ticker):
        try:
            aj, cj = self._prep(ticker)
            return self._full.invoke({"ticker": ticker, "aj": aj, "cj": cj})
        except Exception as e:
            return f"Error: {e}"

    def ask(self, ticker, question):
        try:
            aj, cj = self._prep(ticker)
            return self._qa.invoke({"ticker": ticker, "aj": aj, "cj": cj, "q": question})
        except Exception as e:
            return f"Error: {e}"

    def compare(self, tickers):
        try:
            data = {}
            for i, t in enumerate(tickers):
                sd = _Collector.collect(t)
                data[f"stock_{i+1}"] = {"ticker": t,
                    "analysis": sd.analysis_result, "info": sd.company_info}
            r = self.llm.invoke(
                "Compare these stocks. Recommend for: short-term, long-term, dividend, value.\n"
                + _json.dumps(data, indent=2))
            return r.content if hasattr(r, "content") else str(r)
        except Exception as e:
            return f"Error: {e}"

    def summary(self, ticker):
        try:
            aj, cj = self._prep(ticker)
            return self._sum.invoke({"ticker": ticker, "aj": aj, "cj": cj})
        except Exception as e:
            return f"Error: {e}"

class FinancialBotInterface:
    """Drop-in replacement — same API as main.FinancialBotInterface."""
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.bot = _FinBot(api_key, model)

    def analyze(self, ticker: str, analysis_type: str = "comprehensive") -> str:
        ticker = ticker.upper()
        return (self.bot.summary(ticker)
                if analysis_type in ("quick", "summary")
                else self.bot.comprehensive(ticker))

    def ask(self, ticker: str, question: str) -> str:
        return self.bot.ask(ticker.upper(), question)

    def compare_stocks(self, tickers: list) -> str:
        return self.bot.compare(tickers)
from dotenv import load_dotenv
import os
import auth as _auth
from auth import has_accepted_disclaimer, mark_disclaimer_accepted
from market_sectors import get_sector_stocks, broker_links_html

load_dotenv()

st.set_page_config(
    page_title="Nivesh AI - Stock Analysis Dashboard",
    page_icon="🤖",
    layout="wide"
)

# ── Cookie controller — rendered on EVERY render so JS can send cookie data ─────
# On the very first render the JS component hasn't loaded yet, so ctrl.get()
# returns None even when a valid cookie exists (common on Windows/Chrome).
# One silent rerun fixes the timing: second render always has cookie data ready.
try:
    from streamlit_cookies_controller import CookieController as _CC
    _nivesh_ctrl = _CC(key="nivesh_main")           # key stabilises component identity
    st.session_state["_nivesh_cookie_ctrl"] = _nivesh_ctrl
    if "_cookie_ready" not in st.session_state:
        st.session_state["_cookie_ready"] = True
        st.rerun()                                  # second render: cookies are available
except Exception:
    pass

# ── WhatsApp Auth Gate ─────────────────────────────────────────────────────────
if not _auth.is_authenticated():
    _auth.show_auth_page()
    st.stop()     # block the rest of the app until logged in

# ── Session state defaults ─────────────────────────────────────────────────────
for k, v in [
    ("chat_history",     []),
    ("pending_question", None),
    ("current_ticker",   None),
    ("news_data",        None),
    ("news_analysis",    None),
    ("master_summary",   None),
    ("last_prediction",  None),
    ("user_name",        "Investor"),
    ("user_name", "Investor"),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Disclaimer / Terms Gate ───────────────────────────────────────────────────
# Check MongoDB first — if user already accepted once, skip the gate forever
_disc_user = st.session_state.get("wa_user") or {}
if not st.session_state.get("disclaimer_accepted"):
    if has_accepted_disclaimer(_disc_user):
        st.session_state.disclaimer_accepted = True

if not st.session_state.get("disclaimer_accepted", False):
    st.markdown("""
<style>
.disc-outer{
  max-width:700px;margin:40px auto;
  background:linear-gradient(135deg,#ffffff,#f0f6ff);
  border:2px solid #0077b6;border-radius:20px;
  padding:36px 40px;box-shadow:0 8px 32px rgba(0,119,182,0.15);
}
.disc-title{
  font-size:26px;font-weight:800;color:#023e8a;
  text-align:center;margin-bottom:4px;
}
.disc-sub{
  font-size:13px;color:#0077b6;text-align:center;
  margin-bottom:24px;letter-spacing:0.5px;
}
.disc-section{
  background:#e8f4fd;border-left:4px solid #0077b6;
  border-radius:0 10px 10px 0;padding:12px 16px;
  margin:12px 0;
}
.disc-section-title{
  font-size:13px;font-weight:700;color:#023e8a;
  text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;
}
.disc-section p{font-size:13px;color:#1a1a2e;margin:0;line-height:1.7;}
.disc-warn{
  background:linear-gradient(135deg,#fff3cd,#ffe69c);
  border:1px solid #e6a817;border-radius:10px;
  padding:14px 18px;margin:16px 0;
  font-size:13px;color:#3d2b00;line-height:1.7;
}
.disc-footer{
  text-align:center;font-size:12px;color:#0077b6;
  margin-top:20px;line-height:1.8;
}
</style>
<div class="disc-outer">
  <div class="disc-title">📜 Nivesh AI — निवेशक सहमति पत्र</div>
  <div class="disc-sub">Investor Acknowledgement & Risk Disclosure | कृपया ध्यान से पढ़ें और समझें</div>

  <div class="disc-section">
    <div class="disc-section-title">⚠️ जोखिम की चेतावनी / Risk Warning</div>
    <p>
      <b>निवेश विद्या जोखिम के अधीन है।</b> शेयर बाज़ार में निवेश करने से आपकी मूल राशि का नुकसान हो सकता है।
      पिछला प्रदर्शन भविष्य के परिणामों की गारंटी नहीं देता।<br><br>
      <b>Investing is subject to market risks.</b> The value of your investments can go up or down.
      Past performance does not guarantee future results. You may lose some or all of your invested capital.
    </p>
  </div>

  <div class="disc-section">
    <div class="disc-section-title">🤖 AI की सीमाएं / AI Limitations</div>
    <p>
      Nivesh AI एक <b>शैक्षिक उपकरण</b> है। यह SEBI-पंजीकृत निवेश सलाहकार नहीं है।
      इसकी predictions statistical models पर आधारित हैं — ये 100% सटीक नहीं होतीं।<br><br>
      Nivesh AI is an <b>educational tool only</b>. It is NOT a SEBI-registered investment advisor.
      All predictions are based on statistical models and historical data — they are NOT guarantees.
    </p>
  </div>

  <div class="disc-section">
    <div class="disc-section-title">📋 आपकी ज़िम्मेदारी / Your Responsibility</div>
    <p>
      कोई भी निवेश निर्णय लेने से पहले <b>अपना खुद का शोध करें (DYOR — Do Your Own Research)</b>।
      ज़रूरत पड़े तो SEBI-पंजीकृत वित्तीय सलाहकार से परामर्श लें।<br><br>
      Before making any investment decision, <b>always do your own research</b>.
      Consult a SEBI-registered financial advisor if needed. Never invest money you cannot afford to lose.
    </p>
  </div>

  <div class="disc-warn">
    🔔 <b>याद रखें / Remember:</b><br>
    • शेयर बाज़ार में <b>कोई guaranteed return नहीं होता।</b><br>
    • Nivesh AI की signals <b>सुझाव हैं, आदेश नहीं।</b><br>
    • <b>पहले सीखो, फिर निवेश करो।</b> Gyan Kendra tab ज़रूर पढ़ें।<br>
    • <b>कभी भी उधार लेकर या EMI के पैसे से</b> शेयर न खरीदें।<br><br>
    No guaranteed returns exist in stock markets. Nivesh AI signals are suggestions, not commands.
    Never invest borrowed money or funds needed for daily expenses.
  </div>

  <div class="disc-footer">
    इस सॉफ्टवेयर का उपयोग करके आप उपरोक्त सभी शर्तों से सहमत होते हैं।<br>
    By clicking <b>"मैं सहमत हूँ / I Agree"</b> below, you confirm you have read,
    understood, and accepted all terms and risk disclosures above.
  </div>
</div>
""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2, 3, 2])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        # Name already collected at WhatsApp login — no need to ask again
        _profile_name = (st.session_state.get("wa_user") or {}).get("name", "")
        if _profile_name:
            st.info(f"Agreeing as **{_profile_name}**")
        if st.button(
            "✅ मैं सहमत हूँ — I Have Read & Agree to All Terms",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.disclaimer_accepted = True
            st.session_state.user_name = _profile_name or "Investor"
            mark_disclaimer_accepted(_disc_user)   # persist to MongoDB
            st.rerun()
    st.stop()

# ── Personalised greeting after disclaimer ─────────────────────────────────────
_wa_user_now = st.session_state.get("wa_user") or {}
user_name = _wa_user_now.get("name") or st.session_state.get("user_name") or "Investor"
st.session_state["user_name"] = user_name

# ── Razorpay payment callback (runs every render, before tabs) ─────────────────
_qp = st.query_params
_rzp_pay_id  = _qp.get("rzp_payment_id", "")
_rzp_ord_id  = _qp.get("rzp_order_id",   "")
_rzp_sig     = _qp.get("rzp_signature",  "")
_rzp_cancel  = _qp.get("rzp_cancelled",  "")
if _rzp_pay_id and _rzp_ord_id and _rzp_sig:
    _rzp_user_phone = (st.session_state.get("wa_user") or {}).get("phone", "")
    if _rzp_user_phone and not payment_already_used(_rzp_pay_id):
        if verify_razorpay_payment(_rzp_ord_id, _rzp_pay_id, _rzp_sig):
            _rzp_amount = st.session_state.pop("_rzp_pending_amount", 0.0)
            add_wallet_transaction(
                _rzp_user_phone, float(_rzp_amount), "credit",
                f"Wallet top-up ₹{_rzp_amount:.0f}", _rzp_pay_id,
            )
            st.session_state["_rzp_success_msg"] = (
                f"✅ ₹{_rzp_amount:.0f} added to your Nivesh AI Wallet!"
            )
    st.query_params.clear()
    st.rerun()
elif _rzp_cancel:
    st.query_params.clear()
    st.session_state.pop("_rzp_order", None)
    st.session_state.pop("_rzp_order_ts", None)
    st.session_state.pop("_rzp_pending_amount", None)
    st.session_state["_rzp_cancel_msg"] = "Payment cancelled. Select an amount to try again."
    st.rerun()

# ── Custom component styles (only our own classes, never Streamlit internals) ──
st.markdown("""<style>
/* ── Prediction cards ── light theme */
.pred-card{
  background:linear-gradient(135deg,#e8f4fd,#d0e8f7,#b8dcf0);
  border:1px solid #0077b644;border-radius:14px;
  padding:18px 20px;margin:6px 0;color:#1a1a2e;min-height:110px;
  box-shadow:0 2px 8px rgba(0,119,182,0.10);}
.pred-card h3{margin:0 0 6px 0;font-size:11px;color:#0077b6;
  letter-spacing:1.5px;text-transform:uppercase;}
.pred-card .price{font-size:26px;font-weight:700;color:#023e8a;}
.pred-card .delta{font-size:12px;margin-top:4px;}

/* ── Buy banners ── light */
.buy-banner{border-radius:12px;padding:16px 20px;margin:10px 0;
  font-size:15px;font-weight:600;color:#1a1a2e;}
.buy-strong-buy {background:linear-gradient(90deg,#d4f7d4,#a8edbc);border:2px solid #1b9e4b;}
.buy-buy        {background:linear-gradient(90deg,#e0f7e9,#c3f0d5);border:2px solid #2dc653;}
.buy-hold       {background:linear-gradient(90deg,#fff9e6,#fff0b3);border:2px solid #e6a817;}
.buy-sell       {background:linear-gradient(90deg,#fde8e8,#facaca);border:2px solid #e03131;}
.buy-strong-sell{background:linear-gradient(90deg,#ffd0d0,#ffb3b3);border:2px solid #c0392b;}

/* ── Consensus box ── light */
.consensus-box{border-radius:14px;padding:20px 24px;margin:12px 0;
  font-size:15px;font-weight:600;color:#1a1a2e;border:2px solid #0077b6;
  box-shadow:0 2px 12px rgba(0,0,0,0.08);}
.consensus-buy     {background:linear-gradient(135deg,#d4f7d4,#b8f0c8,#a0e8b8);border-color:#1b9e4b;color:#0a3d1a;}
.consensus-hold    {background:linear-gradient(135deg,#fff9e6,#fff3cc,#ffe8a0);border-color:#e6a817;color:#3d2b00;}
.consensus-sell    {background:linear-gradient(135deg,#fde8e8,#facaca,#f5a0a0);border-color:#e03131;color:#3d0000;}
.consensus-conflict{background:linear-gradient(135deg,#ede9ff,#ddd5ff,#ccc0ff);border-color:#5c4fd6;color:#1a1040;}
.consensus-sub{font-size:13px;font-weight:400;opacity:0.90;margin-top:6px;line-height:1.6;}
.signal-row{display:flex;gap:10px;flex-wrap:wrap;margin-top:10px;}
.signal-pill{border-radius:20px;padding:4px 14px;font-size:12px;font-weight:600;border:1px solid;}
.pill-buy {background:#d4f7d466;border-color:#1b9e4b;color:#0a3d1a;}
.pill-sell{background:#fde8e866;border-color:#e03131;color:#3d0000;}
.pill-hold{background:#fff9e666;border-color:#e6a817;color:#3d2b00;}
.conflict-explain{background:#f0eeff;border:1px solid #5c4fd644;border-radius:10px;
  padding:14px 18px;margin:8px 0;color:#1a1040;font-size:13px;line-height:1.7;}

/* ── Calc card ── light */
.calc-card{background:linear-gradient(135deg,#eef4fb,#ddeaf7);
  border:1px solid #90c2e7;border-radius:12px;
  padding:20px;margin:8px 0;color:#1a1a2e;
  box-shadow:0 2px 8px rgba(0,0,0,0.07);}
.calc-profit{color:#1b9e4b;font-size:22px;font-weight:700;}
.calc-loss  {color:#e03131;font-size:22px;font-weight:700;}
.calc-label {font-size:11px;color:#0077b6;text-transform:uppercase;letter-spacing:1px;}

/* ── News cards ── light */
.news-card{background:linear-gradient(135deg,#f0f6ff,#e4eeff);
  border-left:3px solid #0077b6;border-radius:8px;
  padding:12px 16px;margin:5px 0;color:#1a1a2e;
  box-shadow:0 1px 4px rgba(0,0,0,0.07);}
.news-card-global{border-left-color:#e6a817;}
.news-title{font-size:14px;font-weight:600;color:#1a1a2e;}
.news-meta {font-size:11px;color:#0077b6;margin-top:3px;}
.news-snip {font-size:12px;color:#555;margin-top:4px;}

/* ── Summary box ── light */
.summary-box{background:linear-gradient(135deg,#eef4fb,#ddeaf7);
  border:1px solid #90c2e7;border-radius:12px;
  padding:20px;margin:10px 0;color:#1a1a2e;line-height:1.7;
  box-shadow:0 2px 8px rgba(0,0,0,0.07);}

/* ── Conflict card ── light */
.conflict-card{background:linear-gradient(135deg,#fff0f0,#ffe0e0);
  border-left:3px solid #e03131;border-radius:8px;
  padding:12px;margin:4px 0;color:#2c1010;font-size:13px;}

/* ── Sentiment spans ── light */
.sbull{color:#1b9e4b;font-weight:700;}
.sbear{color:#e03131;font-weight:700;}
.sneut{color:#e6a817;font-weight:700;}
.up  {color:#1b9e4b;}
.down{color:#e03131;}
.flat{color:#e6a817;}

/* ── Risk Meter badge ── */
.risk-badge{display:inline-block;border-radius:20px;padding:4px 14px;
  font-size:12px;font-weight:700;letter-spacing:.5px;margin-left:8px;}
.risk-low   {background:#d4f7d4;color:#0a3d1a;border:1px solid #1b9e4b;}
.risk-medium{background:#fff9e6;color:#3d2b00;border:1px solid #e6a817;}
.risk-high  {background:#fde8e8;color:#3d0000;border:1px solid #e03131;}

/* ── Watchlist button ── */
.wl-btn{display:inline-flex;align-items:center;gap:6px;border-radius:10px;
  padding:6px 14px;font-size:13px;font-weight:600;cursor:pointer;
  border:1.5px solid;text-decoration:none;margin:4px 0;}
.wl-add   {background:#fff9e6;color:#3d2b00;border-color:#e6a817;}
.wl-remove{background:#d4f7d4;color:#0a3d1a;border-color:#1b9e4b;}

/* ── Sidebar watchlist items ── */
.wl-item{background:#f0f6ff;border-radius:8px;padding:8px 12px;
  margin:4px 0;font-size:13px;border-left:3px solid #0077b6;}

/* ── Sector Overview ── */
.sector-hero{
  background:linear-gradient(135deg,#0077b6,#023e8a);
  border-radius:16px;padding:24px 28px;color:#fff;margin:0 0 20px 0;
  box-shadow:0 4px 20px rgba(0,119,182,0.3);
}
.sector-hero h2{margin:0;font-size:24px;font-weight:800;}
.sector-hero p{margin:8px 0 0 0;opacity:0.88;font-size:14px;line-height:1.6;}
.sector-hero .meta{font-size:12px;opacity:0.65;margin-top:8px;}
.sec-section-title{
  font-size:18px;font-weight:700;color:#023e8a;
  margin:20px 0 4px 0;border-left:4px solid #0077b6;padding-left:10px;
}
.sec-caption{font-size:12px;color:#666;margin-bottom:12px;}
.stock-card{
  border-radius:14px;padding:16px 18px;margin:4px 0;
  color:#1a1a2e;border:1.5px solid;min-height:100px;
  box-shadow:0 2px 8px rgba(0,0,0,0.07);
}
.stock-card-gain{background:linear-gradient(135deg,#d4f7d4,#b8f0c8);border-color:#1b9e4b;}
.stock-card-loss{background:linear-gradient(135deg,#fde8e8,#facaca);border-color:#e03131;}
.stock-card-neutral{background:linear-gradient(135deg,#f0f6ff,#e4eeff);border-color:#90c2e7;}
.stock-card-fav{background:linear-gradient(135deg,#fff9e6,#fff3cc);border-color:#e6a817;
  box-shadow:0 2px 12px rgba(230,168,23,0.2);}
.sc-badge{font-size:10px;background:#e6a817;color:#fff;border-radius:8px;
  padding:2px 8px;font-weight:700;display:inline-block;margin-bottom:6px;}
.sc-name{font-size:15px;font-weight:700;}
.sc-ticker{font-size:11px;color:#666;margin:2px 0 6px 0;}
.sc-price{font-size:22px;font-weight:700;margin:4px 0;}
.sc-gain{color:#1b9e4b;font-weight:600;font-size:14px;}
.sc-loss{color:#e03131;font-weight:600;font-size:14px;}
.sc-flat{color:#e6a817;font-weight:600;font-size:14px;}
.sc-mktcap{font-size:11px;color:#555;margin-top:4px;}
.sector-table-row{
  display:flex;align-items:center;background:#f8fbff;
  border-radius:10px;padding:10px 14px;margin:4px 0;
  border:1px solid #e0ecf8;gap:12px;
}
.no-data-card{background:#f8f8f8;border:1px dashed #ccc;border-radius:10px;
  padding:14px;text-align:center;color:#888;font-size:13px;}
</style>""", unsafe_allow_html=True)

# ── API key ────────────────────────────────────────────────────────────────────
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("⚠️ Nivesh AI not configured. Please set GEMINI_API_KEY.")
    st.stop()

bot_interface = FinancialBotInterface(API_KEY, model="gemini-2.5-flash")

# ── Watchlist / Alert imports ─────────────────────────────────────────────────
from auth import (
    add_to_watchlist, remove_from_watchlist,
    get_watchlist, is_in_watchlist,
    add_price_alert, get_price_alerts, remove_price_alert,
    check_and_fire_alerts, send_alert_email,
    add_portfolio_item, get_portfolio,
    remove_portfolio_item, update_portfolio_item,
    get_wallet_balance, add_wallet_transaction,
    get_wallet_transactions, payment_already_used,
    create_razorpay_order, verify_razorpay_payment,
    fetch_razorpay_payment,
)

# ── Helpers ────────────────────────────────────────────────────────────────────
def get_indian_ticker(sym):
    sym = sym.upper().strip()
    return sym if (".NS" in sym or ".BO" in sym) else f"{sym}.NS"

def safe_fmt(v, fmt="currency", d=2):
    if v is None or v == "N/A": return "N/A"
    try:
        if isinstance(v, str): v = float(v.replace(",", ""))
        if fmt == "currency":   return f"₹{v:,.{d}f}"
        if fmt == "percentage": return f"{v*100:.{d}f}%"
        if fmt == "number":     return f"{v:,.{d}f}"
        return str(v)
    except: return "N/A"

def fmt_market_cap(v):
    if v is None: return "N/A"
    try:
        v = float(v)
        if v >= 1e12: return f"₹{v/1e12:.2f}T"
        if v >= 1e9:  return f"₹{v/1e9:.2f}B"
        if v >= 1e7:  return f"₹{v/1e7:.2f} Cr"
        if v >= 1e5:  return f"₹{v/1e5:.2f} Lakh"
        return f"₹{v:,.0f}"
    except: return "N/A"

def get_live_price_info(stock):
    try:
        info = stock.info
        cp   = info.get("currentPrice") or info.get("regularMarketPrice")
        prev = info.get("previousClose")
        if cp and prev:
            chg = cp - prev
            return cp, chg, chg / prev * 100
    except: pass
    return None, None, None

def delta_card(pred, base):
    if pred is None or base is None: return ""
    pct   = (pred - base) / base * 100
    cls   = "up" if pct > 0 else "down"
    arrow = "▲" if pct > 0 else "▼"
    return f'<span class="{cls}">{arrow} {pct:+.2f}% vs current</span>'

def sentiment_css(label):
    l = label.lower()
    if "bull" in l: return "sbull"
    if "bear" in l: return "sbear"
    return "sneut"

def buy_banner_css(signal):
    s = signal.lower()
    if "strong buy"  in s: return "buy-strong-buy"
    if "buy"         in s: return "buy-buy"
    if "strong sell" in s: return "buy-strong-sell"
    if "sell"        in s: return "buy-sell"
    return "buy-hold"

def pl_color(val):
    return "calc-profit" if val >= 0 else "calc-loss"

def render_list(items, header, icon):
    clean = [str(i) for i in (items or []) if i is not None and str(i).strip()]
    if not clean: return
    st.subheader(f"{icon} {header}")
    for item in clean:
        st.write(f"• {item}")

def _pill(label, verdict):
    v   = verdict.lower()
    cls = "pill-buy" if "buy" in v else "pill-sell" if "sell" in v else "pill-hold"
    return f'<span class="signal-pill {cls}">{label}: {verdict}</span>'

def calc_risk_meter(hist: pd.DataFrame):
    """Return (label, css_class, annualized_vol_pct) from 30-day price history."""
    try:
        returns = hist["Close"].pct_change().dropna()
        if len(returns) < 5:
            return "Unknown", "", None
        vol = returns.tail(30).std() * (252 ** 0.5) * 100   # annualised %
        if vol < 20:
            return "Low Risk", "risk-low", round(vol, 1)
        elif vol < 40:
            return "Medium Risk", "risk-medium", round(vol, 1)
        else:
            return "High Risk", "risk-high", round(vol, 1)
    except Exception:
        return "Unknown", "", None


def build_consensus(tech_short, fund_long, pred_signal, pred_pct, sentiment_score):
    """Reconcile all signals into one honest verdict with explanation."""
    t = tech_short.lower()
    f = fund_long.lower()
    p = pred_signal.lower()

    buy_votes  = sum(1 for v in [t, f, p] if "buy"  in v)
    sell_votes = sum(1 for v in [t, f, p] if "sell" in v)

    # True conflict = technical says sell but model says buy (or vice versa)
    tech_sell    = "sell" in t
    model_buy    = "buy"  in p
    tech_buy     = "buy"  in t
    model_sell   = "sell" in p
    conflicting  = (tech_sell and model_buy) or (tech_buy and model_sell)

    conflict_note = ""

    if conflicting:
        css  = "consensus-conflict"
        head = "⚠️ Mixed Signals — Caution Advised"
        exp  = (
            f"Technical analysis says <b>{'Sell' if tech_sell else 'Buy'}</b> "
            f"(current price momentum is {'bearish' if tech_sell else 'bullish'} — "
            f"price is {'below' if tech_sell else 'above'} key moving averages). "
            f"However, the statistical model predicts a <b>{pred_pct:+.1f}%</b> move "
            f"{'upward' if pred_pct > 0 else 'downward'}. "
            f"<b>Nivesh AI recommendation: Do not buy yet. Wait for technical indicators "
            f"(RSI, MACD, SMA crossover) to confirm before entering.</b>"
        )
        conflict_note = (
            "<b>Why do Technical and Prediction disagree?</b> "
            "Technical analysis reads <i>current</i> price momentum — it is bearish right now. "
            "The statistical model uses historical patterns and may anticipate a future mean-reversion bounce. "
            "They are measuring different timeframes. When they conflict like this, <b>reduce risk: "
            "wait for the RSI to cross above 40 and MACD to turn positive before buying.</b>"
        )
    elif buy_votes >= 2:
        css  = "consensus-buy"
        head = "✅ Consensus: Buy / Accumulate"
        exp  = (
            f"{buy_votes}/3 signals align bullish. "
            f"Statistical model forecasts <b>{pred_pct:+.1f}%</b> upside. "
            f"{'Positive news sentiment supports this move.' if sentiment_score > 0.1 else 'Monitor news sentiment for additional confirmation.'}"
        )
    elif sell_votes >= 2:
        css  = "consensus-sell"
        head = "🔴 Consensus: Sell / Avoid"
        exp  = (
            f"{sell_votes}/3 signals align bearish. "
            f"Statistical model forecasts <b>{pred_pct:+.1f}%</b> change. "
            f"{'Negative news sentiment adds to downside risk.' if sentiment_score < -0.1 else 'Wait for conditions to improve before entering.'}"
        )
    else:
        css  = "consensus-hold"
        head = "🟡 Consensus: Hold / Watch"
        exp  = (
            f"Signals are mixed with no strong conviction. "
            f"Statistical model forecasts <b>{pred_pct:+.1f}%</b> change. "
            f"No clear edge in either direction — wait for a clearer setup."
        )

    return css, head, exp, conflict_note


# ── Sector Overview ───────────────────────────────────────────────────────────
_SECTOR_ICONS = {
    "gold":"🥇","silver":"🥈","oil":"🛢️","gas":"🔥","energy":"⚡","solar":"☀️",
    "power":"💡","bank":"🏦","nbfc":"💳","insurance":"🛡️","it":"💻","software":"🖥️",
    "ai":"🤖","pharma":"💊","hospital":"🏥","healthcare":"❤️‍🩹","auto":"🚗","ev":"⚡",
    "fmcg":"🛒","food":"🍽️","realty":"🏠","real estate":"🏠","cement":"🧱",
    "infra":"🏗️","railway":"🚂","defence":"🛡️","telecom":"📡","media":"📺",
    "retail":"🛍️","steel":"⚙️","copper":"🔴","aluminium":"🔵","diamond":"💎",
    "jewellery":"💍",
}
_SECTOR_DESC = {
    "gold":       "Companies that deal in gold — jewellery makers, gold ETFs, and gold loan providers. Gold rises when markets are fearful.",
    "silver":     "Silver-related companies and ETFs. Silver is both a precious metal and an industrial commodity.",
    "oil":        "Companies that drill, refine, and sell petroleum and fuel. Profits linked to global crude oil prices.",
    "gas":        "Natural gas distribution companies. Essential fuel for homes, factories, and CNG vehicles.",
    "energy":     "Electricity and energy companies — from thermal plants to renewable sources.",
    "solar":      "Solar energy companies riding India's green energy boom. Government push for 500GW by 2030.",
    "power":      "Electricity producers and distributors — power is essential for every industry in India.",
    "bank":       "Banks where people save money and take loans. Banks earn from interest — they grow when economy grows.",
    "nbfc":       "Non-Banking Finance Companies — they give loans like banks but without a banking licence. Bajaj Finance is a popular example.",
    "insurance":  "Insurance companies — they collect premiums and pay claims. Steady, defensive sector.",
    "it":         "Software companies that build apps, websites, and tech for global clients. Earnings in USD — benefits when rupee weakens.",
    "software":   "Software companies serving global clients. India's largest export sector by value.",
    "ai":         "Companies at the forefront of Artificial Intelligence and digital transformation in India.",
    "pharma":     "Medicine makers — companies that produce drugs for India and export globally. Defensive sector.",
    "hospital":   "Hospital chains — Apollo, Fortis, Max. Growing demand due to rising healthcare awareness.",
    "healthcare": "Hospitals, pharma, and diagnostics together. One of India's fastest-growing sectors.",
    "auto":       "Car and two-wheeler manufacturers. Sales linked to economy, festive seasons, and fuel prices.",
    "ev":         "Electric vehicle makers and battery companies. India's EV revolution is just beginning.",
    "fmcg":       "Fast-Moving Consumer Goods — daily use products like soap, biscuits, shampoo. Very stable sector.",
    "food":       "Food and beverage companies. Evergreen demand — people always need to eat and drink.",
    "realty":     "Real estate developers who build houses, malls, and offices. Linked to interest rates.",
    "real estate":"Real estate developers — DLF, Godrej Properties, Lodha. Benefits from low interest rates.",
    "cement":     "Cement makers — foundation of all construction. Linked to infrastructure and housing boom.",
    "infra":      "Infrastructure builders — roads, bridges, ports, and airports. Grows with government spending.",
    "railway":    "Railway infrastructure — IRCTC, IRFC, RVNL. India's massive railway expansion drives these.",
    "defence":    "Companies that make weapons, aircraft, and defence equipment. 'Make in India' defence push.",
    "telecom":    "Mobile and internet service providers. Jio disrupted the market — now Airtel leads.",
    "media":      "TV channels, OTT platforms, and entertainment companies.",
    "retail":     "Retail chains and consumer stores. D-Mart is the most efficient retailer in India.",
    "steel":      "Steel and iron manufacturers. Demand linked to construction, auto, and capital goods sectors.",
    "copper":     "Copper is used in wiring, plumbing, and electronics. Prices rise with global growth.",
    "aluminium":  "Aluminium for packaging, aviation, and electric vehicles. Linked to energy costs.",
    "diamond":    "Diamond jewellery companies. Titan and Kalyan Jewellers are market leaders.",
    "jewellery":  "Jewellery retailers — gold, diamonds, and precious metals. Linked to weddings and festivals.",
}

def render_sector_overview(sector_name: str, stocks: list):
    """Beginner-friendly sector overview: search, hero, gainers, losers, favourites, table."""
    icon         = _SECTOR_ICONS.get(sector_name.lower(), "📊")
    desc         = _SECTOR_DESC.get(sector_name.lower(),
                                    "A group of related companies listed on NSE/BSE.")
    display_name = sector_name.title()

    # ── Top navigation bar ───────────────────────────────────────────────────
    nav_left, nav_mid, nav_right = st.columns([2, 4, 2])
    with nav_left:
        if st.button("🏠 Back to Dashboard", use_container_width=True):
            st.session_state.pop("_sector_mode", None)
            st.session_state["_pending_sym"] = "ITC"
            st.rerun()
    with nav_mid:
        search_query = st.text_input(
            "🔍 Search within sector or type any stock symbol",
            placeholder="e.g. Silver ETF, Titan, RELIANCE…",
            key="_sector_search",
            label_visibility="collapsed",
        ).strip()
        if search_query:
            # If it looks like a direct symbol, go to analysis
            from market_sectors import resolve_sector as _rs
            sym_candidate = search_query.upper().replace(" ", "")
            # Check if it matches a stock name in current sector first
            matched = [d for d in stocks
                       if search_query.lower() in d[0].lower()
                       or search_query.lower() in d[1].lower()]
            if not matched:
                # Could be a direct ticker — go to full analysis
                clean = search_query.upper().strip()
                st.session_state["_pending_sym"] = clean
                st.session_state.pop("_sector_mode", None)
                st.rerun()
    with nav_right:
        st.markdown(f"<div style='text-align:right;padding-top:6px;font-size:13px;color:#0077b6'>"
                    f"<b>{icon} {display_name}</b> Sector</div>", unsafe_allow_html=True)

    # ── Hero banner ──────────────────────────────────────────────────────────
    st.markdown(f"""
<div class="sector-hero">
  <h2>{icon} {display_name} Sector — Live Overview</h2>
  <p>{desc}</p>
  <p class="meta">
    {len(stocks)} stocks tracked &nbsp;|&nbsp; Prices live from NSE
    &nbsp;|&nbsp; Click <b>Analyze →</b> on any card to get full AI analysis
  </p>
</div>
""", unsafe_allow_html=True)

    # ── Fetch live prices — try .NS first, fallback to .BO ───────────────────
    with st.spinner(f"Fetching live prices for all {display_name} stocks…"):
        price_data = []
        for name, tkr in stocks:
            cp = prev = mktcap = high52 = low52 = None
            used_tkr = tkr
            for try_tkr in [tkr, tkr.replace(".NS", ".BO")]:
                try:
                    info  = yf.Ticker(try_tkr).info
                    _cp   = info.get("currentPrice") or info.get("regularMarketPrice")
                    _prev = info.get("previousClose")
                    if _cp and _cp > 0:
                        cp      = _cp
                        prev    = _prev
                        mktcap  = info.get("marketCap")
                        high52  = info.get("fiftyTwoWeekHigh")
                        low52   = info.get("fiftyTwoWeekLow")
                        used_tkr = try_tkr
                        break
                except Exception:
                    continue

            if cp and prev and prev > 0:
                chg = cp - prev
                pct = chg / prev * 100
            else:
                chg = pct = None

            price_data.append({
                "name":    name,
                "ticker":  used_tkr,
                "price":   cp,
                "change":  chg,
                "pct":     pct,
                "mktcap":  mktcap,
                "high52":  high52,
                "low52":   low52,
                "has_data": cp is not None,
            })

    # Apply search filter if user typed something
    display_data = price_data
    if search_query:
        matched = [d for d in price_data
                   if search_query.lower() in d["name"].lower()
                   or search_query.lower() in d["ticker"].lower()]
        if matched:
            display_data = matched

    gainers = sorted([d for d in display_data if d["pct"] and d["pct"] > 0],
                     key=lambda x: x["pct"], reverse=True)
    losers  = sorted([d for d in display_data if d["pct"] and d["pct"] < 0],
                     key=lambda x: x["pct"])

    def _card_html(d, card_cls, badge=""):
        price_str = f"₹{d['price']:,.2f}" if d['price'] else "—"
        if d['pct'] is not None:
            arrow = "▲" if d['pct'] > 0 else "▼"
            c_cls = "sc-gain" if d['pct'] > 0 else "sc-loss"
            chg_s = f'<span class="{c_cls}">{arrow} {d["pct"]:+.2f}% today</span>'
        elif not d["has_data"]:
            chg_s = '<span style="font-size:11px;color:#aaa">⚠️ Not listed on NSE/BSE yet</span>'
        else:
            chg_s = '<span class="sc-flat">No change data</span>'
        mc = d.get("mktcap")
        mc_str = ""
        if mc:
            if   mc >= 1e12: mc_str = f"Mkt Cap: ₹{mc/1e12:.1f}T"
            elif mc >= 1e9:  mc_str = f"Mkt Cap: ₹{mc/1e9:.1f}B"
            elif mc >= 1e7:  mc_str = f"Mkt Cap: ₹{mc/1e7:.0f} Cr"
        badge_html = f'<div class="sc-badge">{badge}</div>' if badge else ""
        sym = d['ticker'].replace('.NS', '').replace('.BO', '')
        # Grey out cards with no data
        if not d["has_data"]:
            card_cls = "stock-card-neutral"
        return f"""
<div class="stock-card {card_cls}">
  {badge_html}
  <div class="sc-name">{d['name']}</div>
  <div class="sc-ticker">{sym}</div>
  <div class="sc-price">{price_str}</div>
  <div>{chg_s}</div>
  <div class="sc-mktcap">{mc_str}</div>
</div>"""

    def _analyze_btn(d, key_prefix):
        sym = d['ticker'].replace('.NS', '').replace('.BO', '')
        label = f"Analyze {d['name']} →" if d["has_data"] else f"Try Analyzing {d['name']} →"
        if st.button(label, key=f"{key_prefix}_{d['ticker']}", use_container_width=True):
            st.session_state["_pending_sym"]  = sym
            st.session_state["_jump_to_pred"] = True   # land on Prediction tab
            st.session_state.pop("_sector_mode", None)
            st.rerun()

    # ── Gainers & Losers ─────────────────────────────────────────────────────
    col_g, col_l = st.columns(2)
    with col_g:
        st.markdown('<div class="sec-section-title">📈 Today\'s Best Gainers</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="sec-caption">Stocks that went UP the most today</div>',
                    unsafe_allow_html=True)
        if gainers:
            for d in gainers[:3]:
                st.markdown(_card_html(d, "stock-card-gain"), unsafe_allow_html=True)
                _analyze_btn(d, "gain")
        else:
            st.markdown('<div class="no-data-card">No gainers with live data yet today — '
                        'check back after market opens (9:15 AM IST).</div>',
                        unsafe_allow_html=True)

    with col_l:
        st.markdown('<div class="sec-section-title">📉 Today\'s Losers</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="sec-caption">Stocks that went DOWN the most today</div>',
                    unsafe_allow_html=True)
        if losers:
            for d in losers[:3]:
                st.markdown(_card_html(d, "stock-card-loss"), unsafe_allow_html=True)
                _analyze_btn(d, "loss")
        else:
            st.markdown('<div class="no-data-card">No losers today — all stocks holding steady.</div>',
                        unsafe_allow_html=True)

    st.markdown("---")

    # ── All-time favourites: biggest by market cap, only with live data ───────
    st.markdown('<div class="sec-section-title">⭐ All-Time Favourites</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sec-caption">Biggest & most popular companies in this sector '
                '(ranked by market size)</div>', unsafe_allow_html=True)

    # Prefer stocks that have live data AND market cap; fallback to any with data
    fav_pool = sorted([d for d in display_data if d["has_data"] and d["mktcap"]],
                      key=lambda x: x["mktcap"], reverse=True)
    if not fav_pool:
        fav_pool = [d for d in display_data if d["has_data"]]
    if not fav_pool:
        fav_pool = display_data  # last resort: show all even without data
    fav_data = fav_pool[:3]

    badges = ["🥇 #1 Pick", "🥈 #2 Pick", "🥉 #3 Pick"]
    fav_cols = st.columns(max(len(fav_data), 1))
    for i, d in enumerate(fav_data):
        with fav_cols[i]:
            st.markdown(_card_html(d, "stock-card-fav", badges[i]), unsafe_allow_html=True)
            _analyze_btn(d, "fav")

    st.markdown("---")

    # ── Full sector table ────────────────────────────────────────────────────
    st.markdown('<div class="sec-section-title">📊 All Stocks in This Sector</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sec-caption">Click Analyze → on any row to get charts, '
                'AI predictions, news, and buy/sell signal</div>', unsafe_allow_html=True)

    hdr = st.columns([3, 2, 2, 2, 2])
    for col, label in zip(hdr, ["Company", "Live Price", "Today's Change", "Mkt Cap", "Action"]):
        col.markdown(f"**{label}**")
    st.markdown('<hr style="margin:4px 0 8px 0;border-color:#e0ecf8">',
                unsafe_allow_html=True)

    for d in display_data:
        c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
        sym = d['ticker'].replace('.NS', '').replace('.BO', '')
        with c1:
            st.write(f"**{d['name']}**")
            st.caption(sym)
        with c2:
            if d['price']:
                st.write(f"₹{d['price']:,.2f}")
            else:
                st.caption("Not on NSE/BSE")
        with c3:
            if d['pct'] is not None:
                arrow = "▲" if d['pct'] > 0 else "▼"
                color = "green" if d['pct'] > 0 else "red"
                st.markdown(f":{color}[{arrow} {d['pct']:+.2f}%]")
            else:
                st.caption("—")
        with c4:
            mc = d.get("mktcap")
            if mc:
                if   mc >= 1e12: st.write(f"₹{mc/1e12:.1f}T")
                elif mc >= 1e9:  st.write(f"₹{mc/1e9:.1f}B")
                elif mc >= 1e7:  st.write(f"₹{mc/1e7:.0f} Cr")
                else:            st.caption("—")
            else:
                st.caption("—")
        with c5:
            if st.button("Analyze →", key=f"tbl_{d['ticker']}", use_container_width=True):
                st.session_state["_pending_sym"]  = sym
                st.session_state["_jump_to_pred"] = True
                st.session_state.pop("_sector_mode", None)
                st.rerun()

    st.markdown("---")

    # ── Stocks with no data — explain why ────────────────────────────────────
    no_data = [d for d in display_data if not d["has_data"]]
    if no_data:
        with st.expander(f"⚠️ {len(no_data)} stock(s) without live price data — click to see why"):
            st.markdown(
                "The following stocks could not fetch live prices from Yahoo Finance. "
                "This usually means they are **ETFs with non-standard tickers**, "
                "**recently listed**, or **delisted**. "
                "You can still try analyzing them — click the button to attempt."
            )
            for d in no_data:
                sym = d['ticker'].replace('.NS', '').replace('.BO', '')
                cc1, cc2 = st.columns([4, 2])
                with cc1:
                    st.write(f"• **{d['name']}** ({sym})")
                with cc2:
                    if st.button(f"Try Analyzing →", key=f"nd_{d['ticker']}",
                                 use_container_width=True):
                        st.session_state["_pending_sym"]  = sym
                        st.session_state["_jump_to_pred"] = True
                        st.session_state.pop("_sector_mode", None)
                        st.rerun()

    st.markdown("---")
    st.caption(
        "💡 **Tip for beginners:** Don't know which stock to pick? "
        "Start with the ⭐ All-Time Favourites above — they are the biggest, "
        "most stable companies in this sector. Click Analyze → to see AI predictions, "
        "charts, and a buy/sell signal in plain language."
    )


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔍 Search Stock / Sector")

    # Initialise search state once
    # Apply any pending symbol navigation BEFORE the widget renders
    if "_pending_sym" in st.session_state:
        st.session_state["_raw_search"] = st.session_state.pop("_pending_sym")

    if "_raw_search" not in st.session_state:
        st.session_state["_raw_search"] = "ITC"

    # Quick sector chips — write directly into _raw_search then rerun
    _QUICK = ["Gold","Silver","Oil","Pharma","IT","Bank","Auto","Steel",
              "Power","Defence","FMCG","Realty","EV","Railway","Telecom"]
    st.caption("Browse by category:")
    _chip_cols = st.columns(3)
    for _i, _s in enumerate(_QUICK):
        with _chip_cols[_i % 3]:
            if st.button(_s, key=f"chip_{_s}", use_container_width=True):
                st.session_state["_raw_search"] = _s.lower()
                st.session_state["_sector_mode"] = _s.lower()
                st.session_state.pop("_sector_selected_ticker", None)
                st.rerun()

    st.markdown("---")

    # Single source of truth: _raw_search
    raw_input = st.text_input(
        "Enter symbol or sector",
        key="_raw_search",
        placeholder="e.g. RELIANCE, Gold, Pharma, IT…",
    ).strip()   # keep original case for sector matching

    sector_stocks = get_sector_stocks(raw_input)

    if sector_stocks:
        # ── Sector mode: dropdown + option to view full analysis ───────────
        st.success(f"📂 **{raw_input.title()}** sector")
        options      = [f"{name}  ({tkr})" for name, tkr in sector_stocks]
        _prev_sel    = st.session_state.get("_sector_selected_ticker", options[0])
        _sel_default = _prev_sel if _prev_sel in options else options[0]
        selected_opt = st.selectbox("Pick a stock to analyze", options,
                                    index=options.index(_sel_default))
        st.session_state["_sector_selected_ticker"] = selected_opt
        ticker = selected_opt.split("(")[-1].rstrip(")").strip()

        if st.session_state.get("_sector_mode"):
            st.info("📊 Viewing sector overview. Pick a stock above and click below for deep analysis.")
            if st.button("🔬 Full Analysis of Selected Stock",
                         use_container_width=True, type="primary"):
                st.session_state.pop("_sector_mode", None)
                st.rerun()
        else:
            if st.button("🏠 Back to Sector Overview", use_container_width=True):
                st.session_state["_sector_mode"] = raw_input.lower()
                st.rerun()
    else:
        # ── Direct symbol mode — clear sector overview ─────────────────────
        st.session_state.pop("_sector_mode", None)
        sym      = raw_input.upper()         # uppercase only for ticker
        exchange = st.selectbox("Exchange", ["NSE", "BSE"])
        ticker   = (get_indian_ticker(sym) if exchange == "NSE"
                    else f"{sym}.BO")

    if st.session_state.current_ticker != ticker:
        for k in ["chat_history", "news_data", "news_analysis", "master_summary"]:
            st.session_state[k] = [] if k == "chat_history" else None
        st.session_state.pending_question = None
        # Only show "Switched to" when NOT in sector overview mode
        if st.session_state.current_ticker is not None and not st.session_state.get("_sector_mode"):
            st.success(f"📊 Switched to: **{ticker}**")
    st.session_state.current_ticker = ticker
    if not st.session_state.get("_sector_mode"):
        st.caption(f"Analyzing: **{ticker}**")

    st.subheader("Date Range")
    end_date   = datetime.now()
    start_date = end_date - timedelta(days=365)
    date_range = st.date_input(
        "Select Date Range",
        value=(start_date, end_date),
        max_value=end_date,
    )
    st.divider()
    # ── Watchlist ─────────────────────────────────────────────────────────────
    _sb_user = st.session_state.get("wa_user") or {}
    _sb_phone = _sb_user.get("phone", "")
    if _sb_phone:
        st.subheader("⭐ My Watchlist")
        _wl_items = get_watchlist(_sb_phone)
        if _wl_items:
            for _wl in _wl_items:
                _wl_col1, _wl_col2 = st.columns([3, 1])
                with _wl_col1:
                    _sym_clean = _wl["ticker"].replace(".NS","").replace(".BO","")
                    st.markdown(
                        f'<div class="wl-item">📌 <b>{_sym_clean}</b><br>'
                        f'<span style="font-size:11px;color:#555">'
                        f'{_wl.get("company_name","")[:22]}</span></div>',
                        unsafe_allow_html=True,
                    )
                with _wl_col2:
                    if st.button("→", key=f"wl_goto_{_wl['ticker']}",
                                 help=f"Analyze {_sym_clean}"):
                        st.session_state["_pending_sym"] = _sym_clean
                        st.session_state.pop("_sector_mode", None)
                        st.rerun()
        else:
            st.caption("No stocks saved yet. Click ⭐ Add to Watchlist on any stock.")
        st.divider()

        # ── Wallet balance in sidebar ─────────────────────────────────────────
        _sb_balance = get_wallet_balance(_sb_phone)
        st.markdown(
            f'<div style="background:linear-gradient(135deg,#0f172a,#1e3a5f);'
            f'border-radius:12px;padding:14px 16px;text-align:center;margin-bottom:8px">'
            f'<div style="font-size:11px;color:#94a3b8;text-transform:uppercase;'
            f'letter-spacing:.06em;margin-bottom:4px">💳 Nivesh AI Wallet</div>'
            f'<div style="font-size:22px;font-weight:800;color:#fff">₹{_sb_balance:,.2f}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.divider()

    # ── Logged-in user info + logout ──────────────────────────────────────────
    _u = st.session_state.get("wa_user") or {}
    _current_display_name = _u.get("name") or st.session_state.get("user_name", "User")

    if st.session_state.get("_editing_name"):
        with st.form("edit_name_form", clear_on_submit=True):
            _new_name = st.text_input("New name", value=_current_display_name, max_chars=50)
            c1, c2 = st.columns(2)
            with c1:
                _save = st.form_submit_button("Save", use_container_width=True)
            with c2:
                _cancel = st.form_submit_button("Cancel", use_container_width=True)
        if _save and _new_name.strip():
            from auth import update_user_name
            _phone = _u.get("phone", "")
            _email = _u.get("email", "")
            if update_user_name(_new_name.strip(), phone=_phone, email=_email):
                _u["name"] = _new_name.strip()
                st.session_state["wa_user"] = _u
                st.session_state["user_name"] = _new_name.strip()
                st.session_state["_editing_name"] = False
                st.success("Name updated!")
                st.rerun()
        if _cancel:
            st.session_state["_editing_name"] = False
            st.rerun()
    else:
        col_name, col_edit = st.columns([3, 1])
        with col_name:
            st.markdown(f"👤 **{_current_display_name}**")
        with col_edit:
            if st.button("✏️", key="edit_name_btn", help="Edit name"):
                st.session_state["_editing_name"] = True
                st.rerun()

    st.caption(f"📱 +91-{_u.get('phone', '')}")
    if st.button("Logout", use_container_width=True):
        _auth.logout()
    st.divider()
    st.success("🤖 **Powered by Nivesh AI**")
    st.caption("📰 India + Global live news")
    st.caption("💰 Investment P&L calculator")
    st.caption("🎯 Unified consensus signal")
    st.caption("📊 Optimised for Indian markets")
    st.divider()
    if st.button("🚪 Logout / Reset Session", use_container_width=True):
        _auth.logout()

# ── Header ─────────────────────────────────────────────────────────────────────
user_name = st.session_state.get("user_name") or (st.session_state.get("wa_user") or {}).get("name") or "Investor"
st.title("🤖 Nivesh AI - Stock Analysis Dashboard")
st.markdown(
    f"Namaste **{user_name}** 🙏 — Comprehensive stock analysis for Indian markets. "
    "Live news · Sentiment predictions · Unified consensus signal."
)

# ── Sector Overview mode — show overview page instead of stock analysis ────────
_sm = st.session_state.get("_sector_mode")
if _sm:
    _ss = get_sector_stocks(_sm)
    if _ss:
        render_sector_overview(_sm, _ss)
        st.stop()
    else:
        st.session_state.pop("_sector_mode", None)

if not ticker:
    st.info("👈 Enter a ticker in the sidebar to begin.")
    st.stop()

try:
    stock = yf.Ticker(ticker)
    current_price, price_change, change_pct = get_live_price_info(stock)

    if current_price:
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            st.metric(
                f"Live Price — {ticker}",
                safe_fmt(current_price, "currency"),
                (f"{safe_fmt(price_change,'currency')} ({change_pct:.2f}%)"
                 if price_change else None),
            )
        with c2:
            info = stock.info
            st.metric("Market Cap", fmt_market_cap(info.get("marketCap")))
        with c3:
            vol = info.get("volume")
        vol_str = (f"{vol/1e6:.1f}M" if vol and vol>=1e6 else f"{vol/1e3:.0f}K" if vol and vol>=1e3 else str(vol) if vol else "N/A")
        st.metric("Volume", vol_str)

    # ── Broker Buy Buttons ────────────────────────────────────────────────────
    _co_name = stock.info.get("longName", "") if current_price else ""
    st.markdown(broker_links_html(ticker, _co_name), unsafe_allow_html=True)

    st.divider()
    dr_start, dr_end = (date_range if len(date_range)==2 else (date_range[0], date_range[0]))
    hist = stock.history(start=dr_start, end=dr_end)
    if hist.empty:
        st.error(f"No data for {ticker}.")
        st.stop()

    # ── Risk Meter + Watchlist row ────────────────────────────────────────────
    _risk_label, _risk_cls, _risk_vol = calc_risk_meter(hist)
    _user_phone = (st.session_state.get("wa_user") or {}).get("phone", "")
    _user_email = (st.session_state.get("wa_user") or {}).get("email", "")

    rm_col, wl_col = st.columns([3, 2])
    with rm_col:
        if _risk_cls:
            _vol_txt = f"  ({_risk_vol}% ann. volatility)" if _risk_vol else ""
            st.markdown(
                f'<span class="risk-badge {_risk_cls}">{"🟢" if "Low" in _risk_label else "🟡" if "Medium" in _risk_label else "🔴"}'
                f' {_risk_label}</span>'
                f'<span style="font-size:12px;color:#888">{_vol_txt}</span>',
                unsafe_allow_html=True,
            )
            st.caption("Volatility vs Nifty 50 — Low < 20% · Medium 20-40% · High > 40%")

    with wl_col:
        if _user_phone:
            _in_wl = is_in_watchlist(_user_phone, ticker)
            if _in_wl:
                if st.button("✅ In Watchlist — Remove", key="wl_remove",
                             use_container_width=True):
                    remove_from_watchlist(_user_phone, ticker)
                    st.success(f"Removed {ticker} from watchlist.")
                    st.rerun()
            else:
                if st.button("⭐ Add to Watchlist", key="wl_add",
                             use_container_width=True, type="primary"):
                    add_to_watchlist(_user_phone, ticker, _co_name)
                    st.success(f"⭐ {ticker} added to watchlist!")
                    st.rerun()

    # ── Fire any triggered price alerts ──────────────────────────────────────
    if current_price and _user_phone:
        _fired = check_and_fire_alerts(ticker, current_price)
        for _alert in _fired:
            send_alert_email(_alert, current_price)
            st.toast(
                f"🔔 Price alert triggered for {ticker}! "
                f"₹{current_price:,.2f} {'≥' if _alert['direction']=='above' else '≤'} "
                f"₹{_alert['target_price']:,.2f} — email sent.",
                icon="🔔",
            )

    st.divider()

    try:
        master_agent    = MasterAgent(ticker, gemini_api_key=API_KEY)
        analysis_result = master_agent.get_final_verdict()
    except Exception as e:
        st.warning(f"Analysis partial: {e}")
        master_agent    = None
        analysis_result = {
            "verdict":  {"short_term": "Hold", "long_term": "Hold"},
            "rationale":{"technical": ["In progress…"], "fundamental": ["In progress…"]},
        }

    plotly_tpl = "plotly_white"
    plot_bg    = "#ffffff"

    # When arriving from sector overview "Analyze →", auto-run prediction
    _from_sector = st.session_state.pop("_jump_to_pred", False)
    if _from_sector:
        st.session_state["_auto_predict"] = True
        st.info(
            "✅ Stock loaded from sector overview! "
            "Scroll to **🔮 Price Prediction** tab below — "
            "Nivesh AI will run the prediction automatically for you.",
            icon="🤖",
        )

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
        "📊 Technical", "📑 Fundamental", "📰 News & Summary",
        "🔮 Price Prediction", "🤖 AI Advisor", "💬 Ask Questions",
        "📚 Gyan Kendra", "⭐ Watchlist", "💼 Portfolio", "💳 Wallet",
    ])

    # ── Persist active tab across refreshes ───────────────────────────────────
    # JS: on load, click the tab stored in ?tab=N; on tab click, update ?tab=N
    _active_tab = int(st.query_params.get("tab", 0))
    import streamlit.components.v1 as _tab_comp
    _tab_comp.html(f"""
    <script>
    (function() {{
      var TARGET = {_active_tab};
      function applyTab() {{
        var btns = window.parent.document.querySelectorAll('[data-baseweb="tab"]');
        if (!btns.length) {{ setTimeout(applyTab, 120); return; }}
        // click the saved tab
        if (TARGET > 0 && TARGET < btns.length) {{
          btns[TARGET].click();
        }}
        // listen for future tab clicks to save index in URL
        btns.forEach(function(btn, idx) {{
          btn.addEventListener('click', function() {{
            var url = new URL(window.parent.location.href);
            url.searchParams.set('tab', idx);
            window.parent.history.replaceState(null, '', url.toString());
          }});
        }});
      }}
      applyTab();
    }})();
    </script>
    """, height=0)

    # ══════════════════════════════════════════════════════════════════════
    # TAB 1 — TECHNICAL
    # ══════════════════════════════════════════════════════════════════════
    with tab1:
        st.subheader("Price Chart with Technical Indicators")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_sma = st.checkbox("Show SMA", True)
            sma_p    = st.slider("SMA Period", 5, 200, 20)
        with c2:
            show_rsi = st.checkbox("Show RSI", True)
            rsi_p    = st.slider("RSI Period", 5, 30, 14)
        with c3:
            show_macd = st.checkbox("Show MACD", True)

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
            row_heights=[0.6, 0.2, 0.2],
            subplot_titles=("Price Chart", "RSI", "MACD"),
        )
        fig.add_trace(
            go.Candlestick(
                x=hist.index, open=hist["Open"], high=hist["High"],
                low=hist["Low"], close=hist["Close"], name="Price",
            ), row=1, col=1,
        )
        if show_sma:
            sma = hist["Close"].rolling(sma_p).mean()
            fig.add_trace(
                go.Scatter(x=hist.index, y=sma, name=f"SMA {sma_p}",
                           line=dict(color="#3498db", width=2)), row=1, col=1,
            )
        if show_rsi:
            d = hist["Close"].diff()
            g = d.where(d > 0, 0).rolling(rsi_p).mean()
            l = (-d.where(d < 0, 0)).rolling(rsi_p).mean()
            rsi_vals = 100 - (100 / (1 + g / l))
            fig.add_trace(
                go.Scatter(x=hist.index, y=rsi_vals, name="RSI",
                           line=dict(color="purple", width=2)), row=2, col=1,
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red",   row=2, col=1, opacity=0.5)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1, opacity=0.5)
        if show_macd:
            e1        = hist["Close"].ewm(span=12, adjust=False).mean()
            e2        = hist["Close"].ewm(span=26, adjust=False).mean()
            macd_line = e1 - e2
            sig       = macd_line.ewm(span=9, adjust=False).mean()
            fig.add_trace(
                go.Scatter(x=hist.index, y=macd_line, name="MACD",
                           line=dict(color="#3498db", width=2)), row=3, col=1,
            )
            fig.add_trace(
                go.Scatter(x=hist.index, y=sig, name="Signal",
                           line=dict(color="orange", width=2)), row=3, col=1,
            )

        fig.update_layout(
            height=800, template=plotly_tpl,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis_rangeslider_visible=False, showlegend=True, hovermode="x unified",
        )
        fig.update_xaxes(title_text="Date",      row=3, col=1)
        fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
        fig.update_yaxes(title_text="RSI",       row=2, col=1)
        fig.update_yaxes(title_text="MACD",      row=3, col=1)
        st.plotly_chart(fig, use_container_width=True)

        # ── Individual signals — clearly NOT the final verdict ──────────────
        st.subheader("📊 Individual Indicator Signals")
        st.caption(
            "ℹ️ These are raw signals from each indicator independently. "
            "They may conflict with each other — that's normal. "
            "Go to **🔮 Price Prediction** to see the unified **Nivesh AI Consensus** that resolves them."
        )
        c1, c2 = st.columns(2)
        with c1:
            vs = analysis_result["verdict"]["short_term"]
            (st.success if vs == "Buy" else st.error if vs == "Sell" else st.warning)(
                f"**Technical Short-term:** {'🟢' if vs=='Buy' else '🔴' if vs=='Sell' else '🟡'} {vs}"
            )
            st.write("**Technical reasoning:**")
            for p in analysis_result["rationale"]["technical"]:
                st.write(f"• {p}")
        with c2:
            vl = analysis_result["verdict"]["long_term"]
            (st.success if vl == "Buy" else st.error if vl == "Sell" else st.warning)(
                f"**Fundamental Long-term:** {'🟢' if vl=='Buy' else '🔴' if vl=='Sell' else '🟡'} {vl}"
            )
            st.write("**Fundamental reasoning:**")
            for p in analysis_result["rationale"]["fundamental"]:
                st.write(f"• {p}")

        st.info(
            "💡 **Tip:** These signals sometimes disagree with the prediction model — "
            "that's expected since they use different methods. "
            "Head to **🔮 Price Prediction** for the single Nivesh AI Consensus that tells you what to actually do."
        )

    # ══════════════════════════════════════════════════════════════════════
    # TAB 2 — FUNDAMENTAL
    # ══════════════════════════════════════════════════════════════════════
    with tab2:
        st.subheader("Fundamental Analysis")
        info = stock.info
        c1, c2 = st.columns(2)
        with c1:
            st.write(f"**Company:** {info.get('longName','N/A')}")
            st.write(f"**Sector:** {info.get('sector','N/A')}")
            st.write(f"**Industry:** {info.get('industry','N/A')}")
        with c2:
            st.write(f"**Country:** {info.get('country','N/A')}")
            st.write(f"**Exchange:** {info.get('exchange','N/A')}")
            st.write(f"**Currency:** {info.get('currency','INR')}")
        st.divider()
        st.subheader("💰 Valuation")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Current Price", safe_fmt(info.get("currentPrice"), "currency"),
                      help="शेयर की मौजूदा बाज़ार कीमत। The current trading price of one share on NSE/BSE.")
            st.metric("Market Cap",    fmt_market_cap(info.get("marketCap")),
                      help="कंपनी की कुल कीमत = कीमत × शेयर। Large cap > ₹20,000 Cr (safe & stable). Mid cap ₹5k–20k Cr. Small cap < ₹5k Cr (risky but high growth).")
            st.metric("P/E Ratio",     safe_fmt(info.get("trailingPE"),   "number"),
                      help="कीमत ÷ कमाई। Price-to-Earnings ratio. Below 15 = potentially undervalued. Above 30 = expensive. Always compare within the same sector — never across different industries.")
        with c2:
            st.metric("52W High", safe_fmt(info.get("fiftyTwoWeekHigh"), "currency"),
                      help="पिछले 52 हफ्तों (1 साल) में सबसे ऊँची कीमत। Highest price in the last 1 year. If current price is near 52W High, the stock is on an uptrend.")
            st.metric("52W Low",  safe_fmt(info.get("fiftyTwoWeekLow"),  "currency"),
                      help="पिछले 52 हफ्तों में सबसे कम कीमत। Lowest price in 1 year. Buying near 52W Low can be a value opportunity — but verify why it fell first.")
            st.metric("Volume",   safe_fmt(info.get("volume"),           "number", 0),
                      help="आज कितने शेयर खरीदे-बेचे गए। Number of shares traded today. High volume = strong interest. Unusually high volume with a price move = strong signal.")
        with c3:
            dy = info.get("dividendYield")
            st.metric("Dividend Yield", safe_fmt(dy, "percentage") if dy else "N/A",
                      help="कंपनी हर साल शेयरधारकों को कितना % देती है। Annual dividend ÷ share price × 100. 3–5% = good passive income. Like interest on a fixed deposit, but from company profits.")
            st.metric("Beta", safe_fmt(info.get("beta"),        "number"),
                      help="शेयर कितना उछलता-गिरता है Nifty की तुलना में। Beta = 1 → moves with Nifty. Below 1 = more stable (FMCG, Pharma). Above 1 = more volatile (IT, small caps). Good for beginners: Beta < 0.8.")
            st.metric("EPS",  safe_fmt(info.get("trailingEps"), "currency"),
                      help="प्रति शेयर कमाई = कुल मुनाफा ÷ कुल शेयर। Earnings Per Share. Higher & growing EPS = healthy company. Look for EPS growing consistently over 3–5 years.")
        st.divider()
        st.subheader("📊 Financial Health")
        c1, c2 = st.columns(2)
        with c1:
            pm = info.get("profitMargins")
            st.metric("Profit Margin",  safe_fmt(pm,  "percentage") if pm  else "N/A",
                      help="₹100 की बिक्री पर कितना मुनाफा। Net Profit ÷ Revenue × 100. Above 15% = strong pricing power. FMCG & IT companies typically have 20–40%. Benchmark: Asian Paints, HDFC Bank.")
            roe = info.get("returnOnEquity")
            st.metric("ROE",            safe_fmt(roe, "percentage") if roe else "N/A",
                      help="निवेशकों के पैसे पर return। Return on Equity = Net Profit ÷ Shareholders' Equity. Above 15% = efficient management. Warren Buffett's favourite metric — looks for ROE > 15% for 10+ years.")
            rg = info.get("revenueGrowth")
            st.metric("Revenue Growth", safe_fmt(rg,  "percentage") if rg  else "N/A",
                      help="पिछले साल की तुलना में बिक्री कितनी बढ़ी। Year-over-year revenue increase. Above 10% = healthy growth. Consistent growth > 15% = strong business momentum.")
        with c2:
            cr = info.get("currentRatio")
            st.metric("Current Ratio", safe_fmt(cr, "number") if cr else "N/A",
                      help="कंपनी क्या अपना छोटा कर्ज़ चुका सकती है? Current Assets ÷ Current Liabilities. Above 1.5 = healthy. Below 1 = warning — company may struggle to pay short-term bills.")
            de = info.get("debtToEquity")
            st.metric("Debt/Equity",   safe_fmt(de, "number") if de else "N/A",
                      help="कर्ज़ ÷ equity। Total Debt ÷ Shareholders' Equity. Below 1 = safe. Above 2 = risky — company is heavily borrowed. Note: Banks & NBFCs naturally have high D/E — different rules apply.")
            eg = info.get("earningsQuarterlyGrowth")
            st.metric("Earnings Growth", safe_fmt(eg, "percentage") if eg else "N/A",
                      help="पिछले तिमाही की तुलना में मुनाफा कितना बढ़ा। Quarter-over-quarter earnings growth. Positive & accelerating = strong buy signal. Negative for 2+ quarters = caution.")
        st.divider()
        st.subheader("📝 About")
        st.write(info.get("longBusinessSummary", "No description available."))

        # ── Price Alert UI ────────────────────────────────────────────────────
        st.divider()
        st.subheader("🔔 Price Alerts")
        _alert_phone = (st.session_state.get("wa_user") or {}).get("phone", "")
        _alert_email = (st.session_state.get("wa_user") or {}).get("email", "")
        if not _alert_phone:
            st.info("🔒 Login required to set price alerts.")
        else:
            _existing_alerts = get_price_alerts(_alert_phone, ticker)
            if _existing_alerts:
                st.markdown("**Your active alerts for this stock:**")
                for _al in _existing_alerts:
                    _dir_icon = "📈" if _al.get("direction") == "above" else "📉"
                    _al_col1, _al_col2 = st.columns([4, 1])
                    with _al_col1:
                        st.markdown(
                            f'{_dir_icon} Alert when price goes **{_al.get("direction","above")}** '
                            f'₹{_al.get("target_price","?")} &nbsp;'
                            f'<span style="color:#888;font-size:0.8em;">({_al.get("email","")})</span>',
                            unsafe_allow_html=True,
                        )
                    with _al_col2:
                        if st.button("🗑️", key=f"del_alert_{_al.get('_id')}",
                                     help="Delete this alert"):
                            remove_price_alert(str(_al["_id"]))
                            st.rerun()
            else:
                st.caption("No active alerts for this stock yet.")

            with st.expander("➕ Set a new price alert", expanded=False):
                with st.form(key=f"alert_form_{ticker}"):
                    _target_price = st.number_input(
                        "Target Price (₹)",
                        min_value=0.01, step=1.0, format="%.2f",
                        help="Alert fires when the stock crosses this price",
                    )
                    _direction = st.selectbox(
                        "Alert when price goes",
                        options=["above", "below"],
                        format_func=lambda x: "📈 Above (hits target)" if x == "above" else "📉 Below (falls to target)",
                        help="'Above' = notify when stock rises past target. 'Below' = notify when it drops below target.",
                    )
                    _alert_email_input = st.text_input(
                        "Send alert to email",
                        value=_alert_email or "",
                        placeholder="divyansh@gmail.com",
                        help="You'll receive an email when the alert fires.",
                    )
                    _submit_alert = st.form_submit_button("🔔 Set Alert", type="primary")
                    if _submit_alert:
                        if not _alert_email_input:
                            st.error("Please enter an email address.")
                        elif _target_price <= 0:
                            st.error("Please enter a valid target price.")
                        else:
                            add_price_alert(_alert_phone, ticker, _co_name,
                                            float(_target_price), _direction,
                                            _alert_email_input)
                            st.success(f"✅ Alert set! You'll be emailed when {ticker} goes {_direction} ₹{_target_price:.2f}")
                            st.rerun()

    # ══════════════════════════════════════════════════════════════════════
    # TAB 3 — NEWS & SUMMARY
    # ══════════════════════════════════════════════════════════════════════
    with tab3:
        st.subheader("📰 Live News Intelligence")
        st.markdown(
            "News from **Google News + Yahoo Finance** split into "
            "**🇮🇳 India** and **🌍 Global** feeds, analysed by **Nivesh AI**."
        )
        col_btn1, col_btn2 = st.columns([1, 1])
        with col_btn1:
            fetch_btn = st.button("🔄 Fetch & Analyse News", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("🗑️ Clear & Refresh", use_container_width=True):
                st.session_state.news_data = st.session_state.news_analysis = st.session_state.master_summary = None
                st.rerun()

        if fetch_btn or st.session_state.news_analysis:
            if fetch_btn or not st.session_state.news_analysis:
                with st.spinner("📡 Fetching India + Global news… analysing with Nivesh AI (~20 s)"):
                    try:
                        if master_agent:
                            st.session_state.news_data      = master_agent.get_live_news()
                            st.session_state.news_analysis  = master_agent.get_news_analysis()
                            st.session_state.master_summary = master_agent.get_master_summary()
                    except Exception as e:
                        st.error(f"Error: {e}")

            na = st.session_state.news_analysis
            nd = st.session_state.news_data
            ms = st.session_state.master_summary

            if na and ms:
                st.markdown("---")
                overall = ms.get("overall_verdict", "Hold 🟡")
                (st.success if "Buy" in overall else st.error if "Sell" in overall else st.warning)(
                    f"## 🏆 Overall Verdict: {overall}"
                )
                vc1, vc2, vc3 = st.columns(3)
                for col, label, val in [
                    (vc1, "📊 Technical (Short)",  ms["verdicts"]["technical_short"]),
                    (vc2, "📑 Fundamental (Long)", ms["verdicts"]["fundamental_long"]),
                    (vc3, "📰 News Signal",         ms["verdicts"]["news_based"]),
                ]:
                    with col:
                        icon = "🟢" if "Buy" in val else "🔴" if "Sell" in val else "🟡"
                        st.metric(label, f"{icon} {val}")

                st.markdown("---")
                st.subheader("🧠 Nivesh AI Market Summary")
                sl    = na.get("sentiment_label", "Neutral")
                sc    = na.get("sentiment_score", 0)
                css_s = sentiment_css(sl)
                st.markdown(f"""<div class="summary-box">
<p>{na.get('summary','')}</p>
<hr style="border-color:#415a77;margin:10px 0">
<b>Sentiment:</b> <span class="{css_s}">{sl} ({sc:+.2f})</span>
&nbsp;|&nbsp; <b>Est. Price Impact:</b> {na.get('price_impact_estimate',0):+.1f}%
&nbsp;|&nbsp; <b>News Action:</b> {na.get('buy_signal','Hold')}
</div>""", unsafe_allow_html=True)

                ic1, ic2 = st.columns(2)
                with ic1:
                    st.subheader("🇮🇳 India Market Impact")
                    st.info(na.get("india_impact", "No India analysis available."))
                with ic2:
                    st.subheader("🌍 Global / War Impact")
                    st.warning(na.get("global_impact", "No global analysis available."))

                active_conflicts = [
                    str(c) for c in na.get("active_conflicts", [])
                    if c is not None and str(c).strip()
                ]
                if active_conflicts:
                    st.subheader("⚔️ Active Global Conflicts & Impact")
                    st.caption("Nivesh AI monitors current wars and geopolitical events affecting Indian markets")
                    conflict_cols = st.columns(min(len(active_conflicts), 3))
                    icons = ["🔴", "🟠", "🟡"]
                    for i, conflict in enumerate(active_conflicts[:3]):
                        with conflict_cols[i]:
                            st.markdown(
                                f'<div class="conflict-card">{icons[i%3]} {conflict}</div>',
                                unsafe_allow_html=True,
                            )

                tc1, tc2, tc3 = st.columns(3)
                with tc1: render_list(na.get("key_themes"),        "Key Themes", "🔑")
                with tc2: render_list(na.get("risk_factors"),       "Risks",      "⚠️")
                with tc3: render_list(na.get("positive_catalysts"), "Catalysts",  "🚀")

                st.markdown("---")
                if nd:
                    news_tab1, news_tab2, news_tab3 = st.tabs([
                        f"🇮🇳 India Stock ({len(nd.get('india_stock_news',[]))})",
                        f"🇮🇳 India Macro ({len(nd.get('india_macro_news',[]))})",
                        f"🌍 Global ({len(nd.get('global_news',[]))})",
                    ])
                    with news_tab1:
                        st.caption("Stock-specific news from Indian sources + Yahoo Finance")
                        for a in nd.get("india_stock_news", [])[:12]:
                            st.markdown(
                                f'<div class="news-card"><div class="news-title">📰 {a["title"]}</div>'
                                f'<div class="news-meta">🕒 {a.get("published","")[:25]}'
                                f' &nbsp;|&nbsp; 📡 {a.get("source","")}</div>'
                                f'{"<div class=news-snip>"+a["snippet"]+"</div>" if a.get("snippet") else ""}'
                                f'</div>', unsafe_allow_html=True,
                            )
                    with news_tab2:
                        st.caption("RBI, Sensex, Nifty, India economy, budget, FII/DII")
                        for a in nd.get("india_macro_news", [])[:15]:
                            st.markdown(
                                f'<div class="news-card"><div class="news-title">🇮🇳 {a["title"]}</div>'
                                f'<div class="news-meta">🕒 {a.get("published","")[:25]}'
                                f' &nbsp;|&nbsp; 📡 {a.get("source","")}</div></div>',
                                unsafe_allow_html=True,
                            )
                    with news_tab3:
                        st.caption("US Fed, Iran-Israel/US war, Russia-Ukraine, oil prices, China, dollar")
                        for a in nd.get("global_news", [])[:15]:
                            st.markdown(
                                f'<div class="news-card news-card-global"><div class="news-title">🌍 {a["title"]}</div>'
                                f'<div class="news-meta">🕒 {a.get("published","")[:25]}'
                                f' &nbsp;|&nbsp; 📡 {a.get("source","")}</div></div>',
                                unsafe_allow_html=True,
                            )
                st.caption(f"🕐 Fetched: {nd.get('fetched_at','') if nd else ''} &nbsp;|&nbsp; Powered by Nivesh AI")
        else:
            st.info("👆 Click **Fetch & Analyse News** to get India + Global news with Nivesh AI analysis.")

    # ══════════════════════════════════════════════════════════════════════
    # TAB 4 — PRICE PREDICTION + CONSENSUS + INVESTMENT CALCULATOR
    # ══════════════════════════════════════════════════════════════════════
    with tab4:
        st.subheader("🔮 Nivesh AI Price Prediction")
        days_ahead = st.slider("Forecast horizon (trading days)", 7, 60, 30, key="pred_days")
        show_band  = st.checkbox("Show ±2% confidence band", value=True)
        use_news   = st.checkbox("🗞️ Apply news sentiment adjustment", value=True)

        _auto_pred = st.session_state.pop("_auto_predict", False)
        if st.button("🚀 Run Nivesh AI Prediction", type="primary", use_container_width=True) or _auto_pred:
            with st.spinner("⚙️ Running prediction models…"):
                try:
                    pa   = master_agent if master_agent else MasterAgent(ticker, API_KEY)
                    pred = pa.get_price_prediction(days_ahead, use_news_sentiment=use_news)
                    pred["_fut_dates_str"] = [d.strftime("%Y-%m-%d") for d in pred["future_dates"]]
                    st.session_state.last_prediction = pred
                except Exception as e:
                    st.error(f"❌ Prediction failed: {str(e)}")

        pred = st.session_state.get("last_prediction")
        if pred:
            from datetime import datetime as _dt
            fut_dates   = [_dt.strptime(d, "%Y-%m-%d") for d in pred.get("_fut_dates_str", [])]
            cp          = pred["current_price"]
            lr_preds    = pred["lr_predictions"]
            arima_preds = pred["arima_predictions"]
            ensemble    = pred["ensemble"]
            pred_id     = pred.get("prediction_id", "")
            buy_now     = pred.get("buy_now", {})
            sentiment   = pred.get("sentiment_score", 0)
            end_price   = (ensemble or lr_preds or arima_preds or [cp])[-1]
            pct         = (end_price - cp) / cp * 100

            if pct > 1:    st.success(f"📈 {pred['summary']}")
            elif pct < -1: st.error(f"📉 {pred['summary']}")
            else:          st.info(f"➡️ {pred['summary']}")

            # ── NIVESH AI CONSENSUS ─────────────────────────────────────────
            st.markdown("---")
            st.subheader("🎯 Nivesh AI Consensus — What Should You Do?")
            st.caption(
                "This box combines Technical + Fundamental + Statistical model signals into "
                "one honest recommendation. When signals conflict, it tells you exactly why."
            )

            tech_short  = analysis_result["verdict"]["short_term"]
            fund_long   = analysis_result["verdict"]["long_term"]
            pred_signal = buy_now.get("signal", "Hold 🟡")

            con_css, con_head, con_exp, con_conflict = build_consensus(
                tech_short, fund_long, pred_signal, pct, sentiment
            )

            sent_label = ("Bullish" if sentiment > 0.1
                          else "Bearish" if sentiment < -0.1 else "Neutral")
            pills_html = (
                f'<div class="signal-row">'
                f'{_pill("📊 Technical", tech_short)}'
                f'{_pill("📑 Fundamental", fund_long)}'
                f'{_pill("📈 Model", pred_signal.split(" ")[0])}'
                f'{_pill("📰 Sentiment", sent_label) if sentiment != 0 else ""}'
                f'</div>'
            )

            st.markdown(
                f'<div class="consensus-box {con_css}">'
                f'<div style="font-size:18px;font-weight:700">{con_head}</div>'
                f'<div class="consensus-sub">{con_exp}</div>'
                f'{pills_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            if con_conflict:
                st.markdown(
                    f'<div class="conflict-explain">📖 {con_conflict}</div>',
                    unsafe_allow_html=True,
                )

            # ── Raw model signal (kept for transparency) ────────────────────
            st.markdown("---")
            with st.expander("📊 Raw Statistical Model Signal (detail)", expanded=False):
                st.caption("This is the raw output from the price prediction model alone, before consensus reconciliation.")
                signal  = buy_now.get("signal",     "Hold 🟡")
                reason  = buy_now.get("reason",     "")
                conf    = buy_now.get("confidence", 0)
                css_cls = buy_banner_css(signal)
                st.markdown(
                    f'<div class="buy-banner {css_cls}">'
                    f'📈 &nbsp;<b>Model Signal:</b> {signal}<br>'
                    f'<span style="font-size:13px;font-weight:400;opacity:0.9">{reason}</span><br>'
                    f'<span style="font-size:12px;opacity:0.7">Confidence: {conf:.0f}%'
                    f' &nbsp;|&nbsp; Predicted Change: {pct:+.2f}%'
                    f'{"&nbsp;|&nbsp; Sentiment: "+str(sentiment) if use_news else ""}'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )

            # ── Price cards ─────────────────────────────────────────────────
            st.markdown("---")
            st.subheader("📌 Price Targets at End of Forecast")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(
                    f'<div class="pred-card"><h3>Current Price</h3>'
                    f'<div class="price">₹{cp:.2f}</div>'
                    f'<div class="delta flat">Live market price</div></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                lr_end = lr_preds[-1] if lr_preds else None
                st.markdown(
                    f'<div class="pred-card"><h3>Linear Regression</h3>'
                    f'<div class="price">{"₹"+f"{lr_end:.2f}" if lr_end else "N/A"}</div>'
                    f'<div class="delta">{delta_card(lr_end, cp)}</div></div>',
                    unsafe_allow_html=True,
                )
            with c3:
                ar_end = arima_preds[-1] if arima_preds else None
                st.markdown(
                    f'<div class="pred-card"><h3>ARIMA Model</h3>'
                    f'<div class="price">{"₹"+f"{ar_end:.2f}" if ar_end else "N/A"}</div>'
                    f'<div class="delta">{delta_card(ar_end, cp)}</div></div>',
                    unsafe_allow_html=True,
                )
            with c4:
                ens_end = ensemble[-1] if ensemble else None
                st.markdown(
                    f'<div class="pred-card"><h3>🏆 Ensemble (Best)</h3>'
                    f'<div class="price">{"₹"+f"{ens_end:.2f}" if ens_end else "N/A"}</div>'
                    f'<div class="delta">{delta_card(ens_end, cp)}</div></div>',
                    unsafe_allow_html=True,
                )

            # ── Forecast chart ──────────────────────────────────────────────
            st.markdown("---")
            st.subheader("📈 Forecast Chart")
            fig_p  = go.Figure()
            hist60 = stock.history(
                start=(datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
            ).tail(60)
            fig_p.add_trace(go.Scatter(
                x=hist60.index, y=hist60["Close"], name="Historical",
                mode="lines", line=dict(color="#0077b6", width=2),
            ))
            fig_p.add_trace(go.Scatter(
                x=[hist60.index[-1]], y=[cp], mode="markers",
                marker=dict(color="#023e8a", size=9), name="Today",
            ))
            if lr_preds:
                fig_p.add_trace(go.Scatter(
                    x=fut_dates[:len(lr_preds)], y=lr_preds, name="LR", mode="lines",
                    line=dict(color="#06d6a0", width=2, dash="dot"),
                ))
            if arima_preds:
                fig_p.add_trace(go.Scatter(
                    x=fut_dates[:len(arima_preds)], y=arima_preds, name="ARIMA", mode="lines",
                    line=dict(color="#ffd166", width=2, dash="dash"),
                ))
            if ensemble:
                fig_p.add_trace(go.Scatter(
                    x=fut_dates[:len(ensemble)], y=ensemble,
                    name="🏆 Ensemble", mode="lines", line=dict(color="#ff6b6b", width=3),
                ))
                if show_band:
                    upper = [p * 1.02 for p in ensemble]
                    lower = [p * 0.98 for p in ensemble]
                    fig_p.add_trace(go.Scatter(
                        x=fut_dates[:len(ensemble)] + fut_dates[:len(ensemble)][::-1],
                        y=upper + lower[::-1], fill="toself",
                        fillcolor="rgba(255,107,107,0.10)",
                        line=dict(color="rgba(0,0,0,0)"), name="±2% Band",
                    ))
            fig_p.add_hline(y=cp, line_dash="dot", line_color="#0077b6", opacity=0.5,
                            annotation_text=f"Current ₹{cp:.2f}", annotation_position="top left")
            fig_p.update_layout(
                height=480, template=plotly_tpl, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                yaxis=dict(title="Price (₹)", gridcolor="rgba(128,128,128,0.15)"),
                xaxis=dict(gridcolor="rgba(128,128,128,0.15)"),
            )
            st.plotly_chart(fig_p, use_container_width=True)

            # ── Weekly table ────────────────────────────────────────────────
            if pred.get("weekly_table"):
                st.subheader("📅 Week-by-Week Price Targets")
                rows = []
                for row in pred["weekly_table"]:
                    r = {"Period": f"{row['week']} ({row['date_range']})"}
                    if "lr"       in row: r["Linear Regression"] = f"₹{row['lr']}"
                    if "arima"    in row: r["ARIMA"]             = f"₹{row['arima']}"
                    if "ensemble" in row: r["🏆 Ensemble"]       = f"₹{row['ensemble']}"
                    rows.append(r)
                st.dataframe(pd.DataFrame(rows).set_index("Period"), use_container_width=True)

            # ── Accuracy ────────────────────────────────────────────────────
            st.subheader("📐 Model Accuracy (Back-test)")
            ac1, ac2, ac3 = st.columns(3)
            with ac1:
                if pred["lr_mae"] and pred["lr_mape"]:
                    st.metric("Linear Regression", f"~{max(0,100-pred['lr_mape']):.1f}%",
                              delta=f"MAE ₹{pred['lr_mae']:.2f}")
            with ac2:
                if pred["arima_mae"] and pred["arima_mape"]:
                    st.metric("ARIMA", f"~{max(0,100-pred['arima_mape']):.1f}%",
                              delta=f"MAE ₹{pred['arima_mae']:.2f}")
            with ac3:
                vals = [x for x in [pred["lr_mape"] or 0, pred["arima_mape"] or 0] if x > 0]
                if vals:
                    st.metric("Ensemble", f"~{max(0,100-sum(vals)/len(vals)):.1f}%",
                              delta="55% LR + 45% ARIMA")

            # ── Investment Calculator ────────────────────────────────────────
            st.markdown("---")
            st.subheader("💰 Investment Calculator")
            st.markdown("Enter how much you want to invest — Nivesh AI shows your projected profit or loss.")

            inv_col1, inv_col2 = st.columns([1, 2])
            with inv_col1:
                invest_amt = st.number_input(
                    "Investment Amount (₹)",
                    min_value=100.0, max_value=10_000_000.0,
                    value=10000.0, step=500.0, format="%.0f",
                )

            calc = calculate_investment(invest_amt, cp, ensemble or lr_preds or [], fut_dates)
            if calc:
                with inv_col2:
                    st.caption(f"{calc['shares']:.4f} shares @ ₹{cp:.2f} each")
                pl_val  = calc["profit_loss"]
                pl_pct  = calc["pl_pct"]
                pl_cls  = pl_color(pl_val)
                pl_sign = "+" if pl_val >= 0 else ""
                pl_icon = "📈" if pl_val >= 0 else "📉"
                st.markdown(f"""<div class="calc-card">
<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px">
  <div>
    <div class="calc-label">You Invest</div>
    <div style="font-size:20px;font-weight:700">₹{calc['investment']:,.0f}</div>
    <div class="calc-label" style="margin-top:6px">Shares Bought</div>
    <div style="font-size:16px">{calc['shares']:.4f} shares</div>
  </div>
  <div style="text-align:center">
    <div class="calc-label">Projected Value in {days_ahead} Trading Days</div>
    <div class="{pl_cls}" style="font-size:28px">₹{calc['end_value']:,.2f}</div>
    <div class="{pl_cls}" style="font-size:16px">
      {pl_icon} {pl_sign}₹{abs(pl_val):,.2f} ({pl_sign}{pl_pct:.2f}%)
    </div>
  </div>
  <div>
    <div class="calc-label">Best Case 🚀</div>
    <div style="font-size:14px;font-weight:600">
      ₹{calc['best_case']['value']:,.2f} (+₹{calc['best_case']['profit']:,.2f})
    </div>
    <div class="calc-label" style="margin-top:6px">Worst Case ⚠️</div>
    <div style="font-size:14px;font-weight:600">
      ₹{calc['worst_case']['value']:,.2f} (-₹{abs(calc['worst_case']['loss']):,.2f})
    </div>
  </div>
</div>
</div>""", unsafe_allow_html=True)

                if calc.get("weekly"):
                    st.markdown("**📅 Week-by-Week Projection:**")
                    df_calc = pd.DataFrame([{
                        "Week":            w["week"],
                        "Date":            w["date"],
                        "Est. Price":      f"₹{w['price']:,.2f}",
                        "Portfolio Value": f"₹{w['value']:,.2f}",
                        "Profit/Loss":     f"{'+'if w['profit_loss']>=0 else ''}₹{w['profit_loss']:,.2f}",
                        "Return %":        f"{'+'if w['pl_pct']>=0 else ''}{w['pl_pct']:.2f}%",
                    } for w in calc["weekly"]])
                    st.dataframe(df_calc.set_index("Week"), use_container_width=True)
                st.caption("⚠️ Uses Nivesh AI ensemble forecast. Actual returns may differ. Not financial advice.")

            # ── Buy now on your broker ───────────────────────────────────────
            st.markdown(broker_links_html(ticker, _co_name), unsafe_allow_html=True)

            if pred_id:
                st.caption(f"📌 Prediction ID: `{pred_id}` — verify it in the Tracker below.")

        # ── Prediction tracker ───────────────────────────────────────────────
        st.markdown("---")
        with st.expander("✅ Prediction Tracker — Mark Correct / Incorrect", expanded=False):
            st.caption("One prediction saved per stock per day. Mark outcome when target date arrives.")
            if master_agent:
                stats = master_agent.get_accuracy_stats()
                if stats["total"] > 0:
                    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                    sc1.metric("Total",     stats["total"])
                    sc2.metric("✅ Correct", stats["correct"])
                    sc3.metric("⚠️ Partial", stats["partial"])
                    sc4.metric("❌ Wrong",   stats["incorrect"])
                    sc5.metric("Accuracy",  f"{stats['accuracy_pct']}%")
                    st.progress(stats["accuracy_pct"] / 100)
                col_clr, _ = st.columns([1, 3])
                with col_clr:
                    if st.button("🗑️ Clear All Predictions", type="secondary"):
                        master_agent.tracker.history = []
                        master_agent.tracker._save()
                        st.success("Cleared!")
                        st.rerun()
                pending = master_agent.get_pending_predictions()
                if pending:
                    st.markdown(f"**{len(pending)} pending verification(s):**")
                    for p in pending:
                        cols = st.columns([2, 1, 1, 1])
                        with cols[0]:
                            chg  = p["predicted_change_pct"]
                            icon = "📈" if chg >= 0 else "📉"
                            st.markdown(
                                f"{icon} **{p['ticker']}** — ₹{p['predicted_price']}"
                                f" ({chg:+.1f}%) | Made: {p['date_made'][:10]}"
                                f" | Verify by: {p['target_date']}"
                            )
                        with cols[1]:
                            actual = st.number_input(
                                "Actual ₹", min_value=0.0, key=f"a_{p['id']}",
                                step=0.5, label_visibility="collapsed", placeholder="Actual price",
                            )
                        with cols[2]:
                            outcome = st.selectbox(
                                "", ["auto", "correct", "partial", "incorrect"],
                                key=f"o_{p['id']}", label_visibility="collapsed",
                            )
                        with cols[3]:
                            if st.button("Save", key=f"s_{p['id']}", type="primary"):
                                if actual > 0:
                                    master_agent.mark_prediction(p["id"], actual, outcome, "")
                                    st.success("Saved!")
                                    st.rerun()
                                else:
                                    st.warning("Enter price first.")
                else:
                    st.info("No pending predictions. Run a prediction above to start tracking!")

                recent   = master_agent.get_prediction_history(10)
                verified = [r for r in recent if r["outcome"] is not None]
                if verified:
                    st.markdown("**Recent verified predictions:**")
                    df_h = pd.DataFrame([{
                        "Date":      r["date_made"][:10],
                        "Predicted": f"₹{r['predicted_price']}",
                        "Change":    f"{r['predicted_change_pct']:+.1f}%",
                        "Actual":    f"₹{r['actual_price']}" if r["actual_price"] else "—",
                        "Outcome":   {"correct":"✅","partial":"⚠️","incorrect":"❌"}.get(r["outcome"],"—"),
                    } for r in verified])
                    st.dataframe(df_h.set_index("Date"), use_container_width=True)

        st.warning("⚠️ Statistical models for educational reference only. Not financial advice.")

    # ══════════════════════════════════════════════════════════════════════
    # TAB 5 — AI ADVISOR
    # ══════════════════════════════════════════════════════════════════════
    with tab5:
        st.subheader("🤖 Nivesh AI Investment Advisor")
        atype = st.radio("Analysis Type:", ["📋 Comprehensive", "⚡ Quick Summary"], horizontal=True)
        if st.button("🚀 Generate Analysis", type="primary", use_container_width=True):
            with st.spinner("🧠 Nivesh AI analysing…"):
                try:
                    resp = bot_interface.analyze(
                        ticker,
                        "comprehensive" if "Comprehensive" in atype else "quick",
                    )
                    st.success("✅ Done!")
                    st.markdown("---")
                    st.markdown(resp)
                    st.session_state.chat_history.append({
                        "role": "assistant", "content": resp,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })
                except Exception as e:
                    st.error(f"❌ {e}")

        if st.session_state.chat_history:
            with st.expander("📜 Previous Analyses"):
                for msg in reversed(st.session_state.chat_history[-5:]):
                    if msg["role"] == "assistant":
                        st.markdown(f"**{msg.get('timestamp','')}:**")
                        st.markdown(
                            (msg["content"][:500] + "…")
                            if len(msg["content"]) > 500
                            else msg["content"]
                        )
                        st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════
    # TAB 6 — ASK QUESTIONS
    # ══════════════════════════════════════════════════════════════════════
    with tab6:
        st.subheader("💬 Ask Nivesh AI")
        c1, c2 = st.columns([3, 1])
        with c1:
            st.info(f"📊 Analysing: **{ticker}**")
        with c2:
            if st.button("🗑️ Clear"):
                st.session_state.chat_history = []
                st.rerun()

        for msg in st.session_state.chat_history:
            if msg.get("role") == "user":
                with st.chat_message("user"):
                    st.write(msg["content"])
            elif msg.get("role") == "assistant" and "timestamp" not in msg:
                with st.chat_message("assistant"):
                    st.write(msg["content"])

        if st.session_state.pending_question:
            prompt = st.session_state.pending_question
            st.session_state.pending_question = None
            if not any(
                m.get("content") == prompt and m.get("role") == "user"
                for m in st.session_state.chat_history[-1:]
            ):
                st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            with st.chat_message("assistant"):
                with st.spinner("🤔 Analysing…"):
                    try:
                        r = bot_interface.ask(ticker, prompt)
                        st.write(r)
                        st.session_state.chat_history.append({"role": "assistant", "content": r})
                    except Exception as e:
                        st.error(f"❌ {e}")

        prompt = st.chat_input(f"Ask about {ticker}…")
        if prompt:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            with st.chat_message("assistant"):
                with st.spinner("🤔 Analysing…"):
                    try:
                        r = bot_interface.ask(ticker, prompt)
                        st.write(r)
                        st.session_state.chat_history.append({"role": "assistant", "content": r})
                    except Exception as e:
                        st.error(f"❌ {e}")

        st.divider()
        st.caption("💡 Suggested:")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Should I buy now?"):
                st.session_state.pending_question = "Should I buy this stock now?"
                st.rerun()
            if st.button("Main risks?"):
                st.session_state.pending_question = "What are the main risks?"
                st.rerun()
        with c2:
            if st.button("Good for long-term?"):
                st.session_state.pending_question = "Is this good for long-term investment?"
                st.rerun()
            if st.button("Compare competitors"):
                st.session_state.pending_question = "How does this compare with competitors?"
                st.rerun()

        st.divider()
        with st.expander("📊 Compare Multiple Stocks"):
            comp_input = st.text_input(
                "Competitor tickers (comma-separated)",
                placeholder="e.g. HINDUNILVR.NS, DABUR.NS",
            )
            if st.button("🔎 Compare", type="primary"):
                if comp_input:
                    comps = [t.strip().upper() for t in comp_input.split(",")]
                    if 1 <= len(comps) <= 4:
                        with st.spinner("Comparing…"):
                            try:
                                r = bot_interface.compare_stocks([ticker] + comps)
                                st.success("✅ Done!")
                                st.markdown(r)
                            except Exception as e:
                                st.error(f"Error: {e}")
                    else:
                        st.warning("Enter 1–4 tickers.")
                else:
                    st.warning("Enter competitor tickers.")


    # ══════════════════════════════════════════════════════════════════════
    # ══════════════════════════════════════════════════════════════════════
    # TAB 7 — GYAN KENDRA — 100% Streamlit, Python-filtered cards
    # ══════════════════════════════════════════════════════════════════════
    with tab7:

        GYAN_DATA = [
            ("📈 Market Directions","🟢 Bullish 📈 (तेजी)","जब बाज़ार या स्टॉक ऊपर जा रहा हो — कीमतें बढ़ रही हों।","When the market or stock is going UP — prices rising, investors optimistic.","ITC rose from ₹290 to ₹310 this week — clearly bullish.","RSI > 50, price above SMA 50, MACD positive, high volume = bullish combo.","bullish तेजी up rising optimistic rally rsi sma macd buy"),
            ("📈 Market Directions","🔴 Bearish 📉 (मंदी)","जब बाज़ार या स्टॉक नीचे जा रहा हो — कीमतें गिर रही हों।","When the market or stock is going DOWN — prices falling, investors pessimistic.","ITC fell from ₹330 to ₹300 after weak quarterly results.","Price below SMA 50, RSI below 40, MACD negative, high FII selling.","bearish मंदी down falling pessimistic sell crash rsi sma macd fii"),
            ("📈 Market Directions","🟡 Sideways (साइडवेज़)","कीमत न ऊपर न नीचे — एक रेंज में।","Price moves in a flat range — market is undecided.","ITC trading between ₹300–₹315 for 2 weeks.","Wait for a breakout above resistance or below support before entering.","sideways साइडवेज़ neutral flat range consolidation breakout"),
            ("📈 Market Directions","🚀 Rally (तेज़ उछाल)","अचानक तेज़ी से कीमत ऊपर जाना।","A sharp, fast upward price move — triggered by good news or strong results.","ITC rallied 5% after strong Q3 results.","Rallies can be short-lived. Check if fundamentals support the move.","rally उछाल sharp fast rise jump news results sudden"),
            ("📈 Market Directions","📉 Correction (सुधार)","ऊपर जाने के बाद थोड़ा नीचे आना — सामान्य है।","A temporary decline after a rise — healthy and normal. Usually 5–10%.","ITC rose to ₹380 then corrected to ₹340.","Corrections are buying opportunities in fundamentally strong stocks.","correction सुधार pullback dip temporary decline buying opportunity"),
            ("📈 Market Directions","💥 Crash (क्रैश)","अचानक बड़ी गिरावट — पैनिक की वजह से।","A sudden 20%+ drop caused by panic, bad news, or global events.","Nifty crashed 30% in March 2020 (COVID-19).","Do not panic-sell in crashes. Strong stocks always recover over time.","crash क्रैश panic 20 percent covid nifty fall sudden"),

            ("📊 Technical Indicators","📏 RSI — Relative Strength Index","RSI 0–100। 30 से नीचे = oversold। 70 से ऊपर = overbought।","Momentum indicator. Below 30 = oversold (buy zone). Above 70 = overbought (sell zone).","ITC RSI = 28 → oversold → potential bounce.","Wait for RSI to rise back above 30 before buying — confirms reversal.","rsi relative strength index 30 70 oversold overbought momentum buy sell indicator"),
            ("📊 Technical Indicators","📡 MACD","MACD line signal को ऊपर काटे = Buy। नीचे = Sell।","12-day EMA minus 26-day EMA. Crosses above signal = bullish. Below = bearish.","MACD crossed above signal on ITC → Buy triggered.","Works best in trending markets. False signals in sideways markets.","macd moving average convergence divergence signal line crossover 12 26 ema"),
            ("📊 Technical Indicators","📉 SMA — Simple Moving Average","पिछले N दिनों की औसत कीमत। Price > SMA 50 = uptrend।","Average price over N days. Price above SMA = bullish. Golden Cross = strong buy.","ITC ₹304 > SMA 50 (₹295) = bullish.","SMA 50 crossing above SMA 200 = Golden Cross = strong long-term buy.","sma simple moving average 20 50 200 golden cross death cross trend period"),
            ("📊 Technical Indicators","⚡ EMA — Exponential Moving Average","हाल की कीमतों को ज़्यादा वज़न — SMA से तेज़ react।","Like SMA but reacts faster — gives more weight to recent prices.","EMA 20 reacted to ITC's drop faster than SMA 20.","Use EMA for short-term signals, SMA for long-term trends.","ema exponential moving average recent faster reaction short term weight"),
            ("📊 Technical Indicators","🎯 Bollinger Bands","तीन bands: मध्य SMA ± 2σ। ऊपरी = overbought। निचली = oversold।","Middle SMA plus or minus 2 std deviations. Near upper = overbought. Near lower = oversold.","ITC touched lower Bollinger Band → historically bounces.","Bands narrow before big moves (squeeze). Watch for breakout direction.","bollinger bands upper lower middle squeeze breakout volatility standard deviation"),
            ("📊 Technical Indicators","🧭 CCI — Commodity Channel Index","+100 से ऊपर = strong uptrend। -100 से नीचे = downtrend।","Above +100 = strong uptrend. Below -100 = strong downtrend.","ITC CCI = -120 → strong downtrend signal.","Nivesh AI uses CCI to confirm short-term signals in Technical tab.","cci commodity channel index 100 uptrend downtrend short term confirm"),
            ("📊 Technical Indicators","💪 ADX — Average Directional Index","ट्रेंड की ताकत मापता है। 25+ = strong trend।","Measures trend strength only (not direction). Above 25 = strong. Below 20 = weak.","ITC ADX = 32 → strong trend in progress.","ADX tells HOW STRONG. Combine with RSI/MACD for direction.","adx average directional index trend strength 25 weak sideways strong"),
            ("📊 Technical Indicators","📊 Volume (वॉल्यूम)","कितने शेयर ट्रेड हुए। ज़्यादा वॉल्यूम = ज़्यादा विश्वास।","High volume + rise = strong bullish. High volume + fall = strong bearish.","ITC rose 3% on 2x avg volume → strong conviction.","Price moves on low volume are unreliable. Always confirm with volume.","volume वॉल्यूम shares traded high low conviction confirm signal"),
            ("📊 Technical Indicators","🏗️ Support and Resistance","Support = बार-बार उठता है। Resistance = बार-बार गिरता है।","Support = price where stock bounces up. Resistance = where it falls repeatedly.","ITC: support ₹295, resistance ₹325.","Buy near support, sell near resistance. Broken resistance = new support.","support resistance level price bounce breakout entry exit zone key"),

            ("📑 Fundamental Terms","💰 P/E Ratio","P/E = कीमत ÷ कमाई। कम = सस्ता। ज़्यादा = महंगा।","Share Price divided by EPS. Low P/E below 15 = undervalued. High above 30 = expensive.","ITC P/E = 18.7 → fairly valued for FMCG.","Never compare P/E across sectors. Compare within same industry only.","pe ratio price earnings undervalued overvalued 15 30 valuation cheap expensive"),
            ("📑 Fundamental Terms","💵 EPS — Earnings Per Share","EPS = कुल कमाई ÷ कुल शेयर।","Net Profit divided by Total Shares. Higher and growing EPS = healthy company.","ITC EPS 16.25 growing 15% yearly → positive.","Look for growing EPS over 3 to 5 years, not just one quarter.","eps earnings per share profit net income growing quarterly annual"),
            ("📑 Fundamental Terms","🏢 Market Cap","Market Cap = कीमत × शेयर = कंपनी की कुल कीमत।","Share Price times Total Shares. Large cap above 20000 Cr. Mid 5k to 20k Cr. Small below 5k Cr.","ITC Market Cap 3.78T → Large cap, stable, lower risk.","Large caps safer but slower. Small caps riskier but can give 10x returns.","market cap capitalisation large mid small company size crore trillion"),
            ("📑 Fundamental Terms","📈 ROE — Return on Equity","ROE = निवेशकों के पैसे पर return। 15%+ = अच्छा।","Net Profit divided by Shareholders Equity. Above 15% = efficient use of capital.","HDFC Bank ROE 17% consistently → very efficient.","Warren Buffett looks for ROE above 15% for 10 or more consecutive years.","roe return equity 15 percent efficient shareholders buffett"),
            ("📑 Fundamental Terms","⚖️ Debt to Equity","D/E = कर्ज़ ÷ equity। 1 से कम = सुरक्षित।","Total Debt divided by Equity. Below 1 = safe. Above 2 = high risk.","ITC D/E = 0.51 → manageable debt.","Banking stocks naturally have high D/E — different rules apply.","debt equity ratio de safe risk leverage borrowing loan 1 2"),
            ("📑 Fundamental Terms","💸 Dividend Yield","कंपनी मुनाफे का हिस्सा शेयरधारकों को देती है।","Annual Dividend divided by Share Price times 100. Good passive income while holding.","ITC dividend yield 3.5% → good passive income.","High dividend plus stable business = ideal for income investors.","dividend yield income passive shareholder payout annual percent"),
            ("📑 Fundamental Terms","📊 Profit Margin","हर ₹100 की बिक्री पर कितना मुनाफा। 15%+ = बढ़िया।","Net Profit divided by Revenue. Above 15% = strong pricing power.","ITC profit margin 43.9% → exceptionally high.","High margins = pricing power. Benchmark: HDFC Bank, Asian Paints.","profit margin 15 percent revenue pricing power net strong business"),
            ("📑 Fundamental Terms","📐 Beta","Beta 1 = बाज़ार जितना। 1 से कम = कम volatile।","Beta 1 = moves same as Nifty. Above 1 = more volatile. Below 1 = more stable.","ITC Beta 0.5 → less volatile than Nifty = defensive stock.","Low beta stocks like FMCG and Pharma are safer in crashes.","beta volatility market nifty 1 low high defensive stable fmcg it"),

            ("🔮 Nivesh AI Signals","🎯 Consensus Signal","Technical + Fundamental + Price Model — तीनों मिलाकर एक फैसला।","Combines all 3 signals into one honest recommendation — the final word from Nivesh AI.","Technical Sell + Fundamental Sell + Model Buy → Mixed Signals.","Never act on just one signal. Consensus considers all angles.","consensus signal technical fundamental model combine three honest recommendation"),
            ("🔮 Nivesh AI Signals","⚠️ Mixed Signals","Technical Sell + Model Buy = conflict। इंतज़ार करो।","Signals disagree — do NOT buy. Wait for at least 2 signals to align before entering.","ITC Technical Sell + Model plus 2% → Wait for RSI above 40 and MACD crossover.","In conflict: reduce position size, wait for 2 signals to agree before entering.","mixed signals conflict technical sell prediction buy wait caution"),
            ("🔮 Nivesh AI Signals","🟢 Buy Signal","कम से कम 2 संकेत Buy = Consensus Buy। अच्छा मौका।","At least 2 of 3 signals agree stock will rise. Strongest when all 3 align plus positive news.","Technical Buy + Fundamental Buy + Model +3% = Strong Buy.","Even on Buy signal, use SIP — do not invest all at once.","buy signal green 2 3 signals agree upside opportunity strong accumulate"),
            ("🔮 Nivesh AI Signals","🔴 Sell Signal","2+ संकेत Sell = नया निवेश न करें।","At least 2 of 3 say stock will fall. Do not buy new. Consider partial exit of existing.","Technical Sell + Fundamental Sell + bearish news = Strong Sell.","Do not panic-sell everything. Review in 2 to 3 days — markets can reverse.","sell signal red 2 signals bearish exit avoid decline fall"),
            ("🔮 Nivesh AI Signals","🟡 Hold Signal","Signals मिले-जुले = Hold। इंतज़ार करो।","No clear direction. Do not buy more, do not sell existing. Wait for clarity.","Technical Hold + Fundamental Buy + Model +1% = Hold.","Hold is the most common signal. Patience is your best strategy.","hold signal yellow neutral wait no clear direction patience amber"),
            ("🔮 Nivesh AI Signals","🔮 Price Prediction Models","Linear Regression + ARIMA। Ensemble = सबसे भरोसेमंद।","Two models weighted together. Ensemble = most reliable forecast.","LR: 315 | ARIMA: 307 | Ensemble: 311 → use Ensemble.","Models use past patterns — treat as probability, not certainty.","prediction model linear regression arima ensemble forecast statistical"),
            ("🔮 Nivesh AI Signals","📰 Sentiment Score","Sentiment = खबरों का असर। +1 = अच्छा। -1 = बुरा।","Score -1 to +1 measuring news tone — adjusts prediction up or down accordingly.","Sentiment -0.40 → prediction reduced to reflect bad news.","High negative sentiment plus good technicals = caution. Wait for news to stabilize.","sentiment score news positive negative adjust bullish bearish impact"),

            ("💰 Investment Concepts","🗓️ SIP — Systematic Investment Plan","हर महीने थोड़ा-थोड़ा — ₹1000 हर महीने।","Fixed amount invested regularly. Averages buying cost — removes timing pressure.","5000 per month in ITC → more shares when price low.","SIP is the safest strategy for volatile stocks.","sip systematic investment plan monthly regular fixed amount rupees dca"),
            ("💰 Investment Concepts","🌍 FII and DII Flows","FII खरीदे = बाज़ार चढ़े। FII बेचे = बाज़ार गिरे।","FII Foreign buying = bullish. FII selling = bearish. DII cushions FII selling.","FII sold 5000 Cr in March → Nifty fell 3%.","Check FII/DII daily on NSE website or Moneycontrol.","fii dii foreign institutional domestic investor buying selling nifty flow"),
            ("💰 Investment Concepts","🛑 Stop Loss","एक कीमत जिससे नीचे auto-sell — नुकसान सीमित।","Pre-set price at which you auto-sell to limit losses. Essential risk tool.","Buy ITC at 310. Stop loss at 295. Falls to 295 → auto-sell.","Never invest without a stop loss. 5 to 8 percent is standard.","stop loss stoploss risk management limit 5 8 percent auto sell protect"),
            ("💰 Investment Concepts","🌈 Diversification","सारे पैसे एक स्टॉक में नहीं — अलग सेक्टर में बाँटो।","Spread across sectors IT FMCG Banking Pharma to reduce risk.","25% ITC + 25% TCS + 25% HDFC Bank + 25% Sun Pharma = well diversified.","Ideal: 8 to 15 stocks across 4 to 5 different sectors.","diversification portfolio sectors spread risk stocks it fmcg bank pharma"),
            ("💰 Investment Concepts","🐂 Bull Run and Bear Market","Bull Run = लंबे समय बाज़ार ऊपर। Bear = 20%+ गिरावट।","Bull Run = sustained rise over months or years. Bear Market = 20%+ fall from peak.","India bull run 2020 to 2024: Nifty 7500 to 26000.","In bear market good stocks fall too — but recover the fastest.","bull run bear market sustained rise fall years nifty 2020 2024"),
            ("💰 Investment Concepts","📅 52-Week High and Low","पिछले 52 हफ्तों में सबसे ऊंची और नीची कीमत।","Breaking 52W high = very bullish. Near 52W low = potential value buy.","ITC 52W High 528, Low 397. Currently 304.","Check WHY a stock fell to 52W low before buying it.","52 week high low annual price range value near bottom top"),

            ("🇮🇳 Indian Markets","🏛️ NSE vs BSE","NSE = Nifty 50। BSE = Sensex।","NSE has Nifty 50. BSE has Sensex. Most stocks trade on both at nearly same prices.","ITC.NS = NSE. ITC.BO = BSE. Use .NS in Nivesh AI.","NSE has higher liquidity — prefer NSE for trading.","nse bse national bombay stock exchange nifty sensex ns bo suffix"),
            ("🇮🇳 Indian Markets","📊 Nifty 50 and Sensex","Nifty = NSE के 50 सबसे बड़े। Sensex = BSE के 30।","Nifty 50 = top 50 NSE companies. Sensex = top 30 BSE. Reflects overall market health.","Nifty above 22000 = healthy. Below 19000 = stress.","Check Nifty trend before making any individual stock decisions.","nifty 50 sensex index top companies health barometer 22000 19000"),
            ("🇮🇳 Indian Markets","🏦 RBI and Repo Rate","Repo Rate cut = सस्ते loan = बाज़ार चढ़े।","RBI controls monetary policy. Rate cut = bullish. Rate hike = bearish for markets.","RBI cuts 0.25% → home loan EMIs fall → banking stocks rise.","RBI meets every 2 months — rate decisions move markets significantly.","rbi repo rate reserve bank india monetary policy interest loan emi cut hike"),
            ("🇮🇳 Indian Markets","💱 Rupee vs Dollar","रुपया कमज़ोर = IT को फायदा। Import वालों को नुकसान।","Weak rupee benefits IT exporters TCS Infosys but hurts importers oil pharma.","USD/INR 83 to 87 → TCS gains, BPCL loses.","Check Nivesh AI Global News for rupee movement impact on your stock.","rupee dollar usd inr forex it export import oil weak strong tcs infosys"),
            ("🇮🇳 Indian Markets","🌍 Geopolitical Impact","युद्ध, तेल — ये सब भारतीय बाज़ार को प्रभावित करते हैं।","India imports 85% of oil. Middle East conflict → oil rises → inflation → market falls.","Iran-Israel escalates → crude +10% → Nifty -3%.","Always check Nivesh AI Global News before trading.","geopolitical war oil iran israel russia ukraine middle east india inflation crude"),

            ("🤖 How to Use Nivesh AI","🚀 Getting Started","Symbol डालें → Exchange चुनें → Tabs में जाएं।","1. Enter stock symbol in sidebar like ITC. 2. Select NSE or BSE. 3. Navigate tabs.","Type HDFCBANK → NSE → analyzes HDFCBANK.NS automatically.","Nivesh AI adds .NS suffix automatically for NSE stocks.","getting started enter symbol nse bse sidebar analyze step tutorial"),
            ("🤖 How to Use Nivesh AI","📊 Technical Tab","Chart + RSI + MACD। Current momentum बताता है।","Candlestick chart with RSI and MACD. Quick Verdict = short and long-term signal from price action.","RSI = 28 + MACD turning up → Short-term Buy signal.","Technical signals are price-only. Do not reflect news or fundamentals.","technical tab chart rsi macd sma candlestick verdict short term"),
            ("🤖 How to Use Nivesh AI","🔮 Prediction Tab","Days चुनें → Run → Consensus box पहले पढ़ें।","Set forecast days then Run Prediction then read Consensus box first.","30-day forecast Mixed Signals → Do not buy yet.","Consensus box = final reconciled recommendation. Read it FIRST.","prediction tab forecast days slider run consensus box result ensemble"),
            ("🤖 How to Use Nivesh AI","📰 News Tab","Fetch News → India + Global news।","Click Fetch and Analyse News → live India and Global news analyzed by Nivesh AI.","Bullish India news + bearish global oil = mixed sentiment.","Always fetch news before investing. Sentiment adjusts the prediction.","news tab fetch india global sentiment war rbi fii live analysis"),
            ("🤖 How to Use Nivesh AI","💰 Investment Calculator","₹ amount → shares, projected value, P&L मिलेगा।","Enter investment amount → projected returns based on ensemble forecast with best and worst case.","50000 in ITC → projected 51090 in 30 days.","Use Best and Worst Case to understand the full risk range.","investment calculator rupees amount shares projected profit loss best worst"),
            ("🤖 How to Use Nivesh AI","💬 Ask Questions","कोई भी सवाल पूछें — हिंदी में भी।","Type any question in Ask Questions tab. Nivesh AI answers in detail. Hindi works too.","Should I buy ITC now? or ITC ke risks kya hain?","Use suggested question buttons for quick one-tap analysis.","ask questions chat query hindi english advisor suggest button"),
        ]

        # ── CSS ──────────────────────────────────────────────────────────────
        st.markdown("""<style>
.gk-header{background:linear-gradient(135deg,#e8f4fd,#d0e8f7);border-radius:14px;
  padding:20px 24px;margin-bottom:4px;border:1px solid rgba(0,119,182,.27)}
.gk-header h2{font-size:21px;font-weight:800;color:#023e8a;margin-bottom:4px}
.gk-header p{font-size:13px;color:#0077b6;margin:0}
.gk-sec{background:linear-gradient(90deg,rgba(0,119,182,.09),rgba(0,119,182,.02));
  border-left:4px solid #0077b6;border-radius:0 8px 8px 0;
  padding:9px 16px;margin:18px 0 8px;font-size:16px;font-weight:700;color:#023e8a}
.gk-card{background:#fff;border:1.5px solid #d0e8f7;border-radius:12px;
  padding:15px 16px;box-shadow:0 2px 8px rgba(0,119,182,.07);margin-bottom:4px}
.gk-title{font-size:15px;font-weight:700;color:#023e8a;margin-bottom:7px}
.gk-hi{font-size:13px;color:#0077b6;background:#e8f4fd;border-radius:6px;
  padding:6px 10px;margin-bottom:7px;font-style:italic;line-height:1.6}
.gk-en{font-size:13px;color:#1a1a2e;line-height:1.6;margin-bottom:7px}
.gk-ex{font-size:12px;color:#444;background:#f0f6ff;border-radius:6px;
  padding:6px 10px;margin-bottom:6px;line-height:1.5}
.gk-tip{font-size:12px;color:#1b6b34;background:#f0fff4;border-radius:6px;
  padding:6px 10px;border-left:3px solid #1b9e4b;line-height:1.5}
.gk-wa-bar{background:linear-gradient(135deg,#f0fff4,#e6ffee);
  border:1px solid rgba(37,211,102,.4);border-radius:12px;
  padding:13px 17px;margin:24px 0 6px;
  display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
.gk-wa-bar h4{font-size:14px;font-weight:700;color:#0a3d1a;margin:0}
.gk-wa-bar p{font-size:12px;color:#1b6b34;margin:2px 0 0}
.gk-wa-btn{display:inline-block;background:linear-gradient(135deg,#25D366,#128C7E);
  color:#fff !important;font-size:13px;font-weight:700;padding:9px 20px;
  border-radius:50px;text-decoration:none;white-space:nowrap}
.gk-footer{text-align:center;font-size:12px;color:#0077b6;
  background:linear-gradient(135deg,#e8f4fd,#d0e8f7);
  border-radius:10px;padding:13px;margin-top:14px}
</style>""", unsafe_allow_html=True)

        # ── Header ───────────────────────────────────────────────────────────
        st.markdown("""<div class="gk-header">
  <h2>📚 Gyan Kendra — Your Stock Market Knowledge Centre</h2>
  <p>Everything you need to understand stock markets, Nivesh AI signals, and how to invest wisely. 🇮🇳 Hindi + English</p>
</div>""", unsafe_allow_html=True)

        # ── Streamlit native search ──────────────────────────────────────────
        search_q = st.text_input(
            "🔍 Search any term to instantly filter",
            placeholder="e.g. RSI, Bearish, P/E, MACD, FII, SIP, Consensus...",
            key="gk_search",
        )
        q = search_q.strip().lower()

        # ── Score and filter ─────────────────────────────────────────────────
        def gk_score(row, q):
            if not q:
                return 1
            title_l = row[1].lower()
            kw_l    = row[6].lower()
            body_l  = " ".join(row[2:6]).lower()
            s = 0
            if title_l == q:            s += 12
            elif title_l.startswith(q): s += 8
            elif q in title_l:          s += 5
            if q in kw_l:               s += 3
            if q in body_l:             s += 1
            return s

        if q:
            scored = [(gk_score(r, q), r) for r in GYAN_DATA if gk_score(r, q) > 0]
            scored.sort(key=lambda x: -x[0])
            filtered = [r for _, r in scored]
            count = len(filtered)
            if count:
                st.caption(f"🔎 {count} result{'s' if count != 1 else ''} found for '{search_q}'")
            flat_mode = True
        else:
            filtered = GYAN_DATA
            flat_mode = False

        # ── Render helper ────────────────────────────────────────────────────
        def render_card(row):
            _, title, hi, en, ex, tip, _ = row
            return (
                '<div class="gk-card">'
                '<div class="gk-title">' + title + '</div>'
                '<div class="gk-hi">🇮🇳 ' + hi + '</div>'
                '<div class="gk-en">' + en + '</div>'
                '<div class="gk-ex">📌 <b>Example:</b> ' + ex + '</div>'
                '<div class="gk-tip">💡 <b>Pro Tip:</b> ' + tip + '</div>'
                '</div>'
            )

        # ── No results ───────────────────────────────────────────────────────
        if not filtered and q:
            import urllib.parse as _up
            wa_msg = 'Namaste! Mujhe Nivesh AI Gyan Kendra mein "' + search_q + '" topic add karna hai. Kripya include karein.'
            wa_url = "https://wa.me/919557340005?text=" + _up.quote(wa_msg)
            st.markdown(
                '<div style="background:linear-gradient(135deg,#fff8e1,#fffaed);'
                'border:2px solid #e6a817;border-radius:14px;padding:26px 24px;text-align:center;margin:14px 0">'
                '<div style="font-size:19px;font-weight:800;color:#3d2b00;margin-bottom:8px">'
                '🤔 "' + search_q + '" नहीं मिला</div>'
                '<p style="font-size:13px;color:#7a5c00;line-height:1.8;margin-bottom:16px">'
                'यह topic अभी Gyan Kendra में नहीं है।<br>'
                '<b>WhatsApp करें — हम 24 घंटे में add कर देंगे! 🚀</b></p>'
                '<a href="' + wa_url + '" target="_blank" style="display:inline-block;'
                'background:linear-gradient(135deg,#25D366,#128C7E);color:#fff;'
                'font-size:14px;font-weight:700;padding:11px 24px;border-radius:50px;text-decoration:none">'
                '💬 इस Topic को Gyan Kendra में जोड़वाएं</a>'
                '<div style="font-size:12px;color:#a07a00;margin-top:10px">'
                '+91 95573 40005 · निःशुल्क · हिंदी या English</div></div>',
                unsafe_allow_html=True
            )

        elif flat_mode:
            # Search results — flat 2-col grid sorted by relevance
            cols = st.columns(2)
            for i, row in enumerate(filtered):
                with cols[i % 2]:
                    st.markdown(render_card(row), unsafe_allow_html=True)
                    st.write("")

        else:
            # Browse mode — grouped by section
            sections = {}
            for row in GYAN_DATA:
                sections.setdefault(row[0], []).append(row)
            for sec, rows in sections.items():
                st.markdown('<div class="gk-sec">' + sec + '</div>', unsafe_allow_html=True)
                cols = st.columns(2)
                for i, row in enumerate(rows):
                    with cols[i % 2]:
                        st.markdown(render_card(row), unsafe_allow_html=True)
                        st.write("")

        # ── WhatsApp suggest bar ─────────────────────────────────────────────
        import urllib.parse as _up2
        wa_add = "https://wa.me/919557340005?text=" + _up2.quote("Namaste! Main Gyan Kendra mein ek naya topic add karwana chahta hoon. Topic: ")
        st.markdown(
            '<div class="gk-wa-bar">'
            '<div><h4>💡 कोई topic missing है? Add करवाएं!</h4>'
            '<p>To add a new topic — WhatsApp us. We\'ll add it within 24 hours.</p></div>'
            '<a class="gk-wa-btn" href="' + wa_add + '" target="_blank">💬 WhatsApp us to Add Topic</a>'
            '</div>'
            '<div class="gk-footer">🎓 <b>Nivesh AI Gyan Kendra</b> — पहले सीखो, फिर निवेश करो। 🇮🇳<br>'
            'From RSI to geopolitics — your complete stock market guide.</div>',
            unsafe_allow_html=True
        )

    # ══════════════════════════════════════════════════════════════════════
    # TAB 8 — WATCHLIST
    # ══════════════════════════════════════════════════════════════════════
    with tab8:
        _wl_phone = (st.session_state.get("wa_user") or {}).get("phone", "")
        if not _wl_phone:
            st.markdown("""
<div style="text-align:center;padding:48px 24px">
  <div style="font-size:48px;margin-bottom:12px">🔒</div>
  <div style="font-size:20px;font-weight:700;color:#1a1a2e;margin-bottom:8px">Login Required</div>
  <div style="font-size:14px;color:#666">Login via WhatsApp or Email to save and view your watchlist.</div>
</div>""", unsafe_allow_html=True)
        else:
            _wl_items = get_watchlist(_wl_phone)

            # ── Header ──────────────────────────────────────────────────
            st.markdown("""<style>
.wl-tab-card{background:#fff;border:1.5px solid #e2e8f0;border-radius:14px;
  padding:18px 20px;margin-bottom:10px;box-shadow:0 2px 8px rgba(0,0,0,.05);
  transition:box-shadow .2s}
.wl-tab-card:hover{box-shadow:0 4px 16px rgba(0,0,0,.1)}
.wl-tab-name{font-size:16px;font-weight:700;color:#1a1a2e}
.wl-tab-ticker{font-size:12px;color:#666;background:#f1f5f9;
  border-radius:20px;padding:2px 10px;display:inline-block;margin-top:4px}
.wl-tab-price{font-size:22px;font-weight:800;color:#0f172a}
.wl-tab-change-up{color:#16a34a;font-size:13px;font-weight:600}
.wl-tab-change-dn{color:#dc2626;font-size:13px;font-weight:600}
.wl-tab-change-neu{color:#64748b;font-size:13px;font-weight:600}
.wl-empty{text-align:center;padding:60px 24px;background:#f8fafc;
  border-radius:16px;border:2px dashed #cbd5e1}
</style>""", unsafe_allow_html=True)

            st.subheader("⭐ My Watchlist")

            if not _wl_items:
                st.markdown("""<div class="wl-empty">
  <div style="font-size:44px;margin-bottom:12px">⭐</div>
  <div style="font-size:18px;font-weight:700;color:#334155;margin-bottom:8px">Your watchlist is empty</div>
  <div style="font-size:13px;color:#64748b">Search for any stock → open it → click <b>⭐ Add to Watchlist</b></div>
</div>""", unsafe_allow_html=True)
            else:
                st.caption(f"{len(_wl_items)} stock{'s' if len(_wl_items) != 1 else ''} saved")
                st.write("")
                _cols = st.columns(2)
                for _wi, _witem in enumerate(_wl_items):
                    _wticker = _witem.get("ticker", "")
                    _wname   = _witem.get("name", _wticker)
                    _wcol    = _cols[_wi % 2]
                    with _wcol:
                        # fetch live price
                        try:
                            import yfinance as _yf2
                            _wdata = _yf2.Ticker(_wticker).fast_info
                            _wcp   = _wdata.last_price
                            _wprev = _wdata.previous_close
                            _wchg  = _wcp - _wprev if (_wcp and _wprev) else 0
                            _wpct  = (_wchg / _wprev * 100) if _wprev else 0
                            _wprice_str  = f"₹{_wcp:,.2f}" if _wcp else "N/A"
                            if _wchg > 0:
                                _wchg_str   = f"▲ +₹{_wchg:.2f} (+{_wpct:.2f}%)"
                                _wchg_cls   = "wl-tab-change-up"
                            elif _wchg < 0:
                                _wchg_str   = f"▼ ₹{_wchg:.2f} ({_wpct:.2f}%)"
                                _wchg_cls   = "wl-tab-change-dn"
                            else:
                                _wchg_str   = "—"
                                _wchg_cls   = "wl-tab-change-neu"
                        except Exception:
                            _wprice_str = "N/A"
                            _wchg_str   = "—"
                            _wchg_cls   = "wl-tab-change-neu"

                        st.markdown(
                            f'<div class="wl-tab-card">'
                            f'<div style="display:flex;justify-content:space-between;align-items:flex-start">'
                            f'<div><div class="wl-tab-name">{_wname}</div>'
                            f'<span class="wl-tab-ticker">{_wticker}</span></div>'
                            f'<div style="text-align:right">'
                            f'<div class="wl-tab-price">{_wprice_str}</div>'
                            f'<div class="{_wchg_cls}">{_wchg_str}</div>'
                            f'</div></div></div>',
                            unsafe_allow_html=True,
                        )
                        _btn_col1, _btn_col2 = st.columns(2)
                        with _btn_col1:
                            if st.button("🔍 Analyse", key=f"wl_analyse_{_wticker}",
                                         use_container_width=True):
                                st.session_state["_pending_sym"] = _wticker
                                st.rerun()
                        with _btn_col2:
                            if st.button("🗑️ Remove", key=f"wl_del_{_wticker}",
                                         use_container_width=True):
                                remove_from_watchlist(_wl_phone, _wticker)
                                st.rerun()
                        st.write("")

    # ══════════════════════════════════════════════════════════════════════
    # TAB 9 — PORTFOLIO
    # ══════════════════════════════════════════════════════════════════════
    with tab9:
        _pt_phone = (st.session_state.get("wa_user") or {}).get("phone", "")

        # ── CSS ─────────────────────────────────────────────────────────
        st.markdown("""<style>
.pt-hero{background:linear-gradient(135deg,#0f172a,#1e3a5f);border-radius:18px;
  padding:28px 30px;margin-bottom:20px;color:#fff}
.pt-hero-title{font-size:13px;color:#94a3b8;margin-bottom:4px;text-transform:uppercase;letter-spacing:.06em}
.pt-hero-val{font-size:32px;font-weight:800;color:#fff;margin-bottom:2px}
.pt-hero-sub{font-size:13px;color:#94a3b8}
.pt-stat{background:rgba(255,255,255,.07);border-radius:12px;padding:14px 18px;flex:1;min-width:120px}
.pt-stat-label{font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;margin-bottom:4px}
.pt-stat-val{font-size:20px;font-weight:700;color:#fff}
.pt-gain{color:#4ade80}
.pt-loss{color:#f87171}
.pt-card{background:#fff;border:1.5px solid #e2e8f0;border-radius:16px;
  padding:20px;margin-bottom:12px;box-shadow:0 2px 10px rgba(0,0,0,.06)}
.pt-card-top{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:14px}
.pt-card-name{font-size:15px;font-weight:700;color:#0f172a}
.pt-card-ticker{font-size:12px;color:#64748b;background:#f1f5f9;
  border-radius:20px;padding:2px 10px;display:inline-block;margin-top:3px}
.pt-card-pnl-pos{font-size:18px;font-weight:800;color:#16a34a}
.pt-card-pnl-neg{font-size:18px;font-weight:800;color:#dc2626}
.pt-card-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:10px}
.pt-card-cell{background:#f8fafc;border-radius:10px;padding:10px 12px}
.pt-card-cell-label{font-size:10px;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em;margin-bottom:3px}
.pt-card-cell-val{font-size:14px;font-weight:700;color:#1e293b}
.pt-empty{text-align:center;padding:60px 24px;background:#f8fafc;
  border-radius:16px;border:2px dashed #cbd5e1}
.pt-section-head{font-size:11px;font-weight:700;color:#64748b;text-transform:uppercase;
  letter-spacing:.08em;margin:20px 0 10px;padding-bottom:6px;border-bottom:2px solid #e2e8f0}
</style>""", unsafe_allow_html=True)

        if not _pt_phone:
            st.markdown("""<div style="text-align:center;padding:48px 24px">
  <div style="font-size:48px;margin-bottom:12px">🔒</div>
  <div style="font-size:20px;font-weight:700;color:#1a1a2e;margin-bottom:8px">Login Required</div>
  <div style="font-size:14px;color:#666">Login to track your portfolio and see live P&L.</div>
</div>""", unsafe_allow_html=True)
        else:
            _pt_items = get_portfolio(_pt_phone)

            # ── Live price cache (30-min TTL) ────────────────────────────
            import yfinance as _yf3, time as _time
            _PT_TTL = 1800  # 30 minutes
            _pt_cache      = st.session_state.get("_pt_price_cache", {})
            _pt_cache_ts   = st.session_state.get("_pt_price_ts", 0)
            _pt_cache_age  = _time.time() - _pt_cache_ts
            _pt_tickers_unique = list({p["ticker"] for p in _pt_items})

            # Refresh button row + last-updated label
            _rh1, _rh2 = st.columns([5, 1])
            with _rh1:
                if _pt_cache_ts:
                    _mins_ago = int(_pt_cache_age // 60)
                    _secs_ago = int(_pt_cache_age % 60)
                    if _mins_ago == 0:
                        _age_str = f"{_secs_ago}s ago"
                    elif _mins_ago < 60:
                        _age_str = f"{_mins_ago}m ago"
                    else:
                        _age_str = f"{_mins_ago // 60}h {_mins_ago % 60}m ago"
                    _stale_note = " ⚠️ Auto-refreshing…" if _pt_cache_age >= _PT_TTL else ""
                    st.caption(f"🕐 Prices last updated: **{_age_str}**{_stale_note}")
                else:
                    st.caption("🔄 Fetching live prices…")
            with _rh2:
                if st.button("🔄 Refresh", key="pt_refresh_btn", use_container_width=True,
                             help="Fetch latest prices from NSE"):
                    st.session_state.pop("_pt_price_cache", None)
                    st.session_state.pop("_pt_price_ts", None)
                    st.rerun()

            # Fetch only if cache is empty or stale
            _pt_live = _pt_cache if (_pt_tickers_unique and _pt_cache_age < _PT_TTL
                                      and _pt_cache) else {}
            if _pt_tickers_unique and not _pt_live:
                with st.spinner("📡 Fetching live prices…"):
                    try:
                        _batch = _yf3.download(
                            " ".join(_pt_tickers_unique),
                            period="2d", progress=False, auto_adjust=True,
                        )
                        for _t in _pt_tickers_unique:
                            try:
                                _closes = (_batch["Close"] if len(_pt_tickers_unique) == 1
                                           else _batch["Close"][_t])
                                _closes = _closes.dropna()
                                if len(_closes) >= 1:
                                    _pt_live[_t] = float(_closes.iloc[-1])
                            except Exception:
                                pass
                    except Exception:
                        pass
                st.session_state["_pt_price_cache"] = _pt_live
                st.session_state["_pt_price_ts"]    = _time.time()

            # Auto-page-refresh after 30 min via HTML meta tag
            st.markdown('<meta http-equiv="refresh" content="1800">',
                        unsafe_allow_html=True)

            # ── Compute portfolio totals ─────────────────────────────────
            _total_invested = 0.0
            _total_current  = 0.0
            for _pi in _pt_items:
                _t   = _pi["ticker"]
                _cp  = _pt_live.get(_t)
                _inv = float(_pi.get("invested", 0))
                _total_invested += _inv
                _total_current  += (_cp * float(_pi.get("quantity", 0))) if _cp else _inv
            _total_pnl = _total_current - _total_invested
            _total_pct = (_total_pnl / _total_invested * 100) if _total_invested else 0
            _pnl_color = "#4ade80" if _total_pnl >= 0 else "#f87171"
            _pnl_sign  = "+" if _total_pnl >= 0 else ""

            # ── Best / Worst performer ───────────────────────────────────
            _best_name = _worst_name = "—"
            _best_pct  = None
            _worst_pct = None
            for _pi in _pt_items:
                _t  = _pi["ticker"]
                _cp = _pt_live.get(_t)
                _bp = float(_pi.get("buy_price", 0))
                if _cp and _bp:
                    _pp = (_cp - _bp) / _bp * 100
                    if _best_pct is None or _pp >= _best_pct:
                        _best_pct  = _pp
                        _best_name = _pi.get("company_name") or _t
                    if _worst_pct is None or _pp <= _worst_pct:
                        _worst_pct  = _pp
                        _worst_name = _pi.get("company_name") or _t
            _best_pct  = _best_pct  or 0.0
            _worst_pct = _worst_pct or 0.0

            # ── Hero summary card ────────────────────────────────────────
            if _pt_items:
                # Three big money boxes: Invested → Current → Profit
                st.markdown(
                    f'<div class="pt-hero">'

                    # Row 1 — three equal money boxes
                    f'<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:18px">'

                    f'<div style="background:rgba(255,255,255,.1);border-radius:14px;padding:16px 18px">'
                    f'  <div class="pt-hero-title">💰 You Invested</div>'
                    f'  <div style="font-size:26px;font-weight:800;color:#fff">₹{_total_invested:,.0f}</div>'
                    f'  <div style="font-size:11px;color:#94a3b8;margin-top:4px">{len(_pt_items)} holding{"s" if len(_pt_items)!=1 else ""}</div>'
                    f'</div>'

                    f'<div style="background:rgba(255,255,255,.1);border-radius:14px;padding:16px 18px">'
                    f'  <div class="pt-hero-title">📈 Current Value</div>'
                    f'  <div style="font-size:26px;font-weight:800;color:#fff">₹{_total_current:,.0f}</div>'
                    f'  <div style="font-size:11px;color:#94a3b8;margin-top:4px">Live market price</div>'
                    f'</div>'

                    f'<div style="background:rgba(255,255,255,.12);border-radius:14px;padding:16px 18px;'
                    f'border:1.5px solid {_pnl_color}44">'
                    f'  <div class="pt-hero-title">{"🟢 Total Profit" if _total_pnl>=0 else "🔴 Total Loss"}</div>'
                    f'  <div style="font-size:26px;font-weight:800;color:{_pnl_color}">'
                    f'    {_pnl_sign}₹{abs(_total_pnl):,.0f}</div>'
                    f'  <div style="font-size:13px;color:{_pnl_color};margin-top:4px;font-weight:700">'
                    f'    {_pnl_sign}{_total_pct:.2f}% overall return</div>'
                    f'</div>'

                    f'</div>'

                    # Row 2 — smaller stats
                    f'<div style="display:flex;gap:10px;flex-wrap:wrap">'
                    f'<div class="pt-stat">'
                    f'  <div class="pt-stat-label">Best Performer</div>'
                    f'  <div class="pt-stat-val pt-gain" style="font-size:13px">'
                    f'    {_best_name[:20]} {"+" if _best_pct >= 0 else ""}{_best_pct:.1f}%</div></div>'
                    + (
                    f'<div class="pt-stat">'
                    f'  <div class="pt-stat-label">Worst Performer</div>'
                    f'  <div class="pt-stat-val {"pt-loss" if _worst_pct < 0 else "pt-gain"}" style="font-size:13px">'
                    f'    {_worst_name[:20]} {"+" if _worst_pct >= 0 else ""}{_worst_pct:.1f}%</div></div>'
                    if len(_pt_items) > 1 else ""
                    ) +
                    f'</div>'

                    f'</div>',
                    unsafe_allow_html=True,
                )

            # ── Holdings grid ────────────────────────────────────────────
            if not _pt_items:
                st.markdown("""<div class="pt-empty">
  <div style="font-size:44px;margin-bottom:12px">💼</div>
  <div style="font-size:18px;font-weight:700;color:#334155;margin-bottom:8px">Your portfolio is empty</div>
  <div style="font-size:13px;color:#64748b">Add your first holding using the form below ↓</div>
</div>""", unsafe_allow_html=True)
            else:
                st.markdown('<div class="pt-section-head">📋 My Holdings</div>', unsafe_allow_html=True)
                _hcols = st.columns(2)
                for _hi, _ph in enumerate(_pt_items):
                    _pt   = _ph["ticker"]
                    _pid  = _ph["_id"]
                    _pcp  = _pt_live.get(_pt)
                    _pbp  = float(_ph.get("buy_price", 0))
                    _pqty = float(_ph.get("quantity", 0))
                    _pinv = float(_ph.get("invested", 0))
                    _pcur = _pcp * _pqty if _pcp else _pinv
                    _ppnl = _pcur - _pinv
                    _ppct = (_ppnl / _pinv * 100) if _pinv else 0
                    _pnl_cls = "pt-card-pnl-pos" if _ppnl >= 0 else "pt-card-pnl-neg"
                    _psign   = "+" if _ppnl >= 0 else ""
                    _pcp_str = f"₹{_pcp:,.2f}" if _pcp else "N/A"
                    _pname   = _ph.get("company_name") or _pt
                    _editing = st.session_state.get(f"_pt_edit_{_pid}", False)

                    with _hcols[_hi % 2]:
                        st.markdown(
                            f'<div class="pt-card">'
                            f'<div class="pt-card-top">'
                            f'<div><div class="pt-card-name">{_pname}</div>'
                            f'<span class="pt-card-ticker">{_pt}</span></div>'
                            f'<div><div class="{_pnl_cls}">{_psign}₹{_ppnl:,.0f}</div>'
                            f'<div style="font-size:12px;color:{"#16a34a" if _ppnl>=0 else "#dc2626"};text-align:right">'
                            f'{_psign}{_ppct:.2f}%</div></div></div>'
                            f'<div class="pt-card-grid">'
                            f'<div class="pt-card-cell"><div class="pt-card-cell-label">Buy Price</div>'
                            f'<div class="pt-card-cell-val">₹{_pbp:,.2f}</div></div>'
                            f'<div class="pt-card-cell"><div class="pt-card-cell-label">Qty</div>'
                            f'<div class="pt-card-cell-val">{_pqty:g}</div></div>'
                            f'<div class="pt-card-cell"><div class="pt-card-cell-label">CMP</div>'
                            f'<div class="pt-card-cell-val">{_pcp_str}</div></div>'
                            f'<div class="pt-card-cell"><div class="pt-card-cell-label">Invested</div>'
                            f'<div class="pt-card-cell-val">₹{_pinv:,.0f}</div></div>'
                            f'<div class="pt-card-cell"><div class="pt-card-cell-label">Current Val</div>'
                            f'<div class="pt-card-cell-val">₹{_pcur:,.0f}</div></div>'
                            f'<div class="pt-card-cell"><div class="pt-card-cell-label">Total Return</div>'
                            f'<div class="pt-card-cell-val" style="color:{"#16a34a" if _ppnl>=0 else "#dc2626"}">'
                            f'{_psign}{_ppct:.1f}%</div></div>'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )

                        # ── Inline edit form ─────────────────────────────
                        if _editing:
                            with st.form(key=f"pt_edit_form_{_pid}"):
                                _e1, _e2 = st.columns(2)
                                with _e1:
                                    _e_buy = st.number_input(
                                        "New Buy Price (₹)",
                                        value=float(_pbp),
                                        min_value=0.0, step=1.0, format="%.2f",
                                    )
                                with _e2:
                                    _e_qty = st.number_input(
                                        "New Quantity",
                                        value=float(_pqty),
                                        min_value=0.0, step=1.0, format="%.2f",
                                    )
                                _es1, _es2 = st.columns(2)
                                with _es1:
                                    _e_save = st.form_submit_button("💾 Save", use_container_width=True,
                                                                     type="primary")
                                with _es2:
                                    _e_cancel = st.form_submit_button("✖ Cancel", use_container_width=True)
                                if _e_save:
                                    if _e_buy <= 0 or _e_qty <= 0:
                                        st.error("Values must be greater than 0.")
                                    else:
                                        update_portfolio_item(_pid, float(_e_buy), float(_e_qty))
                                        st.session_state.pop(f"_pt_edit_{_pid}", None)
                                        st.rerun()
                                if _e_cancel:
                                    st.session_state.pop(f"_pt_edit_{_pid}", None)
                                    st.rerun()

                        # ── Action buttons ───────────────────────────────
                        _pb1, _pb2, _pb3 = st.columns(3)
                        with _pb1:
                            if st.button("🔍 Analyse", key=f"pt_analyse_{_pt}_{_hi}",
                                         use_container_width=True):
                                st.session_state["_pending_sym"] = _pt
                                st.rerun()
                        with _pb2:
                            _edit_label = "✖ Cancel Edit" if _editing else "✏️ Edit"
                            if st.button(_edit_label, key=f"pt_edit_btn_{_pid}",
                                         use_container_width=True):
                                if _editing:
                                    st.session_state.pop(f"_pt_edit_{_pid}", None)
                                else:
                                    st.session_state[f"_pt_edit_{_pid}"] = True
                                st.rerun()
                        with _pb3:
                            if st.button("🗑️ Remove", key=f"pt_del_{_pid}",
                                         use_container_width=True):
                                remove_portfolio_item(_pid)
                                st.session_state.pop(f"_pt_edit_{_pid}", None)
                                st.rerun()
                        st.write("")

            # ── Add holding form ─────────────────────────────────────────
            st.markdown('<div class="pt-section-head">➕ Add a Holding</div>', unsafe_allow_html=True)
            with st.form(key="portfolio_add_form"):
                _fa, _fb = st.columns(2)
                with _fa:
                    _f_sym = st.text_input("Stock Symbol (NSE)",
                                           placeholder="e.g. INFY, HDFCBANK, TATAMOTORS",
                                           help="Enter NSE ticker. Nivesh AI adds .NS automatically.")
                with _fb:
                    _f_name = st.text_input("Company Name (optional)",
                                            placeholder="e.g. Infosys Ltd",
                                            help="Leave blank — auto-detected when possible.")
                _fc, _fd = st.columns(2)
                with _fc:
                    _f_buy = st.number_input("Buy Price (₹)", value=0.0,
                                             min_value=0.0, step=1.0, format="%.2f",
                                             help="Average price you paid per share.")
                with _fd:
                    _f_qty = st.number_input("Quantity (shares)", value=0.0,
                                             min_value=0.0, step=1.0, format="%.2f",
                                             help="Total number of shares held.")
                _f_submit = st.form_submit_button("💼 Add to Portfolio", type="primary",
                                                  use_container_width=True)
                if _f_submit:
                    if not _f_sym.strip():
                        st.error("Please enter a stock symbol.")
                    elif _f_buy <= 0 or _f_qty <= 0:
                        st.error("⚠️ Buy price and quantity must be greater than 0. Please fill both fields.")
                    else:
                        _f_ticker = get_indian_ticker(_f_sym.strip().upper())
                        _f_cname = _f_name.strip()
                        if not _f_cname:
                            try:
                                import yfinance as _yf4
                                _f_cname = _yf4.Ticker(_f_ticker).info.get("longName", "") or _f_ticker
                            except Exception:
                                _f_cname = _f_ticker
                        add_portfolio_item(_pt_phone, _f_ticker, _f_cname,
                                           float(_f_buy), float(_f_qty))
                        st.success(f"✅ {_f_cname} ({_f_ticker}) added to your portfolio!")
                        st.rerun()

    # ══════════════════════════════════════════════════════════════════════
    # TAB 10 — WALLET
    # ══════════════════════════════════════════════════════════════════════
    with tab10:
        import os as _os
        from streamlit.components import v1 as _components
        _RZP_KEY_PUB = _os.getenv("RAZORPAY_KEY_ID", "rzp_test_Se6HgTKcQAQvua")

        _wt_phone = (st.session_state.get("wa_user") or {}).get("phone", "")
        _wt_name  = (st.session_state.get("wa_user") or {}).get("name", "Investor")

        # ── CSS ─────────────────────────────────────────────────────────
        st.markdown("""<style>
.wt-hero{background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 60%,#312e81 100%);
  border-radius:20px;padding:36px 32px;margin-bottom:24px;
  display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:20px}
.wt-hero-left{}
.wt-hero-label{font-size:12px;color:#94a3b8;text-transform:uppercase;
  letter-spacing:.1em;margin-bottom:6px}
.wt-hero-val{font-size:52px;font-weight:900;color:#fff;line-height:1.05;margin-bottom:4px}
.wt-hero-sub{font-size:13px;color:#64748b}
.wt-hero-icon{font-size:64px;opacity:.35}
.wt-section-title{font-size:16px;font-weight:700;color:#1e293b;margin:20px 0 4px}
.wt-section-sub{font-size:13px;color:#64748b;margin-bottom:16px}
.wt-row{display:flex;gap:12px;margin-bottom:12px;flex-wrap:wrap}
.wt-pack{flex:1;min-width:140px;border-radius:16px;padding:18px 16px;text-align:center;
  border:2px solid #e2e8f0;background:#fff;position:relative;overflow:hidden}
.wt-pack.feat{border-color:#6366f1;background:linear-gradient(135deg,#f0f0ff,#e9e4ff)}
.wt-pack-badge{position:absolute;top:0;left:50%;transform:translateX(-50%);
  background:#6366f1;color:#fff;font-size:10px;font-weight:700;
  border-radius:0 0 10px 10px;padding:2px 12px;white-space:nowrap}
.wt-pack-amt{font-size:26px;font-weight:900;color:#1e293b;margin-top:8px}
.wt-pack-lbl{font-size:11px;color:#64748b;margin:3px 0 0;text-transform:uppercase;letter-spacing:.05em}
.wt-custom-box{background:#f8fafc;border:2px solid #e2e8f0;border-radius:16px;
  padding:20px 24px;margin:8px 0 20px}
.wt-txn-card{background:#fff;border:1.5px solid #f1f5f9;border-radius:14px;
  padding:0 16px;margin-top:8px}
.wt-txn-row{display:flex;justify-content:space-between;align-items:center;
  padding:14px 0;border-bottom:1px solid #f8fafc}
.wt-txn-row:last-child{border-bottom:none}
.wt-txn-credit{color:#16a34a;font-weight:800;font-size:16px;white-space:nowrap}
.wt-txn-debit{color:#dc2626;font-weight:800;font-size:16px;white-space:nowrap}
.wt-txn-desc{font-size:13px;font-weight:600;color:#334155}
.wt-txn-time{font-size:11px;color:#94a3b8;margin-top:2px}
</style>""", unsafe_allow_html=True)

        if not _wt_phone:
            st.markdown("""<div style="text-align:center;padding:48px 24px">
  <div style="font-size:48px;margin-bottom:12px">🔒</div>
  <div style="font-size:20px;font-weight:700;color:#1a1a2e;margin-bottom:8px">Login Required</div>
  <div style="font-size:14px;color:#666">Login to access your Nivesh AI Wallet.</div>
</div>""", unsafe_allow_html=True)
        else:
            # ── Success / cancel toasts ──────────────────────────────────
            if st.session_state.get("_rzp_success_msg"):
                st.success(st.session_state.pop("_rzp_success_msg"))
            if st.session_state.get("_rzp_cancel_msg"):
                st.warning(st.session_state.pop("_rzp_cancel_msg"))

            # ── Razorpay checkout — shown FIRST at top when order pending ──
            _rzp_order_pending = st.session_state.get("_rzp_order")
            # Auto-expire stale orders (Razorpay orders expire after 15 min)
            import time as _time2
            _rzp_order_age = _time2.time() - st.session_state.get("_rzp_order_ts", 0)
            if _rzp_order_pending and _rzp_order_age > 600:  # 10 min safety margin
                st.session_state.pop("_rzp_order", None)
                st.session_state.pop("_rzp_order_ts", None)
                st.session_state.pop("_rzp_pending_amount", None)
                st.warning("⚠️ Payment session expired. Please select an amount again.")
                _rzp_order_pending = None
            if _rzp_order_pending:
                _rzp_order_id  = _rzp_order_pending.get("id", "")
                _rzp_amount_ps = int(_rzp_order_pending.get("amount", 0))  # paise as int
                _rzp_amt_inr   = st.session_state.get("_rzp_pending_amount", 0)

                st.markdown(
                    f'<div style="background:linear-gradient(135deg,#f0f0ff,#e9e4ff);'
                    f'border:2px solid #6366f1;border-radius:18px;padding:22px 28px;'
                    f'margin-bottom:12px;text-align:center">'
                    f'<div style="font-size:20px;font-weight:800;color:#4338ca;margin-bottom:4px">'
                    f'💳 Complete payment of ₹{_rzp_amt_inr:.0f}</div>'
                    f'<div style="font-size:13px;color:#6366f1">'
                    f'Click the button below → pay → come back here and click <b>✅ I have paid</b></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Checkout iframe — shows payment ID prominently after success
                # No auto-redirect; user copies ID and pastes below
                _rzp_html = f"""<!DOCTYPE html><html><head>
<script src="https://checkout.razorpay.com/v1/checkout.js"></script>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Segoe UI',sans-serif;background:#f5f3ff;
    display:flex;align-items:center;justify-content:center;min-height:260px}}
  .wrap{{text-align:center;padding:20px 16px;width:100%}}
  .logo{{font-size:36px;margin-bottom:6px}}
  .title{{font-size:16px;font-weight:700;color:#1e1b4b;margin-bottom:3px}}
  .sub{{font-size:12px;color:#6366f1;margin-bottom:14px}}
  .methods{{display:flex;gap:6px;flex-wrap:wrap;justify-content:center;margin-bottom:14px}}
  .m{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:4px 10px;font-size:11px;color:#64748b}}
  .pay-btn{{background:#6366f1;color:#fff;border:none;border-radius:12px;
    font-size:16px;font-weight:700;padding:13px 36px;cursor:pointer;
    box-shadow:0 4px 16px rgba(99,102,241,.35);width:100%;max-width:300px}}
  .pay-btn:hover{{background:#4f46e5}}
  .success-box{{display:none;background:#f0fdf4;border:2px solid #16a34a;
    border-radius:14px;padding:18px 14px;margin-top:10px}}
  .success-box h3{{color:#166534;font-size:15px;margin-bottom:10px}}
  .pid-wrap{{background:#fff;border:1px solid #bbf7d0;border-radius:10px;
    padding:10px 12px;margin-bottom:10px;word-break:break-all}}
  .pid-label{{font-size:11px;color:#166534;margin-bottom:4px;font-weight:600;text-transform:uppercase;letter-spacing:.05em}}
  .pid-val{{font-size:22px;font-weight:800;color:#14532d;font-family:monospace;letter-spacing:.04em}}
  .copy-btn{{background:#16a34a;color:#fff;border:none;border-radius:8px;
    padding:7px 18px;font-size:13px;font-weight:700;cursor:pointer;width:100%}}
  .copy-btn:active{{background:#15803d}}
  .copy-tip{{font-size:11px;color:#166534;margin-top:6px}}
</style>
</head><body><div class="wrap">
  <div class="logo">💳</div>
  <div class="title">Pay ₹{_rzp_amt_inr:.0f} — Nivesh AI Wallet</div>
  <div class="sub">Secure · Instant · Powered by Razorpay</div>
  <div class="methods">
    <span class="m">📱 UPI</span><span class="m">💳 Card</span>
    <span class="m">🏦 Net Banking</span><span class="m">👛 Wallets</span>
  </div>
  <button class="pay-btn" id="pay-btn" onclick="openRzp()">🔒 Pay ₹{_rzp_amt_inr:.0f} Now</button>
  <div class="success-box" id="success-box">
    <h3>✅ Payment Successful!</h3>
    <div class="pid-wrap">
      <div class="pid-label">Your Payment ID</div>
      <div class="pid-val" id="pid-text"></div>
    </div>
    <button class="copy-btn" onclick="copyPid()">📋 Copy Payment ID</button>
    <div class="copy-tip" id="copy-tip">Copy this ID and paste it in the box below ↓</div>
  </div>
</div>
<script>
var _pid = "";
function openRzp() {{
  var options = {{
    key:         "{_RZP_KEY_PUB}",
    amount:      {_rzp_amount_ps},
    currency:    "INR",
    order_id:    "{_rzp_order_id}",
    name:        "Nivesh AI",
    description: "Wallet Top-up",
    image:       "https://img.icons8.com/fluency/96/economic-growth.png",
    prefill:     {{ name: "{_wt_name}", contact: "{_wt_phone}" }},
    theme:       {{ color: "#6366f1" }},
    handler: function(response) {{
      _pid = response.razorpay_payment_id;
      document.getElementById("pay-btn").style.display = "none";
      document.getElementById("pid-text").textContent = _pid;
      document.getElementById("success-box").style.display = "block";
    }}
  }};
  new Razorpay(options).open();
}}
function copyPid() {{
  if (!_pid) return;
  navigator.clipboard.writeText(_pid).then(function() {{
    document.getElementById("copy-tip").textContent = "✅ Copied! Now paste below and click Verify.";
  }}).catch(function() {{
    document.getElementById("copy-tip").textContent = "Select and copy the ID manually.";
  }});
}}
</script>
</body></html>"""
                _components.html(_rzp_html, height=320, scrolling=False)

                # Always-visible manual verify — paste ID here after payment
                st.markdown(
                    '<div style="background:#fffbeb;border:1.5px solid #fbbf24;border-radius:12px;'
                    'padding:14px 18px;margin-top:4px;margin-bottom:8px">'
                    '<div style="font-size:13px;font-weight:700;color:#92400e;margin-bottom:6px">'
                    '📋 Step 2 — Paste your Payment ID &amp; verify</div>'
                    '<div style="font-size:12px;color:#78350f">'
                    'After paying, copy the ID shown above and paste it here.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                _manual_pid = st.text_input(
                    "Payment ID",
                    placeholder="pay_XXXXXXXXXXXXXXXX",
                    label_visibility="collapsed",
                    key="manual_pay_id",
                )
                if st.button("✅ Verify & Credit Wallet", key="rzp_manual_verify",
                             type="primary", use_container_width=True):
                    if not _manual_pid.strip():
                        st.error("Paste your payment ID first.")
                    elif payment_already_used(_manual_pid.strip()):
                        st.error("This payment ID was already credited.")
                    else:
                        with st.spinner("Verifying with Razorpay…"):
                            try:
                                _pd = fetch_razorpay_payment(_manual_pid.strip())
                                if _pd.get("status") in ("captured", "authorized") and \
                                   _pd.get("order_id") == _rzp_order_id:
                                    _cr = _pd["amount"] / 100
                                    add_wallet_transaction(_wt_phone, _cr, "credit",
                                        f"Wallet top-up ₹{_cr:.0f}", _manual_pid.strip())
                                    st.session_state.pop("_rzp_order", None)
                                    st.session_state.pop("_rzp_order_ts", None)
                                    st.session_state.pop("_rzp_pending_amount", None)
                                    st.session_state["_rzp_success_msg"] = f"✅ ₹{_cr:.0f} added to your wallet!"
                                    st.rerun()
                                else:
                                    st.error(f"Payment not complete (status: {_pd.get('status')}). Try again.")
                            except Exception as _ve:
                                st.error(f"Verification error: {_ve}")

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                if st.button("✖ Cancel & go back", key="rzp_cancel_manual",
                             use_container_width=True):
                    st.session_state.pop("_rzp_order", None)
                    st.session_state.pop("_rzp_order_ts", None)
                    st.session_state.pop("_rzp_pending_amount", None)
                    st.rerun()

                st.stop()

            _wt_balance = get_wallet_balance(_wt_phone)

            # ── Hero balance card ────────────────────────────────────────
            st.markdown(
                f'<div class="wt-hero">'
                f'<div class="wt-hero-left">'
                f'  <div class="wt-hero-label">💳 Nivesh AI Wallet</div>'
                f'  <div class="wt-hero-val">₹{_wt_balance:,.2f}</div>'
                f'  <div class="wt-hero-sub">Available balance &nbsp;·&nbsp; '
                f'  Accepted across all Nivesh AI features</div>'
                f'</div>'
                f'<div class="wt-hero-icon">💰</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ── Top-up packs ─────────────────────────────────────────────
            st.markdown('<div class="wt-section-title">💸 Add Money</div>', unsafe_allow_html=True)
            st.markdown('<div class="wt-section-sub">Pay via UPI · Card · Net Banking · Wallets — powered by Razorpay</div>', unsafe_allow_html=True)

            _PACKS = [
                {"amount": 49,   "label": "Starter",  "feat": False, "badge": ""},
                {"amount": 99,   "label": "Basic",    "feat": False, "badge": ""},
                {"amount": 199,  "label": "Popular",  "feat": True,  "badge": "🔥 Most Popular"},
                {"amount": 499,  "label": "Pro",      "feat": False, "badge": ""},
                {"amount": 999,  "label": "Premium",  "feat": False, "badge": "⭐ Best Value"},
                {"amount": 1999, "label": "Elite",    "feat": False, "badge": ""},
            ]

            # ── Pack grid — 2 rows × 3 cols, each card fully self-contained ──
            for _row_packs in [_PACKS[:3], _PACKS[3:]]:
                _pcols = st.columns(3, gap="medium")
                for _i3, _pk in enumerate(_row_packs):
                    with _pcols[_i3]:
                        _is_feat  = _pk["feat"]
                        _bg       = "linear-gradient(135deg,#f0f0ff,#e9e4ff)" if _is_feat else "#fff"
                        _border   = "#6366f1" if _is_feat else "#e2e8f0"
                        _badge_html = (
                            f'<div style="position:absolute;top:0;left:50%;transform:translateX(-50%);'
                            f'background:#6366f1;color:#fff;font-size:10px;font-weight:700;'
                            f'border-radius:0 0 10px 10px;padding:3px 14px;white-space:nowrap">'
                            f'{_pk["badge"]}</div>'
                            if _pk["badge"] else ""
                        )
                        st.markdown(
                            f'<div style="background:{_bg};border:2px solid {_border};'
                            f'border-radius:16px;padding:{"28px" if _pk["badge"] else "20px"} 16px 16px;'
                            f'text-align:center;position:relative;margin-bottom:8px">'
                            f'{_badge_html}'
                            f'<div style="font-size:26px;font-weight:900;color:#1e293b;'
                            f'margin-top:{"8px" if _pk["badge"] else "0"}">'
                            f'₹{_pk["amount"]}</div>'
                            f'<div style="font-size:11px;color:#64748b;text-transform:uppercase;'
                            f'letter-spacing:.05em;margin-top:4px">{_pk["label"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            f"Add ₹{_pk['amount']}",
                            key=f"rzp_pack_{_pk['amount']}",
                            use_container_width=True,
                            type="primary" if _is_feat else "secondary",
                        ):
                            with st.spinner("Creating order…"):
                                try:
                                    _order = create_razorpay_order(float(_pk["amount"]))
                                    st.session_state["_rzp_pending_amount"] = float(_pk["amount"])
                                    st.session_state["_rzp_order"]          = _order
                                    st.session_state["_rzp_order_ts"]       = _time.time()
                                    st.rerun()
                                except Exception as _ez:
                                    st.error(f"Order failed: {_ez}")
                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            # ── Custom amount ────────────────────────────────────────────
            st.markdown('<div class="wt-custom-box">', unsafe_allow_html=True)
            st.markdown("**✏️ Enter a custom amount**")
            _cc1, _cc2 = st.columns([2, 1])
            with _cc1:
                _cust_amt = st.number_input(
                    "Amount (₹)", value=0.0, min_value=0.0, step=10.0, format="%.0f",
                    label_visibility="collapsed", placeholder="Enter amount e.g. 350",
                )
            with _cc2:
                _cust_lbl = f"Add ₹{int(_cust_amt)}" if _cust_amt >= 1 else "Add Money"
                if st.button(_cust_lbl, key="rzp_custom", use_container_width=True,
                             type="primary"):
                    if _cust_amt < 1:
                        st.error("Enter an amount (minimum ₹1)")
                    else:
                        with st.spinner("Creating order…"):
                            try:
                                _order = create_razorpay_order(float(_cust_amt))
                                st.session_state["_rzp_pending_amount"] = float(_cust_amt)
                                st.session_state["_rzp_order"]          = _order
                                st.session_state["_rzp_order_ts"]       = _time.time()
                                st.rerun()
                            except Exception as _ez:
                                st.error(f"Order failed: {_ez}")
            st.markdown('</div>', unsafe_allow_html=True)

            st.divider()

            # ── Transaction history ──────────────────────────────────────
            st.markdown('<div class="wt-section-title">📋 Transaction History</div>',
                        unsafe_allow_html=True)
            _txns = get_wallet_transactions(_wt_phone)
            if not _txns:
                st.markdown(
                    '<div style="text-align:center;padding:32px 16px;background:#f8fafc;'
                    'border-radius:14px;border:2px dashed #e2e8f0;color:#64748b;font-size:14px">'
                    '📭 No transactions yet — add money to get started!</div>',
                    unsafe_allow_html=True,
                )
            else:
                import datetime as _dt
                _txn_rows = ""
                for _tx in _txns:
                    _tx_amt  = float(_tx.get("amount", 0))
                    _tx_sign = "+" if _tx_amt >= 0 else ""
                    _tx_cls  = "wt-txn-credit" if _tx_amt >= 0 else "wt-txn-debit"
                    _tx_icon = "⬆️" if _tx_amt >= 0 else "⬇️"
                    _tx_desc = _tx.get("description", "Transaction")
                    _tx_ts   = _tx.get("created_at", 0)
                    _tx_time = (_dt.datetime.fromtimestamp(_tx_ts)
                                .strftime("%d %b %Y, %I:%M %p") if _tx_ts else "—")
                    _tx_pid  = _tx.get("razorpay_payment_id", "")
                    _pid_html = (f'&nbsp;·&nbsp;<code style="font-size:10px;color:#94a3b8">'
                                 f'{_tx_pid[:20]}</code>' if _tx_pid else "")
                    _txn_rows += (
                        f'<div class="wt-txn-row">'
                        f'<div style="display:flex;align-items:center;gap:12px">'
                        f'  <div style="width:36px;height:36px;border-radius:50%;'
                        f'       background:{"#f0fdf4" if _tx_amt>=0 else "#fef2f2"};'
                        f'       display:flex;align-items:center;justify-content:center;'
                        f'       font-size:16px;flex-shrink:0">{_tx_icon}</div>'
                        f'  <div>'
                        f'    <div class="wt-txn-desc">{_tx_desc}</div>'
                        f'    <div class="wt-txn-time">{_tx_time}{_pid_html}</div>'
                        f'  </div>'
                        f'</div>'
                        f'<div class="{_tx_cls}">{_tx_sign}₹{abs(_tx_amt):,.2f}</div>'
                        f'</div>'
                    )
                st.markdown(f'<div class="wt-txn-card">{_txn_rows}</div>',
                            unsafe_allow_html=True)

except Exception as e:
    st.error(f"❌ Error analysing {ticker}")
    st.exception(e)

st.divider()
st.caption("🤖 Nivesh AI v6 — India + Global News | Investment Calculator | Unified Consensus | 📚 Gyan Kendra | ⭐ Watchlist | 💼 Portfolio | 💳 Wallet | Data: Yahoo Finance + Google News")
st.caption("⚠️ Educational purposes only. Not financial advice. Always do your own research before investing.")