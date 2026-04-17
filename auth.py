# auth.py — WhatsApp OTP + Email OTP Login for Nivesh AI
# Flow (both methods):
#   1. User picks WhatsApp or Email tab
#   2. Enters phone / email → OTP sent
#   3. Enters OTP → verified
#   4. New user → registration form (name + optional other field)
#   5. Existing user → straight to dashboard

import os
import random
import time
import smtplib
import certifi
import requests
import streamlit as st
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from pymongo import MongoClient
from dotenv import load_dotenv
import json

# try:
#     from streamlit_cookies_controller import CookieController as _CookieController
#     _COOKIES_OK = True
# except ImportError:
#     _COOKIES_OK = False

# if _COOKIES_OK:
#     if "_nivesh_cookie_ctrl" not in st.session_state:
#         st.session_state["_nivesh_cookie_ctrl"] = _CookieController()



def _save_local(identifier, method):
    st.query_params["auth"] = json.dumps({
        "id": identifier,
        "method": method
    })

def _restore_local():
    try:
        data = json.loads(st.query_params.get("auth", "{}"))

        identifier = data.get("id")
        method = data.get("method")

        if not identifier:
            return False

        user = (
            _get_user_by_phone(identifier)
            if method == "whatsapp"
            else _get_user_by_email(identifier)
        )

        if user:
            st.session_state["wa_authenticated"] = True
            st.session_state["wa_user"] = user
            return True

    except:
        pass

    return False




load_dotenv()

# ── DB ──────────────────────────────────────────────────────────────────────
_MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb+srv://651hilarious_db_user:divyansh123@cluster0.7s9s79d.mongodb.net/?appName=Cluster0",
)
_client   = MongoClient(_MONGO_URI, tlsCAFile=certifi.where())
_db       = _client["nivesh_ai"]
users_col = _db["users"]

# ── WhatsApp (AiSensy) ───────────────────────────────────────────────────────
_WA_API_KEY  = os.getenv("WA_API_KEY", "")
_WA_TEMPLATE = os.getenv("WA_OTP_TEMPLATE", "ayood_login_template")
_WA_USERNAME = os.getenv("WA_USERNAME", "Layood Technologies")
_AISENSY_URL = "https://backend.aisensy.com/campaign/t1/api/v2"

# ── Email (Hostinger SMTP) ───────────────────────────────────────────────────
_EMAIL_SENDER   = os.getenv("EMAIL_SENDER",   "verify@divyanshjindal.com")
_EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
_SMTP_HOST      = "smtp.hostinger.com"
_SMTP_PORT      = 587

_OTP_TTL_SECS = 300  # 5 minutes

# ── Helpers ──────────────────────────────────────────────────────────────────
def _gen_otp() -> str:
    return str(random.randint(100000, 999999))


def _send_whatsapp_otp(phone: str, otp: str) -> bool:
    if not _WA_API_KEY:
        st.warning("WA_API_KEY not set — OTP shown below (dev mode).")
        st.info(f"DEV OTP: **{otp}**")
        return True

    payload = {
        "apiKey":       _WA_API_KEY,
        "campaignName": _WA_TEMPLATE,
        "destination":  phone,
        "userName":     _WA_USERNAME,
        "templateParams": [otp],
        "source":       "nivesh-ai-login",
        "media":        {},
        "buttons": [
            {
                "type":     "button",
                "sub_type": "url",
                "index":    0,
                "parameters": [{"type": "text", "text": otp}],
            }
        ],
        "carouselCards": [],
        "location":     {},
        "attributes":   {},
        "paramsFallbackValue": {"FirstName": otp},
    }
    try:
        resp = requests.post(
            _AISENSY_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        if resp.status_code == 200:
            return True
        st.error(f"WhatsApp API error {resp.status_code}: {resp.text}")
        return False
    except requests.RequestException as e:
        st.error(f"WhatsApp send failed: {e}")
        return False


def _send_email_otp(to_email: str, otp: str) -> bool:
    """Send OTP via Hostinger SMTP."""
    if not _EMAIL_PASSWORD:
        st.warning("EMAIL_PASSWORD not set — OTP shown below (dev mode).")
        st.info(f"DEV OTP: **{otp}**")
        return True

    subject = "Your Nivesh AI Login OTP"
    html_body = f"""
    <div style="font-family:Arial,sans-serif;max-width:480px;margin:0 auto;
                padding:32px;border-radius:12px;border:1px solid #e0e0e0;">
      <h2 style="color:#023e8a;margin:0 0 8px 0">📈 Nivesh AI</h2>
      <p style="color:#555;margin:0 0 24px 0">Stock Analysis & AI Insights</p>
      <p style="font-size:15px;color:#1a1a2e">Your one-time login OTP is:</p>
      <div style="font-size:36px;font-weight:800;letter-spacing:8px;
                  color:#023e8a;background:#e8f4fd;border-radius:10px;
                  padding:16px 24px;text-align:center;margin:16px 0;">
        {otp}
      </div>
      <p style="font-size:13px;color:#888">
        This OTP is valid for <b>5 minutes</b>.<br>
        Do not share it with anyone.<br><br>
        If you did not request this, ignore this email.
      </p>
      <hr style="border:none;border-top:1px solid #eee;margin:20px 0">
      <p style="font-size:11px;color:#aaa;text-align:center">
        Nivesh AI — Powered by Divyansh Jindal
      </p>
    </div>
    """
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = f"Nivesh AI <{_EMAIL_SENDER}>"
    msg["To"]      = to_email
    msg.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP(_SMTP_HOST, _SMTP_PORT, timeout=15) as server:
            server.ehlo()
            server.starttls()
            server.login(_EMAIL_SENDER, _EMAIL_PASSWORD)
            server.sendmail(_EMAIL_SENDER, to_email, msg.as_string())
        return True
    except smtplib.SMTPAuthenticationError:
        st.error("Email authentication failed. Check EMAIL_PASSWORD in .env")
        return False
    except Exception as e:
        st.error(f"Email send failed: {e}")
        return False


# ── Razorpay ────────────────────────────────────────────────────────────────
_RZP_KEY_ID     = os.getenv("RAZORPAY_KEY_ID",     "rzp_test_Se6HgTKcQAQvua")
_RZP_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "hkqHZfCR0DcaXBqmjrzcCtM6")

# ── Extra collections ────────────────────────────────────────────────────────
watchlist_col  = _db["watchlist"]
alerts_col     = _db["price_alerts"]
portfolio_col  = _db["portfolio"]
wallet_col     = _db["wallet_transactions"]

# ── DB helpers ───────────────────────────────────────────────────────────────
def _get_user_by_phone(phone: str):
    return users_col.find_one({"phone": phone})

def _get_user_by_email(email: str):
    return users_col.find_one({"email": email.lower()})

def has_accepted_disclaimer(user: dict) -> bool:
    """Check if user has previously accepted the disclaimer."""
    if not user:
        return False
    return bool(user.get("disclaimer_accepted"))

def update_user_name(new_name: str, phone: str = "", email: str = "") -> bool:
    """Update display name in MongoDB and return True on success."""
    new_name = new_name.strip()
    if not new_name:
        return False
    query = {}
    if phone:
        query["phone"] = phone
    elif email:
        query["email"] = email.lower()
    if not query:
        return False
    users_col.update_one(query, {"$set": {"name": new_name}})
    return True

def mark_disclaimer_accepted(user: dict):
    """Persist disclaimer acceptance to the user's MongoDB document."""
    if not user:
        return
    query = {}
    if user.get("phone"):
        query["phone"] = user["phone"]
    elif user.get("email"):
        query["email"] = user["email"]
    if query:
        users_col.update_one(query, {"$set": {"disclaimer_accepted": True}})

def _create_user(phone: str = "", name: str = "", email: str = ""):
    doc = {
        "phone":      phone,
        "name":       name,
        "email":      email.lower() if email else "",
        "created_at": time.time(),
    }
    users_col.insert_one(doc)
    return doc


# ── Watchlist ─────────────────────────────────────────────────────────────────
def add_to_watchlist(user_phone: str, ticker: str, company_name: str = ""):
    watchlist_col.update_one(
        {"user_phone": user_phone, "ticker": ticker},
        {"$set": {
            "user_phone":   user_phone,
            "ticker":       ticker,
            "company_name": company_name,
            "added_at":     time.time(),
        }},
        upsert=True,
    )

def remove_from_watchlist(user_phone: str, ticker: str):
    watchlist_col.delete_one({"user_phone": user_phone, "ticker": ticker})

def get_watchlist(user_phone: str) -> list:
    return list(watchlist_col.find(
        {"user_phone": user_phone},
        {"_id": 0, "ticker": 1, "company_name": 1, "added_at": 1},
    ).sort("added_at", -1))

def is_in_watchlist(user_phone: str, ticker: str) -> bool:
    return watchlist_col.find_one({"user_phone": user_phone, "ticker": ticker}) is not None


# ── Portfolio ─────────────────────────────────────────────────────────────────
def add_portfolio_item(user_phone: str, ticker: str, company_name: str,
                       buy_price: float, quantity: float) -> str:
    """Add a new buy lot. Returns inserted _id as string."""
    from bson import ObjectId
    doc = {
        "user_phone":   user_phone,
        "ticker":       ticker,
        "company_name": company_name,
        "buy_price":    buy_price,
        "quantity":     quantity,
        "invested":     round(buy_price * quantity, 2),
        "added_at":     time.time(),
    }
    result = portfolio_col.insert_one(doc)
    return str(result.inserted_id)

def get_portfolio(user_phone: str) -> list:
    from bson import ObjectId
    rows = list(portfolio_col.find(
        {"user_phone": user_phone},
        {"ticker": 1, "company_name": 1, "buy_price": 1,
         "quantity": 1, "invested": 1, "added_at": 1},
    ).sort("added_at", -1))
    for r in rows:
        r["_id"] = str(r["_id"])
    return rows

def remove_portfolio_item(item_id_str: str):
    from bson import ObjectId
    portfolio_col.delete_one({"_id": ObjectId(item_id_str)})

def update_portfolio_item(item_id_str: str, buy_price: float, quantity: float):
    from bson import ObjectId
    portfolio_col.update_one(
        {"_id": ObjectId(item_id_str)},
        {"$set": {
            "buy_price": buy_price,
            "quantity":  quantity,
            "invested":  round(buy_price * quantity, 2),
        }},
    )


# ── Wallet ────────────────────────────────────────────────────────────────────
def get_wallet_balance(user_phone: str) -> float:
    result = list(wallet_col.aggregate([
        {"$match": {"user_phone": user_phone}},
        {"$group": {"_id": None, "total": {"$sum": "$amount"}}},
    ]))
    return round(result[0]["total"], 2) if result else 0.0

def add_wallet_transaction(user_phone: str, amount: float, txn_type: str,
                           description: str, razorpay_payment_id: str = ""):
    """amount positive = credit, negative = debit."""
    wallet_col.insert_one({
        "user_phone":          user_phone,
        "amount":              round(amount, 2),
        "type":                txn_type,
        "description":         description,
        "razorpay_payment_id": razorpay_payment_id,
        "created_at":          time.time(),
    })

def get_wallet_transactions(user_phone: str, limit: int = 30) -> list:
    return list(wallet_col.find(
        {"user_phone": user_phone},
        {"_id": 0, "amount": 1, "type": 1, "description": 1,
         "razorpay_payment_id": 1, "created_at": 1},
    ).sort("created_at", -1).limit(limit))

def payment_already_used(razorpay_payment_id: str) -> bool:
    """Guard against double-crediting the same payment."""
    return wallet_col.find_one({"razorpay_payment_id": razorpay_payment_id}) is not None

def fetch_razorpay_payment(payment_id: str) -> dict:
    """Fetch payment details from Razorpay API to verify status manually."""
    import requests as _req
    resp = _req.get(
        f"https://api.razorpay.com/v1/payments/{payment_id}",
        auth=(_RZP_KEY_ID, _RZP_KEY_SECRET),
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


# ── Razorpay ──────────────────────────────────────────────────────────────────
def create_razorpay_order(amount_inr: float) -> dict:
    """Create Razorpay order. Returns order dict with at least 'id' key."""
    import requests as _req
    resp = _req.post(
        "https://api.razorpay.com/v1/orders",
        json={"amount": int(round(amount_inr * 100)), "currency": "INR",
              "receipt": f"nivesh_{int(time.time())}"},
        auth=(_RZP_KEY_ID, _RZP_KEY_SECRET),
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()

def verify_razorpay_payment(order_id: str, payment_id: str, signature: str) -> bool:
    import hmac, hashlib
    expected = hmac.new(
        _RZP_KEY_SECRET.encode(),
        f"{order_id}|{payment_id}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


# ── Price Alerts ──────────────────────────────────────────────────────────────
def add_price_alert(user_phone: str, ticker: str, target_price: float,
                    direction: str, email: str, company_name: str = ""):
    """direction: 'above' (alert when price ≥ target) or 'below' (≤ target)."""
    alerts_col.insert_one({
        "user_phone":   user_phone,
        "ticker":       ticker,
        "company_name": company_name,
        "target_price": target_price,
        "direction":    direction,
        "email":        email,
        "created_at":   time.time(),
        "triggered":    False,
    })

def get_price_alerts(user_phone: str, ticker: str = None) -> list:
    from bson import ObjectId
    query = {"user_phone": user_phone, "triggered": False}
    if ticker:
        query["ticker"] = ticker
    rows = list(alerts_col.find(
        query,
        {"ticker": 1, "company_name": 1, "target_price": 1,
         "direction": 1, "email": 1, "created_at": 1},
    ).sort("created_at", -1))
    for r in rows:
        r["_id"] = str(r["_id"])
    return rows

def remove_price_alert(alert_id_str: str):
    from bson import ObjectId
    alerts_col.delete_one({"_id": ObjectId(alert_id_str)})

def check_and_fire_alerts(ticker: str, current_price: float) -> list:
    """Mark matching alerts as triggered and return their docs for email sending."""
    from bson import ObjectId
    fired = []
    for alert in alerts_col.find({"ticker": ticker, "triggered": False}):
        hit = (
            (alert["direction"] == "above" and current_price >= alert["target_price"]) or
            (alert["direction"] == "below" and current_price <= alert["target_price"])
        )
        if hit:
            alerts_col.update_one(
                {"_id": alert["_id"]},
                {"$set": {"triggered": True, "triggered_at": time.time(),
                           "triggered_price": current_price}},
            )
            alert["_id"] = str(alert["_id"])
            fired.append(alert)
    return fired


def send_alert_email(alert: dict, current_price: float) -> bool:
    """Send a price-alert triggered email."""
    to_email = alert.get("email", "")
    if not to_email or not _EMAIL_PASSWORD:
        return False
    ticker  = alert["ticker"]
    target  = alert["target_price"]
    dirword = "risen above" if alert["direction"] == "above" else "fallen below"
    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:480px;margin:0 auto;
                padding:32px;border-radius:12px;border:1px solid #e0e0e0;">
      <h2 style="color:#023e8a;margin:0 0 8px 0">📈 Nivesh AI — Price Alert Triggered!</h2>
      <p style="font-size:15px;color:#1a1a2e">
        Your alert for <b>{ticker}</b> has been triggered.
      </p>
      <div style="background:#e8f4fd;border-radius:10px;padding:16px 20px;margin:16px 0;">
        <div style="font-size:13px;color:#0077b6">Stock</div>
        <div style="font-size:22px;font-weight:700;color:#023e8a">{ticker}</div>
        <div style="font-size:13px;color:#0077b6;margin-top:12px">Current Price</div>
        <div style="font-size:22px;font-weight:700;color:#1b9e4b">₹{current_price:,.2f}</div>
        <div style="font-size:13px;color:#555;margin-top:8px">
          Price has <b>{dirword}</b> your target of <b>₹{target:,.2f}</b>
        </div>
      </div>
      <p style="font-size:13px;color:#888">
        This alert has been marked as done. Set a new alert in Nivesh AI if needed.<br><br>
        ⚠️ This is not investment advice. Always do your own research.
      </p>
      <hr style="border:none;border-top:1px solid #eee;margin:20px 0">
      <p style="font-size:11px;color:#aaa;text-align:center">
        Nivesh AI — Powered by Divyansh Jindal
      </p>
    </div>
    """
    subject = f"🔔 Nivesh AI Alert: {ticker} price {dirword} ₹{target:,.2f}"
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = f"Nivesh AI <{_EMAIL_SENDER}>"
    msg["To"]      = to_email
    msg.attach(MIMEText(html, "html"))
    try:
        with smtplib.SMTP(_SMTP_HOST, _SMTP_PORT, timeout=15) as server:
            server.ehlo(); server.starttls()
            server.login(_EMAIL_SENDER, _EMAIL_PASSWORD)
            server.sendmail(_EMAIL_SENDER, to_email, msg.as_string())
        return True
    except Exception:
        return False


# ── Session-state keys ────────────────────────────────────────────────────────
_KEY_AUTHENTICATED = "wa_authenticated"
_KEY_USER          = "wa_user"
_KEY_OTP           = "wa_otp"
_KEY_OTP_SENT_AT   = "wa_otp_sent_at"
_KEY_PHONE         = "wa_phone"
_KEY_STEP          = "wa_step"      # "phone" | "otp" | "register"
_KEY_METHOD        = "auth_method"  # "whatsapp" | "email"
_KEY_EMAIL         = "auth_email"


# _COOKIE_NAME = "nivesh_session"


# def _cookie_ctrl():
#     """Return the CookieController rendered at the top of app.py each render."""
#     return st.session_state.get("_nivesh_cookie_ctrl")


# def _save_session_cookie(identifier: str, method: str):
#     """Persist login to browser cookie so refresh doesn't log out."""
#     ctrl = _cookie_ctrl()
#     if ctrl is None:
#         return
#     try:
#         ctrl.set(_COOKIE_NAME, f"{method}:{identifier}")
#     except Exception:
#         pass



# def _clear_session_cookie():
#     ctrl = _cookie_ctrl()
#     if ctrl is None:
#         return
#     try:
#         ctrl.remove(_COOKIE_NAME)
#     except Exception:
#         pass



# def _restore_from_cookie():
#     """Try to restore authentication state from browser cookie."""
#     ctrl = _cookie_ctrl()
#     if ctrl is None:
    #     return False
    # try:
    #     val = ctrl.get(_COOKIE_NAME)
    #     if not val:
    #         return False
    #     method, identifier = val.split(":", 1)
    #     user = (
    #         _get_user_by_phone(identifier)
    #         if method == "whatsapp"
    #         else _get_user_by_email(identifier)
    #     )
    #     if user:
    #         st.session_state[_KEY_AUTHENTICATED] = True
    #         st.session_state[_KEY_USER]          = user
    #         st.session_state[_KEY_METHOD]        = method
    #         if method == "whatsapp":
    #             st.session_state[_KEY_PHONE] = identifier
    #         else:
    #             st.session_state[_KEY_EMAIL] = identifier
    #         return True
    # except Exception:
    #     pass
    # return False


def _init_session():
    defaults = {
        _KEY_AUTHENTICATED: False,
        _KEY_USER:          None,
        _KEY_OTP:           None,
        _KEY_OTP_SENT_AT:   None,
        _KEY_PHONE:         "",
        _KEY_EMAIL:         "",
        _KEY_STEP:          "input",
        _KEY_METHOD:        "whatsapp",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Restore from cookie if not already authenticated
    # if not st.session_state[_KEY_AUTHENTICATED]:
    #     _restore_from_cookie()
    if not st.session_state[_KEY_AUTHENTICATED]:
        _restore_local()

def is_authenticated() -> bool:
    _init_session()
    return st.session_state[_KEY_AUTHENTICATED]


# def logout():
#     # _clear_session_cookie()
#     for k in [_KEY_AUTHENTICATED, _KEY_USER, _KEY_OTP,
#                _KEY_OTP_SENT_AT, _KEY_PHONE, _KEY_EMAIL,
#                _KEY_STEP, _KEY_METHOD]:
#         if k in st.session_state:
#             del st.session_state[k]
#     st.rerun()
def logout():
    # 🧹 Clear session
    for k in [_KEY_AUTHENTICATED, _KEY_USER, _KEY_OTP,
               _KEY_OTP_SENT_AT, _KEY_PHONE, _KEY_EMAIL,
               _KEY_STEP, _KEY_METHOD]:
        if k in st.session_state:
            del st.session_state[k]

    # 🔥 IMPORTANT: clear URL auth (main fix)
    if "auth" in st.query_params:
        del st.query_params["auth"]

    st.rerun()


# ── Shared OTP step ───────────────────────────────────────────────────────────
def _otp_step(identifier: str, method: str):
    """Render OTP entry + verify for both methods. identifier = phone or email."""
    if method == "whatsapp":
        st.info(f"OTP sent to WhatsApp **+91-{identifier}**")
    else:
        st.info(f"OTP sent to **{identifier}**")

    elapsed   = time.time() - (st.session_state[_KEY_OTP_SENT_AT] or 0)
    remaining = int(_OTP_TTL_SECS - elapsed)

    if remaining <= 0:
        st.error("OTP expired. Please start again.")
        if st.button("Start again", key="otp_expired_back"):
            st.session_state[_KEY_STEP] = "input"
            st.rerun()
        return

    st.caption(f"OTP valid for {remaining // 60}m {remaining % 60}s")

    with st.form("otp_form"):
        entered = st.text_input("Enter 6-digit OTP", max_chars=6, placeholder="••••••")
        col_v, col_r = st.columns(2)
        with col_v:
            verify = st.form_submit_button("Verify ✓", use_container_width=True)
        with col_r:
            resend = st.form_submit_button("Resend OTP", use_container_width=True)

    if resend:
        new_otp = _gen_otp()
        sent = (
            _send_whatsapp_otp(identifier, new_otp)
            if method == "whatsapp"
            else _send_email_otp(identifier, new_otp)
        )
        if sent:
            st.session_state[_KEY_OTP]         = new_otp
            st.session_state[_KEY_OTP_SENT_AT] = time.time()
            st.success("New OTP sent!")
            st.rerun()

    if verify:
        if entered.strip() == st.session_state[_KEY_OTP]:
            # OTP correct — find existing user
            user = (
                _get_user_by_phone(identifier)
                if method == "whatsapp"
                else _get_user_by_email(identifier)
            )
            if user:
                st.session_state[_KEY_AUTHENTICATED] = True
                st.session_state[_KEY_USER]          = user
                st.session_state[_KEY_STEP]          = "input"
                # _save_session_cookie(identifier, method)
                _save_local(identifier, method)
                st.success(f"Welcome back, {user['name']}!")
                time.sleep(1)
                st.rerun()
            else:
                st.session_state[_KEY_STEP] = "register"
                st.rerun()
        else:
            st.error("Incorrect OTP. Please try again.")

    st.markdown("---")
    back_label = "← Change number" if method == "whatsapp" else "← Change email"
    if st.button(back_label, key="otp_back"):
        st.session_state[_KEY_STEP] = "input"
        st.rerun()


# ── Registration step (shared) ────────────────────────────────────────────────
def _register_step(method: str):
    identifier = (
        st.session_state[_KEY_PHONE]
        if method == "whatsapp"
        else st.session_state[_KEY_EMAIL]
    )
    st.success("Verified! Complete your profile to continue.")

    with st.form("register_form"):
        name = st.text_input("Full Name *", placeholder="Enter Name")
        if method == "whatsapp":
            email = st.text_input("Email (optional)", placeholder="Enter Email")
            phone = identifier
        else:
            phone = st.text_input("WhatsApp Number (optional)", placeholder="Enter number")
            email = identifier
        done = st.form_submit_button("Create Account →", use_container_width=True)

    if done:
        name = name.strip()
        if not name:
            st.error("Name is required.")
        else:
            user = _create_user(
                phone=phone.strip() if phone else "",
                name=name,
                email=email.strip() if email else "",
            )
            st.session_state[_KEY_AUTHENTICATED] = True
            st.session_state[_KEY_USER]          = user
            st.session_state[_KEY_STEP]          = "input"
            # _save_session_cookie(identifier, method)
            _save_local(identifier, method)
            st.success(f"Welcome to Nivesh AI, {name}!")
            time.sleep(1)
            st.rerun()


# ── Main auth page ────────────────────────────────────────────────────────────
def show_auth_page():
    """Render the full login / signup page."""
    _init_session()

    st.markdown("""
    <style>
    .auth-title {
        font-size: 2rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 4px;
        color: #000;
    }
    .auth-sub {
        text-align: center;
        color: #888;
        margin-bottom: 20px;
        font-size: 0.95rem;
    }
    </style>
    """, unsafe_allow_html=True)

    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown('<div class="auth-title">📈 Nivesh AI</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-sub">Stock Analysis & AI Insights</div>',
                    unsafe_allow_html=True)

        # ── Method tabs ──────────────────────────────────────────────────────
        tab_wa, tab_em = st.tabs(["📱 WhatsApp OTP", "✉️ Email OTP"])

        # Each tab reads the step ONLY when its method is active.
        # This prevents one tab's render from resetting the other's flow.
        _active_method = st.session_state[_KEY_METHOD]
        _active_step   = st.session_state[_KEY_STEP]

        # ══ WhatsApp tab ═════════════════════════════════════════════════════
        with tab_wa:
            # If currently in email flow, this tab shows a fresh input form
            _wa_step = _active_step if _active_method == "whatsapp" else "input"

            if _wa_step == "input":
                with st.form("wa_phone_form"):
                    phone = st.text_input(
                        "WhatsApp Number",
                        placeholder="Enter Number",
                        help="10-digit Indian mobile number. +91 added automatically.",
                    )
                    submitted = st.form_submit_button(
                        "Send OTP via WhatsApp →", use_container_width=True
                    )
                if submitted:
                    phone = phone.strip().replace(" ", "").replace("-", "")
                    if len(phone) != 10 or not phone.isdigit():
                        st.error("Enter a valid 10-digit mobile number.")
                    else:
                        otp = _gen_otp()
                        if _send_whatsapp_otp(phone, otp):
                            st.session_state[_KEY_PHONE]       = phone
                            st.session_state[_KEY_OTP]         = otp
                            st.session_state[_KEY_OTP_SENT_AT] = time.time()
                            st.session_state[_KEY_STEP]        = "otp"
                            st.session_state[_KEY_METHOD]      = "whatsapp"
                            st.success(f"OTP sent to WhatsApp +91-{phone}")
                            st.rerun()

            elif _wa_step == "otp":
                _otp_step(st.session_state[_KEY_PHONE], "whatsapp")

            elif _wa_step == "register":
                _register_step("whatsapp")

        # ══ Email tab ════════════════════════════════════════════════════════
        with tab_em:
            # If currently in whatsapp flow, this tab shows a fresh input form
            _em_step = _active_step if _active_method == "email" else "input"

            if _em_step == "input":
                with st.form("em_email_form"):
                    email_input = st.text_input(
                        "Email Address",
                        placeholder="Enter Email",
                        help="OTP will be sent to this email address.",
                    )
                    submitted = st.form_submit_button(
                        "Send OTP via Email →", use_container_width=True
                    )
                if submitted:
                    email_input = email_input.strip().lower()
                    if "@" not in email_input or "." not in email_input.split("@")[-1]:
                        st.error("Enter a valid email address.")
                    else:
                        otp = _gen_otp()
                        if _send_email_otp(email_input, otp):
                            st.session_state[_KEY_EMAIL]       = email_input
                            st.session_state[_KEY_OTP]         = otp
                            st.session_state[_KEY_OTP_SENT_AT] = time.time()
                            st.session_state[_KEY_STEP]        = "otp"
                            st.session_state[_KEY_METHOD]      = "email"
                            st.success(f"OTP sent to **{email_input}**")
                            st.rerun()

            elif _em_step == "otp":
                _otp_step(st.session_state[_KEY_EMAIL], "email")

            elif _em_step == "register":
                _register_step("email")
