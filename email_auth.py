"""Passwordless email sign-in with persistent challenges and shared rate limits."""

import hashlib
import hmac
import re
import secrets
import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import formataddr

import flask
import flask_login

blueprint = flask.Blueprint('email_auth', __name__)
CODE_LIFETIME = 600
MAX_ATTEMPTS = 5


def normalize_email(value):
    """Validate a plain email address and normalize it for ownership lookup."""
    value = value.strip().lower()
    if len(value) > 254 or value.count('@') != 1:
        raise ValueError('Enter a valid email address.')
    local, domain = value.split('@')
    labels = domain.split('.')
    valid_local = re.fullmatch(r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}", local)
    valid_domain = len(labels) >= 2 and all(
        re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label) for label in labels)
    if not valid_local or local.startswith('.') or local.endswith('.') or '..' in local or not valid_domain:
        raise ValueError('Enter a valid email address.')
    return value


def validate_config(config):
    """Require the SMTP settings used by Genomics2Go before enabling email login."""
    for key in ('EMAIL_SERVER', 'EMAIL_FROM', 'EMAIL_SENDER', 'EMAIL_PASSWORD'):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError('Email authentication requires ' + key)
    normalize_email(config['EMAIL_FROM'])
    port = config.get('EMAIL_PORT', 465)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('EMAIL_PORT must be a valid SMTP TLS port')


def init_app(app, database, user_lookup):
    """Register sign-in routes using the application's existing identity store."""
    app.extensions['email_auth'] = {'database': database, 'user_lookup': user_lookup}
    app.register_blueprint(blueprint)


def connection():
    """Open additive auth tables without altering existing users or datasets."""
    con = flask.current_app.extensions['email_auth']['database']()
    con.execute('''CREATE TABLE IF NOT EXISTS email_challenge (
        id TEXT PRIMARY KEY, email TEXT NOT NULL, code_hash TEXT NOT NULL,
        created INTEGER NOT NULL, expires INTEGER NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0, used INTEGER NOT NULL DEFAULT 0)''')
    con.execute('''CREATE TABLE IF NOT EXISTS email_rate (
        scope TEXT NOT NULL, key TEXT NOT NULL, started INTEGER NOT NULL,
        count INTEGER NOT NULL, PRIMARY KEY (scope, key))''')
    con.commit()
    return con


def digest(value):
    """Key hashes so neither short codes nor rate keys can be guessed offline."""
    key = flask.current_app.secret_key
    if isinstance(key, str):
        key = key.encode('utf-8')
    return hmac.new(key, value.encode('utf-8'), hashlib.sha256).hexdigest()


def hit_limits(con, limits, now):
    """Apply rate limits inside the caller's SQLite write transaction."""
    rows = []
    for scope, key, duration, maximum in limits:
        key = digest(scope + '\0' + key)
        row = con.execute('SELECT started, count FROM email_rate WHERE scope = ? AND key = ?',
                          (scope, key)).fetchone()
        started, count = row if row and now < row[0] + duration else (now, 0)
        if count >= maximum:
            return False
        rows.append((scope, key, started, count + 1))
    con.executemany('INSERT OR REPLACE INTO email_rate VALUES (?, ?, ?, ?)', rows)
    return True


def issue_code(email, address):
    """Reserve a challenge and throttle sends across workers and browser sessions."""
    now = int(time.time())
    identifier = secrets.token_urlsafe(32)
    code = f'{secrets.randbelow(1000000):06d}'
    con = connection()
    try:
        with con:
            con.execute('BEGIN IMMEDIATE')
            con.execute('DELETE FROM email_challenge WHERE expires < ?', (now,))
            con.execute('DELETE FROM email_rate WHERE started < ?', (now - 3600,))
            limits = [('cooldown', email, 60, 1), ('email', email, 3600, 5),
                      ('send_ip', address, 3600, 20), ('global', 'all', 3600, 100)]
            if not hit_limits(con, limits, now):
                return None
            con.execute('UPDATE email_challenge SET used = 1 WHERE email = ?', (email,))
            con.execute('INSERT INTO email_challenge (id, email, code_hash, created, expires) VALUES (?, ?, ?, ?, ?)',
                        (identifier, email, digest(identifier + '\0' + email + '\0' + code), now, now + CODE_LIFETIME))
        return identifier, code
    finally:
        con.close()


def consume_code(identifier, code, address):
    """Consume a code once, including persistent limits on incorrect attempts."""
    now = int(time.time())
    con = connection()
    try:
        with con:
            con.execute('BEGIN IMMEDIATE')
            if not hit_limits(con, [('verify_ip', address, 900, 30)], now):
                return None, 429
            row = con.execute('SELECT email, code_hash, expires, attempts, used FROM email_challenge WHERE id = ?',
                              (identifier,)).fetchone()
            if row is None or row[4] or row[2] <= now or row[3] >= MAX_ATTEMPTS:
                return None, 400
            hashed = digest(identifier + '\0' + row[0] + '\0' + code)
            valid = bool(re.fullmatch(r'[0-9]{6}', code)) and hmac.compare_digest(hashed, row[1])
            con.execute('UPDATE email_challenge SET attempts = attempts + 1, used = ? WHERE id = ?',
                        (int(valid or row[3] + 1 >= MAX_ATTEMPTS), identifier))
            return (row[0], 200) if valid else (None, 400)
    finally:
        con.close()


def send_code(email, code):
    """Send one plain-text message through authenticated, certificate-checked SMTP TLS."""
    config = flask.current_app.config
    message = EmailMessage()
    message['From'] = formataddr(('Dovex', config['EMAIL_FROM']))
    message['To'] = email
    message['Subject'] = 'Your Dovex sign-in code'
    message.set_content(f'Your Dovex sign-in code is: {code}\n\n'
                        'This code expires in 10 minutes and can be used once.\n'
                        'If you did not request it, you can ignore this email.\n')
    with smtplib.SMTP_SSL(config['EMAIL_SERVER'], config.get('EMAIL_PORT', 465),
                          timeout=10, context=ssl.create_default_context()) as server:
        server.login(config['EMAIL_SENDER'], config['EMAIL_PASSWORD'])
        server.send_message(message)


def require_email_mode():
    """Never enable email login in local or OAuth modes by visiting a route."""
    if flask.current_app.config.get('AUTH') != 'email':
        flask.abort(404)


@blueprint.route('/login', methods=['GET', 'POST'])
def request_code():
    """Request a code without revealing whether an account already exists."""
    require_email_mode()
    if flask_login.current_user.is_authenticated:
        return flask.redirect(flask.url_for('main'))
    if flask.request.method == 'GET':
        return flask.render_template('login.html', verifying=False)
    try:
        email = normalize_email(flask.request.form.get('email', ''))
    except ValueError:
        return flask.render_template('login.html', verifying=False, error='Enter a valid email address.'), 400
    result = issue_code(email, flask.request.remote_addr or 'unknown')
    if result is None:
        return flask.render_template('login.html', verifying=False,
                                     error='Too many requests. Please wait before requesting another code.'), 429
    identifier, code = result
    try:
        send_code(email, code)
    except Exception as error:
        # SMTP responses may contain addresses or secrets; log only the exception class.
        flask.current_app.logger.error('Sign-in email delivery failed (%s)', type(error).__name__)
        con = connection()
        try:
            with con:
                con.execute('UPDATE email_challenge SET used = 1 WHERE id = ?', (identifier,))
        finally:
            con.close()
        return flask.render_template('login.html', verifying=False,
                                     error='Could not send a code. Please try again shortly.'), 503
    flask.session['email_challenge'] = identifier
    return flask.redirect(flask.url_for('email_auth.verify_code'), code=303)


@blueprint.route('/login/verify', methods=['GET', 'POST'])
def verify_code():
    """Verify mailbox access, retain existing email ownership, and start a clean session."""
    require_email_mode()
    if flask_login.current_user.is_authenticated:
        return flask.redirect(flask.url_for('main'))
    identifier = flask.session.get('email_challenge')
    if not identifier:
        return flask.redirect(flask.url_for('email_auth.request_code'))
    if flask.request.method == 'GET':
        return flask.render_template('login.html', verifying=True)
    email, status = consume_code(identifier, flask.request.form.get('code', ''), flask.request.remote_addr or 'unknown')
    if email is None:
        error = 'Invalid or expired code. Try again or request a new code.'
        if status == 429:
            error = 'Too many attempts. Please wait before trying again.'
        return flask.render_template('login.html', verifying=True, error=error), status
    con = connection()
    try:
        existing = con.execute('SELECT email FROM users WHERE email = ? COLLATE NOCASE', (email,)).fetchall()
    finally:
        con.close()
    if len(existing) > 1:
        flask.current_app.logger.error('Ambiguous email ownership during sign-in')
        flask.abort(409, 'Account needs administrator assistance.')
    owner = existing[0][0] if existing else email
    user = flask.current_app.extensions['email_auth']['user_lookup'](owner)
    flask.session.clear()
    flask_login.login_user(user)
    return flask.redirect(flask.url_for('uploads'), code=303)
