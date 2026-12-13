"""Email-code authentication regressions with isolated storage and captured mail."""

import io
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import flask
import pytest

import email_auth
import main
from email_auth import send_code as smtp_send_code


@pytest.fixture
def email_app(app_storage, monkeypatch):
    """Enable email mode without contacting any real mail server."""
    settings = {'AUTH': 'email', 'EMAIL_SERVER': 'smtp.example.test', 'EMAIL_PORT': 465,
                'EMAIL_FROM': 'dovex@example.test', 'EMAIL_SENDER': 'synthetic-user', 'EMAIL_PASSWORD': 'synthetic-secret'}
    for key, value in settings.items():
        monkeypatch.setitem(main.app.config, key, value)
    outbox = []
    monkeypatch.setattr(email_auth, 'send_code', lambda email, code: outbox.append((email, code)))
    return outbox


def csrf(client, route='/login'):
    """Obtain a real signed CSRF token from the form."""
    html = client.get(route).get_data(as_text=True)
    return re.search(r'name="csrf_token" value="([^"]+)"', html)[1]


def request(client, email='owner@example.test', **kwargs):
    return client.post('/login', data={'email': email, 'csrf_token': csrf(client)}, **kwargs)


def verify(client, code, **kwargs):
    return client.post('/login/verify', data={'code': code, 'csrf_token': csrf(client, '/login/verify')}, **kwargs)


def challenge(client):
    with client.session_transaction() as session:
        return session['email_challenge']


def test_email_mode_does_not_need_oauth(email_app):
    app = flask.Flask('email-config')
    app.config.update(main.app.config)
    app.config.update(SECRET_KEY='x' * 40, OAUTH2_PROVIDERS={}, SESSION_COOKIE_SECURE=False)
    main.secure_config(app)
    assert app.config['SESSION_COOKIE_SECURE']
    client = main.app.test_client()
    assert b'href="/login"' in client.get('/').data
    assert client.get('/authorize/google').status_code == 404
    assert client.get('/callback/google').status_code == 404
    assert client.get('/data/iris.data').status_code == 200
    assert client.get('/explore/iris.data').status_code == 200


@pytest.mark.parametrize('field', ['EMAIL_SERVER', 'EMAIL_FROM', 'EMAIL_SENDER', 'EMAIL_PASSWORD'])
def test_missing_smtp_configuration_fails_closed(email_app, field):
    app = flask.Flask('missing-mail-setting')
    app.config.update(main.app.config)
    app.config.update(SECRET_KEY='x' * 40)
    app.config[field] = ''
    with pytest.raises(ValueError):
        main.secure_config(app)


@pytest.mark.parametrize('address', ['invalid', 'a@@b.com', 'a\r\nBcc:other@example.test',
                                     'Name <a@example.test>', '.a@example.test', 'a..b@example.test',
                                     'a@-example.test', 'a@localhost', 'a@ex ample.test', 'a' * 65 + '@example.test'])
def test_invalid_email_does_not_send(email_app, address):
    client = main.app.test_client()
    assert request(client, address).status_code == 400
    assert not email_app


@pytest.mark.parametrize('route,form', [('/login', {'email': 'owner@example.test'}), ('/login/verify', {'code': '123456'})])
@pytest.mark.parametrize('token', [None, 'invalid'])
def test_login_forms_require_csrf(email_app, route, form, token):
    client = main.app.test_client()
    if token:
        form = {**form, 'csrf_token': token}
    assert client.post(route, data=form).status_code == 400
    assert not email_app


def test_verified_email_keeps_existing_upload_ownership(email_app, app_storage):
    with main.create_database() as con:
        con.execute('INSERT INTO dataset VALUES (?, ?, ?, ?, ?)',
                    ('legacy.csv', 'owner@example.test', 'Existing Google upload', '', 8))
    (app_storage / 'legacy.csv').write_text('A,B\n1,2\n')
    client = main.app.test_client()
    assert request(client, ' OWNER@Example.Test ').status_code == 303
    assert email_app[0][0] == 'owner@example.test'
    with client.session_transaction() as session:
        assert '_user_id' not in session
        assert email_app[0][1] not in str(dict(session))
    assert verify(client, email_app[0][1]).status_code == 303
    with client.session_transaction() as session:
        assert session['_user_id'] == 'owner@example.test'
        assert 'email_challenge' not in session
    assert b'Existing Google upload' in client.get('/uploads').data
    token = csrf(client, '/')
    response = client.post('/', data={
        'title': 'Email upload', 'csrf_token': token, 'file': (io.BytesIO(b'A,B\n1,2\n'), 'new.csv'),
    })
    filename = response.location.rsplit('/', 1)[1]
    assert client.post('/delete/' + filename, data={'csrf_token': token}).status_code == 303
    assert client.post('/logout', data={'csrf_token': token}).status_code == 302
    # The same email can recover management access from another browser.
    with mock.patch.object(email_auth.time, 'time', return_value=time.time() + 61):
        other_browser = main.app.test_client()
        assert request(other_browser).status_code == 303
        assert verify(other_browser, email_app[-1][1]).status_code == 303
        assert b'Existing Google upload' in other_browser.get('/uploads').data


def test_new_user_created_only_after_verification(email_app):
    client = main.app.test_client()
    assert request(client, 'new@example.test').status_code == 303
    with main.create_database() as con:
        assert con.execute('SELECT 1 FROM users WHERE email = ?', ('new@example.test',)).fetchone() is None
    assert verify(client, email_app[-1][1]).status_code == 303
    with main.create_database() as con:
        assert con.execute('SELECT 1 FROM users WHERE email = ?', ('new@example.test',)).fetchone()


def test_case_preserves_legacy_identity(email_app):
    with main.create_database() as con:
        con.execute('INSERT INTO users VALUES (?)', ('Legacy@Example.Test',))
    client = main.app.test_client()
    request(client, 'legacy@example.test')
    assert verify(client, email_app[-1][1]).status_code == 303
    with client.session_transaction() as session:
        assert session['_user_id'] == 'Legacy@Example.Test'


def test_ambiguous_case_does_not_merge_accounts(email_app):
    with main.create_database() as con:
        con.executemany('INSERT INTO users VALUES (?)', [('Legacy@Example.Test',), ('legacy@example.test',)])
    client = main.app.test_client()
    request(client, 'legacy@example.test')
    assert verify(client, email_app[-1][1]).status_code == 409
    with client.session_transaction() as session:
        assert '_user_id' not in session


def test_stored_challenge_has_no_plaintext_code(email_app):
    client = main.app.test_client()
    request(client)
    with main.app.app_context():
        con = email_auth.connection()
        row = con.execute('SELECT code_hash FROM email_challenge WHERE id = ?', (challenge(client),)).fetchone()
        con.close()
        assert len(row[0]) == 64
        assert row[0] != email_app[-1][1]
        assert row[0] != __import__('hashlib').sha256(email_app[-1][1].encode()).hexdigest()


def test_wrong_codes_lock_challenge_and_new_cookie_cannot_reset_it(email_app):
    client = main.app.test_client()
    request(client)
    identifier = challenge(client)
    wrong = '000000' if email_app[-1][1] != '000000' else '111111'
    for _ in range(5):
        assert verify(client, wrong).status_code == 400
    another = main.app.test_client()
    with another.session_transaction() as session:
        session['email_challenge'] = identifier
    assert verify(another, email_app[-1][1]).status_code == 400


def test_code_is_bound_to_requesting_browser(email_app):
    first = main.app.test_client()
    request(first)
    second = main.app.test_client()
    assert second.post('/login/verify', data={'csrf_token': csrf(second), 'code': email_app[-1][1]}).status_code == 302
    with second.session_transaction() as session:
        assert '_user_id' not in session


def test_expired_code_rejected(email_app):
    client = main.app.test_client()
    request(client)
    with mock.patch.object(email_auth.time, 'time', return_value=time.time() + 601):
        assert verify(client, email_app[-1][1]).status_code == 400


def test_code_single_use_even_under_concurrency(email_app):
    client = main.app.test_client()
    request(client)
    identifier = challenge(client)
    code = email_app[-1][1]

    def consume(_):
        with main.app.app_context():
            return email_auth.consume_code(identifier, code, '127.0.0.1')[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(consume, range(2))) == [200, 400]


def test_resend_invalidates_previous_code(email_app):
    client = main.app.test_client()
    request(client)
    old_id = challenge(client)
    old_code = email_app[-1][1]
    with mock.patch.object(email_auth.time, 'time', return_value=time.time() + 61):
        assert request(client).status_code == 303
        with main.app.app_context():
            assert email_auth.consume_code(old_id, old_code, '127.0.0.1')[1] == 400
        assert verify(client, email_app[-1][1]).status_code == 303


def test_cooldown_and_email_limits_survive_new_sessions_and_addresses(email_app):
    now = int(time.time())
    with main.app.app_context(), mock.patch.object(email_auth.time, 'time', return_value=now) as clock:
        assert email_auth.issue_code('owner@example.test', 'one')
        assert email_auth.issue_code('owner@example.test', 'two') is None
        for index in range(1, 5):
            clock.return_value = now + index * 61
            assert email_auth.issue_code('owner@example.test', str(index))
        clock.return_value = now + 305
        assert email_auth.issue_code('owner@example.test', 'another') is None
        clock.return_value = now + 3601
        assert email_auth.issue_code('owner@example.test', 'another')


def test_per_address_and_global_send_limits(email_app):
    with main.app.app_context():
        for index in range(20):
            assert email_auth.issue_code(f'a{index}@example.test', 'one')
        assert email_auth.issue_code('blocked@example.test', 'one') is None
        for index in range(20, 100):
            assert email_auth.issue_code(f'a{index}@example.test', str(index))
        assert email_auth.issue_code('global@example.test', 'fresh') is None


def test_verification_address_limit(email_app):
    with main.app.app_context():
        for _ in range(30):
            assert email_auth.consume_code('missing', '123456', 'one')[1] == 400
        assert email_auth.consume_code('missing', '123456', 'one')[1] == 429


def test_spoofed_forwarded_header_does_not_bypass_send_limit(email_app):
    for index in range(20):
        client = main.app.test_client()
        assert request(client, f'a{index}@example.test', headers={'X-Forwarded-For': str(index)}).status_code == 303
    client = main.app.test_client()
    assert request(client, 'blocked@example.test', headers={'X-Forwarded-For': 'another'}).status_code == 429


def test_send_failure_is_generic_does_not_enable_code_and_logs_no_secret(email_app, monkeypatch, caplog):
    def failure(email, code):
        email_app.append((email, code))
        raise RuntimeError('sensitive SMTP response')

    monkeypatch.setattr(email_auth, 'send_code', failure)
    client = main.app.test_client()
    response = request(client)
    assert response.status_code == 503
    assert b'sensitive SMTP response' not in response.data
    assert 'sensitive SMTP response' not in caplog.text
    assert email_app[-1][1] not in caplog.text
    assert 'owner@example.test' not in caplog.text
    with main.app.app_context():
        con = email_auth.connection()
        identifier = con.execute('SELECT id FROM email_challenge').fetchone()[0]
        con.close()
        assert email_auth.consume_code(identifier, email_app[-1][1], 'one')[1] == 400


def test_smtp_uses_genomics2go_tls_settings(email_app):
    with main.app.app_context(), mock.patch.object(email_auth.smtplib, 'SMTP_SSL') as smtp:
        smtp_send_code('owner@example.test', '012345')
        assert smtp.call_args.args == ('smtp.example.test', 465)
        assert smtp.call_args.kwargs['timeout'] == 10
        assert smtp.call_args.kwargs['context'].check_hostname
        server = smtp.return_value.__enter__.return_value
        server.login.assert_called_once_with('synthetic-user', 'synthetic-secret')
        message = server.send_message.call_args.args[0]
        assert message['To'] == 'owner@example.test'
        assert '012345' in message.get_content()
        assert message.get_content_type() == 'text/plain'


def test_auth_tables_are_additive_and_old_data_untouched(email_app, app_storage):
    client = main.app.test_client()
    request(client)
    con = sqlite3.connect(app_storage / 'catalog.sqlite')
    assert [row[1] for row in con.execute('PRAGMA table_info(users)')] == ['email']
    assert [row[1] for row in con.execute('PRAGMA table_info(dataset)')] == ['filename', 'email', 'title', 'created', 'size']
    con.close()


@pytest.mark.parametrize('mode', ['none', 'oauth'])
def test_email_routes_disabled_in_other_modes(app_storage, monkeypatch, mode):
    monkeypatch.setitem(main.app.config, 'AUTH', mode)
    client = main.app.test_client()
    assert client.get('/login').status_code == 404
    assert client.get('/login/verify').status_code == 404


@pytest.mark.parametrize('value', [-1, 6, '1', None, True])
def test_invalid_proxy_configuration_rejected(email_app, value):
    app = flask.Flask('invalid-proxy')
    app.config.update(main.app.config)
    app.config.update(SECRET_KEY='x' * 40, TRUSTED_PROXY_HOPS=value)
    with pytest.raises(ValueError, match='TRUSTED_PROXY_HOPS'):
        main.secure_config(app)


def test_explicit_proxy_configuration_uses_forwarded_client_for_limits(email_app, monkeypatch):
    from werkzeug.middleware.proxy_fix import ProxyFix
    monkeypatch.setattr(main.app, 'wsgi_app', ProxyFix(main.app.wsgi_app, x_for=1, x_proto=0))
    for index in range(21):
        client = main.app.test_client()
        response = request(client, f'a{index}@example.test', headers={'X-Forwarded-For': f'192.0.2.{index}'})
        assert response.status_code == 303


def test_deployment_environment_loads_email_mode_without_oauth(monkeypatch):
    settings = {'DOVEX_AUTH': 'email', 'DOVEX_SECRET_KEY': 'z' * 40,
                'EMAIL_SERVER': 'smtp.example.test', 'EMAIL_FROM': 'dovex@example.test',
                'EMAIL_SENDER': 'synthetic', 'EMAIL_PASSWORD': 'synthetic', 'EMAIL_PORT': '465',
                'DOVEX_TRUSTED_PROXY_HOPS': '1'}
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    app = flask.Flask('environment-config', root_path=str(Path.cwd()))
    main.load_app_config(app, local_config='does-not-exist.py')
    assert app.config['AUTH'] == 'email'
    assert app.config['EMAIL_PORT'] == 465
    assert app.config['TRUSTED_PROXY_HOPS'] == 1
    assert app.config['SESSION_COOKIE_SECURE']
