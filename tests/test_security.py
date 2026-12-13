"""Regression coverage for storage authorization and deployment security."""
import io
import re
from pathlib import Path
from unittest import mock

import flask
import pytest
from flask.sessions import SecureCookieSessionInterface

import main

pytestmark = pytest.mark.usefixtures('app_storage')


def client_as(email=None):
    """Return a session and a real CSRF token, optionally authenticated."""
    client = main.app.test_client()
    with client.session_transaction() as session:
        if email:
            session['_user_id'] = email
            session['_fresh'] = True
    html = client.get('/').get_data(as_text=True)
    if email:
        token = re.search(r'name="csrf_token" value="([^"]+)"', html)[1]
    else:
        with main.app.test_request_context('/'):
            from flask_wtf.csrf import generate_csrf
            token = generate_csrf()
            raw = flask.session['csrf_token']
        with client.session_transaction() as session:
            session['csrf_token'] = raw
    return client, token


def register(name='owned.csv', owner='owner@example.test', contents='A,B\n1,2\n3,4\n'):
    """Create only synthetic records and files in isolated test storage."""
    target = Path(main.app.config['UPLOAD_FOLDER']) / name
    if not target.exists():
        target.write_text(contents)
    with main.create_database() as con:
        con.execute('insert into dataset values (?, ?, ?, ?, ?)', (name, owner, 'Synthetic', '', 10))
    return target


def has_metadata(name='owned.csv'):
    with main.create_database() as con:
        return con.execute('select 1 from dataset where filename = ?', (name,)).fetchone() is not None


@pytest.mark.parametrize('email,status', [(None, 302), ('other@example.test', 404), ('owner@example.test', 303)])
def test_delete_requires_owner(email, status):
    target = register()
    client, token = client_as(email)
    response = client.post('/delete/owned.csv', data={'csrf_token': token})
    assert response.status_code == status
    assert target.exists() == (status != 303)
    assert has_metadata() == (status != 303)


@pytest.mark.parametrize('route', ['/delete/owned.csv', '/logout'])
def test_destructive_get_rejected(route):
    target = register()
    client, _ = client_as('owner@example.test')
    assert client.get(route).status_code == 405
    assert target.exists() and has_metadata()


@pytest.mark.parametrize('mode', ['none', 'oauth', 'email'])
@pytest.mark.parametrize('route', ['/', '/delete/owned.csv', '/logout'])
@pytest.mark.parametrize('token', [None, 'invalid'])
def test_mutations_require_csrf(route, token, mode, monkeypatch):
    monkeypatch.setitem(main.app.config, 'AUTH', mode)
    target = register()
    client, _ = client_as('owner@example.test')
    assert client.post(route, data={} if token is None else {'csrf_token': token}).status_code == 400
    assert target.exists() and has_metadata()


@pytest.mark.parametrize('name', ['meta.sqlite', 'catalog.sqlite', 'iris.data', 'forestfires.csv',
                                  'meta.sqlite-wal', 'meta.sqlite-shm', 'meta.sqlite-journal',
                                  'catalog.sqlite-wal', 'catalog.sqlite-shm', 'catalog.sqlite-journal'])
def test_protected_files_cannot_be_deleted(name):
    target = register(name)
    before = target.read_bytes() if target.exists() else None
    client, token = client_as('owner@example.test')
    with mock.patch.object(Path, 'unlink', side_effect=AssertionError('Protected file unlink attempted')):
        assert client.post('/delete/' + name, data={'csrf_token': token}).status_code == 404
    # SQLite itself may remove obsolete journal/WAL files when opening a connection.
    if not name.endswith(('-wal', '-shm', '-journal')):
        assert target.read_bytes() == before
    assert has_metadata(name)
    if name not in ('iris.data', 'forestfires.csv'):
        assert client.get('/data/' + name).status_code == 404
        assert client.get('/explore/' + name).status_code == 404
        assert client.post('/process/' + name, data={'method': 'correlation'}).status_code == 404


def test_unknown_file_not_deleted(app_storage):
    target = app_storage / 'unknown.csv'
    target.write_text('untouched')
    client, token = client_as('owner@example.test')
    assert client.post('/delete/unknown.csv', data={'csrf_token': token}).status_code == 404
    assert target.read_text() == 'untouched'


def test_paths_and_symlinks(app_storage):
    (app_storage / 'directory').mkdir()
    register()
    (app_storage / 'link.csv').symlink_to(app_storage / 'owned.csv')
    register('link.csv')
    client, token = client_as('owner@example.test')
    for name in ('../owned.csv', '/etc/passwd', '..', '.', 'directory', 'link.csv'):
        with pytest.raises(FileNotFoundError):
            main.storage_path(name)
    assert client.post('/delete/link.csv', data={'csrf_token': token}).status_code == 404
    assert (app_storage / 'owned.csv').exists()
    assert client.get('/data/link.csv').status_code == 404
    assert client.get('/data/..%2Fowned.csv').status_code == 404


def test_missing_owned_file_cleans_metadata():
    register().unlink()
    client, token = client_as('owner@example.test')
    assert client.post('/delete/owned.csv', data={'csrf_token': token}).status_code == 303
    assert not has_metadata()


def test_filesystem_failure_preserves_metadata():
    target = register()
    client, token = client_as('owner@example.test')
    with mock.patch.object(Path, 'unlink', side_effect=PermissionError('synthetic denial')):
        response = client.post('/delete/owned.csv', data={'csrf_token': token})
    assert response.status_code == 500
    assert b'synthetic denial' not in response.data
    assert target.exists() and has_metadata()


def test_database_failure_rolls_back_metadata():
    target = register()
    with main.create_database() as con:
        con.execute("CREATE TRIGGER fail_delete BEFORE DELETE ON dataset BEGIN SELECT RAISE(ABORT, 'test'); END")
    client, token = client_as('owner@example.test')
    assert client.post('/delete/owned.csv', data={'csrf_token': token}).status_code == 500
    assert has_metadata()
    assert not target.exists()  # The filesystem and SQLite are deliberately not claimed atomic.


def provider_config():
    return {'google': {'client_id': 'synthetic', 'client_secret': 'synthetic',
                       'authorize_url': 'https://example.test/authorize', 'token_url': 'https://example.test/token',
                       'scopes': ['email'],
                       'userinfo': {'url': 'https://example.test/me', 'email': lambda data: data['email']}}}


@pytest.mark.parametrize('settings', [
    {'SECRET_KEY': None}, {'SECRET_KEY': 'short'}, {'SECRET_KEY': 'ducks in space'},
    {'DEBUG': True}, {'OAUTH2_PROVIDERS': {}}, {'OAUTH2_PROVIDERS': {'google': {}}},
])
def test_invalid_authenticated_startup(settings):
    app = flask.Flask('config-test')
    app.config.update(AUTH='oauth', SECRET_KEY='x' * 40, OAUTH2_PROVIDERS=provider_config())
    app.config.update(settings)
    with pytest.raises(ValueError):
        main.secure_config(app)


def test_local_random_keys_and_secure_defaults():
    apps = [flask.Flask('one'), flask.Flask('two')]
    for app in apps:
        main.secure_config(app)
        assert app.config['AUTH'] == 'none'
        assert not app.debug
        assert app.config['SESSION_COOKIE_HTTPONLY']
        assert app.config['SESSION_COOKIE_SAMESITE'] == 'Lax'
    assert apps[0].secret_key != apps[1].secret_key
    apps[0].config['SECRET_KEY'] = 'ducks in space'
    with pytest.raises(ValueError):
        main.secure_config(apps[0])


def test_public_config_and_no_fallback(monkeypatch):
    monkeypatch.setitem(main.app.config, 'AUTH', 'oauth')
    monkeypatch.setitem(main.app.config, 'OAUTH2_PROVIDERS', provider_config())
    main.secure_config(main.app)
    assert main.app.config['SESSION_COOKIE_SECURE']
    client = main.app.test_client()
    assert client.get('/authorize/unknown').status_code == 404
    response = client.get('/authorize/google')
    assert response.location.startswith('https://example.test/authorize?')
    with client.session_transaction() as session:
        assert '_user_id' not in session
    assert client.get('/callback/google').status_code == 401


@pytest.mark.parametrize('mode', ['none', 'oauth', 'email'])
def test_old_key_cookie_rejected(mode, monkeypatch):
    monkeypatch.setitem(main.app.config, 'AUTH', mode)
    old = flask.Flask('old')
    old.secret_key = 'ducks in space'
    cookie = SecureCookieSessionInterface().get_signing_serializer(old).dumps({'_user_id': 'owner@example.test'})
    client = main.app.test_client()
    client.set_cookie(main.app.config['SESSION_COOKIE_NAME'], cookie)
    assert client.get('/uploads').status_code == 302


@pytest.mark.parametrize('mode', ['none', 'oauth', 'email'])
def test_anonymous_reading_and_analysis(mode, monkeypatch):
    monkeypatch.setitem(main.app.config, 'AUTH', mode)
    register()
    client = main.app.test_client()
    assert client.get('/explore/owned.csv').status_code == 200
    assert client.get('/data/owned.csv').json['meta']['header'] == ['A', 'B']
    with mock.patch.dict(main.ml.METHODS, {'synthetic': lambda data, config: data.read()}):
        assert client.post('/process/owned.csv', data={'method': 'synthetic'}).status_code == 200
    assert client.get('/data/iris.data').status_code == 200


def test_local_upload_explore_delete_logout():
    client = main.app.test_client()
    assert client.get('/authorize/google').status_code == 302
    html = client.get('/').get_data(as_text=True)
    token = re.search(r'name="csrf_token" value="([^"]+)"', html)[1]
    response = client.post('/', data={
        'csrf_token': token, 'title': '<script>title</script>',
        'file': (io.BytesIO(b'A,B\n1,2\n3,4\n'), 'sample.csv'),
    })
    assert response.status_code == 302
    filename = response.location.rsplit('/', 1)[1]
    assert b'&lt;script&gt;title&lt;/script&gt;' in client.get(response.location).data
    assert client.get('/data/' + filename).status_code == 200
    assert client.post('/delete/' + filename, data={'csrf_token': token}).status_code == 303
    assert client.post('/logout', data={'csrf_token': token}).status_code == 302
    assert client.get('/uploads').status_code == 302


def test_authenticated_debug_environment_rejected(monkeypatch):
    monkeypatch.setenv('FLASK_DEBUG', '1')
    app = flask.Flask('debug-environment')
    app.config.update(AUTH='oauth', DEBUG=False, SECRET_KEY='x' * 40, OAUTH2_PROVIDERS=provider_config())
    with pytest.raises(ValueError, match='Debugging'):
        main.secure_config(app)
