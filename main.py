# -*- coding: utf-8 -*-
"""
Main Flask application for Dovex.

Provides web interface for data upload, exploration, and analysis.
Handles OAuth2 authentication, file storage, and routes for visualization and ML processing.
"""

import datetime
import os
import re
from pathlib import Path
import sqlite3
import requests
import secrets
import urllib
import uuid
import pandas as pd
import numpy as np
from pandas.core.dtypes.common import infer_dtype_from_object

import flask
import flask_login
from flask_wtf.csrf import CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix

import email_auth
import ml
import proxy
import util

# import plotly.graph_objs as go
# import pandas as pd

NOAUTH = 'main'
DEFAULT_USER = 'dovex@supernifty.org'

MISSINGNESS = False


def load_app_config(app, default_config='config.py', local_config='config.local.py'):
    """
    Load committed defaults first, then apply optional local overrides.
    """
    app.config.from_pyfile(default_config)
    app.config.from_pyfile(local_config, silent=True)
    secure_config(app)


def secure_config(app):
    """Validate deployment settings and establish safe session defaults."""
    mode = app.config.setdefault('AUTH', 'none')
    if not isinstance(mode, str) or not mode:
        raise ValueError('AUTH must be none or an explicit authentication mode')
    hops = app.config.setdefault('TRUSTED_PROXY_HOPS', 0)
    if type(hops) is not int or not 0 <= hops <= 5:
        raise ValueError('TRUSTED_PROXY_HOPS must be an integer from 0 to 5')
    authenticated = mode != 'none'
    key = app.config.get('SECRET_KEY')
    if key == 'ducks in space':
        raise ValueError('Replace the published SECRET_KEY and rotate existing sessions')
    if authenticated:
        if not isinstance(key, str) or len(key) < 32:
            raise ValueError('Authenticated mode requires a SECRET_KEY of at least 32 characters')
        if app.config.get('DEBUG') or flask.helpers.get_debug_flag():
            raise ValueError('Debugging is forbidden in authenticated mode')
        if mode == 'email':
            email_auth.validate_config(app.config)
        else:
            validate_oauth(app.config)
    elif not key:
        app.config['SECRET_KEY'] = secrets.token_hex(32)
    app.config['SESSION_COOKIE_HTTPONLY'] = True
    app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
    app.config['SESSION_COOKIE_SECURE'] = app.config.get('SESSION_COOKIE_SECURE', False) or authenticated


def validate_oauth(config):
    """Require complete provider configuration for existing OAuth installations."""
    providers = config.get('OAUTH2_PROVIDERS')
    if not isinstance(providers, dict) or not providers:
        raise ValueError('Authenticated mode requires OAuth providers')
    if not all(valid_provider(provider) for provider in providers.values()):
        raise ValueError('Invalid OAuth provider configuration')


def valid_provider(provider):
    """Require complete HTTPS provider configuration before enabling login."""
    try:
        fields = ('client_id', 'client_secret', 'authorize_url', 'token_url')
        return all((
            all(isinstance(provider[k], str) and provider[k].strip() for k in fields),
            provider['authorize_url'].startswith('https://'),
            provider['token_url'].startswith('https://'),
            isinstance(provider['scopes'], list),
            bool(provider['scopes']),
            all(isinstance(scope, str) and bool(scope.strip()) for scope in provider['scopes']),
            provider['userinfo']['url'].startswith('https://'),
            callable(provider['userinfo']['email']),
        ))
    except (KeyError, TypeError, AttributeError):
        return False


app = flask.Flask(__name__, template_folder='templates')
load_app_config(app)
app.wsgi_app = ProxyFix(proxy.ReverseProxied(app.wsgi_app),
                        x_for=app.config['TRUSTED_PROXY_HOPS'], x_proto=app.config['TRUSTED_PROXY_HOPS'])

csrf = CSRFProtect(app)

login = flask_login.LoginManager(app)
login.login_view = NOAUTH


# ----- auth database -----


class User (flask_login.UserMixin):
  """
  User model for flask-login authentication.
  """
  _email = None

  def __init__(self, email):
    """Initialize user with email address."""
    self._email = email

  def is_authenticated(self):
    """Return True if user is authenticated."""
    return True

  def is_active(self):
    """Return True if user account is active."""
    return True

  def is_anonymous(self):
    """Return False since this is an authenticated user."""
    return False

  def get_id(self):
    """Return unique identifier (email) for user."""
    return self._email


def create_database():
  """
  Create SQLite database with users and dataset tables if not exists.
  Returns database connection.
  """
  db = os.path.join(app.config['UPLOAD_FOLDER'], app.config['META'])
  con = sqlite3.connect(db)
  cursor = con.cursor()
  cursor.execute('''
      CREATE TABLE IF NOT EXISTS users (email text primary key not null)''')
  cursor.execute('''
      CREATE TABLE IF NOT EXISTS dataset (
          filename text primary key not null,
          email text not null,
          title text not null,
          created text not null,
          size integer not null)''')
  con.commit()
  return con


# def users():
#   db = os.path.join(app.config['UPLOAD_FOLDER'], app.config['META'])
#   con = sqlite3.connect(db)
#   return con


def find_or_create_user(email):
  """
  Find existing user by email or create new user. Returns User instance.
  """
  con = create_database()
  cursor = con.cursor()
  cursor.execute("select email from users where email = ?", (email,))
  existing = cursor.fetchone()
  if existing is None:
    # add new user
    cursor.execute('insert into users values (?)', (email,))
    con.commit()
    return User(email)
  else:
    return User(existing[0])


@login.user_loader
def load_user(user_id):
    """
    Flask-login callback to reload user from session. Returns User or None.
    """
    cursor = create_database().cursor()
    cursor.execute("select email from users where email = ?", (user_id,))
    existing = cursor.fetchone()
    if existing is None:
      return None
    else:
      return User(existing[0])


email_auth.init_app(app, create_database, find_or_create_user)


@app.route('/', methods=['GET', 'POST'])
def main():
    """
    Main upload page. POST saves file and redirects to explore page.
    """
    if flask.request.method == 'POST':
        if not flask_login.current_user.is_authenticated:
            flask.abort(403)
        # check if the post request has the file part
        if 'file' not in flask.request.files:
            flask.abort(400, 'No file part')
            return flask.redirect(flask.request.url)
        data = flask.request.files['file']
        title = flask.request.form['title']
        # if user does not select file, browser also
        # submit a empty part without filename
        if data.filename == '':
            flask.abort(400, 'No selected file')
            return flask.redirect(flask.request.url)
        if data:
            filename = str(uuid.uuid4())
            write(data, filename, title=title)
            # process file
            return flask.redirect(flask.url_for('explore', filename=filename))
    return flask.render_template('main.html')


@app.route('/uploads', methods=['GET'])
@flask_login.login_required
def uploads():
  """
  Display list of current user's uploaded datasets.
  """
  db = os.path.join(app.config['UPLOAD_FOLDER'], app.config['META'])
  con = sqlite3.connect(db)
  cursor = con.cursor()
  items = []
  for item in cursor.execute('select filename, title, created, size from dataset where email = ?', (flask_login.current_user._email,)):
    items.append({'filename': item[0], 'title': item[1], 'created': item[2], 'size': item[3]})
  return flask.render_template('uploads.html', items=items)


@app.route('/delete/<filename>', methods=['POST'])
@flask_login.login_required
def delete(filename):
    """Authorize and serialize deletion before touching dataset storage."""
    con = create_database()
    try:
        con.execute('BEGIN IMMEDIATE')
        owned = con.execute('select 1 from dataset where filename = ? and email = ?',
                            (filename, flask_login.current_user.get_id())).fetchone()
        if owned is None:
            flask.abort(404)
        try:
            target = storage_path(filename, deleting=True)
        except FileNotFoundError:
            flask.abort(404)
        try:
            target.unlink()
        except FileNotFoundError:
            pass  # An owned, missing file permits stale metadata cleanup.
        con.execute('delete from dataset where filename = ? and email = ?',
                    (filename, flask_login.current_user.get_id()))
        con.commit()
    except (OSError, sqlite3.Error):
        app.logger.exception('Dataset deletion failed')
        flask.abort(500)
    finally:
        con.rollback()
        con.close()
    return flask.redirect(flask.url_for('uploads'), code=303)


def write(data, filename, title=''):
    """
    Save uploaded file to disk and record metadata in database.
    """
    target_fn = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    data.save(target_fn)
    size = os.stat(target_fn).st_size

    con = create_database()
    cursor = con.cursor()
    # now insert
    cursor.execute('insert into dataset values (?, ?, ?, ?, ?)', (filename, flask_login.current_user._email, title, datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), size))
    con.commit()


def storage_path(filename, deleting=False):
    """Resolve a flat, regular dataset path while protecting database storage."""
    root = Path(app.config['UPLOAD_FOLDER']).resolve()
    database = Path(os.path.join(str(root), app.config['META'])).resolve()
    protected = {root / 'meta.sqlite', database}
    protected |= {Path(str(p) + suffix) for p in tuple(protected)
                  for suffix in ('-journal', '-wal', '-shm')}
    if not re.fullmatch(r'[\w.-]+', filename) or filename in ('.', '..'):
        raise FileNotFoundError
    target = root / filename
    if any((target.is_symlink(), target.resolve().parent != root, target.resolve() in protected,
            target.exists() and not target.is_file(),
            deleting and filename in ('iris.data', 'forestfires.csv'))):
        raise FileNotFoundError
    return target


def read(filename):
    """Open a validated dataset, never a database or symbolic link."""
    return storage_path(filename).open()


def get_dataset_title(filename):
    """
    Return the saved dataset title for a filename, or None if unavailable.
    """
    con = create_database()
    cursor = con.cursor()
    cursor.execute('select title from dataset where filename = ?', (filename,))
    item = cursor.fetchone()
    if item is None:
        return None

    title = item[0].strip()
    return title or None


def matches_dtypes(df, dtypes):
    """
    Return boolean Series indicating which columns match given dtype specifications.
    Uses pandas select_dtypes logic.
    """
    dtypes = list(map(infer_dtype_from_object, dtypes))
    boolean_list = [any([issubclass(coltype.type, t) for t in dtypes])
                     for (column, coltype) in df.dtypes.items()]
    return pd.Series(boolean_list, index=df.columns)


def guess_datatypes(df, known_datatypes=None):
    """
    Infer datatypes for columns where not specified. Fills empty strings
    with 'numeric' or 'categorical' based on pandas dtype.
    """
    ALLOWED_VALUES = {'categorical', 'numeric', ''}
    if known_datatypes is None:
        known_datatypes = ['']*df.shape[1]
    if len(set(known_datatypes) - ALLOWED_VALUES) > 0:
        raise ValueError("Unrecognised datatypes: {}".format(set(known_datatypes) - ALLOWED_VALUES))

    datatypes = pd.Series(known_datatypes, index=df.columns)
    unknown = datatypes == ''
    looks_numeric = matches_dtypes(df, [np.number])
    # for now either numeric or categorical
    looks_categorical = ~looks_numeric
    datatypes[unknown & looks_numeric] = 'numeric'
    datatypes[unknown & looks_categorical] = 'categorical'
    return datatypes


@app.route('/config/<filename>')
def config(filename):
    """
    Store configuration options for dataset (not yet implemented).
    """
    flask.abort(404)


@app.route('/data/<filename>')
def json_data(filename):
    """
    Read dataset from disk and return as JSON with inferred/specified datatypes.
    Supports datatype specification via second row starting with '#'.
    """
    try:
        meta = {}

        # read datasest
        data = []
        lines = 0
        datatype_row = None
        with read(filename) as data_fh:
            df = pd.read_csv(data_fh, header=0, sep=util.choose_delimiter(data_fh))

        if str(df.iloc[0, 0])[0] == '#':
            datatype_row = df.iloc[0, :]
            datatype_row[0] = datatype_row[0][1:]
            df = df.iloc[1:, :]
        else:
            datatype_row = None

        # metadata derived from the dataset
        meta['header'] = list(df.columns)
        meta['lines'] = len(df)
        meta['datatype'] = list(guess_datatypes(df, known_datatypes=datatype_row))

        # TODO get dataset configuration

        # TODO: if desired, set variables with missing values to categorical
        if MISSINGNESS:
            # Create a missingness variable for every variable that has missing data.
            new_fields = []
            for field in meta['header']:
                if df[field].isnull().sum() > 0:
                    newfield = "missing_"+field
                    print("{} has missing values, creating {}".format(field, newfield))
                    df[newfield] = df[field].isnull()
                    new_fields.append(newfield)
            meta['header'] += new_fields
            meta['datatype'] += ['categorical']*len(new_fields)

        df_str = df[meta['header']].astype(str)
        df_str[df.isnull()] = '' # TODO??? converting NA etc to ''?
        data = [list(record) for record in df_str.to_records(index=False)]

        return flask.jsonify(meta=meta, data=data)
    except FileNotFoundError:
        flask.abort(404)


@app.route('/explore/<filename>')
def explore(filename):
    """
    Render interactive visualization page for dataset.
    """
    try:
        with read(filename):
            pass
        return flask.render_template(
            'explore.html',
            filename=filename,
            dataset_title=get_dataset_title(filename),
        )
    except FileNotFoundError:
        flask.abort(404)


@app.route('/process/<filename>', methods=['POST'])
@csrf.exempt
def process(filename):
    """
    Execute server-side ML/statistical analysis method on dataset.
    """
    try:
        method = flask.request.form['method']
        if method in ml.METHODS:
            result = ml.METHODS[method](read(filename), flask.request.form)
            return flask.jsonify(result=result)
        else:
            flask.abort(404, 'method not found')
    except FileNotFoundError:
        flask.abort(404, 'data not found')


@app.route('/help')
def show_help():
    """
    Render help documentation page.
    """
    return flask.render_template('help.html')


@app.route('/logout', methods=['POST'])
@flask_login.login_required
def logout():
  """
  Log out current user and redirect to main page.
  """
  flask_login.logout_user()
  flask.flash('You have been logged out.')
  return flask.redirect(flask.url_for(NOAUTH))


def get_oauth_provider(provider):
    """Keep old provider routes disabled when email sign-in is selected."""
    if app.config.get('AUTH') == 'email':
        flask.abort(404)
    provider_data = app.config.get('OAUTH2_PROVIDERS', {}).get(provider)
    if provider_data is None:
        flask.abort(404)
    return provider_data


@app.route('/authorize/<provider>')
def oauth2_authorize(provider):
    """
    Initiate OAuth2 authorization flow for given provider (Google/GitHub).
    If AUTH='none', auto-login as default user.
    """
    if app.config.get('AUTH', 'none') == 'none':
      user = find_or_create_user(DEFAULT_USER)
      # log the user in
      flask_login.login_user(user)
      return flask.redirect(flask.url_for('main')) # TODO redirect to target?

    if not flask_login.current_user.is_anonymous:
        return flask.redirect(flask.url_for(NOAUTH))

    provider_data = get_oauth_provider(provider)

    # generate a random string for the state parameter
    flask.session['oauth2_state'] = secrets.token_urlsafe(16)

    # create a query string with all the OAuth2 parameters
    qs = urllib.parse.urlencode({
        'client_id': provider_data['client_id'],
        'redirect_uri': flask.url_for('oauth2_callback', provider=provider, _external=True),
        'response_type': 'code',
        'scope': ' '.join(provider_data['scopes']),
        'state': flask.session['oauth2_state'],
    })

    # redirect the user to the OAuth2 provider authorization URL
    return flask.redirect(provider_data['authorize_url'] + '?' + qs)


@app.route('/callback/<provider>')
def oauth2_callback(provider):
    """
    Handle OAuth2 callback, exchange code for token, retrieve user email,
    and log in user.
    """
    if not flask_login.current_user.is_anonymous:
        return flask.redirect(flask.url_for(NOAUTH))

    provider_data = get_oauth_provider(provider)

    # if there was an authentication error, flash the error messages and exit
    if 'error' in flask.request.args:
        for k, v in flask.request.args.items():
            if k.startswith('error'):
                flask.flash(f'{k}: {v}')
        return flask.redirect(flask.url_for(NOAUTH))

    # make sure that the state parameter matches the one we created in the
    # authorization request
    expected_state = flask.session.pop('oauth2_state', secrets.token_urlsafe(16))
    if not secrets.compare_digest(flask.request.args.get('state', ''), expected_state):
        flask.abort(401)

    # make sure that the authorization code is present
    if 'code' not in flask.request.args:
        flask.abort(401)

    # exchange the authorization code for an access token
    response = requests.post(provider_data['token_url'], data={
        'client_id': provider_data['client_id'],
        'client_secret': provider_data['client_secret'],
        'code': flask.request.args['code'],
        'grant_type': 'authorization_code',
        'redirect_uri': flask.url_for('oauth2_callback', provider=provider, _external=True),
    }, headers={'Accept': 'application/json'})
    if response.status_code != 200:
        flask.abort(401)
    oauth2_token = response.json().get('access_token')
    if not oauth2_token:
        flask.abort(401)

    # use the access token to get the user's email address
    response = requests.get(provider_data['userinfo']['url'], headers={
        'Authorization': 'Bearer ' + oauth2_token,
        'Accept': 'application/json',
    })
    if response.status_code != 200:
        flask.abort(401)
    email = provider_data['userinfo']['email'](response.json())

    # find or create the user in the database
    user = find_or_create_user(email)

    # log the user in
    flask_login.login_user(user)
    return flask.redirect(flask.url_for('main')) # TODO redirect to target?


if __name__ == '__main__':
    app.run(host='0.0.0.0')
    # app.run()
