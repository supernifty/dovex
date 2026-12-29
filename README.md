[![Build status](https://github.com/supernifty/dovex/actions/workflows/python-app.yml/badge.svg)](https://github.com/supernifty/dovex/actions/workflows/python-app.yml)

# Dovex
Dovex (Data overview, visualization and exploration) is a web-based tool to quickly provide an interactive overview and enable quick exploration of your dataset.

Use to identify columns of interest, explore correlations between inputs, and find problems in your input data.

Try it out by visiting [dovex.supernifty.org](https://dovex.supernifty.org/).

## Local Installation
dovex has been tested on Python 3.

```
uv sync
```

## Usage

To run the software locally, first install the requirements above, then start the web server:
```
uv run python main.py
```

Configuration defaults live in `config.py`. For machine-local overrides, create an untracked `config.local.py`; it is loaded automatically if present and should be used for developer-specific settings or secrets.

Useful development commands:
```
uv run pytest
node --test tests/relationship_scatter.test.js  # Node.js 20+
uv run flake8 . --exclude=.venv,.uv-cache,__pycache__ --count --select=E9,F63,F7,F82 --show-source --statistics
uv run flake8 . --exclude=.venv,.uv-cache,__pycache__ --count --exit-zero --max-complexity=10 --max-line-length=127 --ignore=E111,E114 --statistics
```

Next, visit http://127.0.0.1:5000/ and upload your data. The software expects the data to be in CSV or TSV format.

The first line should be column headings, followed by lines of data.

## Running with Docker
The app has been packaged as a Docker container.

```
docker run -p 5000:5000 supernifty/dovex:latest
```

By default, the app stores uploaded datasets in the uploads directory. To persist uploaded datasets, use a mount point when starting the docker instance:
```
docker run -p 5000:5000 -v /your/upload/directory:/app/uploads supernifty/dovex:v0.2
```

Point your browser at http://127.0.0.1:5000/ to use the application.

## Data types
Datatypes can be specified by starting the second line with '#'.
Possible datatypes are: categorical, ordinal, numeric.

**ordinal is currently unimplemented**

Without specifying data types, the software will attempt to infer the datatype of each column.

## Provided functionality

* missing data by column
* missing data by sample
* explore input distributions
* explore relationships between features
* prediction

## Datasets
We have included the following public domain datasets:
* [Iris](http://archive.ics.uci.edu/ml/datasets/Iris)
* [Forest Fires](http://archive.ics.uci.edu/ml/datasets/Forest+Fires)

## Authentication and public hosting

The default `AUTH = 'none'` is for a local, credential-free installation. Clicking
Login creates a session under the existing shared local identity. Older local
configurations that omit `AUTH` keep this behavior. Without a configured secret,
a random process-local signing key is generated; restarting invalidates local
sessions. For multiple workers, configure the same private signing key on each.

**Dataset URLs provide access:** anyone holding an uploaded dataset's URL can
read it and run analysis, including without signing in. Authentication controls
uploads, the owner's dataset list, deletion and logout; it does not make dataset
contents private. Bundled samples are readable anonymously and cannot be deleted.

For a public installation, use HTTPS and a production WSGI server (for example,
Gunicorn behind an HTTPS reverse proxy), rather than the Flask development server.

### Email-code sign-in (recommended)

Set these environment variables on the Dovex service:

```sh
DOVEX_AUTH=email
DOVEX_SECRET_KEY=<a persistent, randomly generated secret of at least 32 characters>
EMAIL_SERVER=<the same SMTP host used by Genomics2Go>
EMAIL_FROM=<the same verified sender address used by Genomics2Go>
EMAIL_SENDER=<the same SMTP username used by Genomics2Go>
EMAIL_PASSWORD=<the same SMTP password used by Genomics2Go>
EMAIL_PORT=465
```

Use a protected environment file or the service's secret configuration, keeping
credentials out of source control. `.env.email.example` lists the settings; Dovex
reads its process environment, so a `.env` file must be loaded by your service or
container runtime. Do not reuse Genomics2Go's session signing secret. Existing
`config.local.py` settings override these defaults; update any old `AUTH='oauth'`
override when switching modes. Python overrides can instead set `AUTH='email'`,
`SECRET_KEY`, and the same `EMAIL_*` settings directly.

This uses the same certificate-checked SMTP-over-TLS connection on port 465 as
Genomics2Go's `send.py`, with a 10-second socket timeout. It does not depend on
Google, a new authentication service, or additional Python packages. Reuse the
existing verified SMTP sender; changing the sender domain may need mail-provider
verification.

Visitors enter an email address and receive a six-digit, single-use code valid
for 10 minutes. No separate registration or password is needed. Requests and
verification require CSRF tokens. Signing in from a new browser with the same
email restores dataset management; clearing cookies does not lose ownership.
The existing email identity is retained, including the stored spelling of a
unique case-insensitive match, so Google-owned datasets require no reassignment.
If legacy accounts differ only in letter case, sign-in fails closed with an
administrator-assistance message rather than merging accounts.

Codes are stored only as keyed hashes and bound to the requesting browser's
signed session. Five wrong attempts lock a challenge; a new code invalidates
previous codes for the same email. Successful verification clears the pre-login
session. The metadata database gains two additive tables, `email_challenge` and
`email_rate`; existing user and dataset schemas and records are unchanged.
Expired challenges and old rate entries are pruned when a code is requested.

SQLite transactions share limits across workers and browser sessions: one code
per email per minute, five per email per hour, twenty per client address per
hour, and one hundred total per hour. Verification also permits at most thirty
attempts per client address per fifteen minutes. Send failures consume the send
budget, invalidate the unsent code, and show a generic error. Logs exclude email
addresses, codes, SMTP passwords and SMTP response text.

Forwarded client-address headers are ignored by default. If Dovex is accessible
**only through one trusted reverse proxy**, set `DOVEX_TRUSTED_PROXY_HOPS=1` and
ensure the proxy supplies `X-Forwarded-For` and `X-Forwarded-Proto`. Otherwise all
visitors behind that proxy share its client-address limit. Never trust forwarded
headers while allowing direct untrusted access to the backend. More complex
proxy chains must configure the exact trusted hop count.

Local use still defaults to `AUTH='none'` when `DOVEX_AUTH` is unset. Email login
routes are disabled in local/OAuth modes; OAuth routes are disabled in email mode.
No existing uploads are automatically expired or deleted by email sign-in.
URL-based public reading and analysis remain unchanged.

Browser verification, using captured synthetic mail rather than real delivery:

```sh
uv run --with playwright python tests/browser_email_auth.py
```

### Existing OAuth installations

OAuth remains supported when selected explicitly. For example, use this
untracked `config.local.py`:

```python
import os

AUTH = 'oauth'
DEBUG = False
SECRET_KEY = os.environ['DOVEX_SECRET_KEY']
OAUTH2_PROVIDERS = {
    'google': {
        'client_id': os.environ['DOVEX_GOOGLE_CLIENT_ID'],
        'client_secret': os.environ['DOVEX_GOOGLE_CLIENT_SECRET'],
        'authorize_url': 'https://accounts.google.com/o/oauth2/auth',
        'token_url': 'https://oauth2.googleapis.com/token',
        'scopes': ['https://www.googleapis.com/auth/userinfo.email'],
        'userinfo': {
            'url': 'https://www.googleapis.com/oauth2/v2/userinfo',
            'email': lambda user: user['email'],
        },
    },
}
```

Configure the Google client as a Web application with the exact redirect URI
`https://YOUR_HOST/callback/google`. Keep its secret outside version control.
Authenticated startup rejects incomplete settings for its selected mode, debug mode, missing
or short signing keys (minimum 32 characters), and the previously published key.
Use a randomly generated deployment-specific signing key, for example from
`secrets.token_hex(32)`. Rotate any deployment still using the old published key;
rotation invalidates all existing sessions. All workers must restart with the
new key. Session cookies use HttpOnly and SameSite=Lax; authenticated mode also
requires Secure cookies, so browser login needs HTTPS.

Upload, deletion and logout forms require CSRF tokens in both modes. Deletion and
logout accept POST only. Public analysis POST requests remain exempt because
they read data and return calculations without changing persisted state.
Deletion checks ownership within a SQLite write transaction, then unlinks the file
and removes its metadata. A missing owned file permits stale metadata cleanup.
Filesystem errors preserve metadata. Database errors roll back metadata and are
logged, but cannot restore a file already unlinked: filesystem and database
operations are not atomic. Resource limits and wider dependency updates remain
separate work.

For optional browser verification with a local Chrome installation:

```sh
uv run --with playwright python tests/browser_security.py
```

The smoke test uses workspace-local synthetic storage, removes that storage, and
retains review screenshots in `docs/security-browser/`.
