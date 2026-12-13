"""Default local settings; override in config.local.py or deployment environment."""
import os

AUTH = os.environ.get('DOVEX_AUTH', 'none')
SECRET_KEY = os.environ.get('DOVEX_SECRET_KEY')
UPLOAD_FOLDER = './uploads'
DEBUG = False
META = 'meta.sqlite'
TRUSTED_PROXY_HOPS = int(os.environ.get('DOVEX_TRUSTED_PROXY_HOPS', '0'))

# Same SMTP setting names and implicit TLS transport as Genomics2Go.
EMAIL_SERVER = os.environ.get('EMAIL_SERVER', '')
EMAIL_FROM = os.environ.get('EMAIL_FROM', '')
EMAIL_SENDER = os.environ.get('EMAIL_SENDER', '')
EMAIL_PASSWORD = os.environ.get('EMAIL_PASSWORD', '')
EMAIL_PORT = int(os.environ.get('EMAIL_PORT', '465'))
