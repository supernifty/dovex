"""
Tests for main.py Flask application routes and data handling.
"""

import flask
import flask_login
from unittest import mock

import main
import pytest

pytestmark = pytest.mark.usefixtures("app_storage")


def render_template_as_user(template_name, **context):
    with main.app.test_request_context('/'):
        flask_login.login_user(main.User('person@example.com'))
        return flask.render_template(template_name, **context)


def test_json_data_iris():
    main.app.config['TESTING'] = True
    client = main.app.test_client()
    with main.app.app_context():
        response = client.get('/data/iris.data')
        result = flask.json.loads(response.data)
        assert len(result['data']) == 150
        assert result['meta']['lines'] == 150


def test_uploads_template_renders_one_row_per_dataset():
    items = [
        {'filename': 'first.csv', 'title': 'First', 'created': '2026-04-22 10:00:00', 'size': 123},
        {'filename': 'second.csv', 'title': 'Second', 'created': '2026-04-22 11:00:00', 'size': 456},
    ]

    rendered = render_template_as_user('uploads.html', items=items)

    # One header row plus one row for each dataset
    assert rendered.count('<tr>') == 1 + len(items)
    # Check that dataset titles appear in the rendered output
    assert 'First' in rendered and 'explore' in rendered
    assert 'Second' in rendered
    assert 'Logout person@example.com' in rendered
    # Check for Font Awesome icons and updated UI
    assert 'fas fa-database' in rendered
    assert 'fas fa-trash' in rendered


def test_help_template_shows_authenticated_user_in_nav():
    rendered = render_template_as_user('help.html')

    assert '>New Upload<' in rendered
    assert '>Datasets<' in rendered
    assert 'Logout person@example.com' in rendered
    assert 'A <a href="https://supernifty.org">supernifty</a> project' in rendered
    assert 'dovex is <a href="https://github.com/supernifty/dovex">open-source</a>' in rendered


def test_explore_title_uses_dataset_name_when_available():
    main.app.config['TESTING'] = True
    client = main.app.test_client()

    with mock.patch.object(main, 'get_dataset_title', return_value='Customer Churn'):
        response = client.get('/explore/iris.data')

    assert b'<title>dovex - Customer Churn</title>' in response.data
    assert b'<p class="text-muted">Dataset</p>' in response.data
    assert b'<h3>Customer Churn</h3>' in response.data


def test_explore_title_falls_back_when_dataset_name_missing():
    main.app.config['TESTING'] = True
    client = main.app.test_client()

    with mock.patch.object(main, 'get_dataset_title', return_value=None):
        response = client.get('/explore/iris.data')

    assert b'<title>dovex - Dataset Overview, Visualization and Exploration</title>' in response.data
    assert b'<p class="text-muted">Dataset</p>' not in response.data


def test_load_app_config_applies_optional_local_override(tmp_path):
    default_config = tmp_path / 'config.py'
    local_config = tmp_path / 'config.local.py'
    default_config.write_text("DEBUG = False\nSECRET_KEY = 'base-secret'\nUPLOAD_FOLDER = './uploads'\n")
    local_config.write_text("DEBUG = True\nAUTH = 'none'\n")

    app = flask.Flask(__name__, root_path=str(tmp_path))
    main.load_app_config(app, default_config='config.py', local_config='config.local.py')

    assert app.config['DEBUG'] is True
    assert app.config['SECRET_KEY'] == 'base-secret'
    assert app.config['UPLOAD_FOLDER'] == './uploads'
    assert app.config['AUTH'] == 'none'


def test_load_app_config_ignores_missing_local_override(tmp_path):
    default_config = tmp_path / 'config.py'
    default_config.write_text("DEBUG = False\nUPLOAD_FOLDER = './uploads'\n")

    app = flask.Flask(__name__, root_path=str(tmp_path))
    main.load_app_config(app, default_config='config.py', local_config='config.local.py')

    assert app.config['DEBUG'] is False
    assert app.config['UPLOAD_FOLDER'] == './uploads'
    assert app.config['AUTH'] == 'none'
    assert len(app.config['SECRET_KEY']) >= 32


def test_signed_out_home_links_to_public_samples():
    client = main.app.test_client()
    html = client.get('/').get_data(as_text=True)
    assert '/explore/iris.data' in html
    assert '/explore/forestfires.csv' in html
