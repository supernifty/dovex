"""Optional headless Chrome smoke test for email sign-in; no real email is sent.

Run: uv run --with playwright python tests/browser_email_auth.py
"""

import os
from pathlib import Path
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'tmp' / 'codex'
WORK.mkdir(parents=True, exist_ok=True)
os.environ['TMPDIR'] = str(WORK)
tempfile.tempdir = str(WORK)
sys.path.insert(0, str(ROOT))

import email_auth  # noqa: E402
import main  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402


def run():
    """Check real forms, failure handling, upload ownership and recovery in a new browser."""
    print('Starting isolated email browser smoke; real mail is disabled.', flush=True)
    screenshots = ROOT / 'docs' / 'email-signin-browser'
    screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='email-browser-', dir=WORK) as temporary:
        storage = Path(temporary)
        for name in ('iris.data', 'forestfires.csv'):
            (storage / name).write_bytes((ROOT / 'uploads' / name).read_bytes())
        source = storage / 'synthetic.csv'
        source.write_text('A,B\n1,2\n3,4\n')
        # Deliberately use isolated HTTP test storage; production email mode requires Secure cookies.
        main.app.config.update(UPLOAD_FOLDER=str(storage), META='browser.sqlite', AUTH='email',
                               DEBUG=False, SESSION_COOKIE_SECURE=False)
        main.create_database().close()
        outbox = []
        original_sender = email_auth.send_code
        email_auth.send_code = lambda email, code: outbox.append((email, code))
        server = make_server('127.0.0.1', 0, main.app, threaded=True)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = 'http://127.0.0.1:' + str(server.server_port)
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless=True)
                context = browser.new_context(viewport={'width': 1280, 'height': 900})
                page = context.new_page()
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(base)
                assert page.get_by_role('link', name='Iris dataset').is_visible()
                page.get_by_role('link', name='Login', exact=True).click()
                page.get_by_label('Email address').fill('browser@example.test')
                page.screenshot(path=str(screenshots / 'request-code.png'), full_page=True)
                page.get_by_role('button', name='Email me a code').click()
                page.wait_for_url(base + '/login/verify')
                assert len(outbox) == 1
                assert outbox[0][0] == 'browser@example.test'
                page.screenshot(path=str(screenshots / 'enter-code.png'), full_page=True)
                wrong = '000000' if outbox[-1][1] != '000000' else '111111'
                page.get_by_label('Sign-in code').fill(wrong)
                page.get_by_role('button', name='Sign in', exact=True).click()
                assert page.get_by_role('alert').inner_text().startswith('Invalid or expired code')
                page.get_by_label('Sign-in code').fill(outbox[-1][1])
                page.get_by_role('button', name='Sign in', exact=True).click()
                page.wait_for_url(base + '/uploads')
                page.get_by_role('link', name='New Upload', exact=True).click()
                page.locator('#file').set_input_files(str(source))
                page.locator('#title').fill('Email sign-in upload')
                page.get_by_role('button', name='Upload and analyze').click()
                page.wait_for_url(base + '/explore/*', wait_until='domcontentloaded')
                print('Email sign-in and upload passed; checking recovery.', flush=True)
                page.goto(base + '/uploads')
                page.locator('.dataset-title-link').filter(has_text='Email sign-in upload').wait_for(state='visible')
                page.screenshot(path=str(screenshots / 'owned-uploads.png'), full_page=True)
                page.get_by_role('button', name='Logout', exact=False).click()
                page.wait_for_url(base + '/')
                # Expire only the synthetic cooldown to verify recovery without waiting a minute.
                with main.app.app_context():
                    con = email_auth.connection()
                    with con:
                        con.execute("DELETE FROM email_rate WHERE scope = 'cooldown'")
                    con.close()
                recovery = browser.new_context(viewport={'width': 1280, 'height': 900})
                other_page = recovery.new_page()
                other_page.on('pageerror', lambda error: errors.append(str(error)))
                other_page.goto(base + '/login')
                other_page.get_by_label('Email address').fill('browser@example.test')
                other_page.get_by_role('button', name='Email me a code').click()
                other_page.wait_for_url(base + '/login/verify')
                other_page.get_by_label('Sign-in code').fill(outbox[-1][1])
                other_page.get_by_role('button', name='Sign in', exact=True).click()
                other_page.wait_for_url(base + '/uploads')
                other_page.locator('.dataset-title-link').filter(has_text='Email sign-in upload').wait_for(state='visible')
                assert not errors, errors
                browser.close()
                print('Email browser smoke passed: request, wrong/correct code, upload, logout and new-browser recovery.')
        finally:
            server.shutdown()
            worker.join()
            server.server_close()
            email_auth.send_code = original_sender


if __name__ == '__main__':
    run()
