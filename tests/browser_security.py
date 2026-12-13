"""Optional real-browser security smoke test using isolated workspace storage.

Run with Playwright available and a local Chrome installation:
    uv run --with playwright python tests/browser_security.py
Screenshots are retained under docs/security-browser/; synthetic storage is removed.
"""
import csv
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

import main  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

PAYLOAD = '<img src=x onerror="window.injected=true">'
CATEGORY = '<svg onload="window.injected=true">'


def run():
    """Exercise real rendering, analysis and protected mutation forms."""
    screenshots = ROOT / 'docs' / 'security-browser'
    screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='browser-security-', dir=WORK) as temporary:
        storage = Path(temporary)
        for name in ('iris.data', 'forestfires.csv'):
            (storage / name).write_bytes((ROOT / 'uploads' / name).read_bytes())
        source = storage / 'malicious.csv'
        with source.open('w') as handle:
            writer = csv.writer(handle)
            writer.writerow([PAYLOAD, 'Category', 'Score'])
            for i in range(24):
                writer.writerow([CATEGORY if i % 2 else '<b>literal</b>', 'a' if i % 3 else 'b', i])
        main.app.config.update(UPLOAD_FOLDER=str(storage), META='browser.sqlite', DEBUG=False)
        main.create_database().close()
        server = make_server('127.0.0.1', 0, main.app, threaded=True)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = 'http://127.0.0.1:' + str(server.server_port)
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless=True)
                page = browser.new_page(viewport={'width': 1440, 'height': 1000})
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(base)
                assert page.get_by_role('link', name='Iris dataset').is_visible()
                page.screenshot(path=str(screenshots / 'signed-out.png'), full_page=True)
                page.goto(base + '/authorize/google')
                page.locator('#file').set_input_files(str(source))
                page.locator('#title').fill('Synthetic security smoke')
                page.get_by_role('button', name='Upload and analyze').click()
                page.wait_for_function("window.g && g.data && g.summary")
                filename = page.url.rsplit('/', 1)[1]
                page.get_by_role('link', name='Data', exact=True).click()
                page.wait_for_selector('#table_data tbody td')
                assert PAYLOAD in page.locator('#table_data thead').inner_text()
                assert CATEGORY in page.locator('#table_data tbody').inner_text()
                assert page.locator('#table_data img, #table_data svg').count() == 0
                assert not page.evaluate('Boolean(window.injected)')
                page.screenshot(path=str(screenshots / 'literal-data.png'), full_page=True)
                page.get_by_role('link', name='Overview', exact=True).click()
                page.locator('#table_categorical_columns tbody tr').filter(has_text=PAYLOAD).click()
                assert PAYLOAD in page.locator('#prediction_config').inner_text()
                assert page.locator('#prediction_config img').count() == 0
                # Reinclude the column so server-side correlation exercises it.
                page.locator('#table_categorical_columns tbody tr').filter(has_text=PAYLOAD).click()
                page.get_by_role('link', name='Significance', exact=True).click()
                page.wait_for_selector('#table_correlation tbody td')
                assert PAYLOAD in page.locator('#table_correlation').inner_text()
                assert page.locator('#table_correlation img, #table_correlation svg').count() == 0
                page.locator('.correlation-details').first.click()
                page.wait_for_selector('#table_correlation_detail tbody td')
                assert not page.evaluate('Boolean(window.injected)')
                assert page.locator('#table_correlation_detail img, #table_correlation_detail svg').count() == 0
                assert CATEGORY in page.locator('#table_correlation_detail').inner_text()
                page.wait_for_function("getComputedStyle(document.querySelector('#correlation_detail_modal')).opacity === '1'")
                page.screenshot(path=str(screenshots / 'correlation-details.png'), animations='disabled')
                page.evaluate('''async (payload) => {
                    var target = document.createElement('div');
                    target.id = 'text_plot_smoke';
                    document.body.appendChild(target);
                    await plot_text(target, [{x: [1], y: [2], text: [payload], type: 'scatter'}], {title: payload});
                }''', PAYLOAD)
                assert page.locator('#text_plot_smoke .gtitle').text_content() == PAYLOAD
                assert page.locator('#text_plot_smoke img').count() == 0
                page.evaluate("document.querySelector('#text_plot_smoke').remove()")
                # Also exercise text-only server messages through their real callbacks.
                page.evaluate('(payload) => {prediction_result_callback({error: payload});'
                              'reduction_result_callback({error: payload});}', PAYLOAD)
                assert page.locator('#prediction_result').inner_text() == 'Error: ' + PAYLOAD
                assert page.locator('#reduction_result img').count() == 0
                page.goto(base + '/uploads')
                page.screenshot(path=str(screenshots / 'delete-form.png'), full_page=True)
                page.on('dialog', lambda dialog: dialog.accept())
                page.locator('button[title="Delete dataset"]').click()
                page.wait_for_url(base + '/uploads')
                assert not (storage / filename).exists()
                page.get_by_role('button', name='Logout', exact=False).click()
                page.wait_for_url(base + '/')
                assert page.get_by_role('link', name='Login', exact=True).is_visible()
                assert not page.evaluate('Boolean(window.injected)')
                assert not errors, errors
                browser.close()
                print('Browser smoke passed: upload, literal headers/cells, exclusion, '
                      'correlation details, errors, delete, logout.')
        finally:
            server.shutdown()
            worker.join()
            server.server_close()


if __name__ == '__main__':
    run()
