"""Browser smoke test. Run from the checkout with PYTHONPATH=.:tests."""

import shutil
import socket
import threading
import time

import uvicorn
from playwright.sync_api import sync_playwright
from test_foundry_monitor import build


def check(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome"))
        page = browser.new_page()
        page.set_default_timeout(10000)
        page.goto(url + "/observability")
        page.wait_for_function("document.querySelector('#total').textContent==='0'")
        page.click("#toggle")
        assert page.inner_text("#state") == "Paused"
        for _ in range(2):
            response = page.request.post(url + "/api/v1/rag/evidence", data={"query": "hello"})
            assert response.ok
        page.click("#toggle")
        page.wait_for_function("document.querySelector('#total').textContent==='2'")
        for width in [1280, 375]:
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert page.inner_text("#matched") == "100.0%"
            assert page.inner_text("#rate") == "50.0%"
            page.screenshot(path=f"/tmp/foundry-{width}.png", full_page=True)
        browser.close()


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(build(), lifespan="off", log_level="error"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            check(f"http://127.0.0.1:{sock.getsockname()[1]}")
        finally:
            server.should_exit = True
            worker.join(timeout=5)
