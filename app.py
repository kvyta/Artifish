"""Play Fish locally in your browser.

The game runs entirely in the page (index.html + web/fish.js + web/model.js), which is
what GitHub Pages serves. You can simply double-click index.html; this script is only a
convenience that serves the folder and opens the page.

    python app.py              # http://localhost:8765
    python app.py --port 9000 --no-browser
"""
import argparse, functools, http.server, os, threading, webbrowser

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://localhost:{args.port}/index.html"
    print(f"Fish is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
