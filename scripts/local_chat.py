"""Single-user loopback-only browser interface for the existing local RAG engine."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import URLError

# Bound incoming bytes, individual question characters and stored message count.
# These limits do not replace the independent model-specific token budgets.
MAX_BODY = 16384
MAX_QUESTION = 4096
MAX_HISTORY_MESSAGES = 32
PAGE = Path(__file__).with_name('local_chat.html')


# Single server-owned conversation; the application remains history-agnostic.
# Not a multi-user or isolated multi-tab session store.
class ChatSession:
    def __init__(self, app):
        self.app = app
        self.history = []

    # Validate and trim user text before invoking the expensive application path.
    def ask(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Enter a nonempty question.')
        question = question.strip()
        if len(question) > MAX_QUESTION:
            raise ValueError('Question is too long.')
        report = self.app.ask(question, self.history)
        # Display rejected questions in the browser, but do not carry them into retrieval.
        # Store successful accepted generated turns only. Rejected turns are visible
        # to the browser but do not contaminate later retrieval queries.
        # Acceptance does not prove factual correctness; generated abstentions can be stored.
        if report['relevance_gate']['accepted'] and report['telemetry']['generation_attempted']:
            self.history.extend([{'role': 'user', 'content': question},
                                 {'role': 'assistant', 'content': report['generation']['answer']}])
            # Keep a suffix of at most 16 complete user/assistant pairs. The engine separately
            # chooses a smaller history suffix by Qwen and MiniLM token constraints.
            self.history = self.history[-MAX_HISTORY_MESSAGES:]
        return report

    # Clear conversation state without rebuilding models or corpus indexes.
    def reset(self):
        self.history.clear()


# One session and one static page shared through the nested Handler's closure.
# HTTPServer handles requests sequentially; application lock is independent.
def make_server(app, port=8765):
    session = ChatSession(app)
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        # Bound blocking socket operations, not total inference computation time.
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        # Serialize JSON to UTF-8 bytes; reject non-finite JSON numbers.
        # Set byte-based Content-Length and defensive browser headers, with no caching.
        # CSP allows this page's inline JS/CSS but limits resource connections to self.
        def _send(self, status, payload, content_type='application/json; charset=utf-8'):
            if isinstance(payload, dict):
                payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(payload)

        # Require exact loopback Host, absent/same-origin Origin and no cross-site flag.
        # Loopback binding alone does not protect against browser-originated requests.
        # These checks are defense in depth, not authentication or local-process isolation.
        def _local(self):
            expected = f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host') != expected or self.headers.get('Origin') not in (None, f'http://{expected}') or self.headers.get('Sec-Fetch-Site') == 'cross-site':
                self._send(403, {'error': 'Use the local 127.0.0.1 address.'})
                return False
            return True

        # Serve only the preloaded page; never map arbitrary URL paths to disk files.
        def do_GET(self):
            if not self._local(): return
            if self.path == '/':
                self._send(200, page, 'text/html; charset=utf-8')
            else:
                self._send(404, {'error': 'Not found.'})

        # Validate host/origin, route, media type and bounded body before invoking app.
        # Reject transfer encoding; this endpoint expects explicit Content-Length.
        def do_POST(self):
            if not self._local(): return
            if self.path not in ('/ask', '/reset'):
                self._send(404, {'error': 'Not found.'}); return
            if self.headers.get_content_type() != 'application/json' or self.headers.get('Transfer-Encoding'):
                self._send(415, {'error': 'Expected a JSON request.'}); return
            try:
                # Enforce byte limit before reading and decoding JSON; require an object.
                size = int(self.headers.get('Content-Length', '-1'))
                if not 0 < size <= MAX_BODY:
                    self._send(413, {'error': 'Invalid request size.'}); return
                data = json.loads(self.rfile.read(size).decode('utf-8'))
                if not isinstance(data, dict): raise ValueError('Expected a JSON object.')
            except (ValueError, UnicodeError, TimeoutError):
                self._send(400, {'error': 'Invalid JSON request.'}); return
            try:
                # Strict request schema: reset accepts {}, ask accepts only question.
                # Session history remains unchanged if app.ask raises before returning.
                if self.path == '/reset':
                    if data: raise ValueError('Reset takes an empty object.')
                    session.reset()
                    result = {'ok': True}
                else:
                    if set(data) != {'question'}: raise ValueError('Expected only a question field.')
                    result = session.ask(data['question'])
            # Map invalid input to 400, local runtime/retrieval failures to 503 and
            # unexpected exceptions to 500. Log internal failures in terminal.
            # A deterministic no-evidence answer is a successful application response.
            except ValueError as exc:
                self._send(400, {'error': str(exc)}); return
            except (URLError, OSError, RuntimeError) as exc:
                print(f'Request failed: {exc}', flush=True)
                self._send(503, {'error': 'Local inference or retrieval failed. Check the llama.cpp server and terminal logs.'}); return
            except Exception as exc:
                print(f'Unexpected request failure: {exc!r}', flush=True)
                self._send(500, {'error': 'Unexpected local application error. Check terminal logs.'}); return
            self._send(200, result)

    # HTTPServer processes one request at a time; app.ask also has its own lock.
    # Bind only to IPv4 loopback; port 0 lets tests request an ephemeral OS port.
    # No production concurrency, authentication, TLS or remote deployment claim.
    return HTTPServer(('127.0.0.1', port), Handler)


# Initialize the reusable application once, then serve until interrupted.
# The llama.cpp runtime is a separate local process on port 8080.
def main():
    from src.application import LocalRAGApplication
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    app = LocalRAGApplication()
    print(f'Loaded {len(app.engine.documents)} documents, {len(app.engine.chunks)} chunks; index startup {app.engine.startup_ms:.1f} ms', flush=True)
    with make_server(app, args.port) as server:
        print(f'Open http://127.0.0.1:{server.server_port}/ (Ctrl+C to stop)', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nStopped.')


if __name__ == '__main__':
    main()
