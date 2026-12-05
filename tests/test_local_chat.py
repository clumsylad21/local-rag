import json
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from scripts.local_chat import ChatSession, make_server, MAX_HISTORY_MESSAGES


class FakeApp:
    def __init__(self): self.calls = []
    def ask(self, question, history):
        self.calls.append((question, list(history)))
        if question == 'error': raise OSError('offline')
        accepted = question != 'unrelated'
        return {'generation': {'answer': 'Answer [S1]' if accepted else 'Insufficient evidence'},
                'relevance_gate': {'accepted': accepted},
                'telemetry': {'generation_attempted': accepted}}


class ChatTests(unittest.TestCase):
    def test_history_and_reset(self):
        app = FakeApp(); session = ChatSession(app)
        session.ask('unrelated'); session.ask('first'); session.ask('followup')
        self.assertEqual(app.calls[1][1], [])
        self.assertEqual(app.calls[2][1], [{'role':'user','content':'first'}, {'role':'assistant','content':'Answer [S1]'}])
        session.reset(); self.assertEqual(session.history, [])

    def test_bounded_history_and_failed_turn(self):
        session = ChatSession(FakeApp())
        for i in range(25): session.ask(str(i))
        self.assertEqual(len(session.history), MAX_HISTORY_MESSAGES)
        old = list(session.history)
        with self.assertRaises(OSError): session.ask('error')
        self.assertEqual(session.history, old)

    def test_invalid_input(self):
        app = FakeApp(); session = ChatSession(app)
        for q in ('', None, 'x'*4097):
            with self.assertRaises(ValueError): session.ask(q)
        self.assertEqual(app.calls, [])


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.app = FakeApp(); self.server = make_server(self.app, 0)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        self.thread.start()
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
    def post(self, path, data, headers=None):
        req = Request(self.url+path, data=json.dumps(data).encode(), headers={'Content-Type':'application/json', **(headers or {})})
        with urlopen(req, timeout=3) as r: return json.load(r)
    def test_page_and_reset(self):
        with urlopen(self.url, timeout=3) as r:
            self.assertIn(b'Atlas', r.read()); self.assertEqual(r.headers['Cache-Control'], 'no-store')
        self.post('/ask', {'question':'first'}); self.post('/reset', {}); self.post('/ask', {'question':'second'})
        self.assertEqual(self.app.calls[-1][1], [])
    def test_reject_origin_and_host(self):
        for h in ({'Origin':'https://example.com'}, {'Host':'example.com'}):
            with self.assertRaises(HTTPError) as cm: self.post('/ask', {'question':'first'}, h)
            self.assertEqual(cm.exception.code, 403)
        self.assertEqual(self.app.calls, [])
    def test_errors_and_unknown_paths(self):
        for path,data,status in [('/ask',{},400),('/ask',{'question':'error'},503),('/other',{},404)]:
            with self.assertRaises(HTTPError) as cm: self.post(path,data)
            self.assertEqual(cm.exception.code,status)
        with self.assertRaises(HTTPError) as cm: urlopen(self.url+'/../src/application.py',timeout=3)
        self.assertEqual(cm.exception.code,404)

if __name__ == '__main__': unittest.main()
