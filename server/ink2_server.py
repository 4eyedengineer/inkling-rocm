#!/usr/bin/env python
"""OpenAI-compatible local endpoint for Inkling-2-Mini on the Strata-native engine (strata-ink2 --serve).

  python -I ink2_server.py [--port 8080] [--ctx 1048576] [--chunk 512] [--kv i8r] [--exe build-ink2/strata-ink2-fm16.exe]
         [--model models/inkling-q8kxl-official-layout] [--host-slots 0] [--graph 0]

  GET  /health, /v1/models
  POST /v1/chat/completions   messages, max_tokens, temperature, top_p, top_k, min_p, seed, stop, stream, reasoning_effort, tools

* The chat template is the official one stored in the GGUF (written to chat_template.jinja next to tokenizer.json by
  tools/gguf_tokenizer.py); tokenization uses the GGUF-derived tokenizer.json.  llama.cpp is not involved.
* One engine process owns the GPU; requests are served one at a time.  The engine keeps the KV of the previous prompt, so a
  conversation that extends the previous turn only prefills the new tokens (prefix reuse) - nothing is truncated: a request
  that does not fit the context is rejected with HTTP 400 instead of being shortened.
* Output is the model's text with control tokens removed.  Tool-call and reasoning-block parsing are not implemented.
"""
import argparse, json, os, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ENV = os.path.join(ROOT, 'inkling-rocm', 'scripts', 'env_rocm.bat')
EOS_ID = 200006


class Engine:
    def __init__(self, a):
        extra = f'--kv-host-slots {a.host_slots}' if a.host_slots else ''
        cmd = (f'call "{ENV}" >nul && "{a.exe}" --serve --model "{a.model}" --ctx {a.ctx} --chunk {a.chunk} --tc 1 '
               f'--kv {a.kv} --vram-reserve-mib {a.reserve} --graph {a.graph} {extra}')
        self.log = open(os.path.join(ROOT, 'logs', 'ink2_server_engine.log'), 'w')
        self.p = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        line = self.p.stdout.readline()
        while line and not line.startswith('READY'):
            line = self.p.stdout.readline()
        if not line:
            raise SystemExit('engine failed to start, see logs/ink2_server_engine.log')
        self.ctx = int(line.split()[1])
        self.lock = threading.Lock()

    def generate(self, ids, max_new, params, on_token):
        """runs one GEN; on_token(id) returns False to cancel; returns the DONE info dict"""
        kv = ' '.join(f'{k}={v}' for k, v in params.items() if v is not None)
        self.p.stdin.write(f"GEN {max_new} {kv} {','.join(map(str, ids))}\n"); self.p.stdin.flush()
        cancelled = False
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine exited')
            if line.startswith('T '):
                if not cancelled and on_token(int(line.split()[1])) is False:
                    self.p.stdin.write('STOP\n'); self.p.stdin.flush(); cancelled = True
            elif line.startswith('DONE'):
                f = line.split()
                return {'generated': int(f[1]), 'prompt_tokens': int(f[2]), 'prefill_ms': float(f[3]), 'decode_ms': float(f[4]), 'finish': f[5]}
            elif line.startswith('ERR'):
                raise RuntimeError(line.strip())


def make_app(args):
    from tokenizers import Tokenizer
    import jinja2
    tok = Tokenizer.from_file(os.path.join(args.model, 'tokenizer.json'))
    tpl_src = open(os.path.join(args.model, 'chat_template.jinja'), encoding='utf-8').read()

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    from jinja2.ext import Extension

    class GenerationTag(Extension):
        """Hugging Face's {% generation %} ... {% endgeneration %} marks assistant tokens for training masks; here it is a pass-through"""
        tags = {'generation'}

        def parse(self, parser):
            next(parser.stream)
            body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
            return jinja2.nodes.Scope(body)

    env = jinja2.Environment(loader=jinja2.BaseLoader(), trim_blocks=False, lstrip_blocks=False, extensions=[GenerationTag])
    env.filters['tojson'] = lambda v, sort_keys=False, separators=None, **kw: json.dumps(
        v, sort_keys=sort_keys, separators=tuple(separators) if separators else None, ensure_ascii=False)
    env.globals['raise_exception'] = raise_exception
    template = env.from_string(tpl_src)
    eng = Engine(args)
    model_id = os.path.basename(os.path.normpath(args.model))
    print(f'engine ready: context {eng.ctx:,} tokens', flush=True)

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *a):
            sys.stderr.write('[%s] %s\n' % (self.log_date_time_string(), fmt % a))

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers(); self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            for k, v in (('Access-Control-Allow-Origin', '*'), ('Access-Control-Allow-Headers', '*'), ('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')):
                self.send_header(k, v)
            self.end_headers()

        def do_GET(self):
            if self.path in ('/health', '/v1/health'):
                return self._json(200, {'status': 'ok', 'context': eng.ctx})
            if self.path == '/v1/models':
                return self._json(200, {'object': 'list', 'data': [{'id': model_id, 'object': 'model', 'created': 0, 'owned_by': 'local', 'context_length': eng.ctx}]})
            self._json(404, {'error': {'message': 'not found'}})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                return self._json(404, {'error': {'message': 'not found'}})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                msgs = []
                for m in req['messages']:
                    c = m.get('content')
                    if isinstance(c, list):
                        c = ''.join(p.get('text', '') for p in c if isinstance(p, dict))
                    msgs.append({**m, 'content': c if c is not None else ''})
                prompt_text = template.render(messages=msgs, add_generation_prompt=True, tools=req.get('tools'),
                                              reasoning_effort=req.get('reasoning_effort'))
                ids = tok.encode(prompt_text).ids
            except Exception as e:  # noqa: BLE001
                return self._json(400, {'error': {'message': f'bad request: {e}'}})
            max_new = int(req.get('max_tokens') or req.get('max_completion_tokens') or 512)
            if len(ids) + 1 > eng.ctx:
                return self._json(400, {'error': {'message': f'prompt of {len(ids)} tokens does not fit the {eng.ctx}-token context (nothing is truncated)', 'type': 'context_length_exceeded'}})
            max_new = min(max_new, eng.ctx - len(ids))
            params = {'temperature': req.get('temperature', 1.0), 'top_p': req.get('top_p'), 'top_k': req.get('top_k'),
                      'min_p': req.get('min_p'), 'seed': req.get('seed')}
            stops = req.get('stop') or []
            stops = [stops] if isinstance(stops, str) else stops
            stream = bool(req.get('stream'))
            cid, created = 'chatcmpl-' + uuid.uuid4().hex[:24], int(time.time())
            gen_ids, sent = [], ''
            if stream:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache')
                self.send_header('Access-Control-Allow-Origin', '*'); self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()

                def chunk(obj):
                    data = ('data: ' + (json.dumps(obj) if obj != '[DONE]' else '[DONE]') + '\n\n').encode()
                    self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n'); self.wfile.flush()
                chunk({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id,
                       'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]})
            hit = {'stop': False}

            def on_token(t):
                nonlocal sent
                gen_ids.append(t)
                if t == EOS_ID:
                    return True
                text = tok.decode(gen_ids, skip_special_tokens=True)
                if text.endswith('�'):                       # incomplete UTF-8 sequence: wait for the next token
                    return True
                for s in stops:
                    k = text.find(s)
                    if k >= 0:
                        text = text[:k]; hit['stop'] = True
                delta = text[len(sent):]
                if delta and stream:
                    chunk({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id,
                           'choices': [{'index': 0, 'delta': {'content': delta}, 'finish_reason': None}]})
                sent = text if delta else sent
                return not hit['stop']
            with eng.lock:
                try:
                    info = eng.generate(ids, max_new, params, on_token)
                except Exception as e:  # noqa: BLE001
                    if stream:
                        chunk({'error': {'message': str(e)}}); chunk('[DONE]'); self.wfile.write(b'0\r\n\r\n')
                        return
                    return self._json(500, {'error': {'message': str(e)}})
            text = tok.decode(gen_ids, skip_special_tokens=True)
            for s in stops:
                k = text.find(s)
                if k >= 0:
                    text = text[:k]
            finish = 'stop' if (hit['stop'] or info['finish'] == 'stop') else 'length'
            usage = {'prompt_tokens': info['prompt_tokens'], 'completion_tokens': info['generated'], 'total_tokens': info['prompt_tokens'] + info['generated']}
            if stream:
                tail = text[len(sent):]
                if tail:
                    chunk({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id,
                           'choices': [{'index': 0, 'delta': {'content': tail}, 'finish_reason': None}]})
                chunk({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id,
                       'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}], 'usage': usage})
                chunk('[DONE]'); self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
            else:
                self._json(200, {'id': cid, 'object': 'chat.completion', 'created': created, 'model': model_id,
                                 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': finish}],
                                 'usage': usage, 'timings': {'prefill_ms': info['prefill_ms'], 'decode_ms': info['decode_ms']}})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--ctx', type=int, default=1048576)
    ap.add_argument('--chunk', type=int, default=512)
    ap.add_argument('--kv', default='i8r')
    ap.add_argument('--reserve', type=int, default=0)
    ap.add_argument('--host-slots', type=int, default=0)
    # 0: no decode graph.  With the graph and the expert offload together, about 1 run in 10 gave wrong logits from the
    # first token (results/pr_validation/token_path_hunt.txt); without the graph 0 of 40, at no measurable cost at 640 tokens
    ap.add_argument('--graph', type=int, default=0, choices=(0, 1))
    ap.add_argument('--exe', default=os.path.join(ROOT, 'build-ink2', 'strata-ink2-fm16.exe'))
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'inkling-q8kxl-official-layout'))
    a = ap.parse_args()
    handler = make_app(a)
    srv = ThreadingHTTPServer((a.host, a.port), handler)
    print(f'listening on http://{a.host}:{a.port}/v1/chat/completions', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
