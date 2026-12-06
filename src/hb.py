# -*- coding: utf-8 -*-
import base64, json, os, subprocess, time

REPO = os.environ.get('HB_REPO', 'start1862/cn-distill-5mb')
TOKEN = os.environ.get('HB_TOKEN', '')


def _api(method, path, body=None):
    cmd = ['curl', '-s', '-X', method,
           '-H', 'Authorization: Bearer ' + TOKEN,
           '-H', 'Accept: application/vnd.github+json',
           '-H', 'Content-Type: application/json',
           'https://api.github.com' + path]
    if body is not None:
        cmd += ['-d', json.dumps(body)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return json.loads(r.stdout) if r.stdout else {}
    except Exception:
        return {}


def beat(tag, **kv):
    if not TOKEN:
        return
    path = '/repos/%s/contents/progress/%s.json' % (REPO, tag)
    cur = _api('GET', path)
    sha = cur.get('sha') if isinstance(cur, dict) else None
    kv['tag'] = tag
    kv['ts'] = time.strftime('%H:%M:%S')
    raw = json.dumps(kv, ensure_ascii=False).encode('utf-8')
    body = {'message': 'hb ' + tag, 'content': base64.b64encode(raw).decode(), 'branch': 'main'}
    if sha:
        body['sha'] = sha
    _api('PUT', path, body)
