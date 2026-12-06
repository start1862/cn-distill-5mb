# -*- coding: utf-8 -*-
import base64, json, os, subprocess

REPO = os.environ.get('HB_REPO', 'start1862/cn-distill-5mb')
TOKEN = os.environ.get('HB_TOKEN', '')

def _api(method, path, body=None):
    cmd = ['curl', '-s', '-X', method,
           '-H', 'Authorization: Bearer ' + TOKEN,
           '-H', 'Accept: application/vnd.github+json',
           '-H', 'Content-Type: application/json',
           'https://api.github.com' + path]
    if body is not None:
        import tempfile
        fd, tmp = tempfile.mkstemp()
        with os.fdopen(fd, 'w') as f:
            json.dump(body, f)
        cmd += ['-d', '@' + tmp]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if body is not None:
            os.unlink(tmp)
        return json.loads(r.stdout) if r.stdout else {}
    except Exception as e:
        print('[store] err', e, flush=True)
        return {}

def put_file(local, remote):
    if not TOKEN:
        print('[store] no token', flush=True)
        return False
    raw = open(local, 'rb').read()
    b64 = base64.b64encode(raw).decode()
    path = '/repos/%s/contents/%s' % (REPO, remote)
    cur = _api('GET', path)
    sha = cur.get('sha') if isinstance(cur, dict) else None
    body = {'message': 'artifact ' + remote, 'content': b64, 'branch': 'main'}
    if sha:
        body['sha'] = sha
    r = _api('PUT', path, body)
    ok = bool(r.get('content'))
    print('[store] put', remote, len(raw), 'bytes ->', ok, flush=True)
    return ok

def get_file(remote, local):
    if not TOKEN:
        return False
    os.makedirs(os.path.dirname(local) or '.', exist_ok=True)
    url = 'https://api.github.com/repos/%s/contents/%s' % (REPO, remote)
    cmd = ['curl', '-sL', '--retry', '3', '--max-time', '600',
           '-H', 'Authorization: Bearer ' + TOKEN,
           '-H', 'Accept: application/vnd.github.raw',
           url, '-o', local]
    subprocess.run(cmd, capture_output=True, text=True, timeout=700)
    sz = os.path.getsize(local) if os.path.exists(local) else 0
    print('[store] get', remote, sz, 'bytes', flush=True)
    if sz < 16:
        return False
    return True

def _get_file_b64(remote, local):
    if not TOKEN:
        return False
    r = _api('GET', '/repos/%s/contents/%s' % (REPO, remote))
    if not isinstance(r, dict) or not r.get('content'):
        print('[store] get failed', remote, str(r)[:120], flush=True)
        return False
    raw = base64.b64decode(r['content'])
    os.makedirs(os.path.dirname(local) or '.', exist_ok=True)
    with open(local, 'wb') as f:
        f.write(raw)
    print('[store] get', remote, len(raw), 'bytes', flush=True)
    return True
