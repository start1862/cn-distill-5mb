# -*- coding: utf-8 -*-
"""用 GitHub Release 存取大文件（单文件上限 2GB，适合 200M 模型）"""
import json, os, subprocess, tempfile

REPO = os.environ.get('HB_REPO', 'start1862/cn-distill-5mb')
TOKEN = os.environ.get('HB_TOKEN', '')
TAG = os.environ.get('REL_TAG', 'ckpt')
API = 'https://api.github.com'

def _curl(args, timeout=1800):
    r = subprocess.run(['curl', '-s'] + args, capture_output=True, text=True, timeout=timeout)
    return r.stdout

def _json(args, timeout=120):
    out = _curl(args, timeout)
    try:
        return json.loads(out) if out else {}
    except Exception:
        return {}

def ensure_release():
    r = _json(['-H', 'Authorization: Bearer ' + TOKEN, '-H', 'Accept: application/vnd.github+json',
               '%s/repos/%s/releases/tags/%s' % (API, REPO, TAG)])
    if r.get('id'):
        return r['id']
    r = _json(['-X', 'POST', '-H', 'Authorization: Bearer ' + TOKEN,
               '-H', 'Accept: application/vnd.github+json', '-H', 'Content-Type: application/json',
               '-d', json.dumps({'tag_name': TAG, 'name': TAG, 'draft': False, 'prerelease': True}),
               '%s/repos/%s/releases' % (API, REPO)])
    print('[rel] create', r.get('id'), r.get('message', ''), flush=True)
    return r.get('id')

def upload(local, name):
    rid = ensure_release()
    if not rid:
        return False
    assets = _json(['-H', 'Authorization: Bearer ' + TOKEN, '%s/repos/%s/releases/%s/assets' % (API, REPO, rid)])
    if isinstance(assets, list):
        for a in assets:
            if a.get('name') == name:
                _curl(['-X', 'DELETE', '-H', 'Authorization: Bearer ' + TOKEN,
                       '%s/repos/%s/releases/assets/%s' % (API, REPO, a['id'])])
    url = 'https://uploads.github.com/repos/%s/releases/%s/assets?name=%s' % (REPO, rid, name)
    out = _curl(['-X', 'POST', '-H', 'Authorization: Bearer ' + TOKEN,
                 '-H', 'Content-Type: application/octet-stream',
                 '-H', 'Accept: application/vnd.github+json',
                 '--data-binary', '@' + local, '--max-time', '3600', url], 3700)
    ok = '"id"' in out or 'browser_download_url' in out
    print('[rel] upload', name, os.path.getsize(local) // 1048576, 'MB ->', ok, flush=True)
    return ok

def download(name, local):
    rid = ensure_release()
    if not rid:
        return False
    assets = _json(['-H', 'Authorization: Bearer ' + TOKEN, '%s/repos/%s/releases/%s/assets' % (API, REPO, rid)])
    if not isinstance(assets, list):
        return False
    for a in assets:
        if a.get('name') == name:
            aid = a['id']
            os.makedirs(os.path.dirname(local) or '.', exist_ok=True)
            _curl(['-L', '-H', 'Authorization: Bearer ' + TOKEN,
                   '-H', 'Accept: application/octet-stream',
                   '%s/repos/%s/releases/assets/%s' % (API, REPO, aid),
                   '-o', local, '--max-time', '3600'], 3700)
            ok = os.path.exists(local) and os.path.getsize(local) > 1000
            print('[rel] download', name, '->', ok, flush=True)
            return ok
    print('[rel] not found', name, flush=True)
    return False
