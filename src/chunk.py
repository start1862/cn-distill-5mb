# -*- coding: utf-8 -*-
"""接力入口：拉 checkpoint -> 训 N 步 -> 推回 -> 触发下一节"""
import os, sys, json, subprocess, time
import relstore

STAGE = os.environ.get('STAGE', 'teacher')
CHUNK = os.environ.get('CHUNK', '2200')
VOCAB = os.environ.get('VOCAB', '16000')
OUT = os.environ.get('OUT', 'out')
RAW = os.environ.get('RAW', 'raw')
REPO = os.environ.get('HB_REPO', 'start1862/cn-distill-5mb')
TOKEN = os.environ.get('HB_TOKEN', '')
MAX_CHUNKS = int(os.environ.get('MAX_CHUNKS', '99'))
EXCLUDE = os.environ.get('CHUNK_EXCLUDE', '')

def log(*a):
    print(*a, flush=True)

def trigger_next(chunk_no):
    if not TOKEN:
        return
    name = os.path.basename(os.environ.get('GITHUB_WORKFLOW_REF', 'chunk.yml')).split('/')[0]
    wf = os.environ.get('CHUNK_WORKFLOW', 'chunk.yml')
    body = {'ref': 'main', 'inputs': {'chunk_no': str(chunk_no), 'stage': STAGE, 'chunk': CHUNK}}
    cmd = ['curl', '-s', '-X', 'POST',
           '-H', 'Authorization: Bearer ' + TOKEN,
           '-H', 'Accept: application/vnd.github+json',
           '-H', 'Content-Type: application/json',
           '-d', json.dumps(body),
           'https://api.github.com/repos/%s/actions/workflows/%s/dispatches' % (REPO, wf)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    log('[next] dispatch', wf, 'chunk', chunk_no, r.stdout[:120], r.returncode)

def other_running(my_run_id):
    if not TOKEN:
        return False
    out = subprocess.run(['curl', '-s', '-H', 'Authorization: Bearer ' + TOKEN,
                          '-H', 'Accept: application/vnd.github+json',
                          'https://api.github.com/repos/%s/actions/runs?status=in_progress&per_page=10' % REPO],
                         capture_output=True, text=True, timeout=60).stdout
    try:
        d = json.loads(out)
        for r in d.get('workflow_runs', []):
            if r.get('name') == 'chunk' and str(r.get('id')) != str(my_run_id):
                return True
    except Exception:
        pass
    return False

def main():
    my_id = os.environ.get('GITHUB_RUN_ID', '')
    if other_running(my_id):
        log('[lock] another chunk run in progress, exit')
        return
    chunk_no = int(os.environ.get('CHUNK_NO', '0'))
    log('[chunk] no.', chunk_no, 'stage', STAGE, 'steps', CHUNK)
    if chunk_no >= MAX_CHUNKS:
        log('[chunk] reached MAX_CHUNKS, stop')
        return

    os.makedirs(OUT, exist_ok=True)
    ck_name = '%s_last.pt' % STAGE
    ck_local = os.path.join(OUT, ck_name)
    resumed = False
    if relstore.download(ck_name, ck_local):
        resumed = True
        log('[chunk] resumed from existing', ck_name, os.path.getsize(ck_local) // 1048576, 'MB')
    if os.path.exists(os.path.join(OUT, 'vocab.json')):
        log('[chunk] vocab present')

    cmd = [sys.executable, 'train.py', '--stage', STAGE, '--steps', CHUNK,
           '--out', '../' + OUT, '--raw', '../' + RAW, '--threads', '4', '--vocab', VOCAB]
    if resumed:
        cmd += ['--resume', ck_local]
    log('[chunk] run', ' '.join(cmd))
    t0 = time.time()
    rc = subprocess.call(cmd)
    log('[chunk] train rc', rc, 'sec', round(time.time() - t0))

    final = os.path.join(OUT, ck_name)
    if os.path.exists(final):
        relstore.upload(final, ck_name)

    trigger_next(chunk_no + 1)

if __name__ == '__main__':
    main()
