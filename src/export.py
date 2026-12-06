# -*- coding: utf-8 -*-
import os, sys, json, argparse, struct
import torch
from model import MiniLM
import data as D

LIMIT = 5 * 1024 * 1024

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='out')
    ap.add_argument('--name', default='cnchat')
    return ap.parse_args()

def main():
    a = get_args()
    ck = torch.load(a.ckpt, map_location='cpu')
    cfg = ck['cfg']
    m = MiniLM(D.NF, cfg['d'], cfg['nh'], cfg['nl'], cfg['block'])
    m.load_state_dict(ck['model'])
    m.eval()
    sd = {k: v.float().numpy() for k, v in m.state_dict().items() if 'mask' not in k and k != 'head.weight'}
    print('[export] tensors', len(sd), 'fp32 bytes', sum(v.nbytes for v in sd.values()), flush=True)

    blobs = []
    meta = {'cfg': {k: cfg[k] for k in ('d', 'nh', 'nl', 'block')}, 'keys': []}
    off = 0
    for k, v in sd.items():
        b = v.astype('<f2').tobytes()
        meta['keys'].append([k, list(v.shape), off, len(b)])
        blobs.append(b)
        off += len(b)
    body = b''.join(blobs)
    hj = json.dumps(meta, ensure_ascii=False).encode('utf-8')
    payload = struct.pack('<I', len(hj)) + hj + body
    print('[export] payload bytes', len(payload), 'limit', LIMIT, flush=True)
    if len(payload) > LIMIT:
        print('[export] OVER LIMIT by', len(payload) - LIMIT, flush=True)
        if str(os.environ.get('HARD_LIMIT', '1')).strip() != '0':
            sys.exit(3)
        print('[export] soft limit, continue', flush=True)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, a.name + '.cwm')
    with open(p, 'wb') as f:
        f.write(payload)
    print('[export] wrote', p, os.path.getsize(p), 'bytes', flush=True)

if __name__ == '__main__':
    main()
