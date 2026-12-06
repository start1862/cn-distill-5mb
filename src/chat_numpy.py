# -*- coding: utf-8 -*-
import sys, json, struct, math
import numpy as np

NF = 261
BOS, EOS, USER, BOT, PAD = 256, 257, 258, 259, 260

def load(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        meta = json.loads(f.read(n).decode('utf-8'))
        body = f.read()
    sd = {}
    for k, shape, off, ln in meta['keys']:
        a = np.frombuffer(body[off:off + ln], dtype='<f2').astype(np.float32)
        sd[k] = a.reshape(shape)
    return meta['cfg'], sd

def ln(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * g + b

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))

def fwd(sd, cfg, idx):
    d, nh, nl = cfg['d'], cfg['nh'], cfg['nl']
    T = len(idx)
    x = sd['tok.weight'][idx] + sd['pos.weight'][:T]
    dh = d // nh
    for i in range(nl):
        p = 'blocks.%d.' % i
        h = ln(x, sd[p + 'ln1.weight'], sd[p + 'ln1.bias'])
        qkv = h @ sd[p + 'qkv.weight'].T
        q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
        q = q.reshape(T, nh, dh).transpose(1, 0, 2)
        k = k.reshape(T, nh, dh).transpose(1, 0, 2)
        v = v.reshape(T, nh, dh).transpose(1, 0, 2)
        att = q @ k.transpose(0, 2, 1) / math.sqrt(dh)
        mask = np.triu(np.ones((T, T)), 1).astype(bool)
        att = np.where(mask, -1e30, att)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        y = (att @ v).transpose(1, 0, 2).reshape(T, d)
        x = x + y @ sd[p + 'proj.weight'].T
        h2 = ln(x, sd[p + 'ln2.weight'], sd[p + 'ln2.bias'])
        x = x + gelu(h2 @ sd[p + 'fc1.weight'].T + sd[p + 'fc1.bias']) @ sd[p + 'fc2.weight'].T + sd[p + 'fc2.bias']
    x = ln(x, sd['lnf.weight'], sd['lnf.bias'])
    head = sd.get('head.weight')
    if head is None:
        head = sd['tok.weight']
    return x[-1] @ head.T

def answer(sd, cfg, q, maxn=160, temp=0.7, topk=20, seed=None):
    if seed is not None:
        np.random.seed(seed)
    body = q.replace('\n', ' ').encode('utf-8')
    ids = [BOS, USER] + list(np.frombuffer(body, dtype=np.uint8).astype(np.int64)) + [BOT]
    out = []
    for _ in range(maxn):
        ctx = ids[-cfg['block']:]
        lg = fwd(sd, cfg, np.array(ctx, dtype=np.int64))
        lg = lg / max(1e-6, temp)
        if topk > 0:
            th = np.sort(lg)[-topk]
            lg = np.where(lg < th, -1e30, lg)
        e = np.exp(lg - lg.max())
        p = e / e.sum()
        nxt = int(np.random.choice(len(p), p=p))
        if nxt in (EOS, USER, BOS):
            break
        if nxt >= 256:
            continue
        if nxt >= 256:
            continue
        ids.append(nxt)
        out.append(nxt)
    return bytes([x for x in out if x < 256]).decode('utf-8', 'ignore')

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'out/cnchat.cwm'
    cfg, sd = load(path)
    print('[load]', path, 'd=%d nl=%d vocab=%d' % (cfg['d'], cfg['nl'], sd['tok.weight'].shape[0]), flush=True)
    qs = sys.argv[2:] or ['你好', '你是谁', '今天天气不错', '给我讲个笑话', '我很累', '谢谢']
    for q in qs:
        print('Q:', q, flush=True)
        print('A:', answer(sd, cfg, q), flush=True)

if __name__ == '__main__':
    main()
