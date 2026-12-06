# -*- coding: utf-8 -*-
import json, os, random, re
import torch

# vocab: 0..255 = raw utf-8 bytes ; 256=BOS 257=EOS 258=USER 259=BOT 260=PAD
BOS, EOS, USER, BOT, PAD = 256, 257, 258, 259, 260
NF = 261
BYTE_OFF = 0

def _clean(s):
    s = str(s).replace('\r', ' ')
    s = re.sub(r'[ \t]{2,}', ' ', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()

def build_texts(raw_dir, limit=600000, seed=0):
    random.seed(seed)
    items = []
    spec = [('cqia', 'cqia.jsonl'), ('chat', 'chat.json'), ('belle', 'belle.json')]
    for tag, fn in spec:
        p = os.path.join(raw_dir, fn)
        if not os.path.exists(p):
            print('[data] missing', p, flush=True)
            continue
        n = 0
        with open(p, encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                q = _clean(o.get('instruction', ''))
                i = _clean(o.get('input', ''))
                a = _clean(o.get('output', ''))
                if i:
                    q = q + '\n' + i
                if len(q) < 3 or len(a) < 2:
                    continue
                if len(q) > 400 or len(a) > 700:
                    continue
                items.append((tag, q, a))
                n += 1
                if n >= limit:
                    break
        print('[data]', tag, n, flush=True)
    return items

def make_stream(items, block, cache_path, max_tokens=3000000):
    if os.path.exists(cache_path):
        a = torch.load(cache_path)
        print('[data] cache', a.shape, flush=True)
        return a.long()
    parts = []
    for tag, q, a in items:
        qb = ('\x01' + q.replace('\n', ' ') + '\x01').encode('utf-8')
        ab = a.replace('\n', ' ').encode('utf-8')
        seg = bytearray()
        seg += qb
        seg += ab
        t = torch.frombuffer(bytearray(seg), dtype=torch.uint8).long()
        parts.append(torch.tensor([BOS], dtype=torch.long))
        parts.append(t)
        parts.append(torch.tensor([EOS], dtype=torch.long))
        if len(parts) % 150000 == 0:
            print('[data] enc', len(parts) // 3, flush=True)
    print('[data] total docs', len(parts) // 3, flush=True)
    a = torch.cat(parts)
    del parts
    a = a[:max_tokens]
    print('[data] stream', a.shape, flush=True)
    torch.save(a[:1000], cache_path)
    return a

def sample_batch(stream, block, bs, gen, device=None):
    n = stream.numel()
    hi = n - block - 1
    if hi <= 1:
        raise ValueError('stream too short: n=%d block=%d hi=%d' % (n, block, hi))
    ix = torch.randint(0, hi, (bs,), generator=gen)
    x = torch.stack([stream[i:i + block] for i in ix])
    y = torch.stack([stream[i + 1:i + 1 + block] for i in ix])
    if device is not None:
        x = x.to(device)
        y = y.to(device)
    return x, y

def split_stream(stream, block, n_val=60):
    n = stream.numel()
    n_val = max(1, min(n_val, n // (block * 4)))
    val_start = max(block + 2, n - n_val * block)
    print('[data] split train=%d val=%d' % (val_start, n - val_start), flush=True)
    return stream[:val_start], stream[val_start:]

def val_batches(val, block, nb=20):
    out = []
    n = val.numel()
    for i in range(nb):
        s = (i * block) % max(1, n - block - 1)
        x = val[s:s + block].unsqueeze(0)
        y = val[s + 1:s + 1 + block].unsqueeze(0)
        out.append((x, y))
    return out
