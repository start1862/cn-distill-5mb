# -*- coding: utf-8 -*-
import json, os, random, re
import torch
import tok as TK

# 特殊 token: 0=BOS 1=EOS 2=USER 3=BOT ; BPE 词表从 4 开始
BOS, EOS, USER, BOT = 0, 1, 2, 3

def _clean(s):
    s = str(s).replace('\r', ' ')
    s = re.sub(r'[ \t]{2,}', ' ', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()

def build_texts(raw_dir, limit=600000, seed=0):
    random.seed(seed)
    items = []
    spec = [('cqia', 'cqia.jsonl'), ('chat', 'chat.json'), ('belle', 'belle.json'), ('firefly', 'firefly.json')]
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
                q = _clean(o.get('instruction') or o.get('question') or '')
                i = _clean(o.get('input') or '')
                a = _clean(o.get('output') or o.get('target') or o.get('answer') or '')
                # firefly 风格：input 即问题，target 是回答
                if not q and i and a:
                    q, i = i, ''
                if i:
                    q = q + '\n' + i
                if len(q) < 3 or len(a) < 2:
                    continue
                bad_mark = ('下列', 'A.', 'B.', 'C.', 'D.', '成语', '出处', '答案为', '选择题', '填空', '阅读理解')
                if any(m in a[:120] for m in bad_mark):
                    continue
                bad_mark = ('下列', 'A.', 'B.', 'C.', 'D.', '成语', '出处', '答案为', '选择题', '填空', '阅读理解')
                if any(m in a[:120] for m in bad_mark):
                    continue
                if len(q) > 200 or len(a) > 200:
                    continue
                items.append((tag, q, a))
                n += 1
                if n >= limit:
                    break
        print('[data]', tag, n, flush=True)
    return items

def train_vocab(items, vocab_size=3000):
    sample = list(items)
    random.shuffle(sample)
    sample = sample[:30000]
    texts = []
    for tag, q, a in sample:
        texts.append(q.replace('\n', ' '))
        texts.append(a.replace('\n', ' '))
    piece = TK.train_bpe(texts, vocab_size=vocab_size, sample=len(texts))
    print('[data] bpe vocab', len(piece['vocab']), 'merges', len(piece['merges']), flush=True)
    return piece

def make_stream(items, piece, cache_path, max_tokens=6000000):
    parts = []
    starts = []
    cur = 0
    for tag, q, a in items:
        qids = TK.encode(piece, q.replace('\n', ' ')[:120])
        aids = TK.encode(piece, a.replace('\n', ' ')[:160])
        seg = [BOS, USER] + qids + [BOT] + aids + [EOS]
        starts.append(cur)
        cur += len(seg)
        parts.append(torch.tensor(seg, dtype=torch.long))
        if len(parts) % 150000 == 0:
            print('[data] enc', len(parts), flush=True)
    print('[data] total docs', len(parts), flush=True)
    stream = torch.cat(parts)
    del parts
    stream = stream[:max_tokens]
    starts = [x for x in starts if x + 8 < stream.numel()]
    print('[data] stream', tuple(stream.shape), 'docs', len(starts), flush=True)
    torch.save(stream, cache_path)
    torch.save(torch.tensor(starts, dtype=torch.long), cache_path + '.starts')
    return stream, starts

def sample_doc_batch(stream, starts, block, bs, gen):
    n = len(starts)
    pick = torch.randint(0, n, (bs,), generator=gen).tolist()
    xs, ys = [], []
    for i in pick:
        s0 = starts[i]
        seg = stream[s0:s0 + block + 1]
        if seg.numel() < block + 1:
            pad = block + 1 - seg.numel()
            seg = torch.cat([seg, torch.zeros(pad, dtype=torch.long)])
        xs.append(seg[:-1])
        ys.append(seg[1:])
    return torch.stack(xs), torch.stack(ys)

def val_batches(va, block, n):
    out = []
    step = block + 1
    k = max(0, (va.numel() - 1) // step)
    for i in range(min(n, k)):
        seg = va[i * step:(i + 1) * step]
        out.append((seg[:-1].unsqueeze(0), seg[1:].unsqueeze(0)))
    return out
