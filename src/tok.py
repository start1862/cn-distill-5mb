# -*- coding: utf-8 -*-
"""中文 BPE：从字节级出发，学到高频词块，压缩率约 3-4 倍"""
import json
from collections import Counter

def train_bpe(texts, vocab_size=3000, min_freq=5):
    # 先统计所有字符
    chars = Counter()
    for t in texts:
        chars.update(t)
    vocab = {}
    for c, n in chars.most_common():
        vocab[c] = len(vocab) + 4
    # 字符对合并：反复找最高频相邻对
    corpus = [list(t) for t in texts]
    merges = []
    while len(vocab) < vocab_size:
        pairs = Counter()
        for doc in corpus:
            for i in range(len(doc) - 1):
                pairs[(doc[i], doc[i + 1])] += 1
        if not pairs:
            break
        (a, b), cnt = pairs.most_common(1)[0]
        if cnt < min_freq:
            break
        new = a + b
        if new in vocab:
            # 避免重复，跳过这个对继续找
            break
        merges.append([a, b])
        vocab[new] = len(vocab) + 4
        # 就地合并
        for di in range(len(corpus)):
            doc = corpus[di]
            i = 0
            out = []
            while i < len(doc):
                if i < len(doc) - 1 and doc[i] == a and doc[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(doc[i])
                    i += 1
            corpus[di] = out
    return {'vocab': vocab, 'merges': merges}

def encode(piece, text):
    vocab = piece['vocab']
    ids = []
    i = 0
    n = len(text)
    while i < n:
        best = None
        for L in (4, 3, 2):
            if i + L <= n and text[i:i + L] in vocab:
                best = text[i:i + L]
                break
        if best is None:
            ids.append(vocab.get(text[i], 3))
            i += 1
        else:
            ids.append(vocab[best])
            i += len(best)
    return ids

def decode(piece, ids):
    inv = {}
    for k, v in piece['vocab'].items():
        inv[v] = k
    return ''.join(inv.get(i, '') for i in ids)

def save(piece, path):
    json.dump(piece, open(path, 'w', encoding='utf-8'), ensure_ascii=False)

def load(path):
    return json.load(open(path, encoding='utf-8'))
