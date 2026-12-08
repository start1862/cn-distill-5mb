# -*- coding: utf-8 -*-
"""中文 BPE（增量合并版）：先按词频合并，避免 O(n^2) 全扫"""
import json
from collections import Counter

def train_bpe(texts, vocab_size=32000, min_freq=5, sample=60000):
    texts = texts[:sample]
    chars = Counter()
    for t in texts:
        chars.update(t)
    vocab = {}
    for c, n in chars.most_common():
        vocab[c] = len(vocab) + 4
    base = len(vocab)
    print('[bpe] base chars', base, flush=True)

    # 预切好，之后只在局部做合并
    corpus = [list(t) for t in texts]
    merges = []
    rounds = 0
    while len(vocab) < vocab_size:
        pairs = Counter()
        for doc in corpus:
            for i in range(len(doc) - 1):
                pairs[(doc[i], doc[i + 1])] += 1
        if not pairs:
            break
        # 一次批量取前 N 个高频对，减少扫描轮数
        take = min(400, vocab_size - len(vocab))
        for (a, b), cnt in pairs.most_common(take):
            if cnt < min_freq:
                break
            new = a + b
            if new in vocab:
                continue
            merges.append([a, b])
            vocab[new] = len(vocab) + 4
            for di in range(len(corpus)):
                doc = corpus[di]
                i = 0
                out = []
                hit = False
                while i < len(doc):
                    if i < len(doc) - 1 and doc[i] == a and doc[i + 1] == b:
                        out.append(new)
                        i += 2
                        hit = True
                    else:
                        out.append(doc[i])
                        i += 1
                if hit:
                    corpus[di] = out
        rounds += 1
        if rounds % 3 == 0:
            print('[bpe] vocab', len(vocab), 'rounds', rounds, flush=True)
    print('[bpe] final vocab', len(vocab), 'merges', len(merges), 'rounds', rounds, flush=True)
    return {'vocab': vocab, 'merges': merges}

def encode(piece, text):
    vocab = piece['vocab']
    ids = []
    i = 0
    n = len(text)
    while i < n:
        best = None
        for L in (6, 5, 4, 3, 2):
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
