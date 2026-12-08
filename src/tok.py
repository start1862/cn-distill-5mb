# -*- coding: utf-8 -*-
"""中文词表：一次 n-gram 频率统计，不做迭代合并（O(n) 快）"""
import json
from collections import Counter

SPECIAL = ['<pad>', '<unk>', '<bos>', '<eos>']

def train_bpe(texts, vocab_size=32000, min_freq=8, sample=40000):
    texts = texts[:sample]
    print('[vocab] building from', len(texts), 'docs', flush=True)

    # 1) 字符级频次
    chars = Counter()
    for t in texts:
        chars.update(t)
    print('[vocab] distinct chars', len(chars), flush=True)

    # 2) n-gram 频次（2..5），一次扫描全部累计
    ngrams = {n: Counter() for n in (2, 3, 4, 5)}
    for t in texts:
        L = len(t)
        for n in (2, 3, 4, 5):
            c = ngrams[n]
            for i in range(L - n + 1):
                c[t[i:i + n]] += 1
    for n in ngrams:
        print('[vocab] %d-gram distinct' % n, len(ngrams[n]), flush=True)

    vocab = {}
    for s in SPECIAL:
        vocab[s] = len(vocab)

    # 3) 先放高频字符（保证任何字都能编码）
    for c, _ in chars.most_common():
        if len(vocab) >= vocab_size:
            break
        vocab.setdefault(c, len(vocab))

    # 4) 按 n 从大到小放 n-gram，长的优先（压缩率高）
    for n in (5, 4, 3, 2):
        for g, cnt in ngrams[n].most_common():
            if len(vocab) >= vocab_size:
                break
            if cnt < min_freq:
                break
            if g in vocab:
                continue
            vocab[g] = len(vocab)
        print('[vocab] after %d-gram size' % n, len(vocab), flush=True)
        if len(vocab) >= vocab_size:
            break

    print('[vocab] final', len(vocab), flush=True)
    return {'vocab': vocab, 'merges': []}

def encode(piece, text):
    vocab = piece['vocab']
    ids = []
    i = 0
    n = len(text)
    while i < n:
        best = None
        for L in (5, 4, 3, 2):
            if i + L <= n and text[i:i + L] in vocab:
                best = text[i:i + L]
                break
        if best is None:
            ids.append(vocab.get(text[i], 1))
            i += 1
        else:
            ids.append(vocab[best])
            i += len(best)
    return ids

def decode(piece, ids):
    inv = {v: k for k, v in piece['vocab'].items()}
    return ''.join(inv.get(i, '') for i in ids)

def save(piece, path):
    json.dump(piece, open(path, 'w', encoding='utf-8'), ensure_ascii=False)

def load(path):
    return json.load(open(path, encoding='utf-8'))
