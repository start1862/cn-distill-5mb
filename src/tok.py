# -*- coding: utf-8 -*-
"""极简中文 BPE：把常用汉字/词压成单 token，大幅提升每个 token 的信息量"""
import json, os, re
from collections import Counter

VOCAB_SIZE = 4000

def _split(text):
    return [c for c in text]

def train_bpe(texts, vocab_size=VOCAB_SIZE, min_freq=3):
    """学习高频字符对合并规则"""
    word_freq = Counter()
    for t in texts:
        for ch in t:
            word_freq[ch] += 1
    chars = [c for c, n in word_freq.most_common() if n >= min_freq]
    vocab = {c: i + 4 for i, c in enumerate(chars)}  # 0..3 留给特殊符号
    merges = []
    # 用字符对频率做若干轮合并（教学用简化版）
    corpus = [list(t) for t in texts[:20000]]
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
        merges.append([a, b])
        vocab[new] = len(vocab)
        for doc in corpus:
            i = 0
            while i < len(doc) - 1:
                if doc[i] == a and doc[i + 1] == b:
                    doc[i] = new
                    del doc[i + 1]
                else:
                    i += 1
    return {'vocab': vocab, 'merges': merges}

def encode(piece, text):
    vocab = piece['vocab']
    ids = []
    i = 0
    n = len(text)
    while i < n:
        best = None
        for L in (3, 2):
            if i + L <= n:
                sub = text[i:i + L]
                if sub in vocab:
                    best = sub
                    break
        if best is None:
            ch = text[i]
            ids.append(vocab.get(ch, 3))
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
