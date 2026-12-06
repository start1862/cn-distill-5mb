# -*- coding: utf-8 -*-
import sys, os, argparse
import torch
from model import MiniLM
import data as D

def gen(model, q, block, maxn=120, temp=0.8, topk=40, seed=0):
    torch.manual_seed(seed)
    body = q.replace('\n', ' ').encode('utf-8')
    ids = [D.BOS, D.USER] + list(body) + [D.BOT]
    out = []
    for _ in range(maxn):
        ctx = ids[-block:]
        x = torch.tensor([ctx], dtype=torch.long)
        with torch.no_grad():
            logits, _ = model(x)
        lg = logits[0, -1] / max(1e-6, temp)
        if topk > 0:
            th = torch.topk(lg, min(topk, lg.numel())).values.min()
            lg = torch.where(lg < th, torch.full_like(lg, -1e30), lg)
        probs = torch.softmax(lg, dim=-1)
        nxt = int(torch.multinomial(probs, 1).item())
        if nxt in (D.EOS, D.USER, D.BOS):
            break
        if nxt >= 256:
            continue
        ids.append(nxt)
        out.append(nxt)
    raw = bytes([b for b in out if b < 256])
    return raw.decode('utf-8', 'ignore')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--prompts', nargs='*', default=None)
    ap.add_argument('--temp', type=float, default=0.8)
    ap.add_argument('--topk', type=int, default=40)
    ap.add_argument('--maxn', type=int, default=120)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location='cpu')
    cfg = ck['cfg']
    m = MiniLM(261, cfg['d'], cfg['nh'], cfg['nl'], cfg['block'])
    m.load_state_dict(ck['model'])
    m.eval()
    print('[eval] ckpt=%s step=%s val=%s' % (a.ckpt, ck.get('step'), ck.get('val')), flush=True)
    print('[eval] params=%d d=%d nl=%d' % (sum(p.numel() for p in m.parameters()), cfg['d'], cfg['nl']), flush=True)
    qs = a.prompts or ['你好', '你是谁', '今天天气不错', '讲个笑话', '我有点累', '谢谢你', '你喜欢什么颜色', '明天要下雨吗']
    for q in qs:
        r = gen(m, q, cfg['block'], a.maxn, a.temp, a.topk)
        print('---', flush=True)
        print('问：' + q, flush=True)
        print('答：' + r, flush=True)

if __name__ == '__main__':
    main()
