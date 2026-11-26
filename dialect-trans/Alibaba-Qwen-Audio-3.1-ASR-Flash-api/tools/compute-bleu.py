#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Compute BLEU score for translation/ASR results using sacrebleu.

Usage:
    python compute-bleu.py [--char={0,1}] [--v={0,1}] [--tokenize=zh] test.ref test.hyp > test.bleu

The reference and hypothesis files share the same format:
    utt_id text
The text is passed directly to sacrebleu for tokenization and BLEU computation,
without extra preprocessing (no punctuation removal, no case folding, no tag stripping).
"""

import sys
import codecs
import sacrebleu


def usage():
    print("compute-bleu.py : compute BLEU score for translation/ASR results "
          "using sacrebleu.")
    print("         usage : python compute-bleu.py [--char={0,1}] [--v={0,1}] "
          "[--tokenize=zh] test.ref test.hyp > test.bleu")


if __name__ == '__main__':
    if len(sys.argv) == 1:
        usage()
        sys.exit(0)

    verbose = 1
    tokenize = 'zh'  # default to zh tokenizer for Chinese

    # Parse optional flags (--char accepted for backward compatibility, ignored)
    while len(sys.argv) > 3:
        a = '--char='
        if sys.argv[1].startswith(a):
            del sys.argv[1]
            continue
        a = '--v='
        if sys.argv[1].startswith(a):
            b = sys.argv[1][len(a):].lower()
            del sys.argv[1]
            verbose = 0
            try:
                verbose = int(b)
            except Exception:
                if b == 'true' or b != '0':
                    verbose = 1
            continue
        a = '--tokenize='
        if sys.argv[1].startswith(a):
            tokenize = sys.argv[1][len(a):]
            del sys.argv[1]
            continue
        # ignore unknown switches
        del sys.argv[1]
        continue

    ref_file = sys.argv[1]
    hyp_file = sys.argv[2]

    # Read hypothesis file: utt_id text
    rec_set = {}
    with codecs.open(hyp_file, 'r', 'utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            fid = parts[0]
            text = parts[1] if len(parts) > 1 else ''
            rec_set[fid] = text

    # Read reference file and collect aligned pairs
    all_refs = []
    all_hyps = []

    for line in codecs.open(ref_file, 'r', 'utf-8'):
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        fid = parts[0]
        if fid not in rec_set:
            continue
        ref_text = parts[1] if len(parts) > 1 else ''
        hyp_text = rec_set[fid]

        all_refs.append(ref_text)
        all_hyps.append(hyp_text)

        if verbose:
            # Per-sentence BLEU using sacrebleu
            bleu = sacrebleu.sentence_bleu(hyp_text, [ref_text],
                                           tokenize=tokenize)
            print('\nutt: %s' % fid)
            print('BLEU: %6.2f' % bleu.score)
            print('  precisions: %s' % ' '.join(
                ['%d-gram=%.4f' % (i + 1, p)
                 for i, p in enumerate(bleu.precisions)]))
            print('  brevity_penalty=%.4f  ratio=%.4f  hyp_len=%d  ref_len=%d' %
                  (bleu.bp, bleu.sys_len / bleu.ref_len if bleu.ref_len > 0
                   else 0.0, bleu.sys_len, bleu.ref_len))

    if verbose:
        print('\n==========================================================='
              '========================')
        print()

    # Corpus-level BLEU using sacrebleu
    if len(all_refs) > 0:
        bleu = sacrebleu.corpus_bleu(all_hyps, [all_refs], tokenize=tokenize)
    else:
        bleu = sacrebleu.BLEU(tokenize=tokenize)
        bleu.score = 0.0

    print('Overall BLEU -> %6.2f' % bleu.score)
    print('  precisions: %s' % ' '.join(
        ['%d-gram=%.4f' % (i + 1, p) for i, p in enumerate(bleu.precisions)]))
    print('  brevity_penalty=%.4f  hyp_len=%d  ref_len=%d  num_sentences=%d' %
          (bleu.bp, bleu.sys_len, bleu.ref_len, len(all_refs)))

    if verbose:
        print()
        print('==========================================================='
              '========================')