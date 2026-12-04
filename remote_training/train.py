"""One bounded E5 training experiment. Test gold is never downloaded or opened."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def fuse(left, right, k=60):
    """Fuse indices, resolving score ties by paper index for repeatability."""
    scores = {}
    for ranking in (left, right):
        for rank, index in enumerate(ranking, 1):
            index = int(index)
            scores[index] = scores.get(index, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))


def negative_indices(rankings, gold_indices):
    return [next(int(d) for d in row if int(d) != gold)
            for row, gold in zip(rankings, gold_indices, strict=True)]


def blend_reranking(row, logits, depth, weight, k=60):
    """Weighted reciprocal ranks within the scored prefix, preserving its tail."""
    if not 5 <= depth <= len(row) or len(logits) < depth or not 0 <= weight <= 1:
        raise ValueError('Invalid reranking depth, scores, or blend weight')
    if any(not math.isfinite(float(score)) for score in logits[:depth]):
        raise ValueError('Reranker returned non-finite scores')
    positions = sorted(range(depth), key=lambda i: (-float(logits[i]), i))
    rerank_positions = {index: rank for rank, index in enumerate(positions, 1)}
    blended = sorted(range(depth), key=lambda i: (
        -((1 - weight) / (k + i + 1) + weight / (k + rerank_positions[i])), i))
    return [row[i] for i in blended] + list(row[depth:])


def score_rankings(rankings, queries, papers):
    from ir_project.metrics import summarize
    return {name: summarize([q.gold for q in queries],
                           [[papers[i].uid for i in row[:5]] for row in rows])
            for name, rows in rankings.items()}


def contrastive_loss(query_vectors, document_vectors, positives, negatives):
    """Keep similarity, masking, and loss in FP32 even under outer autocast."""
    import torch
    import torch.nn.functional as F

    device = query_vectors.device
    with torch.autocast(device.type, enabled=False):
        logits = 20 * F.normalize(query_vectors.float(), dim=-1) @ F.normalize(document_vectors.float(), dim=-1).T
        labels = torch.arange(len(positives), device=device)
        gold_ids = torch.tensor(positives, device=device)
        document_ids = torch.tensor(positives + negatives, device=device)
        duplicate = gold_ids[:, None] == document_ids[None, :]
        duplicate[labels, labels] = False
        logits = logits.masked_fill(duplicate, -1e9)
        return F.cross_entropy(logits, labels)


def train_model(model, texts, train, positives, negatives, cfg, output):
    import torch

    device = model.device
    cuda = device.type == 'cuda'
    model.train()
    model[0].auto_model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    scaler = torch.amp.GradScaler('cuda', enabled=cuda)
    rng = random.Random(cfg['seed'])
    steps = math.ceil(len(train) / cfg['batch_size']) * cfg['epochs']
    warmup = max(1, int(steps * 0.1))
    started = time.monotonic()
    step, losses = 0, []
    stopped = False
    # Shared gold papers are common: mask false in-batch negatives explicitly.
    for epoch in range(cfg['epochs']):
        order = list(range(len(train)))
        rng.shuffle(order)
        for start in range(0, len(order), cfg['batch_size']):
            if time.monotonic() - started >= cfg['train_minutes'] * 60:
                stopped = True
                break
            ids = order[start:start + cfg['batch_size']]
            pos = [positives[i] for i in ids]
            neg = [negatives[i] for i in ids]
            query_text = ['query: ' + train[i].text for i in ids]
            doc_text = ['passage: ' + texts[d] for d in pos + neg]
            optimizer.zero_grad(set_to_none=True)
            scale = min((step + 1) / warmup, max(0.0, (steps - step) / max(1, steps - warmup)))
            for group in optimizer.param_groups:
                group['lr'] = cfg['learning_rate'] * scale
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                q = model({k: v.to(device) for k, v in model.tokenize(query_text).items()})['sentence_embedding']
                d = model({k: v.to(device) for k, v in model.tokenize(doc_text).items()})['sentence_embedding']
            loss = contrastive_loss(q, d, pos, neg)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss; inspect training.log')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            losses.append(float(loss.detach()))
            if step % 25 == 0:
                elapsed = time.monotonic() - started
                progress = dict(step=step, planned_steps=steps, elapsed_seconds=elapsed,
                                estimated_remaining_seconds=elapsed / step * (steps - step),
                                mean_loss=sum(losses[-25:]) / len(losses[-25:]))
                write_json(output / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
            if step % 200 == 0:
                model.save(str(output / 'model-latest'))
        if stopped:
            break
    if not step:
        raise RuntimeError('No training steps completed')
    model.save(str(output / 'model-latest'))
    report = dict(steps=step, planned_steps=steps, time_limit_reached=stopped,
                  elapsed_seconds=time.monotonic() - started, mean_loss=sum(losses) / len(losses))
    write_json(output / 'training.json', report)
    del optimizer, scaler
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return report


def main():
    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from fetch_data import fetch_stage
    from ir_project.data import COLLECTION, DEV, TRAIN, TEST, read_papers, read_queries, write_predictions
    from ir_project.metrics import summarize
    from ir_project.retrieval import BM25

    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'selection.json').exists():
        raise ValueError('Use a fresh output directory; selection is already frozen')
    if not torch.cuda.is_available():
        raise RuntimeError('Kaggle GPU is required for this training job')
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.set_num_threads(4)
    # Record exact upstream revisions before any model loading.
    api = HfApi()
    cfg['dense_revision'] = api.model_info(cfg['dense_model']).sha
    cfg['reranker_revision'] = api.model_info(cfg['reranker']).sha
    cfg['gpu'] = torch.cuda.get_device_name(0)
    write_json(out / 'config.json', cfg)
    fetch_stage('dev', args.data_dir)
    papers = read_papers(args.data_dir / COLLECTION)
    train = read_queries(args.data_dir / TRAIN, labeled=True)
    dev = read_queries(args.data_dir / DEV, labeled=True)
    if (len(papers), len(train), len(dev)) != (7718, 12853, 1400):
        raise ValueError('Unexpected official dataset sizes')
    texts = [p.text for p in papers]
    uid_to_idx = {p.uid: i for i, p in enumerate(papers)}
    inputs = {name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
              for name in (COLLECTION, TRAIN, DEV)}
    write_json(out / 'input_hashes.json', inputs)
    bm25 = BM25(texts)
    print('Mining BM25 hard negatives from train only', flush=True)
    positives = [uid_to_idx[q.gold] for q in train]
    negatives = negative_indices([bm25.rank(q.text, 30) for q in train], positives)
    write_json(out / 'training_negatives.json',
               [{'post_id': q.post_id, 'positive': papers[p].uid, 'negative': papers[n].uid}
                for q, p, n in zip(train, positives, negatives, strict=True)])

    def dense_rank(model, queries):
        model.eval()
        docs = model.encode(['passage: ' + t for t in texts],
                            batch_size=cfg['inference_batch_size'], normalize_embeddings=True,
                            show_progress_bar=True)
        query_vectors = model.encode(['query: ' + q.text for q in queries],
                                     batch_size=cfg['inference_batch_size'], normalize_embeddings=True,
                                     show_progress_bar=True)
        return np.argsort(-(query_vectors @ docs.T), axis=1, kind='stable')[:, :100].tolist()

    model = SentenceTransformer(cfg['dense_model'], revision=cfg['dense_revision'], device='cuda')
    model.max_seq_length = cfg['max_length']
    bm_dev = [bm25.rank(q.text, 100) for q in dev]
    zero = dense_rank(model, dev)
    rankings = {'bm25': bm_dev, 'dense_zero_shot': zero,
                'hybrid_zero_shot': [fuse(b, d, cfg['rrf_k']) for b, d in zip(bm_dev, zero)]}
    # Persist the baseline before training starts.
    write_json(out / 'baseline_metrics.json',
               {name: summarize([q.gold for q in dev], [[papers[i].uid for i in row[:5]] for row in rows])
                for name, rows in rankings.items()})
    train_model(model, texts, train, positives, negatives, cfg, out)
    trained = dense_rank(model, dev)
    rankings['dense_trained'] = trained
    rankings['hybrid_trained'] = [fuse(b, d, cfg['rrf_k']) for b, d in zip(bm_dev, trained)]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    def make_reranker():
        kwargs = {'automodel_args': {'torch_dtype': torch.float16}} if cfg.get('reranker_fp16') else {}
        return CrossEncoder(cfg['reranker'], revision=cfg['reranker_revision'],
                            max_length=cfg.get('reranker_max_length', cfg['max_length']),
                            device='cuda', **kwargs)

    reranker = make_reranker()

    def rerank_scores(queries, rows):
        result = []
        # Bound memory and emit progress regularly during cross-encoder inference.
        for start in range(0, len(queries), 32):
            chunk = rows[start:start + 32]
            pairs = [(q.text, texts[i]) for q, row in zip(queries[start:start + 32], chunk)
                     for i in row[:cfg['rerank_depth']]]
            scores = np.asarray(reranker.predict(
                pairs, batch_size=cfg.get('reranker_batch_size', cfg['inference_batch_size']),
                activation_fct=torch.nn.Identity(), show_progress_bar=False)).reshape(len(chunk), -1)
            result.extend(scores.tolist())
            if start % 320 == 0:
                print(f'Reranked {min(start + 32, len(queries))}/{len(queries)} queries', flush=True)
        return result

    retrieval_scores = score_rankings(rankings, dev, papers)
    write_json(out / 'retrieval_metrics.json', retrieval_scores)
    bases = ['hybrid_zero_shot', 'hybrid_trained']
    if cfg.get('rerank_best_only'):
        bases = [max(retrieval_scores, key=lambda name: (
            retrieval_scores[name]['mrr_at_5'], retrieval_scores[name]['mrr_at_1']))]
    rerank_variants = {}
    for base in bases:
        logits = rerank_scores(dev, rankings[base])
        write_json(out / f'dev_{base}_reranker_logits.json', logits)
        for depth in cfg.get('rerank_depths', [cfg['rerank_depth']]):
            for weight in cfg.get('rerank_weights', [1.0]):
                name = f'{base}_rerank_d{depth}_w{weight:g}'
                rankings[name] = [blend_reranking(row, s, depth, weight)
                                  for row, s in zip(rankings[base], logits, strict=True)]
                rerank_variants[name] = dict(base=base, depth=depth, weight=weight)
    scores = {}
    for name, rows in rankings.items():
        uids = [[papers[i].uid for i in row[:5]] for row in rows]
        write_predictions(out / f'dev_{name}.tsv', dev, uids)
        scores[name] = summarize([q.gold for q in dev], uids)
    selected = max(scores, key=lambda name: (scores[name]['mrr_at_5'], scores[name]['mrr_at_1']))
    selection = dict(method=selected, dev_metrics=scores, config=cfg,
                     rerank_variant=rerank_variants.get(selected))
    write_json(out / 'selection.json', selection)
    print('Frozen development selection: ' + selected, flush=True)
    table = ['| Method | Dev MRR@1 | Dev MRR@5 |', '|---|---:|---:|']
    table += [f"| {name} | {s['mrr_at_1']:.4f} | {s['mrr_at_5']:.4f} |" for name, s in scores.items()]
    (out / 'results.md').write_text('\n'.join(table) + '\n\nSelected: ' + selected + '\n')

    # Only the selected system predicts test; no test labels enter this process.
    del reranker
    gc.collect()
    torch.cuda.empty_cache()
    fetch_stage('test', args.data_dir)
    test = read_queries(args.data_dir / TEST, labeled=False)
    if len(test) != 1446:
        raise ValueError('Unexpected test query count')
    if selected == 'bm25':
        rows = [bm25.rank(q.text, 5) for q in test]
    else:
        spec = rerank_variants.get(selected)
        base = spec['base'] if spec else selected
        if base == 'bm25':
            rows = [bm25.rank(q.text, 100) for q in test]
        else:
            source = str(out / 'model-latest') if 'trained' in base else cfg['dense_model']
            kwargs = {} if 'trained' in base else {'revision': cfg['dense_revision']}
            model = SentenceTransformer(source, device='cuda', **kwargs)
            model.max_seq_length = cfg['max_length']
            rows = dense_rank(model, test)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            if base.startswith('hybrid'):
                rows = [fuse(bm25.rank(q.text, 100), d, cfg['rrf_k']) for q, d in zip(test, rows)]
        if spec:
            reranker = make_reranker()
            # Test only scores the frozen selected depth, not the dev grid.
            cfg['rerank_depth'] = spec['depth']
            logits = rerank_scores(test, rows)
            rows = [blend_reranking(row, s, spec['depth'], spec['weight'])
                    for row, s in zip(rows, logits, strict=True)]
    uids = [[papers[i].uid for i in row[:5]] for row in rows]
    assert all(len(row) == len(set(row)) == 5 for row in uids)
    prediction_path = out / 'test_predictions.tsv'
    write_predictions(prediction_path, test, uids)
    write_json(out / 'prediction_manifest.json', {
        'queries': len(test), 'selected_method': selected,
        'selection_sha256': hashlib.sha256((out / 'selection.json').read_bytes()).hexdigest(),
        'test_queries_sha256': hashlib.sha256((args.data_dir / TEST).read_bytes()).hexdigest(),
        'predictions_sha256': hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
    })
    print('\n'.join(table), flush=True)
    print('Saved test predictions. Test gold has not been accessed.', flush=True)


if __name__ == '__main__':
    main()
