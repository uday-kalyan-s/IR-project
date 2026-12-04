"""Summarize stage timings from Kaggle's JSON event log without rerunning inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def summarize(entries, training, job):
    events = []
    for event in entries:
        data = event.get('data', '').strip()
        # Stop before the bootstrap replays the tail of the training log.
        events.append((float(event['time']), data))
        if data == 'Saved test predictions. Test gold has not been accessed.':
            break
    else:
        raise ValueError('The log does not contain completed test prediction')

    starts, encodings, progress = {}, [], {}
    for timestamp, data in events:
        match = re.match(r'^Batches:.*\|\s*(\d+)/(\d+)\s+\[', data)
        if match:
            done, total = map(int, match.groups())
            if done == 0:
                starts[total] = timestamp
            elif done == total and total in starts:
                encodings.append(dict(batches=total, start_seconds=starts.pop(total),
                                      end_seconds=timestamp))
        match = re.fullmatch(r'Reranked (\d+)/(\d+) queries', data)
        if match:
            done, total = map(int, match.groups())
            progress.setdefault(total, []).append((done, timestamp))

    freeze = [t for t, data in events if data.startswith('Frozen development selection:')]
    if len(freeze) != 1 or len(encodings) != 6:
        raise ValueError('Unexpected stage layout; inspect the run log before estimating')

    def throughput(total, depth):
        points = progress[total]
        intervals = []
        for (left, start), (right, end) in zip(points, points[1:]):
            intervals.append(dict(queries=right-left, elapsed_seconds=end-start))
        n = sum(x['queries'] for x in intervals)
        elapsed = sum(x['elapsed_seconds'] for x in intervals)
        if n <= 0 or elapsed <= 0:
            raise ValueError('Insufficient positive timing intervals')
        per_query = elapsed / n
        rates = [x['elapsed_seconds'] / x['queries'] for x in intervals]
        return dict(depth=depth, timed_queries=n, timed_seconds=elapsed,
                    seconds_per_query=per_query, queries_per_second=1/per_query,
                    seconds_per_query_min=min(rates), seconds_per_query_max=max(rates),
                    estimated_full_split_seconds=total*per_query, intervals=intervals)

    for entry in encodings:
        entry['elapsed_seconds'] = entry['end_seconds'] - entry['start_seconds']
    return {
        'hardware': 'One Tesla T4',
        'basis': 'Existing successful Kaggle run; no additional inference or test scoring',
        'full_run_seconds': job['elapsed_seconds'],
        'training_seconds': training['elapsed_seconds'],
        'encoding_passes': dict(zip(['pretrained_papers', 'dev_queries_pretrained',
                                    'trained_papers_dev', 'dev_queries_trained',
                                    'trained_papers_test', 'test_queries_trained'], encodings)),
        'dev_reranking': throughput(1400, 40),
        'test_reranking': throughput(1446, 20),
        'test_prediction_stage': dict(start_seconds=freeze[0], end_seconds=events[-1][0],
                                      elapsed_seconds=events[-1][0]-freeze[0]),
        'notes': [
            'Encoding and prediction-stage durations use logged event boundaries and are approximate.',
            'Reranking estimates use repeated 320-query progress intervals, excluding the first chunk.',
            'Per-query figures are amortized batch timings, not measured interactive request latency.',
            'The full test stage includes model reloads, paper re-encoding, retrieval, reranking, and file writes.',
            'Queue time and earlier failed runs are excluded.',
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log', type=Path, required=True)
    ap.add_argument('--run-dir', type=Path, required=True)
    args = ap.parse_args()
    report = summarize(json.loads(args.log.read_text()),
                       json.loads((args.run_dir/'training.json').read_text()),
                       json.loads((args.run_dir/'job_status.json').read_text()))
    report['source_log_sha256'] = hashlib.sha256(args.log.read_bytes()).hexdigest()
    output = args.run_dir/'timing.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({
        'training_minutes': report['training_seconds']/60,
        'full_run_minutes': report['full_run_seconds']/60,
        'paper_encoding_seconds': report['encoding_passes']['trained_papers_test']['elapsed_seconds'],
        'test_query_encoding_seconds': report['encoding_passes']['test_queries_trained']['elapsed_seconds'],
        'test_reranking_seconds_per_query': report['test_reranking']['seconds_per_query'],
        'test_reranking_estimated_minutes': report['test_reranking']['estimated_full_split_seconds']/60,
        'dev_reranking_estimated_minutes': report['dev_reranking']['estimated_full_split_seconds']/60,
        'test_prediction_minutes': report['test_prediction_stage']['elapsed_seconds']/60,
    }, indent=2))


if __name__ == '__main__':
    main()
