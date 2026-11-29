"""批量 AP 评测：对全部评测变量做笛卡尔积，逐个调用 eval.py。

评测变量（默认覆盖 eval.py 暴露的全部维度）：
    --encoder  16 个编码器
    --loss     l2 / cos
    --score    repo-kl / second-order
    每个真实集分别与四个假数据集中的各个视频组配对。

每个组合以独立子进程运行 eval.py（与单次评测完全一致、内存隔离），从 stdout
解析 AP 分数并写入汇总 CSV。每次运行都从头跑全部组合，并清空旧的汇总文件。
"""

import argparse
import codecs
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from utils.dataset_layout import FAKES, REALS, video_groups

REPO_ROOT = Path(__file__).resolve().parent

# eval.py --encoder 的 16 个选项
DEFAULT_ENCODERS = [
    'CLIP-16', 'CLIP-32', 'XCLIP-16', 'XCLIP-32',
    'DINO-base', 'DINO-large', 'ResNet-18', 'VGG-16',
    'EfficientNet-b4', 'MobileNet-v3',
    'SigLIP-base', 'SigLIP2-base', 'VAE-XL', 'VAE-v2-1',
    'ConvNeXtV2-base', 'ConvNeXtV2-large',
]
DEFAULT_LOSSES = ['l2', 'cos']
DEFAULT_SCORES = ['repo-kl', 'second-order']

AP_RE = re.compile(r'AP\s+Score:\s*([0-9]*\.?[0-9]+)')
KEY = ('encoder', 'loss', 'score', 'real', 'fake')
CSV_FIELDS = [*KEY, 'ap_score', 'status', 'elapsed_sec', 'log']


def discover_fakes(csv_dir, real_csv):
    """CSV 目录下除真实集以外的所有 csv，视作生成器（fake）评测对象。"""
    real_stem = Path(real_csv).stem
    return sorted(
        p.stem for p in csv_dir.glob('*.csv')
        if p.stem != real_stem and not p.stem.lower().startswith('real')
    )


def build_grid(encoders, losses, scores, reals, fakes):
    return [
        dict(zip(KEY, (e, l, s, r, f)))
        for e in encoders for l in losses for s in scores for r in reals for f in fakes
    ]


def append_rows(summary_path, rows):
    """逐条落盘，避免中途异常丢失已跑完的结果。"""
    new_file = not summary_path.is_file()
    with summary_path.open('a', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def run_one(combo, args, progress_label):
    """执行单个组合，返回结果行（ap_score 为 None 表示失败）。"""
    cmd = [
        args.python, '-u', str(REPO_ROOT / 'eval.py'),
        '--progress-label', progress_label,
        '--gpu-id', args.gpu_id, '--seed', str(args.seed),
        '--loss', combo['loss'], '--score', combo['score'],
        '--encoder', combo['encoder'],
        '--real-csv', str(args.real_paths[combo['real']]), '--fake-csv', str(args.fake_paths[combo['fake']]),
    ]
    tag = '_'.join(combo[k].replace('/', '__') for k in KEY)
    log_path = args.log_dir / f'{tag}.log'

    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'  # Windows 下避免 eval.py 打印中文/UTF-8 报编码错

    results_dir = REPO_ROOT / 'results'
    before = set(results_dir.glob('result_*.txt')) if results_dir.is_dir() else set()

    start = time.time()
    # tqdm uses carriage returns; forward chunks without waiting for a newline.
    with log_path.open('wb') as log, subprocess.Popen(
        cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
    ) as proc:
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        for chunk in iter(lambda: proc.stdout.read1(8192), b''):
            log.write(chunk)
            sys.stderr.write(decoder.decode(chunk))
            sys.stderr.flush()
        sys.stderr.write(decoder.decode(b'', final=True))
    elapsed = time.time() - start

    # eval.py 会把单次结果写到 results/result_<时间戳>.txt，归档到日志目录旁
    after = set(results_dir.glob('result_*.txt')) if results_dir.is_dir() else set()
    for extra in after - before:
        try:
            shutil.move(str(extra), str(log_path.with_suffix('.txt')))
        except OSError:
            pass

    match = AP_RE.search(log_path.read_text(encoding='utf-8', errors='replace'))
    if proc.returncode != 0 or match is None:
        return {
            **combo, 'ap_score': '', 'status': f'failed(exit={proc.returncode})',
            'elapsed_sec': f'{elapsed:.1f}', 'log': log_path.name,
        }
    return {
        **combo, 'ap_score': f'{float(match.group(1)):.4f}', 'status': 'ok',
        'elapsed_sec': f'{elapsed:.1f}', 'log': log_path.name,
    }


def print_matrix(rows, fakes):
    """按 (encoder, loss, score) 行 x 生成器列的 AP 矩阵，附均值。"""
    groups = {}
    for r in rows:
        groups.setdefault((r['encoder'], r['loss'], r['score']), {})[r['fake']] = r['ap_score']

    label_w = max(len('encoder/loss/score'), max(
        (len(f'{e}/{l}/{s}') for e, l, s in groups), default=0)) + 2
    col_w = max(8, max((len(f) for f in fakes), default=8) + 1)

    header = 'encoder/loss/score'.ljust(label_w) + ''.join(f.ljust(col_w) for f in fakes) + 'MEAN'
    print(header)
    print('-' * len(header))

    col_values = {f: [] for f in fakes}
    row_means = []
    for key, per_fake in groups.items():
        cells = []
        vals = []
        for f in fakes:
            v = per_fake.get(f, '')
            cells.append(v.ljust(col_w))
            if v:
                vals.append(float(v))
                col_values[f].append(float(v))
        mean = sum(vals) / len(vals) if vals else None
        if mean is not None:
            row_means.append(mean)
        print(f'{"/".join(key)}'.ljust(label_w) + ''.join(cells) + (f'{mean:.4f}' if mean is not None else '-'))

    print('-' * len(header))
    means = []
    for f in fakes:
        m = sum(col_values[f]) / len(col_values[f]) if col_values[f] else None
        means.append(f'{m:.4f}' if m is not None else '-')
    print('MEAN'.ljust(label_w) + ''.join(m.ljust(col_w) for m in means))
    if row_means:
        print(f'\nOverall mean AP ({len(row_means)} rows): {sum(row_means) / len(row_means):.4f}')


def main():
    parser = argparse.ArgumentParser(
        description='批量 AP 评测：对全部评测变量做笛卡尔积并逐个调用 eval.py',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--encoders', nargs='+', choices=DEFAULT_ENCODERS, default=DEFAULT_ENCODERS)
    parser.add_argument('--losses', nargs='+', default=DEFAULT_LOSSES, choices=DEFAULT_LOSSES)
    parser.add_argument('--scores', nargs='+', default=DEFAULT_SCORES, choices=DEFAULT_SCORES)
    parser.add_argument('--data-root', type=Path, default=REPO_ROOT)
    parser.add_argument('--fake-datasets', nargs='+', choices=FAKES, default=FAKES)
    parser.add_argument('--reals', nargs='+', choices=REALS, default=REALS)
    parser.add_argument('--fakes', nargs='+', help='指定组，例如 EvalCrafter/Gen2 或 VideoPhy')
    parser.add_argument('--csv-dir', type=Path, help='仅从此目录选择假集 CSV（兼容单目录模式）')
    parser.add_argument('--real-csv', type=Path, help='仅使用指定的真实集 CSV')
    parser.add_argument('--gpu-id', type=str, default='0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--python', type=str, default=sys.executable,
                        help='运行 eval.py 的解释器（默认当前解释器）')
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'results',
                        help='汇总 CSV 与日志的根目录')
    parser.add_argument('--summary', type=Path, default=None,
                        help='汇总 CSV 路径（默认 <output-dir>/dataset_batch_summary.csv）')
    parser.add_argument('--dry-run', action='store_true', help='只打印组合列表，不执行')
    args = parser.parse_args()

    args.log_dir = args.output_dir / 'batch_logs'
    summary_path = args.summary or (args.output_dir / 'dataset_batch_summary.csv')
    base = args.data_root.resolve()
    args.real_paths = ({args.real_csv.stem: args.real_csv.resolve()} if args.real_csv else
                       {n: base / n / 'csv' / f'{n}.csv' for n in args.reals})
    args.fake_paths = {}
    skipped = []
    if args.csv_dir:
        for n in args.fakes or discover_fakes(args.csv_dir, args.real_csv or 'real_MSRVTT.csv'):
            args.fake_paths[n] = (args.csv_dir / f'{n}.csv').resolve()
    else:
        for n in args.fake_datasets:
            for g in video_groups(base / n):
                key = n if g == n else f'{n}/{g}'
                if args.fakes and key not in args.fakes:
                    continue
                path = base / n / 'csv' / f'{g}.csv'
                if not path.is_file():
                    skipped.append(key)  # 预处理已判定该组无可评测视频（如不足 8 帧）
                    continue
                args.fake_paths[key] = path
    unknown = set(args.fakes or ()) - args.fake_paths.keys()
    if unknown or not args.fake_paths:
        parser.error(f'未找到指定的假集或视频组：{sorted(unknown)}')
    fakes = list(args.fake_paths)
    missing = [str(p) for p in (*args.real_paths.values(), *args.fake_paths.values()) if not p.is_file()]
    if missing:
        raise SystemExit(f'请先运行预处理，缺少 CSV：{missing}')

    grid = build_grid(args.encoders, args.losses, args.scores, args.real_paths, fakes)
    print(f'组合总数: {len(grid)}  '
          f'({len(args.encoders)} encoders x {len(args.losses)} losses x '
          f'{len(args.scores)} scores x {len(args.real_paths)} real x {len(fakes)} fake)')
    print(f'生成器: {fakes}')
    if skipped:
        print(f'跳过（无可用视频）: {skipped}')
    print(f'汇总文件: {summary_path}')

    if args.dry_run:
        for c in grid:
            print('  ' + ' | '.join(c[k] for k in KEY))
        return

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_path.is_file():
        summary_path.unlink()  # 每次从头跑，丢弃历史汇总
    for index, combo in enumerate(grid, start=1):
        label = ' | '.join(combo[k] for k in KEY)
        row = run_one(combo, args, f'[{index}/{len(grid)}] {label}')
        if row['status'] == 'ok':
            print(f"AP={row['ap_score']} ({row['elapsed_sec']}s)  {label}", flush=True)
        else:
            print(f"{row['status']}（详见 {row['log']}）  {label}", flush=True)
        append_rows(summary_path, [row])  # 逐条落盘

    # 汇总本次运行结果
    with summary_path.open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    selected = {tuple(c[k] for k in KEY) for c in grid}
    rows = [r for r in rows if tuple(r[k] for k in KEY) in selected]
    ok_rows = [r for r in rows if r['status'] == 'ok']

    print('\n' + '=' * 60)
    print('AP 汇总（行=encoder/loss/score，列=生成器）')
    print('=' * 60)
    for real in args.real_paths:
        print(f'\n真实集：{real}')
        print_matrix([r for r in ok_rows if r['real'] == real], fakes)

    successes = {tuple(r[k] for k in KEY) for r in ok_rows}
    failed = [r for r in rows if tuple(r[k] for k in KEY) not in successes]
    if failed:
        print(f'\n失败组合 {len(failed)} 个：')
        for r in failed:
            print(f"  {' | '.join(r[k] for k in KEY)}: {r['status']}")

    print(f'\n汇总 CSV: {summary_path}')
    print(f'单次结果与日志: {args.log_dir}')


if __name__ == '__main__':
    main()
