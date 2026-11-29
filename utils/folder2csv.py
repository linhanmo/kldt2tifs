import argparse
import csv
import os
from pathlib import Path
from tqdm import tqdm

if __package__:
    from .dataset_layout import FAKES, REALS, add_dataset_args, datasets, frame_dir, video_groups
else:
    from dataset_layout import FAKES, REALS, add_dataset_args, datasets, frame_dir, video_groups

FRAME_EXT = {'.jpg', '.jpeg', '.png'}


def frame_names(folder):
    """按帧序号排序返回目录内的帧文件名；用 scandir 避免逐文件 stat 的开销。"""
    try:
        with os.scandir(folder) as entries:
            names = []
            for entry in entries:
                stem, ext = os.path.splitext(entry.name)
                if stem.isdecimal() and ext.lower() in FRAME_EXT and entry.is_file():
                    names.append(entry.name)
    except FileNotFoundError:
        return []
    return sorted(names, key=lambda name: int(os.path.splitext(name)[0]))


def main(is_real, dataset_path, folder_paths=None):
    root = Path(dataset_path).resolve()
    roles = {n.lower(): n in REALS for n in (*FAKES, *REALS)}
    expected = roles.get(root.name.lower())
    if is_real is None:
        is_real = expected
    if is_real is None or (expected is not None and expected != is_real):
        raise ValueError(f'请检查 {root.name} 的 --is-real 参数')
    groups = video_groups(root)
    for group in folder_paths or groups:
        if group not in groups:
            raise ValueError(f'{root.name} 中没有视频组 {group}')
        rows = []
        short = 0
        missing = []
        for video in tqdm(groups[group], desc=f'{root.name}/{group}', unit='视频'):
            folder = frame_dir(root, video)
            names = frame_names(folder)
            if not names:
                missing.append(video.relative_to(root / 'video').as_posix())
                continue
            if len(names) < 8:
                short += 1
                continue
            rows.append((folder.as_posix(), (folder / names[0]).as_posix(),
                         'Real Video' if is_real else 'AI Video', int(not is_real),
                         len(names), [int(os.path.splitext(name)[0]) for name in names]))
        detail = []
        if short:
            detail.append(f'不足 8 帧 {short} 个')
        if missing:
            detail.append(f'未抽帧 {len(missing)} 个')
        if not rows:
            print(f'{root.name}/{group}: 没有任何可用视频（{"，".join(detail) or "无视频"}），跳过该组')
            stale = root / 'csv' / f'{group}.csv'
            if stale.is_file():
                stale.unlink()  # 清掉历史残留，避免被评测误用
        else:
            path = root / 'csv' / f'{group}.csv'
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix('.csv.tmp')
            with tmp.open('w', newline='', encoding='utf-8') as fh:
                writer = csv.writer(fh)
                writer.writerow(('content_path', 'image_path', 'type_id', 'label', 'frame_len', 'frame_seq'))
                writer.writerows(rows)
            tmp.replace(path)
            print(f'{path}: {len(rows)} 条' + (f'，跳过 {"，".join(detail)}' if detail else ''))
        for name in missing:
            print(f'  未抽帧跳过：{root.name}/{group}/{name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='按数据集标签生成视频帧索引')
    add_dataset_args(parser)
    parser.add_argument('--is-real', type=str.lower, choices=('true', 'false'),
                        help='已知数据集自动判断；其他目录须指定')
    parser.add_argument('--folders', nargs='+', help='只生成指定组的 CSV')
    args = parser.parse_args()
    for root in datasets(args.dataset_path):
        main(None if args.is_real is None else args.is_real == 'true', root, args.folders)
