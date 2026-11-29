import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKES = ('EvalCrafter', 'GenVideo', 'VideoPhy', 'VidProM')
REALS = ('MSVD', 'MSRVTT')
VIDEO_EXT = {'.mp4', '.avi', '.mov', '.mkv', '.gif'}


def add_dataset_args(parser):
    parser.add_argument('--dataset-path', nargs='+', type=Path, metavar='目录',
                        help='一个或多个数据集根目录；默认处理仓库下的六个数据集')


def datasets(paths):
    return [p.resolve() for p in paths] if paths else [ROOT / n for n in (*FAKES, *REALS)]


def _video_files(base):
    """用 scandir 递归收集视频文件，避免 pathlib 逐文件 stat 的开销。"""
    files = []
    stack = [base]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file() and os.path.splitext(entry.name)[1].lower() in VIDEO_EXT:
                    files.append(Path(entry.path))
    return sorted(files)


def video_groups(root):
    """以当前视频为准，避免迁移后残留的帧目录或 CSV 混入评测。"""
    base = root / 'video'
    groups = {}
    seen = set()
    for path in _video_files(base):
        rel = path.relative_to(base)
        if root.name.casefold() == 'genvideo' and rel.parts[0].casefold().startswith('real_'):
            continue
        stem = rel.with_suffix('')
        if stem in seen:
            raise ValueError(f'多个视频对应同一个帧目录：{root / "frames" / stem}')
        seen.add(stem)
        group = root.name if len(rel.parts) == 1 else rel.parts[0]
        groups.setdefault(group, []).append(path)
    if not groups:
        raise ValueError(f'找不到支持的视频：{base}')
    return groups


def frame_dir(root, video):
    return root / 'frames' / video.relative_to(root / 'video').with_suffix('')
