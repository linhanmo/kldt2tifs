import argparse
import functools
import multiprocessing
import shutil
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from imageio_ffmpeg import get_ffmpeg_exe
from tqdm import tqdm
if __package__:
    from .dataset_layout import add_dataset_args, datasets, frame_dir, video_groups
else:
    from dataset_layout import add_dataset_args, datasets, frame_dir, video_groups

def process_video(video_path, dataset_path):
    """返回 None 表示成功，返回字符串表示该视频无法解码被跳过。"""
    root = Path(dataset_path)
    video_path = Path(video_path)
    dest = frame_dir(root, video_path)
    if video_path.stat().st_size == 0:
        return f"{video_path.name}: 文件为空"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        result = subprocess.run([get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i",
                        str(video_path), "-t", "3", "-vf", "fps=7",
                        str(Path(tmp) / "%d.jpg")], capture_output=True)
        if result.returncode != 0:
            detail = result.stderr.decode('utf-8', 'replace').strip().splitlines()
            return f"{video_path.name}: {detail[-1] if detail else 'ffmpeg 解码失败'}"
        if not any(Path(tmp).glob("*.jpg")):
            return f"{video_path.name}: 未抽到帧"
        if dest.exists():
            shutil.rmtree(dest)
        Path(tmp).rename(dest)
    return None

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='按数据集抽取前 3 秒，每秒 7 帧')
    add_dataset_args(parser)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers 必须大于零')
    with multiprocessing.Pool(processes=args.workers) as pool:
        for root in datasets(args.dataset_path):
            for group, videos in video_groups(root).items():
                skipped = []
                for item in tqdm(pool.imap_unordered(
                        functools.partial(process_video, dataset_path=root), videos),
                        total=len(videos), desc=f'{root.name}/{group}', unit='视频'):
                    if item:
                        skipped.append(item)
                if skipped:
                    tqdm.write(f'{root.name}/{group}: 跳过 {len(skipped)} 个无法解码的视频')
                    for item in skipped:
                        tqdm.write(f'  跳过 {item}')


