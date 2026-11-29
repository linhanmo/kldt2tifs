# KLDT2TIFS

## Environment Setup

Our codebase requires the following Python environment:

- Python >= 3.11.13

Follow these steps to set up the environment:

```bash
pip install -r requirements.txt
```

### 1. Create Dataset Directory Structure

```bash
mkdir GenVideo
cd GenVideo
mkdir video csv frames
```

### 2. Download and Organize Dataset真实视频MSRVTT别用genvideo里面的，去用MSRVTT官方原论文里面的数据，这里的MSRVTT是3帧版本的视频

```bash
wget https://modelscope.cn/datasets/cccnju/Gen-Video/resolve/master/GenVideo-Val.zip
unzip GenVideo-Val.zip
# 只导入 Fake；真实视频使用独立的 MSRVTT/video 和 MSVD/video。
mv GenVideo-Val/Fake/* video/
cd ..
```

### 3. Preprocessing Steps

在仓库根目录运行。默认按数据集目录决定标签，不需要移动视频：

| 数据集 | 标签 | 输入与 CSV |
| --- | --- | --- |
| EvalCrafter、GenVideo、VidProM | fake (1) | `video/<生成器>/...` → `csv/<生成器>.csv` |
| VideoPhy | fake (1) | `video/<视频>.mp4` → `csv/VideoPhy.csv` |
| MSVD、MSRVTT | real (0) | `video/<视频>` → `csv/MSVD.csv`、`csv/MSRVTT.csv` |

```bash
python utils/video2frame.py
python utils/folder2csv.py
python eval_batch.py
```

两个预处理脚本均可用 `--dataset-path MSVD VideoPhy` 只处理部分数据集，并按「数据集/组」显示 tqdm 进度条（设 `TQDM_DISABLE=1` 可关闭）。抽取前 3 秒、每秒 7 帧，每次运行都会逐视频重新抽取并覆盖已有帧（不复用旧结果，重跑即从头开始）；0 字节或无法解码的视频会跳过并计数，不会中断整批任务。帧目录保留视频相对路径并去掉扩展名。CSV 每行一个视频，不足 8 帧或未抽到帧的视频会跳过并计数；某组若一个可用视频都没有（如 1 秒视频只抽到 7 帧，例如 HotShot 组），会跳过整组并在汇总中列明。仅索引当前原视频，旧的 `GenVideo/csv/real_MSRVTT.csv` 不参与默认评测。

### Expected Dataset Structure

After proper processing, your dataset directory structure should look like this:

```
<dataset>/
├── video/
│   ├── <testsetA>/
│   │   ├── <video_id1>.mp4
│   │   ├── <video_id2>.mp4
│   │   └── ...
│   ├── <testsetB>/
│   │   ├── <video_idX>.mp4
│   │   └── ...
│   └── ... 
├── frames/
│   ├── <testsetA>/
│   │   ├── <video_id1>/
│   │   │   ├── 1.jpg
│   │   │   └── ...
│   │   └── ...
│   ├── <testsetB>/
│   │   └── ...
│   └── ... 
└── csv/
    ├── <testsetA>.csv
    ├── <testsetB>.csv
    └── ... 
```

For other datasets used in the paper (such as [EvalCrafter](https://github.com/evalcrafter/evalcrafter), [VideoPhy](https://github.com/Hritikbansal/videophy), and [VidProM](https://github.com/WangWenhao0716/VidProM)), you can download them from their official repositories and follow the same preprocessing steps described above.

## Inference

After completing dataset preprocessing, run inference using `eval.py`:

```bash
python eval.py --gpu-id 0 --loss l2 --encoder XCLIP-16 --real-csv MSRVTT/csv/MSRVTT.csv --fake-csv GenVideo/csv/Crafter.csv
```

批量模式将每个真实集分别与每个假集视频组配对，不合并不同数据集中的同名生成器。先预演，再去掉 `--dry-run` 执行：

```bash
python eval_batch.py --reals MSVD MSRVTT --fakes EvalCrafter/Gen2 GenVideo/Gen2 VideoPhy --encoders XCLIP-16 --losses l2 --scores repo-kl --dry-run
```

不指定筛选参数即使用全部组合。每个组合都作为独立子进程调用 `eval.py` 并显示一条独立的 tqdm 样本进度条（标签形如 `[3/3328] CLIP-16 | l2 | repo-kl | MSVD | VideoPhy`），子进程日志实时透传；每组评测完成后在终端打印其 AP 与耗时。预处理阶段被判为无可评测视频的组（CSV 缺失）会被自动跳过并在开头列明。结果保存在 `results/dataset_batch_summary.csv`，同时每个组合的完整日志与单次结果文件归档在 `results/batch_logs/`（`<组合>.log` 与 `<组合>.txt`）；每次运行都会先清空该汇总文件，从头跑完全部组合，不做断点续跑。单次评测沿用 `eval.py` 的设置，每侧最多读取 CSV 的前 1000 条。

## Acknowledgement

Some of the design of our video processing and dataset structure is adopted from [DeMamba](https://github.com/chenhaoxing/DeMamba). Thanks for their excellent work!
