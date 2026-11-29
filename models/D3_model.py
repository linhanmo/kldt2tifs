import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from transformers import CLIPVisionModel, XCLIPVisionModel, AutoModel,SiglipVisionModel
import torchvision.models as models
from sklearn.linear_model import LinearRegression
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 所有 --encoder 选项的权重都从本地目录加载，推理过程不访问网络。
# 默认 <repo>/models/checkpoints，可用 D3_MODEL_ROOT 环境变量指向别处。
CHECKPOINT_ROOT = Path(os.environ.get(
    "D3_MODEL_ROOT",
    Path(__file__).resolve().parents[1] / "models" / "checkpoints",
))
TRANSFORMERS_ENCODERS = {
    'CLIP-16': CLIPVisionModel,
    'CLIP-32': CLIPVisionModel,
    'XCLIP-16': XCLIPVisionModel,
    'XCLIP-32': XCLIPVisionModel,
    'SigLIP-base': SiglipVisionModel,
    'SigLIP2-base': SiglipVisionModel,
}
TIMM_ENCODERS = {
    'MobileNet-v3': 'mobilenetv3_large_100',
    'ResNet-18': 'resnet18',
    'VGG-16': 'vgg16',
    'EfficientNet-b4': 'efficientnet_b4',
    'DINO-base': 'vit_base_patch16_dinov3',
    'DINO-large': 'vit_large_patch16_dinov3',
    'ConvNeXtV2-base': 'convnextv2_base.fcmae_ft_in22k_in1k',
    'ConvNeXtV2-large': 'convnextv2_large.fcmae_ft_in22k_in1k',
}
VAE_ENCODERS = ('VAE-XL', 'VAE-v2-1')
SD21_UNET = 'sd21-unet'  # 两个 VAE encoder 共用的 SD2.1 UNet


def local_checkpoint(encoder_type):
    path = CHECKPOINT_ROOT / encoder_type
    if not path.is_dir():
        raise FileNotFoundError(
            f"Local weights for '{encoder_type}' not found at {path}. "
            f"Download them with: python utils/fetch_encoders.py --only {encoder_type}"
        )
    return path


def load_transformers_encoder(cls, encoder_type):
    return cls.from_pretrained(local_checkpoint(encoder_type), local_files_only=True)


def load_diffusers_encoder(cls_name, checkpoint, subfolder):
    import diffusers
    return getattr(diffusers, cls_name).from_pretrained(
        local_checkpoint(checkpoint), subfolder=subfolder, local_files_only=True
    )


def load_timm_encoder(encoder_type):
    model = timm.create_model(TIMM_ENCODERS[encoder_type], pretrained=False, num_classes=0)
    path = local_checkpoint(encoder_type)
    weights = sorted(path.glob('*.safetensors')) or sorted(path.glob('*.bin'))
    if not weights:
        raise FileNotFoundError(f"No weight file found in {path}")
    incompatible = timm.models.load_checkpoint(model, str(weights[0]), strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(
            f"{weights[0].name} does not match {encoder_type}: "
            f"missing {sorted(incompatible.missing_keys)[:5]}"
        )
    return model.eval()


def visualize_kl_3d_vs_first_frame(mu, cov_type="identity"):
    """
    仅新增3D KL矩阵图，核心逻辑（帧vs第一帧）不变，保留所有原有样式/标题/颜色
    :param mu: Tensor，形状 [1, t, d]
    :param cov_type: 协方差类型（"identity"或自定义Tensor）
    """
    from matplotlib import pyplot as plt
    # ---------------------- 1. 数据校验与预处理（完全保留原有逻辑） ----------------------
    if not isinstance(mu, torch.Tensor):
        raise TypeError(f"mu必须是PyTorch Tensor类型，当前为 {type(mu)}")
    if len(mu.shape) != 3 or mu.shape[0] != 1:
        raise ValueError(f"mu的形状必须为 [1, t, d]，当前为 {mu.shape}")

    _, t, d = mu.shape
    num_frames = t
    frame_indices = torch.arange(num_frames)
    mu_frames = mu[0]  # [t, d]

    # 协方差处理（完全保留原有逻辑）
    if cov_type == "identity":
        cov_frames = torch.eye(d, device=mu.device, dtype=mu.dtype).unsqueeze(0).repeat(t, 1, 1)
    else:
        if not isinstance(cov_type, torch.Tensor) or len(cov_type.shape) != 4 or cov_type.shape[0] != 1:
            raise ValueError(f"自定义协方差形状必须为 [1, t, d, d]，当前为 {cov_type.shape}")
        cov_frames = cov_type[0]  # [t, d, d]

    # 提取第一帧基准（完全保留）
    mu_first = mu_frames[0]
    cov_first = cov_frames[0]

    # ---------------------- 2. KL散度计算（核心逻辑不变：仅计算帧vs第一帧，新增矩阵仅用于绘图） ----------------------
    def kl_divergence_gaussian(mean1, cov1, mean2, cov2):
        """完全保留原有KL计算逻辑，样式/参数不变"""
        eps = 1e-6 * torch.eye(d, device=mean1.device, dtype=mean1.dtype)
        cov2_reg = cov2 + eps
        cov1_reg = cov1 + eps

        cov2_inv = torch.inverse(cov2_reg)
        cov1_det = torch.det(cov1_reg)
        cov2_det = torch.det(cov2_reg)

        term1 = torch.trace(cov2_inv @ cov1_reg)
        mean_diff = mean2 - mean1
        term2 = mean_diff.T @ cov2_inv @ mean_diff
        term3 = torch.log(cov2_det / cov1_det)

        kl = 0.5 * (term1 + term2.squeeze() - d + term3)
        return torch.clamp(kl, min=0.0)

    # 核心逻辑：仅计算帧vs第一帧的KL（完全保留）
    kl_vs_first = torch.zeros(num_frames, device=mu.device, dtype=mu.dtype)
    for i in range(num_frames):
        kl_vs_first[i] = kl_divergence_gaussian(mu_frames[i], cov_frames[i], mu_first, cov_first)

    # 仅为绘图新增：计算所有帧两两KL矩阵（不影响核心逻辑）
    kl_matrix = torch.zeros((num_frames, num_frames), device=mu.device, dtype=mu.dtype)
    for i in range(num_frames):
        for j in range(num_frames):
            kl_matrix[i, j] = kl_divergence_gaussian(mu_frames[i], cov_frames[i], mu_frames[j], cov_frames[j])

    # ---------------------- 3. 可视化（仅新增第1个子图，原有2个子图样式/标题/颜色全保留） ----------------------
    # 转换为NumPy（仅绘图环节，完全保留原有转换逻辑）
    kl_vs_first_np = kl_vs_first.cpu().detach().numpy()
    frame_indices_np = frame_indices.cpu().numpy()
    mean_kl = torch.mean(kl_vs_first).cpu().detach().numpy()
    median_kl = torch.median(kl_vs_first).cpu().detach().numpy()

    # 画布改为1行3列（仅新增第1个子图）
    fig = plt.figure(figsize=(24, 7))

    # 新增子图1：3D KL矩阵曲面图（仅加图，不改动原有逻辑）
    ax1 = fig.add_subplot(131, projection='3d')
    X, Y = np.meshgrid(frame_indices_np, frame_indices_np)
    Z = kl_matrix.cpu().detach().numpy()
    # 绘制3D曲面（保留原有配色风格）
    surf = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, linewidth=0.2, antialiased=True)
    cbar1 = fig.colorbar(surf, ax=ax1, shrink=0.6, aspect=10, label='KL Divergence')
    # 矩阵图标题还原为你需要的样式
    ax1.set_xlabel('Source Frame Index', fontsize=11)
    ax1.set_ylabel('Target Frame Index', fontsize=11)
    ax1.set_zlabel('KL Divergence', fontsize=11)
    ax1.set_title('3D KL Divergence Matrix (Frame vs Frame)', fontsize=13, fontweight='bold')
    ax1.view_init(elev=30, azim=45)

    # 原有子图1 → 现在子图2：3D时序折线图（样式/标题/颜色完全保留）
    ax2 = fig.add_subplot(132, projection='3d')
    Y_fixed = np.zeros(num_frames)
    ax2.plot(frame_indices_np, Y_fixed, kl_vs_first_np,
             color='#E63946', linewidth=3, marker='o', markersize=5,
             label='KL(Frame || First Frame)')
    ax2.plot(frame_indices_np, Y_fixed, [mean_kl] * num_frames,
             color='#2E86AB', linestyle='--', linewidth=2,
             label=f'Mean KL: {mean_kl:.4f}')
    ax2.set_xlabel('Frame Index', fontsize=11)
    ax2.set_ylabel('Key Frame (Fixed = 0)', fontsize=11)
    ax2.set_zlabel('KL Divergence', fontsize=11)
    ax2.set_title('3D KL Divergence vs Key Frame (Timeline)', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.view_init(elev=20, azim=60)

    # 原有子图2 → 现在子图3：3D直方图（样式/标题/颜色完全保留）
    ax3 = fig.add_subplot(133, projection='3d')
    bins = 15
    counts, bin_edges = np.histogram(kl_vs_first_np, bins=bins)
    x_pos = (bin_edges[:-1] + bin_edges[1:]) / 2
    y_pos = np.zeros_like(x_pos)
    z_pos = np.zeros_like(x_pos)
    dx = (bin_edges[1] - bin_edges[0]) * 0.8
    dy = 0.5
    dz = counts
    ax3.bar3d(x_pos, y_pos, z_pos, dx, dy, dz,
              color=plt.cm.Reds(np.linspace(0.4, 0.8, bins)), alpha=0.8)
    ax3.plot([mean_kl, mean_kl], [0, 0.5], [0, max(counts)],
             color='#F18F01', linewidth=3, linestyle='--',
             label=f'Mean: {mean_kl:.4f}')
    ax3.plot([median_kl, median_kl], [0, 0.5], [0, max(counts)],
             color='#C73E1D', linewidth=3, linestyle='-.',
             label=f'Median: {median_kl:.4f}')
    ax3.set_xlabel('KL Divergence Value', fontsize=11)
    ax3.set_ylabel('Frequency (Depth)', fontsize=11)
    ax3.set_zlabel('Count', fontsize=11)
    ax3.set_title('3D Distribution of KL Divergence Values', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.view_init(elev=25, azim=45)

    plt.tight_layout()
    plt.show()

    # ---------------------- 4. 统计信息输出（完全保留原有逻辑） ----------------------
    max_kl = torch.max(kl_vs_first).cpu().detach().numpy()
    max_idx = torch.argmax(kl_vs_first).cpu().detach().numpy()
    min_kl = torch.min(kl_vs_first).cpu().detach().numpy()
    min_idx = torch.argmin(kl_vs_first).cpu().detach().numpy()

    print("=== KL散度统计信息（所有帧 vs 第一帧） ===")
    print(f"均值: {mean_kl:.4f}")
    print(f"中位数: {median_kl:.4f}")
    print(f"最大值: {max_kl:.4f} (帧索引: {max_idx})")
    print(f"最小值: {min_kl:.4f} (帧索引: {min_idx})")
class D3_model(nn.Module):
    def __init__(self, encoder_type = 'CLIP-16', loss_type = 'cos'):
        super(D3_model, self).__init__()
        self.loss_type = loss_type
        self.encoder_type = encoder_type

        if encoder_type in VAE_ENCODERS:
            self.unet = load_diffusers_encoder('UNet2DConditionModel', SD21_UNET, 'unet').to(DEVICE).eval()
            self.encoder = load_diffusers_encoder('AutoencoderKL', encoder_type, 'vae')
            self.vae_scaling_factor = self.encoder.config.scaling_factor
            self.encoder.eval()

        elif encoder_type in TRANSFORMERS_ENCODERS:
            self.encoder = load_transformers_encoder(TRANSFORMERS_ENCODERS[encoder_type], encoder_type)

        elif encoder_type in TIMM_ENCODERS:
            self.encoder = load_timm_encoder(encoder_type)

        else:
            raise ValueError(f"Unknown encoder: {encoder_type}")

    def forward(self, x):
        b, t, _, h, w = x.shape
        images = x.reshape(-1, 3, h, w)
        if 'VAE' in self.encoder_type:

            # VAE要求输入像素值归一化到[-1, 1]（原有输入若为[0,1]需转换）

            images = 2.0 * images - 1.0  # [0,1] → [-1,1]
            with torch.no_grad():  # VAE仅作为编码器，关闭梯度
                # 编码得到隐空间分布，采样得到隐向量
                latent_dist = self.encoder.encode(images).latent_dist
                outputs = latent_dist.sample()
                # 应用缩放因子（SD VAE标准操作）
                outputs = outputs * self.vae_scaling_factor

                time = torch.tensor([500]).to(DEVICE)  # Timestep
                #noise = torch.randn_like(outputs)
                # 向整个视频 Batch 添加噪声
                #noisy_latents = scheduler.add_noise(outputs, noise, time)
                # SD 2.1 Base 的 cross_attention_dim 是 1024
                # 提供空文本嵌入作为 condition

                encoder_hidden_states = torch.zeros((1, 1, 1024)).to(DEVICE)
                outputs_list = []

                # 原始 outputs 形状: [16,4,28,28] (batch_size=16, channel=4, height=28, width=28)
                batch_size = outputs.shape[0]

                # 逐帧（逐样本）计算
                for i in range(batch_size):
                    # 取出第 i 个样本，保持维度（加 unsqueeze(0) 避免维度丢失）
                    # 单样本形状: [1,4,28,28]
                    single_output = outputs[i].unsqueeze(0)

                    # 对应的时间步和编码器隐藏状态（需匹配单样本维度）
                    # 如果 t 是 [16] 形状，取 t[i].unsqueeze(0)；如果 t 是标量/[1]，直接用 t
                    single_t = time[i].unsqueeze(0) if len(time.shape) > 0 and time.shape[0] == batch_size else time
                    # encoder_hidden_states 同理，需适配单样本输入
                    single_enc_hidden = encoder_hidden_states[i].unsqueeze(0) if len(
                        encoder_hidden_states.shape) > 0 and encoder_hidden_states.shape[
                                                                                     0] == batch_size else encoder_hidden_states

                    # 逐样本传入 unet 计算
                    single_result = self.unet(single_output, single_t, single_enc_hidden).sample

                    # 将单样本结果添加到列表
                    outputs_list.append(single_result)

                # 将列表中的结果拼接回原始 batch 维度
                outputs = torch.cat(outputs_list, dim=0)


        elif self.encoder_type in TRANSFORMERS_ENCODERS:
            outputs = self.encoder(images, output_hidden_states=True)
            outputs = outputs.pooler_output

            # ========== 原有CNN编码器逻辑 ==========
        else:
            with torch.no_grad():  # CNN编码器关闭梯度，和其他编码器一致
                outputs = self.encoder(images)

        outputs=outputs.reshape(b, t, -1)
        vec1 = outputs[:, :-1, :]  # [b, n-1, 768]
        vec2 = outputs[:, 1:, :]   # [b, n-1, 768]
        if self.loss_type == 'cos':
            dis_1st = F.cosine_similarity(vec1, vec2, dim=-1)  # [b, n-1]
        elif self.loss_type == 'l2':
            dis_1st = torch.norm(vec1 - vec2, p=2, dim=-1)  # [b, n-1]
        dis_2nd = dis_1st[:, 1:] - dis_1st[:, :-1]  # [b, n-2]
        dis_2nd_avg = torch.mean(dis_2nd,dim=1)
        dis_2nd_std = torch.std(dis_2nd, dim=1) # [b]

        # ---------------------- 批量计算相邻时序步的高斯KL散度 ----------------------
        mu = outputs  # [b, t, d] → 均值向量

        mu_test = outputs
        #visualize_kl_3d_vs_first_frame(mu_test)
        var = torch.var(outputs, dim=2, keepdim=True).expand_as(mu) + 1e-6  # [b, t, d] → 方差（加eps避免为0）

        # 方式2：固定方差（若特征波动较小，可手动设置）
        # var = torch.ones_like(mu) * 0.01  # 固定方差为0.01

        # 高斯分布KL散度公式（多维独立同分布）：
        # KL(N(μ1, σ1²) ∥ N(μ2, σ2²)) = 0.5 * sum( (σ1²/σ2²) + ((μ2-μ1)²/σ2²) - 1 - log(σ1²/σ2²) )
        mu1 = mu[:, 0:1, :].expand(-1, t-1, -1)  # 取出 `mu` 的第 0 个切片并复制扩张
        mu2 = mu[:, 1:, :]  # 后t-1个时序步的均值 [b, t-1, d]
        var1 = var[:, 0:1, :].expand(-1, t-1, -1)  # 取出 `var` 的第 0 个切片并复制扩张
        var2 = var[:, 1:, :]  # 后t-1个时序步的方差 [b, t-1, d]

        # 代入公式计算
        var_ratio = var2 / var1  # σ1²/σ2²
        mu_diff_sq = (mu1 - mu2) ** 2 / var1  # (μ2-μ1)²/σ2²
        kl_div_per_step = 0.5 * torch.sum(
            var_ratio + mu_diff_sq - 1 - torch.log(var_ratio),
            dim=-1  # 对特征维度求和，得到每个时序步的KL散度
        )  # [b, t-1] → 每个样本、每个相邻时序对的高斯KL散度

        # ---------------------- 与前序格式对齐：全局量化指标 ----------------------
        # 1. 批量KL散度序列
        trajectory_kl_seq = kl_div_per_step  # [b, t-1]
        #print(trajectory_kl_seq)
        # 2. 全局平均KL散度（单值量化，越小说明轨迹分布越连续）
        std_kl_div = torch.std(trajectory_kl_seq,dim=1)
        mean_kl_div = torch.mean(trajectory_kl_seq, dim=1)
        squared_errors = torch.square(trajectory_kl_seq - mean_kl_div)
        # 步骤3：计算均方误差（MSE）
        mse = torch.mean(squared_errors, dim=1)
        # 步骤4：计算均方根误差（RMSE）
        rmse = torch.sqrt(mse)
        # ---------------------- 2. 时序一致性损失（COGVideo核心）----------------------
        #z = outputs
        #frame_diff_loss = torch.norm(z[:, 1:, :] - z[:, 0:1, :].expand(-1, t-1, -1), p=2, dim=-1)  # [b, t-1, d]

        # 第二部分：帧间梯度的L1距离 → 抑制运动突变
        #z_grad = z[:, 1:, :] - z[:, :-1, :]  # 时间维度一阶差分 → [b, t-1, d]
        #grad_diff_loss = torch.norm(z_grad[:, 1:, :] - z_grad[:, :-1, :],p=1,dim=-1)  # [b, t-2, d]

        # COGVideo官方配比：0.8*帧间L2 + 0.2*梯度L1
        #temp_loss = 0.9 * torch.mean(frame_diff_loss, dim=1) + 0.1 * torch.mean(grad_diff_loss, dim=1)

        #final_loss = std_kl_div
        return outputs, dis_2nd_std, rmse
