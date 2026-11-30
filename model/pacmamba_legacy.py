from typing import List, Optional
import torch
import torch.nn as nn
from speechbrain.nnet.activations import Swish
from speechbrain.nnet.normalization import LayerNorm
import torch.nn.functional as F
# Mamba
from mamba_ssm import Mamba
from .mamba.bimamba import Mamba as BiMamba
from .mamba.mm_bimamba import Mamba as MMBiMamba
from .base import BaseNet


# DyT
######################################################
class DynamicTanh(nn.Module):
    def __init__(self, normalized_shape, channels_last, alpha_init_value=0.5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.alpha_init_value = alpha_init_value
        self.channels_last = channels_last

        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        if self.channels_last:
            x = x * self.weight + self.bias
        else:
            x = x * self.weight[:, None, None] + self.bias[:, None, None]
        return x

    def extra_repr(self):
        return f"normalized_shape={self.normalized_shape}, alpha_init_value={self.alpha_init_value}, channels_last={self.channels_last}"


# ResidualGatedFusion
#################################################
class ResidualGatedFusion(nn.Module):
    """Residual gated fusion: h + sigmoid(MLP([h, h_cross])) * h_cross"""

    def __init__(self, hidden, hidden_mid=None):
        super().__init__()
        if hidden_mid is None:
            hidden_mid = hidden
        self.net = nn.Sequential(
            nn.Linear(hidden * 2, hidden_mid),
            nn.ReLU(),
            nn.Linear(hidden_mid, hidden),
        )

    def forward(self, h, h_cross):
        # h, h_cross: (B, T, C)
        g = torch.sigmoid(self.net(torch.cat([h, h_cross], dim=-1)))
        return h + g * h_cross


# DynamicGating
#################################################
class DynamicGating(nn.Module):
    """
    Position-Adaptive Gating:
    g_t = sigmoid( LN( DWConv( W x )_t ) )
    输入/输出形状: (B, T, C)
    """

    def __init__(self, dim: int, use_depthwise: bool = True):
        super().__init__()
        self.dim = dim

        # 先做逐位置线性变换（不引入时间依赖）
        self.fc = nn.Linear(dim, dim)

        # 再用 depth-wise 1D conv 在时间维上建模局部依赖
        if use_depthwise:
            # groups=dim -> 每个通道独立卷积，是典型 depth-wise conv
            self.conv = nn.Conv1d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=3,
                padding=1,
                groups=dim,
                bias=False,
            )
        else:
            self.conv = None

        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor):
        """
        x: (B, T, C)
        return: gate in (0,1), same shape
        """
        # 逐位置线性
        g = self.fc(x)  # (B, T, C)

        # 在时间维上卷积： (B, T, C) -> (B, C, T) -> Conv1d -> (B, T, C)
        if self.conv is not None:
            g = g.transpose(1, 2)  # (B, C, T)
            g = self.conv(g)  # (B, C, T)
            g = g.transpose(1, 2)  # (B, T, C)

        # 归一化 + sigmoid
        g = self.norm(g)  # (B, T, C)
        g = torch.sigmoid(g)
        return g


# EnhancedCrossMambaLayer
#################################################

class EnhancedCrossMambaLayer(nn.Module):
    """
    Enhanced Cross-Mamba (stable training)
    - Shallow unimodal Mamba encoders (1 layer each)
    - Projection to lower-dim for cross signal
    - LayerNorm pre/post
    - Residual gated fusion
    - Learnable scalar alpha (init 0)
    - Optionally return aux features for contrastive loss
    """

    def __init__(
            self,
            d_model,
            proj_dim: Optional[int] = None,  # projection dim for cross signal (default d_model//2)
            activation='Swish',
            dropout=0.0,
            causal=False,
            mamba_config=None,
            use_proj=False,   #新增
            use_pacmg=False, #PACMG动态门控
    ):
        super().__init__()
        assert mamba_config is not None

        if activation == 'Swish':
            activation_cls = Swish
        elif activation == "GELU":
            activation_cls = torch.nn.GELU
        else:
            activation_cls = Swish

        bidirectional = mamba_config.pop('bidirectional')
        # Use light-weight Mamba for cross (same API as your other Mambas)
        if causal or (not bidirectional):
            self.mamba_a = Mamba(d_model=d_model, **mamba_config)
            self.mamba_v = Mamba(d_model=d_model, **mamba_config)
        else:
            self.mamba_a = BiMamba(d_model=d_model, bimamba_type='v2', **mamba_config)
            self.mamba_v = BiMamba(d_model=d_model, bimamba_type='v2', **mamba_config)
        mamba_config['bidirectional'] = bidirectional

        # Norms: pre / post to stabilize distribution
        self.ln_in_a = LayerNorm(d_model, eps=1e-6)
        self.ln_in_v = LayerNorm(d_model, eps=1e-6)
        self.ln_mid_a = LayerNorm(d_model, eps=1e-6)
        self.ln_mid_v = LayerNorm(d_model, eps=1e-6)

        # Projection for cross signals (reduces interference)
        if proj_dim is None:
            proj_dim = max(64, d_model // 2)
        self.use_proj = use_proj
        if use_proj:
            self.proj_a_to_v = nn.Sequential(
                nn.Linear(d_model, proj_dim),
                nn.ReLU(),
                nn.Linear(proj_dim, proj_dim),
            )
            self.proj_v_to_a = nn.Sequential(
                nn.Linear(d_model, proj_dim),
                nn.ReLU(),
                nn.Linear(proj_dim, proj_dim),
            )
            # back-projection to d_model before fusion
            self.back_a = nn.Linear(proj_dim, d_model)
            self.back_v = nn.Linear(proj_dim, d_model)

        # Cross gate (operate in projected space or original dim depending on use_proj)
        if use_pacmg:
            # Cross gate: position-adaptive dynamic gating（PACMG）
            gate_in_dim = proj_dim if use_proj else d_model
            self.gate_a = DynamicGating(gate_in_dim, use_depthwise=True)
            self.gate_v = DynamicGating(gate_in_dim, use_depthwise=True)
        else:
            gate_in_dim = proj_dim if use_proj else d_model
            self.gate_a = nn.Linear(gate_in_dim, gate_in_dim)
            self.gate_v = nn.Linear(gate_in_dim, gate_in_dim)



        # Residual gated fusion (works on original d_model)
        self.residual_fuse_a = ResidualGatedFusion(d_model, hidden_mid=max(64, d_model // 2))
        self.residual_fuse_v = ResidualGatedFusion(d_model, hidden_mid=max(64, d_model // 2))

        # Learnable scalar controlling cross influence (init 0 -> start as identity)
        self.alpha_a = nn.Parameter(torch.tensor(0.0))  # audio receives video
        self.alpha_v = nn.Parameter(torch.tensor(0.0))  # video receives audio

        self.dropout = nn.Dropout(dropout)

    def forward(
            self,
            a_x, v_x,
            a_inference_params=None,
            v_inference_params=None,
            return_aux: bool = False,  # if True, also return projected features for contrastive loss
    ):
        """
        a_x, v_x: (B, T, C = d_model)
        returns: a_out, v_out
        if return_aux: returns (a_out, v_out, a_proj, v_proj)
        """

        # --- Pre-Norm (helps stability) ---
        a_in = self.ln_in_a(a_x)
        v_in = self.ln_in_v(v_x)

        # --- Unimodal shallow Mamba encoding (keeps modality-specific patterns) ---
        # Note: keep signature compatible with your other mamba calls
        a_m = self.mamba_a(a_in, a_inference_params)  # (B, T, C)
        v_m = self.mamba_v(v_in, v_inference_params)

        # --- Mid Norm ---
        a_mn = self.ln_mid_a(a_m)
        v_mn = self.ln_mid_v(v_m)


        if self.use_proj:
            a_proj = self.proj_a_to_v(a_mn)  # (B, T, proj_dim)
            v_proj = self.proj_v_to_a(v_mn)  # (B, T, proj_dim)

            # 动态门控：根据时间上下文自适应调整
            gate_a = self.gate_a(v_proj)  # (B, T, proj_dim)
            gate_v = self.gate_v(a_proj)  # (B, T, proj_dim)

            # cross signals in proj space, then back-project
            a_cross = self.back_a(a_proj * gate_a)  # (B, T, d_model)
            v_cross = self.back_v(v_proj * gate_v)
        else:
            # 不使用投影时，直接在 d_model 维度上做动态门控
            gate_a = self.gate_a(v_mn)  # (B, T, d_model)
            gate_v = self.gate_v(a_mn)  # (B, T, d_model)

            a_cross = gate_a * v_mn
            v_cross = gate_v * a_mn

            # keep proj features references for aux if requested
            a_proj = None
            v_proj = None

        # --- Controlled cross influence via learnable alpha ---
        a_cross = self.alpha_a * a_cross
        v_cross = self.alpha_v * v_cross

        # --- Residual gated fusion (operates in original d_model space) ---
        a_fused = self.residual_fuse_a(a_m, a_cross)  # (B, T, C)
        v_fused = self.residual_fuse_v(v_m, v_cross)

        # --- Dropout and final residual to preserve original identity ---
        a_out = a_x + self.dropout(a_fused)
        v_out = v_x + self.dropout(v_fused)

        if return_aux:
            # return projected features (before back-projection) for e.g. contrastive loss
            if self.use_proj:
                return a_out, v_out, a_proj, v_proj
            else:
                return a_out, v_out, a_mn, v_mn
        else:
            return a_out, v_out


##################################################################

class Locally_Recurrent(nn.Module):

    def __init__(self, in_channels, hidden_channels=128, num_layers=2, bidirectional=True):
        super(Locally_Recurrent, self).__init__()
        self.Bi_LSTM = nn.LSTM(input_size=in_channels,
                               hidden_size=hidden_channels,
                               num_layers=num_layers,
                               bias=True,
                               batch_first=True,
                               bidirectional=bidirectional)
        self.LayerNorm = nn.LayerNorm(normalized_shape=in_channels)
        self.Linear = nn.Linear(hidden_channels * 2 if bidirectional else hidden_channels, in_channels)

    def forward(self, x):
        residual1 = x
        x, _ = self.Bi_LSTM(x)
        x = self.Linear(x)
        x = self.LayerNorm(x + residual1)
        return x


#######################################################


# DFrFT
class DFrFT(nn.Module):
    def __init__(self, alpha: float, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(self, x: torch.Tensor):
        X_fft = torch.fft.fft(x, dim=-1)
        N = x.size(-1)
        n = torch.arange(N, device=x.device, dtype=torch.float32)

        phase = torch.exp(-1j * torch.pi * self.alpha * (n - N / 2) ** 2 / (N + self.eps))

        X_frft = X_fft * phase
        x_frft = torch.fft.ifft(X_frft, dim=-1, norm='ortho')
        x_frft = x_frft / torch.sqrt(torch.tensor(N, device=x.device))
        return x_frft


class TFE_Layer(nn.Module):
    def __init__(self, alpha: float):
        super().__init__()
        self.frft_a = DFrFT(alpha)
        self.frft_b = DFrFT(1 - alpha)
        self.norm = nn.LayerNorm(1)

    def forward(self, x: torch.Tensor):
        Ka = self.frft_a(x)
        Kb = self.frft_b(x)

        prod = Ka * torch.conj(Kb)
        prod = prod / (torch.abs(prod).mean(dim=-1, keepdim=True) + 1e-6)

        real_part = torch.real(prod)
        imag_part = torch.imag(prod)
        Xalpha = torch.cat([real_part, imag_part], dim=-1)
        return Xalpha


class TFE_block(nn.Module):
    def __init__(self, input_dim=25):
        super().__init__()
        self.layers = nn.ModuleList([
            TFE_Layer(alpha=0.1),
            TFE_Layer(alpha=0.2),
            TFE_Layer(alpha=0.3),
            TFE_Layer(alpha=0.4),
        ])
        self.proj = nn.Sequential(
            nn.Linear(input_dim * 8, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor):
        outs = [layer(x) for layer in self.layers]
        XDFrFT = torch.cat(outs, dim=-1)
        return self.proj(XDFrFT)

#TemporalDFrFT
################################################
class TemporalDFrFT(nn.Module):
    """
    在时间维 (dim=1) 上做分数阶傅里叶变换
    输入 / 输出: (B, T, C)，输出为实数 (取实部)
    """
    def __init__(self, alpha_init: float = 0.3, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        if learnable:
            # alpha 可学习 -> Fractional-SSM 里一个可学习的“阶数”
            self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        else:
            self.register_buffer("alpha", torch.tensor(alpha_init, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor):
        """
        x: (B, T, C)
        在 dim=1 (时间维) 上做 FrFT
        """
        B, T, C = x.shape

        # 对时间维做 FFT
        X_fft = torch.fft.fft(x, dim=1)  # (B, T, C)

        # 构造时间索引
        n = torch.arange(T, device=x.device, dtype=torch.float32).view(1, T, 1)  # (1, T, 1)
        alpha = self.alpha.view(1, 1, 1)

        # 分数阶相位因子
        phase = torch.exp(-1j * torch.pi * alpha * (n - T / 2) ** 2 / (T + self.eps))  # (1, T, 1)

        # 应用分数阶相位
        X_frft = X_fft * phase

        # IFFT 回到时域
        x_frft = torch.fft.ifft(X_frft, dim=1)  # (B, T, C)，复数

        # 只取实部，保持与原输入一致的 dtype/shape
        x_frft_real = torch.real(x_frft)
        return x_frft_real



#################################################

class MMCNNEncoderLayer(nn.Module):
    def __init__(
            self,
            input_size,
            output_size,
            dropout=0.0,
            causal=False,
            dilation=1,
    ):
        super().__init__()

        self.a_conv = nn.Conv1d(input_size, output_size, 3, padding=1, dilation=dilation, bias=False)
        self.a_bn = nn.BatchNorm1d(output_size)

        self.v_conv = nn.Conv1d(input_size, output_size, 3, padding=1, dilation=dilation, bias=False)
        self.v_bn = nn.BatchNorm1d(output_size)

        self.relu = nn.ReLU()
        self.a_drop = nn.Dropout(dropout)
        self.v_drop = nn.Dropout(dropout)

        self.a_net = nn.Sequential(self.a_conv, self.a_bn, self.relu, self.a_drop)
        self.v_net = nn.Sequential(self.v_conv, self.v_bn, self.relu, self.v_drop)

        if input_size != output_size:
            self.a_skipconv = nn.Conv1d(input_size, output_size, 1, padding=0, dilation=dilation, bias=False)
            self.v_skipconv = nn.Conv1d(input_size, output_size, 1, padding=0, dilation=dilation, bias=False)
        else:

            self.a_skipconv = None
            self.v_skipconv = None

        self.init_weights()

    def init_weights(self):

        nn.init.xavier_uniform_(self.a_conv.weight.data)
        nn.init.xavier_uniform_(self.v_conv.weight.data)

    def forward(self, xa, xv):

        a_out = self.a_net(xa)
        v_out = self.v_net(xv)

        if self.a_skipconv is not None:
            xa = self.a_skipconv(xa)
        if self.v_skipconv is not None:
            xv = self.v_skipconv(xv)

        a_out = a_out + xa
        v_out = v_out + xv
        return a_out, v_out

#MultiHeadMamba
#################################################

class MultiHeadMamba(nn.Module):
    """
    Multi-Head SSM based on Mamba:
    - 将 d_model 按头数分成 num_heads 个子空间
    - 每个子空间用一个独立的 Mamba / BiMamba
    - 最后在通道维拼接
    输入/输出: (B, T, d_model)
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        causal: bool,
        mamba_config: dict,
    ):
        super().__init__()
        assert mamba_config is not None
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        heads = []
        for _ in range(num_heads):
            cfg = mamba_config.copy()              # 不破坏原 dict
            bidirectional = cfg.pop("bidirectional")
            if causal or (not bidirectional):
                m = Mamba(d_model=self.head_dim, **cfg)
            else:
                m = BiMamba(d_model=self.head_dim, bimamba_type="v2", **cfg)
            heads.append(m)
        self.heads = nn.ModuleList(heads)

    def forward(self, x: torch.Tensor, inference_params=None):
        """
        x: (B, T, C = d_model)
        """
        B, T, C = x.shape
        H = self.num_heads
        D = self.head_dim
        assert C == self.d_model

        # (B, T, C) -> (B, T, H, D)
        x_heads = x.view(B, T, H, D)

        outs = []
        for h in range(H):
            # x_heads[:, :, h, :] -> (B, T, D)
            out_h = self.heads[h](x_heads[:, :, h, :], inference_params)  # (B, T, D)
            outs.append(out_h.unsqueeze(2))  # (B, T, 1, D)

        # (B, T, H, D) -> (B, T, C)
        out = torch.cat(outs, dim=2).reshape(B, T, C)
        return out



#################################################
class MambaEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        d_ffn,
        activation='Swish',
        dropout=0.0,
        causal=False,
        mamba_config=None,
        use_frft: bool = False,      # 是否启用 Fractional-SSM
        frft_alpha: float = 0.3,     # 分数阶初始值
        num_heads: int = 1,          # ★ 新增：多头 Mamba
    ):
        super().__init__()
        assert mamba_config is not None

        if activation == 'Swish':
            activation = Swish
        elif activation == "GELU":
            activation = torch.nn.GELU
        else:
            activation = Swish

        self.causal = causal
        self.num_heads = num_heads
        self.d_model = d_model

        # ====== 核心：单头 vs 多头 Mamba 选择 ======
        if num_heads == 1:
            cfg = mamba_config.copy()
            bidirectional = cfg.pop('bidirectional')
            if causal or (not bidirectional):
                self.mamba = Mamba(
                    d_model=d_model,
                    **cfg
                )
            else:
                self.mamba = BiMamba(
                    d_model=d_model,
                    bimamba_type='v2',
                    **cfg
                )
        else:
            # 多头 Mamba
            self.mamba = MultiHeadMamba(
                d_model=d_model,
                num_heads=num_heads,
                causal=causal,
                mamba_config=mamba_config,
            )

        self.norm1 = LayerNorm(d_model, eps=1e-6)
        self.drop = nn.Dropout(dropout)

        # ===== Fractional-SSM 部分 =====
        self.use_frft = use_frft
        if use_frft:
            self.frft_time = TemporalDFrFT(alpha_init=frft_alpha, learnable=True)
        else:
            self.frft_time = None

    def forward(
        self,
        x,
        inference_params = None
    ):
        """
        x: (B, T, C = d_model)
        """

        # 如果启用 F-SSM，在进入 Mamba 前先做时间维的分数阶变换
        if self.frft_time is not None:
            x_in = self.frft_time(x)      # (B, T, C)
        else:
            x_in = x

        mamba_out = self.mamba(x_in, inference_params)  # (B, T, C)

        out = x + self.norm1(mamba_out)
        return out



class CNNEncoderLayer(nn.Module):
    def __init__(
            self,
            input_size,
            output_size,
            dropout=0.0,
            causal=False,
            dilation=1,
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(input_size, output_size, 3, padding=1, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(output_size)
        self.relu1 = nn.ReLU()

        self.drop = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.bn1, self.relu1, self.drop)

        if input_size != output_size:
            self.conv = nn.Conv1d(input_size, output_size, 1, padding=0, dilation=dilation, bias=False)
        else:
            self.conv = None
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.conv1.weight.data)
        # nn.init.xavier_uniform_(self.conv2.weight.data)

    def forward(self, x):
        out = self.net(x)
        if self.conv is not None:
            x = self.conv(x)
        out = out + x
        return out


class CoSSM(nn.Module):

    def __init__(
            self,
            num_layers,
            input_size,
            output_sizes=[256, 512, 512],
            d_ffn=1024,
            activation='Swish',
            dropout=0.0,
            kernel_size=3,
            causal=False,
            mamba_config=None,
            use_pacmg: bool = False
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        cnn_list = []
        mamba_list = []

        for i in range(len(output_sizes)):
            cnn_list.append(MMCNNEncoderLayer(
                input_size=input_size if i < 1 else output_sizes[i - 1],
                output_size=output_sizes[i],
                dropout=dropout
            ))

            mamba_list.append(EnhancedCrossMambaLayer(
                d_model=output_sizes[i],
                proj_dim=max(64, output_sizes[i] // 2),
                activation=activation,
                dropout=dropout,
                causal=causal,
                mamba_config=mamba_config,
                use_proj= True,  #新增的
                use_pacmg=use_pacmg,  # switchable PACMG gating
            ))

        self.mamba_layers = torch.nn.ModuleList(mamba_list)
        self.cnn_layers = torch.nn.ModuleList(cnn_list)

    def forward(
            self,
            a_x, v_x,
            a_inference_params=None,
            v_inference_params=None,
            return_aux: bool = False,  # ★ 新增
    ):

        a_out = a_x
        v_out = v_x

        # 用于保存最后一层的对齐特征
        a_align = None
        v_align = None

        for idx, (cnn_layer, mamba_layer) in enumerate(zip(self.cnn_layers, self.mamba_layers)):

            a_out, v_out = cnn_layer(a_out.permute(0, 2, 1), v_out.permute(0, 2, 1))

            a_out = a_out.permute(0, 2, 1)
            v_out = v_out.permute(0, 2, 1)

            if return_aux and (idx == len(self.mamba_layers) - 1):
                # 只在最后一层取投影特征作为对齐空间
                a_out, v_out, a_proj, v_proj = mamba_layer(
                    a_out, v_out,
                    a_inference_params=a_inference_params,
                    v_inference_params=v_inference_params,
                    return_aux=True,
                )
                a_align = a_proj  # (B, T, C_align)
                v_align = v_proj
            else:
                a_out, v_out = mamba_layer(
                    a_out, v_out,
                    a_inference_params=a_inference_params,
                    v_inference_params=v_inference_params,
                    return_aux=False,
                )

        if return_aux:
            # 返回: 编码后的 a_out, v_out + 对齐空间特征
            return a_out, v_out, a_align, v_align
        else:
            return a_out, v_out


class EnSSM(nn.Module):

    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        causal=False,
        mamba_config=None,
        num_heads: int = 1,       # ★ 新增：多头数
        use_frft: bool = True,    # 这里默认 EnSSM 里开 F-SSM
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        cnn_list = []
        mamba_list = []

        for i in range(len(output_sizes)):
            cnn_list.append(CNNEncoderLayer(
                    input_size = input_size if i<1 else output_sizes[i-1],
                    output_size = output_sizes[i],
                    dropout=dropout
                ))

            # 可以给不同层设置不同 frft_alpha，这里举例线性递增
            frft_alpha = 0.2 + 0.1 * i  # 你也可以固定用 0.3

            mamba_list.append(MambaEncoderLayer(
                    d_model=output_sizes[i],
                    d_ffn=d_ffn,
                    dropout=dropout,
                    activation=activation,
                    causal=causal,
                    mamba_config=mamba_config,
                    use_frft=use_frft,
                    frft_alpha=frft_alpha,
                    num_heads=num_heads,    # ★ 使用多头 Mamba
                ))

        self.mamba_layers = torch.nn.ModuleList(mamba_list)
        self.cnn_layers = torch.nn.ModuleList(cnn_list)


    def forward(
        self,
        x,
        inference_params = None,
    ):
        out = x

        for cnn_layer, mamba_layer in zip(self.cnn_layers, self.mamba_layers):
            out  = cnn_layer(out.permute(0,2,1))
            out = out.permute(0,2,1)
            out = mamba_layer(
                out,
                inference_params = inference_params,
            )

        return out



# 从main出发调用这个
class DepMamba(BaseNet):

    def __init__(self, audio_input_size=161, video_input_size=161, mm_input_size=128, mm_output_sizes=[256, 64],
                 d_ffn=1024, num_layers=8, dropout=0.1, activation='Swish', causal=False, mamba_config=None, use_pacmg: bool = False, modality_dropout_p: float = 0.0, use_ftss: bool = True):
        super().__init__()
        # Expose per-modality feature dims for robustness evaluation & clean slicing
        self.video_feat_dim = video_input_size
        self.audio_feat_dim = audio_input_size

        self.cossm_encoder = CoSSM(num_layers,
                                   mm_input_size,
                                   mm_output_sizes,
                                   d_ffn,
                                   activation=activation,
                                   dropout=dropout,
                                   causal=causal,
                                   mamba_config=mamba_config,
                                   use_pacmg=use_pacmg)

        self.local_recurrent = Locally_Recurrent(audio_input_size, hidden_channels=mm_input_size, num_layers=2,
                                                 bidirectional=True)
        self.tfe = TFE_block(input_dim=audio_input_size)

        self.conv_audio = nn.Conv1d(audio_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False)
        self.conv_video = nn.Conv1d(video_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False)



        self.modality_dropout_p = modality_dropout_p  # enable ModDrop/CSM during training if > 0


        self.enssm_encoder = EnSSM(
            num_layers,
            mm_output_sizes[-1] * 2,
            [mm_output_sizes[-1] * 2],
            d_ffn,
            activation=activation,
            dropout=dropout,
            causal=causal,
            mamba_config=mamba_config,
            num_heads=2,  # 多头数
            use_frft=use_ftss,  # 是否启用 F-SSM/FTSS
        )

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.output = nn.Linear(mm_output_sizes[-1] * 2, 1)
        self.m = nn.Sigmoid()

        self.proj = nn.Linear(256, 512)  # 对齐输出通道
        self.proj_2 = nn.Linear(25, 256)

        self.proj_3 = nn.Linear(audio_input_size, mm_input_size)

        nn.init.xavier_uniform_(self.conv_audio.weight.data)
        nn.init.xavier_uniform_(self.conv_video.weight.data)

    def feature_extractor(
            self,
            x,
            padding_mask=None,
            a_inference_params=None,
            v_inference_params=None,
            return_align_feats: bool = False,  # ★ 新增
    ):
        # Split concatenated multimodal features into video/audio by configured dims
        vdim = getattr(self, 'video_feat_dim', None)
        adim = getattr(self, 'audio_feat_dim', None)
        if vdim is None or adim is None:
            vdim = x.shape[-1] // 2
            adim = x.shape[-1] - vdim
        xv = x[:, :, :vdim]
        xa = x[:, :, vdim:vdim + adim]

        # ====== ★ Cross-Modal Stochastic Masking (Modality Dropout) ======
        if self.training and self.modality_dropout_p > 0.0:
            B, T, Ca = xa.shape
            # 为每个样本生成一个随机数，决定是否丢某个模态
            rand = torch.rand(B, device=xa.device)

            # 掉 audio 的 mask: rand < p
            drop_a = (rand < self.modality_dropout_p).view(B, 1, 1)  # (B,1,1) -> broadcast
            # 掉 video 的 mask: p <= rand < 2p
            drop_v = ((rand >= self.modality_dropout_p) & (rand < 2 * self.modality_dropout_p)).view(B, 1, 1)

            # 注意：有一部分样本两个模态都保留（rand >= 2p）
            xa = xa * (~drop_a).float()
            xv = xv * (~drop_v).float()
        # ==========================================================

        rel = xa
        xa = self.tfe(xa)

        xa = self.conv_audio(xa.permute(0, 2, 1)).permute(0, 2, 1)
        xv = self.conv_video(xv.permute(0, 2, 1)).permute(0, 2, 1)

        rel_xa = self.local_recurrent(rel)
        rel_xa = self.proj_3(rel_xa)

        xv = xv + rel_xa

        # -------- 多模态编码 + 可选对齐特征 --------
        if return_align_feats:
            xa, xv, a_align, v_align = self.cossm_encoder(
                xa, xv,
                a_inference_params,
                v_inference_params,
                return_aux=True,
            )  # a_align, v_align: (B, T, C_align)
        else:
            xa, xv = self.cossm_encoder(
                xa, xv,
                a_inference_params,
                v_inference_params,
                return_aux=False,
            )
            a_align = None
            v_align = None

        # -------- 后续 EnSSM 编码 --------
        x = torch.cat([xa, xv], dim=-1)
        x = self.enssm_encoder(x)

        if padding_mask is not None:
            x = x * (padding_mask.unsqueeze(-1).float())
            x = x.sum(dim=1) / (padding_mask.unsqueeze(-1).float()).sum(dim=1, keepdim=False)
        else:
            x = self.pool(x.permute(0, 2, 1)).squeeze(-1)

        if return_align_feats:
            return x, a_align, v_align
        else:
            return x

    def classifier(self, x):
        return self.output(x)

        # ====== 新增：跨模态对齐损失 ======
    def compute_alignment_loss(
            self,
            a_align: torch.Tensor,
            v_align: torch.Tensor,
            padding_mask: Optional[torch.Tensor] = None,
            loss_type: str = "cosine",
    ):
        """
        a_align, v_align: (B, T, C_align)，来自 CoSSM 最后一层的对齐空间特征
        padding_mask: (B, T)，1 表示有效位置，0 表示 padding（如果有的话）
        loss_type: "cosine" 或 "l2"
        返回: 标量 loss
        """
        # 时间维聚合 -> 全局表示
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()  # (B, T, 1)
            a_align = a_align * mask
            v_align = v_align * mask
            lengths = mask.sum(dim=1).clamp(min=1e-6)  # (B, 1)
            a_global = a_align.sum(dim=1) / lengths  # (B, C_align)
            v_global = v_align.sum(dim=1) / lengths
        else:
            a_global = a_align.mean(dim=1)  # (B, C_align)
            v_global = v_align.mean(dim=1)

        if loss_type == "cosine":
            a_norm = F.normalize(a_global, dim=-1)
            v_norm = F.normalize(v_global, dim=-1)
            # 1 - cos，相似度越大，loss 越小
            loss = 1.0 - (a_norm * v_norm).sum(dim=-1).mean()
        elif loss_type == "l2":
            loss = (a_global - v_global).pow(2).mean()
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")
        return loss

    def forward(self, x, padding_mask=None, return_align_feats=False):
        if return_align_feats:
            feat, a_align, v_align = self.feature_extractor(
                x,
                padding_mask=padding_mask,
                return_align_feats=True
            )
            out = self.classifier(feat)
            return out, a_align, v_align
        else:
            feat = self.feature_extractor(
                x,
                padding_mask=padding_mask,
                return_align_feats=False
            )
            out = self.classifier(feat)
            return out





class AudioOnlyBaseline(BaseNet):
    """
    Audio-only baseline:
    - 只使用音频模态 (xa)
    - Conv1d + EnSSM + Pool + Linear
    """
    def __init__(
        self,
        audio_input_size=161,
        video_input_size=161,
        mm_input_size=128,
        mm_output_sizes=[256],
        d_ffn=1024,
        num_layers=8,
        dropout=0.1,
        activation='Swish',
        causal=False,
        mamba_config=None,
    ):
        super().__init__()
        self.audio_input_size = audio_input_size
        self.video_input_size = video_input_size

        # 用 mm_output_sizes[0] 作为特征维度
        feat_dim = mm_output_sizes[0]

        self.conv_audio = nn.Conv1d(audio_input_size, feat_dim, 1, padding=0, bias=False)
        nn.init.xavier_uniform_(self.conv_audio.weight.data)

        # 单流 EnSSM（可以继续用 F-SSM）
        self.encoder = EnSSM(
            num_layers=num_layers,
            input_size=feat_dim,
            output_sizes=[feat_dim],
            d_ffn=d_ffn,
            activation=activation,
            dropout=dropout,
            causal=causal,
            mamba_config=mamba_config,
            num_heads=4,
            use_frft=True,
        )

        self.pool = nn.AdaptiveMaxPool1d(1)
        self.output = nn.Linear(feat_dim, 1)

    def feature_extractor(self, x, padding_mask=None, **kwargs):
        # x: (B, T, video_input_size + audio_input_size)
        xa = x[:, :, self.video_input_size:]  # 取音频部分

        xa = self.conv_audio(xa.permute(0, 2, 1)).permute(0, 2, 1)  # (B,T,feat_dim)
        x_enc = self.encoder(xa)  # (B,T,feat_dim)

        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            x_enc = x_enc * mask
            x_enc = x_enc.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        else:
            x_enc = self.pool(x_enc.permute(0, 2, 1)).squeeze(-1)

        return x_enc

    def classifier(self, x):
        return self.output(x)

    def forward(self, x, padding_mask=None, **kwargs):
        feat = self.feature_extractor(x, padding_mask=padding_mask)
        out = self.classifier(feat)
        return out



class VideoOnlyBaseline(BaseNet):
    """
    Video-only baseline:
    - 只使用视频模态 (xv)
    - Conv1d + EnSSM + Pool + Linear
    """
    def __init__(
        self,
        audio_input_size=161,
        video_input_size=161,
        mm_input_size=128,
        mm_output_sizes=[256],
        d_ffn=1024,
        num_layers=8,
        dropout=0.1,
        activation='Swish',
        causal=False,
        mamba_config=None,
    ):
        super().__init__()
        self.audio_input_size = audio_input_size
        self.video_input_size = video_input_size

        feat_dim = mm_output_sizes[0]

        self.conv_video = nn.Conv1d(video_input_size, feat_dim, 1, padding=0, bias=False)
        nn.init.xavier_uniform_(self.conv_video.weight.data)

        self.encoder = EnSSM(
            num_layers=num_layers,
            input_size=feat_dim,
            output_sizes=[feat_dim],
            d_ffn=d_ffn,
            activation=activation,
            dropout=dropout,
            causal=causal,
            mamba_config=mamba_config,
            num_heads=1,
            use_frft=False,
        )

        self.pool = nn.AdaptiveMaxPool1d(1)
        self.output = nn.Linear(feat_dim, 1)

    def feature_extractor(self, x, padding_mask=None, **kwargs):
        # xv: 前 video_input_size 维
        xv = x[:, :, :self.video_input_size]

        xv = self.conv_video(xv.permute(0, 2, 1)).permute(0, 2, 1)  # (B,T,feat_dim)
        x_enc = self.encoder(xv)

        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            x_enc = x_enc * mask
            x_enc = x_enc.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        else:
            x_enc = self.pool(x_enc.permute(0, 2, 1)).squeeze(-1)

        return x_enc

    def classifier(self, x):
        return self.output(x)

    def forward(self, x, padding_mask=None, **kwargs):
        feat = self.feature_extractor(x, padding_mask=padding_mask)
        out = self.classifier(feat)
        return out


class SimpleFusionBaseline(BaseNet):
    """
    Simple early-fusion baseline:
    - audio / video 各自 Conv1d 到同一维度
    - 在特征维上直接 concat
    - 单流 EnSSM 建模
    """
    def __init__(
        self,
        audio_input_size=161,
        video_input_size=161,
        mm_input_size=128,
        mm_output_sizes=[256],
        d_ffn=1024,
        num_layers=8,
        dropout=0.1,
        activation='Swish',
        causal=False,
        mamba_config=None,
    ):
        super().__init__()
        self.audio_input_size = audio_input_size
        self.video_input_size = video_input_size

        feat_dim = mm_output_sizes[0]   # 每个模态的特征维
        fuse_dim = feat_dim * 2         # 拼接后维度

        self.conv_audio = nn.Conv1d(audio_input_size, feat_dim, 1, padding=0, bias=False)
        self.conv_video = nn.Conv1d(video_input_size, feat_dim, 1, padding=0, bias=False)
        nn.init.xavier_uniform_(self.conv_audio.weight.data)
        nn.init.xavier_uniform_(self.conv_video.weight.data)

        self.encoder = EnSSM(
            num_layers=num_layers,
            input_size=fuse_dim,
            output_sizes=[fuse_dim],
            d_ffn=d_ffn,
            activation=activation,
            dropout=dropout,
            causal=causal,
            mamba_config=mamba_config,
            num_heads=1,
            use_frft=False,
        )

        self.pool = nn.AdaptiveMaxPool1d(1)
        self.output = nn.Linear(fuse_dim, 1)

    def feature_extractor(self, x, padding_mask=None, **kwargs):
        xv = x[:, :, :self.video_input_size]
        xa = x[:, :, self.video_input_size:]

        xa = self.conv_audio(xa.permute(0, 2, 1)).permute(0, 2, 1)  # (B,T,feat_dim)
        xv = self.conv_video(xv.permute(0, 2, 1)).permute(0, 2, 1)  # (B,T,feat_dim)

        x_fuse = torch.cat([xa, xv], dim=-1)  # (B,T,2*feat_dim)
        x_enc = self.encoder(x_fuse)

        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            x_enc = x_enc * mask
            x_enc = x_enc.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        else:
            x_enc = self.pool(x_enc.permute(0, 2, 1)).squeeze(-1)

        return x_enc

    def classifier(self, x):
        return self.output(x)

    def forward(self, x, padding_mask=None, **kwargs):
        feat = self.feature_extractor(x, padding_mask=padding_mask)
        out = self.classifier(feat)
        return out



# Unified framework alias for the LMVD-strong PACMamba/DepMamba path.
PACMambaLegacy = DepMamba
