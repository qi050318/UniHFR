from torch import nn
from torch.nn.functional import linear, normalize
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from itertools import repeat
import collections.abc as container_abcs
from torch.utils.checkpoint import checkpoint as checkpoint_train
from .ckpt import checkpoint_wrapper

__all__ = ['iresnet18', 'iresnet34', 'iresnet50', 'iresnet100', 'iresnet200']
using_ckpt = False


class mfm(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, type=1):
        super(mfm, self).__init__()
        self.out_channels = out_channels
        if type == 1:
            self.filter = nn.Conv2d(in_channels, 2 * out_channels, kernel_size=kernel_size, stride=stride,
                                    padding=padding)
        else:
            self.filter = nn.Linear(in_channels, 2 * out_channels)

    def forward(self, x):
        x = self.filter(x)
        out = torch.split(x, self.out_channels, 1)
        return torch.max(out[0], out[1])


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        print(f"Block输入 - 均值: {x.mean().item():.4f}, 标准差: {x.std().item():.4f}")
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        print(f"Norm1输出 - 均值: {norm1_out.mean().item():.4f}, 标准差: {norm1_out.std().item():.4f}")
        print(f"Attention输出 - 均值: {attn_out.mean().item():.4f}, 标准差: {attn_out.std().item():.4f}")
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class group(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(group, self).__init__()
        self.conv_a = mfm(in_channels, in_channels, 1, 1, 0)
        self.conv = mfm(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        x = self.conv_a(x)
        x = self.conv(x)
        return x


class resblock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(resblock, self).__init__()
        self.conv1 = mfm(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = mfm(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        res = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + res
        return out

def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=dilation,
                     groups=groups,
                     bias=False,
                     dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)


class IBasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 groups=1, base_width=64, dilation=1):
        super(IBasicBlock, self).__init__()
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05,)
        self.conv1 = conv3x3(inplanes, planes)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-05,)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-05,)
        self.downsample = downsample
        self.stride = stride

    def forward_impl(self, x):
        identity = x
#         if x.dim()==3:
#             x = x.unsqueeze(2)
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return out

    def forward(self, x):
        if self.training and using_ckpt:
            return checkpoint_train(self.forward_impl, x)
        else:
            return self.forward_impl(x)


class IResNet(nn.Module):
    fc_scale = 7 * 7
    def __init__(self,
                 block, layers, dropout=0, num_features=512, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None, fp16=False, num_classes=None):
        super(IResNet, self).__init__()
        self.extra_gflops = 0.0
        self.fp16 = fp16
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes, eps=1e-05)
        self.prelu = nn.PReLU(self.inplanes)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=2)
        self.layer2 = self._make_layer(block,
                                       128,
                                       layers[1],
                                       stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block,
                                       256,
                                       layers[2],
                                       stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block,
                                       512,
                                       layers[3],
                                       stride=2,
                                       dilate=replace_stride_with_dilation[2])
        self.bn2 = nn.BatchNorm2d(512 * block.expansion, eps=1e-05,)
        self.dropout = nn.Dropout(p=dropout, inplace=True)
        self.fc = nn.Linear(512 * block.expansion * self.fc_scale, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-05)
        nn.init.constant_(self.features.weight, 1.0)
        #self.features.weight.requires_grad = False

        ## add fc
        self.weight = torch.nn.Parameter(torch.normal(mean=0.0, std=0.01, size=(num_classes, num_features)))



        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.1)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, IBasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion, eps=1e-05, ),
            )
        layers = []
        layers.append(
            block(self.inplanes, planes, stride, downsample, self.groups,
                  self.base_width, previous_dilation))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(self.inplanes,
                      planes,
                      groups=self.groups,
                      base_width=self.base_width,
                      dilation=self.dilation))

        return nn.Sequential(*layers)

    def forward(self, x, phase='train'):
        print("Input shape:", x.shape)
        with torch.cuda.amp.autocast(self.fp16):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.prelu(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.bn2(x)
            x = torch.flatten(x, 1)
            x = self.dropout(x)
            x = self.fc(x.float() if self.fp16 else x)
            x = self.features(x)
            bottleneck_embedding = x
        if phase != 'infer':
            with torch.cuda.amp.autocast(self.fp16):
                norm_embeddings = normalize(x)
                norm_weight_activated = normalize(self.weight)
                logits = linear(norm_embeddings, norm_weight_activated)
            #return logits
            return logits, bottleneck_embedding
        else:
            return x

def resize_pos_embed(posemb, posemb_new, hight, width, hw_ratio):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    ntok_new = posemb_new.shape[1]
    posemb_grid = posemb[0]
    gs_old_h = int(math.sqrt(len(posemb_grid) * hw_ratio))
    gs_old_w = gs_old_h // hw_ratio
    # print(len(posemb_grid), gs_old_w, gs_old_h)
    print('Resized position embedding from size:{} to size: {} with height:{} width: {}'.format(posemb.shape,
                                                                                                    posemb_new.shape,
                                                                                                    hight, width))
    posemb_grid = posemb_grid.reshape(1, gs_old_h, gs_old_w, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
    posemb = posemb_grid
    return posemb


def _iresnet(arch, block, layers, pretrained, progress, **kwargs):
    model = IResNet(block, layers, **kwargs)
    if pretrained:
        raise ValueError()
    return model


def iresnet18(pretrained=False, progress=True, **kwargs):
    return _iresnet('iresnet18', IBasicBlock, [2, 2, 2, 2], pretrained,
                    progress, **kwargs)


def iresnet34(pretrained=False, progress=True, **kwargs):
    return _iresnet('iresnet34', IBasicBlock, [3, 4, 6, 3], pretrained,
                    progress, **kwargs)


def iresnet50(pretrained=False, progress=True, **kwargs):
    return _iresnet('iresnet50', IBasicBlock, [3, 4, 14, 3], pretrained,
                    progress, **kwargs)


def iresnet100(pretrained=False, progress=True, **kwargs):
    return _iresnet('iresnet100', IBasicBlock, [3, 13, 30, 3], pretrained,
                    progress, **kwargs)


def iresnet200(pretrained=False, progress=True, **kwargs):
    return _iresnet('iresnet200', IBasicBlock, [6, 26, 60, 6], pretrained,
                    progress, **kwargs)


class IResNetAdapter(nn.Module):
    def __init__(self, base_model, output_dim=768, num_patches=196):
        super(IResNetAdapter, self).__init__()
        self.base_model = base_model
        self.base_model.eval()

        # 正确设置每层的输入维度
        self.layer2_dim = 128  # layer2 输出通道数
        self.layer3_dim = 256  # layer3 输出通道数
        self.layer4_dim = 512  # layer4 输出通道数
        self.global_dim = 512  # 全局特征维度

        # 为每个特征创建正确维度的投影层
        self.global_proj = nn.Linear(self.global_dim, output_dim)
        self.local_proj1 = nn.Linear(self.layer2_dim, output_dim)
        self.local_proj2 = nn.Linear(self.layer3_dim, output_dim)
        self.local_proj3 = nn.Linear(self.layer4_dim, output_dim)
        self.patch_proj = nn.Linear(self.layer4_dim, output_dim)

        # 初始化投影层
        for proj in [self.global_proj, self.local_proj1, self.local_proj2,
                    self.local_proj3, self.patch_proj]:
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)

        # 存储参数
        self.output_dim = output_dim
        self.num_patches = num_patches

        # 钩子函数列表，用于获取中间层特征
        self.hooks = []
        self.features = {}

        # 注册钩子函数
        self._register_hooks()
        

    def _register_hooks(self):
        # 清除之前的钩子
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

        # 定义钩子函数
        def get_features(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook

        # 注册钩子到不同层
        self.hooks.append(self.base_model.layer2.register_forward_hook(get_features('layer2')))
        self.hooks.append(self.base_model.layer3.register_forward_hook(get_features('layer3')))
        self.hooks.append(self.base_model.layer4.register_forward_hook(get_features('layer4')))

    def forward(self, x):
        # 清除之前的特征
        self.features = {}

        # 运行基础模型，获取全局特征
        with torch.no_grad():
            if hasattr(self.base_model, 'fp16') and self.base_model.fp16:
                with torch.amp.autocast('cuda', enabled=True):
                    global_feat = self.base_model(x, phase='infer')
            else:
                global_feat = self.base_model(x, phase='infer')

        # 提取不同层次的特征图
        layer2_feat = self.features['layer2']  # [B, 128, H/4, W/4]
        layer3_feat = self.features['layer3']  # [B, 256, H/8, W/8]
        layer4_feat = self.features['layer4']  # [B, 512, H/16, W/16]
        
        print(f"输入图像维度: {x.shape}")
        print(f"基础模型输出维度: {global_feat.shape}")

        # 全局特征投影
        global_feat = self.global_proj(global_feat)  # [B, 768]
        global_feat = F.normalize(global_feat, p=2, dim=1)
        print(f"全局特征投影后维度: {global_feat.shape}")

        # 局部特征1: 从layer2提取
        local_feat1 = F.adaptive_avg_pool2d(layer2_feat, (1, 1)).flatten(1)
        local_feat1 = self.local_proj1(local_feat1)  # [B, 768]
        local_feat1 = F.normalize(local_feat1, p=2, dim=1)
        print(f"局部特征1投影后维度: {local_feat1.shape}")

        # 局部特征2: 从layer3提取
        local_feat2 = F.adaptive_avg_pool2d(layer3_feat, (1, 1)).flatten(1)
        local_feat2 = self.local_proj2(local_feat2)  # [B, 768]
        local_feat2 = F.normalize(local_feat2, p=2, dim=1)
        print(f"局部特征2投影后维度: {local_feat2.shape}")

        # 局部特征3: 从layer4提取
        local_feat3 = F.adaptive_avg_pool2d(layer4_feat, (1, 1)).flatten(1)
        local_feat3 = self.local_proj3(local_feat3)  # [B, 768]
        local_feat3 = F.normalize(local_feat3, p=2, dim=1)
        print(f"局部特征3投影后维度: {local_feat3.shape}")

        # 所有patch特征: 从layer4提取并重塑
        B, C, H, W = layer4_feat.shape

        # 确保patch数量为196 (14x14)
        if H*W != self.num_patches:
            patch_size = int(math.sqrt(self.num_patches))
            patch_feat = F.interpolate(
                layer4_feat,
                size=(patch_size, patch_size),
                mode='bilinear',
                align_corners=False
            )
            H, W = patch_size, patch_size
        else:
            patch_feat = layer4_feat

        patch_feat = patch_feat.permute(0, 2, 3, 1).reshape(B, H*W, C)  # [B, H*W, C]
        patch_feat = self.patch_proj(patch_feat)  # [B, H*W, 768]
        print(f"Patch特征投影后维度: {patch_feat.shape}")
        patch_feat = F.normalize(patch_feat, p=2, dim=2)
        

        return global_feat, local_feat1, local_feat2, local_feat3, patch_feat

    def load_param(self, model_path, hw_ratio=1):
        """加载参数到内部base_model模型"""
        param_dict = torch.load(model_path, map_location='cpu')
        count = 0

        # 处理不同格式的参数字典
        if 'model' in param_dict:
            param_dict = param_dict['model']
        if 'state_dict' in param_dict:
            param_dict = param_dict['state_dict']
        if 'teacher' in param_dict:  # for dino
            obj = param_dict["teacher"]
            print('Convert dino model......')
            newmodel = {}
            for k, v in obj.items():
                if k.startswith("module."):
                    k = k.replace("module.", "")
                if not k.startswith("backbone."):
                    continue
                old_k = k
                k = k.replace("backbone.", "")
                newmodel[k] = v
            param_dict = newmodel

        # 移除module.前缀
        new_state_dict = {}
        for k, v in param_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v

        # 加载参数到base_model
        base_model_dict = self.base_model.state_dict()
        for k, v in new_state_dict.items():
            if k in base_model_dict:
                if base_model_dict[k].shape == v.shape:
                    base_model_dict[k].copy_(v)
                    count += 1
                    print(f"Loaded parameter: {k}")
                else:
                    print(f"Shape mismatch for {k}: expected {base_model_dict[k].shape}, got {v.shape}")

        print(f'Loaded {count} / {len(base_model_dict)} parameters to base model')
        return count

    def __getattr__(self, name):
        """自动转发未找到的属性到内部base_model模型"""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)


        
def IResNetAdapter_200(pretrained=False, progress=True, num_classes=8, output_dim=768, num_patches=196, **kwargs):
    """返回带适配器的IResNet-200网络"""
    base_model = iresnet200(pretrained=pretrained, progress=progress, num_classes=num_classes, **kwargs)
    return IResNetAdapter(base_model, output_dim=output_dim, num_patches=num_patches)

