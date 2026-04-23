import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from itertools import repeat
import collections.abc as container_abcs
from torch.utils.checkpoint import checkpoint as checkpoint_train
from .ckpt import checkpoint_wrapper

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
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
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
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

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


class network_29layers_v2(nn.Module):
    def __init__(self, block, layers, is_train=False, num_classes=80013, embed_dim=768, num_patches=196,hw_ratio=1,  depth=12,num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,norm_layer=partial(nn.LayerNorm, eps=1e-6),drop_path_rate=0.):
        super(network_29layers_v2, self).__init__()
        self.is_train = is_train
        self.embed_dim = embed_dim
        self.num_patches = num_patches

        # 输入通道转换
        self.conv1 = mfm(1, 48, 5, 1, 2)
        self.block1 = self._make_layer(block, layers[0], 48, 48)
        self.group1 = group(48, 96, 3, 1, 1)
        self.block2 = self._make_layer(block, layers[1], 96, 96)
        self.group2 = group(96, 192, 3, 1, 1)
        self.block3 = self._make_layer(block, layers[2], 192, 192)
        self.group3 = group(192, 128, 3, 1, 1)
        self.block4 = self._make_layer(block, layers[3], 128, 128)
        self.group4 = group(128, 128, 3, 1, 1)
        self.fc = nn.Linear(8 * 8 * 128, 256)


        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        # 分类头
        if self.is_train:
            self.fc_class = nn.Linear(embed_dim, num_classes, bias=False)

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            try:
                block = checkpoint_wrapper(block)
            except:
                print('fairscale checkpoint failed, use naive block')
                pass
            self.blocks.append(block)


    def _make_layer(self, block, num_blocks, in_channels, out_channels):
        layers = []
        for i in range(0, num_blocks):
            layers.append(block(in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        print(f"Model input shape: {x.shape}")  # [batch_size, channels, height, width]
        x = self.conv1(x)
        x = F.max_pool2d(x, 2) + F.avg_pool2d(x, 2)

        x = self.block1(x)
        x = self.group1(x)
        x = F.max_pool2d(x, 2) + F.avg_pool2d(x, 2)

        x = self.block2(x)
        x = self.group2(x)
        x = F.max_pool2d(x, 2) + F.avg_pool2d(x, 2)

        x = self.block3(x)
        x = self.group3(x)
        x = self.block4(x)
        x = self.group4(x)
        x = F.max_pool2d(x, 2) + F.avg_pool2d(x, 2)

        x = x.view(x.size(0), -1)
        fc = self.fc(x)
        fc_norm = F.normalize(fc, p=2, dim=1)

        if self.is_train:
            x = F.dropout(fc, training=self.training)
            out = self.fc2_(x)
            return out, fc_norm
        else:
            # 修改为返回5个特征向量，与TransReID保持一致的输出格式
            # global_feat, local_feat_1, local_feat_2, local_feat_3, local_feat_all
            return fc_norm



    def load_param(self, model_path, hw_ratio):
        """加载预训练模型参数，处理各种前缀问题"""
        param_dict = torch.load(model_path, map_location='cpu')
        count = 0
        print(f"Loading weights from {model_path}")

        # 1. 处理不同类型的模型格式
        if 'model' in param_dict:
            param_dict = param_dict['model']
        if 'state_dict' in param_dict:
            param_dict = param_dict['state_dict']

        # 2. 处理DINO模型(如果需要)
        if 'teacher' in param_dict:
            obj = param_dict["teacher"]
            print('Converting DINO model format...')
            newmodel = {}
            for k, v in obj.items():
                if k.startswith("module."):
                    k = k.replace("module.", "")
                if not k.startswith("backbone."):
                    continue
                k = k.replace("backbone.", "")
                newmodel[k] = v
            param_dict = newmodel

        # 3. 处理"module."前缀，创建清理过的权重字典
        cleaned_dict = {}
        for k, v in param_dict.items():
            # 确保彻底删除"module."前缀
            if k.startswith('module.'):
                cleaned_dict[k[7:]] = v
            else:
                cleaned_dict[k] = v

        # 4. 获取当前模型的state_dict
        model_dict = self.state_dict()
        model_keys = set(model_dict.keys())

        # 5. 尝试多种键名映射方式加载参数
        for k, v in cleaned_dict.items():
            if 'head' in k or 'dist' in k or 'pre_logits' in k:
                continue

            # 直接尝试加载
            if k in model_keys:
                try:
                    model_dict[k].copy_(v)
                    print(f"Loaded: {k}")
                    count += 1
                    continue
                except Exception as e:
                    print(f"Error copying {k}: {e}")

            # 尝试移除可能的前缀
            if '.' in k:
                short_key = '.'.join(k.split('.')[1:])
                if short_key in model_keys:
                    try:
                        model_dict[short_key].copy_(v)
                        print(f"Loaded with prefix removal: {k} -> {short_key}")
                        count += 1
                        continue
                    except Exception as e:
                        print(f"Error copying after prefix removal {k}: {e}")

            # 尝试添加"conv1.filter"这类常见前缀模式
            for prefix in ['', 'module.']:
                possible_key = f"{prefix}{k}"
                if possible_key in model_keys:
                    try:
                        model_dict[possible_key].copy_(v)
                        print(f"Loaded with prefix addition: {k} -> {possible_key}")
                        count += 1
                        break
                    except Exception as e:
                        print(f"Error trying prefix {possible_key}: {e}")

            # 特殊情况处理
            if 'patch_embed.proj.weight' in k and k not in model_keys:
                if hasattr(self, 'patch_embed') and hasattr(self.patch_embed, 'proj'):
                    try:
                        if len(v.shape) < 4:
                            O, I, H, W = self.patch_embed.proj.weight.shape
                            v = v.reshape(O, -1, H, W)
                        self.patch_embed.proj.weight.copy_(v)
                        print(f"Loaded special case: {k}")
                        count += 1
                    except Exception as e:
                        print(f"Error with special case {k}: {e}")

            # 位置编码调整
            if k == 'pos_embed' and k in model_keys and v.shape != model_dict[k].shape:
                try:
                    if 'distilled' in model_path:
                        print('Handling distilled position embedding')
                        v = torch.cat([v[:, 0:1], v[:, 2:]], dim=1)
                    v = resize_pos_embed(v, model_dict[k], 
                                        self.patch_embed.num_y, self.patch_embed.num_x, hw_ratio)
                    model_dict[k].copy_(v)
                    print(f"Loaded with position embedding resize: {k}")
                    count += 1
                except Exception as e:
                    print(f"Error resizing position embedding {k}: {e}")

        # 6. 加载处理后的状态字典
        self.load_state_dict(model_dict)
        print(f'Loaded {count}/{len(model_dict)} parameters successfully')
        return count





def resize_pos_embed(posemb, posemb_new, hight, width, hw_ratio):
        # Rescale the grid of position embeddings when loading from state_dict. Adapted from
        # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
        ntok_new = posemb_new.shape[1]

        posemb_grid = posemb[0]


        gs_old_h = int(math.sqrt(len(posemb_grid)*hw_ratio))
        gs_old_w = gs_old_h // hw_ratio

        #print(len(posemb_grid), gs_old_w, gs_old_h)

        print('Resized position embedding from size:{} to size: {} with height:{} width: {}'.format(posemb.shape, posemb_new.shape, hight, width))
        posemb_grid = posemb_grid.reshape(1, gs_old_h, gs_old_w, -1).permute(0, 3, 1, 2)
        posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
        posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
        posemb = posemb_grid
        return posemb


class LightCNNAdapter(nn.Module):
    """
    LightCNN适配器 - 包装原始LightCNN模型并转换其输出格式
    """
    def __init__(self, num_classes=8, is_train=False, output_dim=768, num_patches=196):
        super(LightCNNAdapter, self).__init__() 
        # 创建原始LightCNN模型
        self.lightcnn = network_29layers_v2(resblock, [1, 2, 3, 4], is_train, num_classes=num_classes)
        

        # 创建投影层
        self.projection = nn.Linear(256, output_dim)

        # 初始化投影层
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

        # 存储参数
        self.output_dim = output_dim
        self.num_patches = num_patches

        self.blocks = self.lightcnn.blocks
        #新加的打印语句
        print(f"[SC] LightCNN trainable: {any(p.requires_grad for p in self.lightcnn.parameters())}")

    def forward(self, x):

        # 调用原始LightCNN获取特征
        fc_norm = self.lightcnn(x)

        # 使用投影层变换特征
        fc_proj = self.projection(fc_norm)
        fc_proj_norm = F.normalize(fc_proj, p=2, dim=1)

        # 创建patch特征矩阵
        batch_size = fc_norm.shape[0]
        cls_token = fc_proj_norm.unsqueeze(1)  # [B, 1, dim]

    # 创建序列tokens (假设我们需要num_patches-1个序列tokens)
        patch_features = torch.zeros(batch_size, self.num_patches-1, self.output_dim).to(x.device)
        patch_features = F.normalize(patch_features, p=2, dim=2)

        # 组合成符合ViT格式的特征 [class_token, patch_tokens]
        # 形状: [B, num_patches, dim]，其中第一个token是class token
        sequence_features = torch.cat([cls_token, patch_features], dim=1)

    # 返回与Transformer兼容的输出格式
    # global_feat也是sequence_features，以符合dual_attn的期望

        # 返回TransReID格式的输出
        return fc_proj_norm, fc_proj_norm, fc_proj_norm, fc_proj_norm, sequence_features

    def load_param(self, model_path, hw_ratio=1):
        """加载参数到内部LightCNN模型"""
        return self.lightcnn.load_param(model_path, hw_ratio)

    def __getattr__(self, name):
        """自动转发未找到的属性到内部lightcnn模型"""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.lightcnn, name)


def LightCNN_29v2(num_classes=8, is_train=True):
    net = network_29layers_v2(resblock, [1, 2, 3, 4], is_train, num_classes=num_classes)
    return net

def LightCNN_Adapter(num_classes=8, is_train=False, output_dim=768, num_patches=196):
    """返回带适配器的LightCNN网络"""
    return LightCNNAdapter(num_classes, is_train, output_dim, num_patches)