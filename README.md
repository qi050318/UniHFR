# UniHFR: A Unified Heterogeneous Face Recognition Framework

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)

**UniHFR** (Unified Heterogeneous Face Recognition) is a streamlined, high-performance unified framework designed for cross-modal and heterogeneous face recognition tasks. 

## 🌟 Key Features

- **All-in-One Cross-Modal Framework:** A single, prompt-guided architecture handling multiple HFR tasks simultaneously.
- **Cross-Modal Joint Training:** Engineered specifically for joint training across diverse face datasets using distributed data parallel.
- **Unified Transformer Backbone:** Pure Transformer with dual-attention aligns cross-modal semantic features to capture discriminative identity across any modality.

## 🛠️ Installation
```
Requirements:
torch==2.4.1
torchvision==0.9.1+cu111
transformers==4.46.3
timm==0.9.16
tensorboardX==2.6.2.2
opencv-python==4.9.0.80
numpy==1.21.2
Pillow==8.3.2
scikit-learn==1.3.0
tqdm==4.65.0
PyYAML==6.0.1
matplotlib==3.7.5
easydict==1.13
```

### 🪛 Prepare Pre-trained Models
```
shell
mkdir logs && cd logs && mkdir pretrained
```
Download pretrained model [lightCNN.pth](https://drive.google.com/file/d/14EGxCCJtf0qvCN6XVNUCo1WR_EZEzKRq/view) and [ALBEF.pth](https://storage.googleapis.com/sfr-pcl-data-research/ALBEF/ALBEF.pth) to pretrained directory

Download [pytorch_model.bin](https://huggingface.co/google-bert/bert-base-uncased/blob/main/pytorch_model.bin) to bert-base-uncased

The file tree should look like this:
```
UniHFR
├── bert-base-uncased
│   └── pytorch_model.bin
├── logs
│   └── pretrained
│       └── pass_vit_base_full.pth
├── crossmod
├── examples
└── scripts
```
### 💾 Prepare data
```
shell
mkdir UniHFR-data && cd UniHFR-data && mkdir data
```
Prepare your heterogeneous face datasetsand organize them into the UniHFR-data/ directory. We provide part of the open-access datasets and please download the CASIA NIR-VIS 2.0 dataset from [here](https://github.com/bioidiap/bob.db.cbsr_nir_vis_2), UoM-SGFM (Set A) dataset from [here](https://cnpgs.wordpress.com/profession/main-projects/fpsr/uom-sgfs/#how-to). The file tree should look like this:
```
UniHFR-data
└── data
     ├── NIR-VIS-2.0
     │    └── protocols
     │          └── train.txt
     │    └──nir_probe.txt
     │    └──vis_gallery.txt
     │    └──s1
     │    └──s2 
     │    └──s3
     │    └──s4         
     ├── Composite-Sketch-databases
     │    └── Photo
     │    └── SKetch-PRIP-VSGC
     │    └── SKetch_probe.txt
     │    └── Photo_gallery.txt   
     │    └── train.txt            
     ├── LAMP-HQ
     │    └── LAMP-HQ   
     │          └── NIR
     │          └── Protocol
     │                 └──test   
     │                 └──train
     │                 └──train.txt
     │                 └──nir_probe.txt
     │                 └──vis_gallery.txt                                     
     │          └── VIS          
     ├── UoM-SGFS_setA_processed
     │    └── Compositedata
     │    └── Photodata
     │    └── train.txt
     │    └── gallery.txt 
     │    └── .txt                           
```

### 🌍 Training
```
shell
python -m torch.distributed.launch --nproc_per_node ${NUM_GPUs} --master_port ${port} examples/train_joint.py -a PASS_Transformer_DualAttn_joint --seed 0 --margin 0.3 --num-instances 4 -b 128 -j 8 --warmup-step 1000 --lr 0.00001 --alpha 3 --optimizer AdamW --weight-decay 0.0005 --scheduler cosine_lr --iters 24000 --port ${port} --logs-dir logs/log --config <your project root>+UniHFR/scripts/config_ablation5.yaml --data-config <your config file> --dropout_clo 0.0 --patch_size_clo 16 --stride_size_clo 16 --patch_size_bio 16 --stride_size_bio 16 --train-list None --test_task_type cross --query-list <your probe file> --gallery-list <your gallery file> --validate --test_feat_type f --attn_type dual_attn --fusion_loss all --fusion_branch bio+clot --vit_type base --vit_fusion_layer 2 --root <your project root>
# e.g., python -m torch.distributed.launch --nproc_per_node 2 --master_port 23456 examples/train_joint.py -a PASS_Transformer_DualAttn_joint --seed 0 --margin 0.3 --num-instances 4 -b 128 -j 8 --warmup-step 1000 --lr 0.00001 --alpha 3 --optimizer AdamW --weight-decay 0.0005 --scheduler cosine_lr --iters 24000 --port 23456 --logs-dir logs/log --config /root/autodl-tmp/UniHFR/scripts/config_ablation5.yaml --data-config /root/autodl-tmp/UniHFR/scripts/config_nis_vir_2.0.yaml --dropout_clo 0.0 --patch_size_clo 16 --stride_size_clo 16 --patch_size_bio 16 --stride_size_bio 16 --train-list None --test_task_type cross --query-list /root/autodl-tmp/UniHFR-data/data/NIR-VIS-2.0/nir_probe.txt --gallery-list /root/autodl-tmp/UniHFR-data/data/NIR-VIS-2.0/vis_gallery.txt --validate --test_feat_type f --attn_type dual_attn --fusion_loss all --fusion_branch bio+clot --vit_type base --vit_fusion_layer 2 --root /root/autodl-tmp/UniHFR-data/data/NIR-VIS-2.0
```

### 🚀 Testing

```
shell
python -u examples/test_joint.py -a PASS_Transformer_DualAttn_joint --resume <Checkpoint Path>  --patch_size_clo 16 --stride_size_clo 16 --patch_size_bio 16 --stride_size_bio 16 -t cross --query-list <your probe file> --gallery-list <your gallery file> --validate_feat fusion --config ./scripts/config_ablation5.yaml  --attn_type dual_attn --fusion_loss all --fusion_branch bio+clot --vit_type base --vit_fusion_layer 2 --test_feat_type f  --root <your project root>
# e.g., python -u examples/test_joint.py -a PASS_Transformer_DualAttn_joint --resume logs/log/checkpoints/checkpoint_1000.pth.tar  --patch_size_clo 16 --stride_size_clo 16 --patch_size_bio 16 --stride_size_bio 16 -t cross --query-list <your project root>+UniHFR-data/data/NIR-VIS-2.0/nir_probe.txt --gallery-list <your project root>+UniHFR-data/data/NIR-VIS-2.0/vis_gallery.txt --validate_feat fusion --config ./scripts/config_ablation5.yaml  --attn_type dual_attn --fusion_loss all --fusion_branch bio+clot --vit_type base --vit_fusion_layer 2 --test_feat_type f  --root <your project root>+UniHFR-data/data/NIR-VIS-2.0
```
