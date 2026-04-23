from __future__ import absolute_import

from .general_trainer import GeneralTrainer
from .pass_trainer import GeneralTransformerTrainer
from .pass_trainer_joint import GeneralTransformerTrainer_joint

class TrainerFactory(object):
    def __init__(self):
        super(TrainerFactory, self).__init__()
        # 核心任务映射：将任务/模型名称映射到对应的训练器
        # 包含单模态 Transformer 和 跨模态联合训练 Transformer
        self.transformer = ['transformer_dualattn']
        self.transformer_joint = ['transformer_dualattn_joint']

    def create(self, name, *args, **kwargs):
        """
        根据名称创建训练器实例。
        如果你指令中的架构名称不在下面两个列表中，它将默认使用 GeneralTrainer。
        """
        if name in self.transformer_joint:
            return GeneralTransformerTrainer_joint(*args, **kwargs)
        
        if name in self.transformer:
            return GeneralTransformerTrainer(*args, **kwargs)
        
        # 默认返回通用训练器（基类）
        return GeneralTrainer(*args, **kwargs)