from __future__ import absolute_import


from .pass_transformer_joint import PASS_Transformer_DualAttn_joint
from .lightcnn import *

__factory = {
    'PASS_Transformer_DualAttn_joint': PASS_Transformer_DualAttn_joint,
    'transformer_dualattn_joint': PASS_Transformer_DualAttn_joint,
    'lightcnn':lightcnn,

}

def names():
    return sorted(__factory.keys())


def create(name, *args, **kwargs):
    """
    Create a model instance.

    """
    if name not in __factory:
        raise KeyError("Unknown model:", name)
    return __factory[name](**kwargs)
