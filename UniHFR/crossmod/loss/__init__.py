from __future__ import absolute_import

from .adaptive_triplet import TripletLoss as AdaptiveTripletLoss, SoftTripletLoss
from .triplet import TripletLoss
from .crossentropy import CrossEntropyLabelSmooth, SoftEntropy
from .transloss import TransLoss

__all__ = [
    'TripletLoss',
    'AdaptiveTripletLoss',
    'CrossEntropyLabelSmooth',
    'SoftTripletLoss',
    'SoftEntropy',
    'TransLoss'
]