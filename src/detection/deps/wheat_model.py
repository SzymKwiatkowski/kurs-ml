"""Wheat model wrapper"""
from effdet import create_model


class WheatModel:
    """Wheat model wrapping class"""

    @staticmethod
    def get_train_efficientdet():
        """
        :return: returns efficientdet model
        """
        checkpoint = create_model('tf_efficientdet_lite3', bench_task='train', num_classes=2, bench_labeler=True,
                                  pretrained=True)
        return checkpoint
