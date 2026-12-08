LOSSES = ("gbce", "bce", "ssm", "softmax_full")


class GSASRecExperimentConfig(object):
    """Experiment configuration.

    loss: 'gbce'         - generalised BCE with calibration parameter `gbce_t` (t=0 is SASRec's BCE) [default];
          'bce'          - plain BCE without the gBCE logit transformation;
          'ssm'          - sampled softmax with `negs_per_pos` uniform negatives;
          'softmax_full' - softmax over the whole catalogue, no negative sampling (SASRec-Softmax).
    Metrics are named 'ndcg@10', 'recall@1', 'recall@10'.
    """
    def __init__(self, dataset_name, sequence_length=200, embedding_dim=256, train_batch_size=128,
                 num_heads=4, num_blocks=3,
                 dropout_rate=0.0,
                 negs_per_pos=256,
                 max_epochs=10000,
                 max_batches_per_epoch=100,
                 metrics=('ndcg@10', 'recall@1', 'recall@10'),
                 val_metric='ndcg@10',
                 early_stopping_patience=200,
                 gbce_t=0.75,
                 filter_rated=True,
                 eval_batch_size=512,
                 recommendation_limit=10,
                 reuse_item_embeddings=False,
                 loss='gbce',
                 seed=1,
                 ):
        assert loss in LOSSES, f"unknown loss {loss}"
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.dropout_rate = dropout_rate
        self.dataset_name = dataset_name
        self.train_batch_size = train_batch_size
        self.negs_per_pos = negs_per_pos
        self.max_epochs = max_epochs
        self.max_batches_per_epoch = max_batches_per_epoch
        self.val_metric = val_metric
        self.metrics = list(metrics)
        self.early_stopping_patience = early_stopping_patience
        self.gbce_t = gbce_t
        self.filter_rated = filter_rated
        self.recommendation_limit = recommendation_limit
        self.eval_batch_size = eval_batch_size
        self.reuse_item_embeddings = reuse_item_embeddings
        self.loss = loss
        self.seed = seed

    def as_dict(self):
        return dict(self.__dict__)

    def run_name(self):
        """Unique, filename-friendly name of the configuration (the seed is appended)."""
        if self.loss == 'softmax_full':
            core = 'softmax_full'
        elif self.loss == 'ssm':
            core = f'ssm-k{self.negs_per_pos}'
        elif self.loss == 'bce':
            core = f'bce-k{self.negs_per_pos}'
        else:
            core = f'gbce-k{self.negs_per_pos}-t{self.gbce_t}'
        return f'{self.dataset_name}-{core}-s{self.seed}'
