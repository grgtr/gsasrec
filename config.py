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
                 # ---- stage 2 (protocol v2); the defaults reproduce the stage-1 behaviour of the loss ----
                 beta=None,              # explicit beta of gBCE (overrides gbce_t), used by the log-scale sweep
                 t_schedule=None,        # None | 'linear': t(e) = gbce_t * min(1, e / t_ramp_epochs)
                 t_ramp_epochs=400,
                 mask_hits=False,        # drop negatives that coincide with the positive (accidental hits)
                 ssm_shift_t=0.0,        # SSM: logits of negatives += ssm_shift_t * log((|I|-1)/k)  (logQ correction)
                 sampler='uniform',      # 'uniform' | 'pop'
                 pop_mix=0.5, pop_gamma=0.5, iw=False,   # popularity mixture sampler and its importance weights
                 hard_m=0, hard_pool=32,  # m of the k negatives are drawn from the top-`hard_pool` items of the model
                 ema_decay=0.999,
                 ema_eval_every=4,       # epochs between validations of the EMA model on all users
                 diag_every=40,          # epochs between the test diagnostics (never used for selection)
                 smooth_window=4,        # the primary selection rule smooths the EMA validation over this many evaluations
                 use_graph=True,         # CUDA graph of the whole training step
                 fast_attention=True,    # F.scaled_dot_product_attention instead of the explicit masked attention (same function)
                 logit_offset_t=0.0,     # D1: BCE/gBCE on logits + logit_offset_t * log(|I|/k) (NCE form; scores are served without the offset)
                 adam_fused=False,       # fused Adam kernel (same update rule)
                 compile=False,          # torch.compile (inductor) of the training forward; needs a C compiler for triton (CC)
                 logits_mode='auto',     # 'gather' (embeddings of the sampled items) | 'matmul' (all scores, then gather) | 'auto'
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
        self.beta = beta
        self.t_schedule = t_schedule
        self.t_ramp_epochs = t_ramp_epochs
        self.mask_hits = mask_hits
        self.ssm_shift_t = ssm_shift_t
        self.sampler = sampler
        self.pop_mix = pop_mix
        self.pop_gamma = pop_gamma
        self.iw = iw
        self.hard_m = hard_m
        self.hard_pool = hard_pool
        self.ema_decay = ema_decay
        self.ema_eval_every = ema_eval_every
        self.diag_every = diag_every
        self.smooth_window = smooth_window
        self.use_graph = use_graph
        self.logits_mode = logits_mode
        self.compile = compile
        self.adam_fused = adam_fused
        self.logit_offset_t = logit_offset_t
        self.fast_attention = fast_attention
        assert sampler in ('uniform', 'pop') and t_schedule in (None, 'linear')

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
