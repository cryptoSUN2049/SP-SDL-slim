"""MixedModel._regularize_group from src/engine.py (MIT)."""
import torch


class Group:
    def _regularize_group(self, h, z, step):
        shape = (len(h), h.shape[1])
        if hasattr(self.regularizer, '_output_collapse_reference') and \
                getattr(self.regularizer, '_logical_batch_shape', None) != shape:
            # The collapse reference scales with this logical group's window
            # count, including unequal segments and the incomplete final group.
            self.regularizer._output_collapse_reference.fill_(float('nan'))
            self.regularizer._collapse_reference_valid = False
            self.regularizer._logical_batch_shape = shape
        # Use common random projections across logical groups and ranks at this
        # step. Dropout and data loading retain independent RNG streams.
        devices = [h.device.index] if h.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.contract['seed'] + 1_000_000 + step)
            with torch.autocast(device_type=h.device.type, enabled=False):
                result = self.regularizer(h.float(), z.float().transpose(0, 1))
        return result
