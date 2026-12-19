# Attribution

This repository builds on the latent world-modeling ecosystem of LeWM / LeWorldModel (Lucas Maes, Quentin
Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero; https://github.com/lucas-maes/le-wm) and
stable-worldmodel (https://github.com/galilai-group/stable-worldmodel). LeWM-derived files under `src/model/`
(`module.py`, `jepa.py`, `train.py`, `utils.py` and their Hydra configurations) and `eval/protocol.py` (from LeWM's eval.py) keep the upstream MIT notice
in `third_party/LeWM-MIT-LICENSE.txt`. Datasets, simulator assets and checkpoints are not relicensed here.

## Signal adapter distribution

Upstream source at https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda.
The original notices accompany this package in LICENSE.sadl and LeWM-MIT-LICENSE.txt.
regularizers.py is unmodified. module.py contains only the SIGReg excerpt. group.py retains MixedModel._regularize_group in a small standalone
class. streaming.py contains the SIGReg portion of src/kernels/sadl_execution.py
with a package-relative import. The collectives in losses/dist_ops.py are adapted
from src/engine.py to use actual rank sizes rather than the trainer layout cache.
