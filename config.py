from pathlib import Path
from cfd_pinn.utils import Precision



ROOT = Path(__file__).resolve().parent
RBC_FILE = ROOT / "samples" / "rbc" / "train" / "rayleigh_benard_Rayleigh_1e6_Prandtl_1.hdf5"
SNAPSHOT_INDICES = list(range(50, 150))

PRECISION = Precision.FP32

N_HIDDEN = 128
N_HIDDEN_LAYERS = 4
ACTIVATION = 'sin'
SINE_FIRST_LAYER_SCALE = 4.0
EPOCHS = 200
OPTIMIZER = "lbfgs"
LBFGS_MAX_ITER = 20
LBFGS_TOLERANCE_CHANGE = 1e-12
LEARNING_RATE = 1e-3
SIMULATIONS_PER_BATCH = 1

CONTINUITY_WEIGHT = 0.005
MOMENTUM_WEIGHT = 0.004
TEMPERATURE_WEIGHT = 0.005
BOUNDARY_WEIGHT = 0.1

CHECKPOINT_PATH = ROOT / "outputs" / "rbc_physics" / "physics.pt"
CHECKPOINT_INTERVAL = 50
RESUME_CHECKPOINT = next(
    (path for path in (
        ROOT / "outputs" / "rbc_reweighted" / "physics_epoch43200.pt",
        ROOT / "outputs" / "physics_epoch43200.pt",
    ) if path.is_file()),
    None,
)

SEED = 40
