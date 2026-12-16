"""AssetIQ experimental CUDA stateless GRU window scorer."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class GRUAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        _, h = self.encoder(x)
        z = self.to_latent(h[-1])
        decoded, _ = self.decoder(z.unsqueeze(1).expand(-1, x.size(1), -1).contiguous())
        return self.output(decoded)


class WindowScorer:
    """Score prevalidated contiguous raw windows. Never sends alerts."""

    def __init__(self, bundle_dir):
        bundle_dir = Path(bundle_dir)
        self.contract = json.loads((bundle_dir / "contract.json").read_text(encoding="utf-8"))
        c = self.contract
        requirements = c["runtime_requirements"]
        if requirements["inference_device"] != "cuda" or requirements["cpu_fallback"] is not False:
            raise ValueError("CUDA-only contract required")
        if not torch.cuda.is_available():
            raise RuntimeError("AssetIQ experimental CUDA model requires a compatible GPU; no CPU fallback")
        if str(torch.__version__) != requirements["torch_build"] or torch.version.cuda != requirements["cuda_build"]:
            raise RuntimeError("PyTorch or CUDA build differs from the qualified model contract")
        self.device = torch.device("cuda")
        if (c["schema_version"], c["candidate"], c["deployment_status"], c["production_approved"]) != (1, "C01", "experimental_offline_only", False):
            raise ValueError("Unsupported or non-experimental bundle")
        p = c["model_parameters"]
        prep = p["preprocessing"]
        self.features = tuple(c["input_contract"]["feature_names"])
        self.digital_indices = [self.features.index(f) for f in c["input_contract"]["digital_features"]]
        self.sequence_length = int(p["sequence_length"])
        self.max_batch_size = int(c["input_contract"]["max_batch_size"])
        if self.sequence_length != 60 or len(self.features) != 15 or list(self.features) != prep["feature_names"]:
            raise ValueError("Invalid feature contract")
        if prep["fit_population"] != "model_ready_train_only":
            raise ValueError("Unexpected scaler provenance")
        self.scaler = StandardScaler()
        self.scaler.mean_ = np.asarray(prep["mean"], dtype=np.float64)
        self.scaler.scale_ = np.asarray(prep["scale"], dtype=np.float64)
        self.scaler.var_ = np.asarray(prep["variance"], dtype=np.float64)
        self.scaler.n_features_in_ = len(self.features)
        self.scaler.n_samples_seen_ = int(prep["fitted_observations"])
        if not all(x.shape == (len(self.features),) and np.isfinite(x).all() for x in (self.scaler.mean_, self.scaler.scale_, self.scaler.var_)) or not (self.scaler.scale_ > 0).all():
            raise ValueError("Invalid scaler statistics")
        path = bundle_dir / "gru_state_dict.pt"
        if c["checkpoint_file"] != path.name or file_sha256(path) != c["checkpoint_sha256"]:
            raise ValueError("Checkpoint integrity check failed")
        self.model = GRUAutoencoder(p["input_dim"], p["hidden_dim"], p["latent_dim"]).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        if sum(x.numel() for x in self.model.parameters()) != p["trainable_parameters"]:
            raise ValueError("Incorrect model architecture")
        self.model.eval()

    def score(self, windows):
        a = np.asarray(windows)
        if a.ndim != 3 or a.shape[1:] != (self.sequence_length, len(self.features)):
            raise ValueError("Expected input shape [batch, 60, 15]")
        if not 1 <= a.shape[0] <= self.max_batch_size:
            raise ValueError("Batch must contain 1 to 512 windows")
        if a.dtype != np.float32:
            raise ValueError("Input tensor must be float32")
        if not np.isfinite(a).all():
            raise ValueError("Missing or non-finite sensor value")
        if not np.isin(a[:, :, self.digital_indices], [0.0, 1.0]).all():
            raise ValueError("Digital sensors must be 0 or 1")
        shape = a.shape
        x = self.scaler.transform(a.reshape(-1, shape[-1])).reshape(shape)
        x = np.ascontiguousarray(x, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite transformed sensor value")
        with torch.inference_mode():
            batch = torch.from_numpy(x).to(self.device)
            prediction = self.model(batch)
            score = (prediction[:, -1] - batch[:, -1]).square().mean(dim=1)
            result = score.cpu().numpy()
        if result.shape != (shape[0],) or not np.isfinite(result).all() or (result < 0).any():
            raise RuntimeError("Invalid anomaly score")
        return result.astype(np.float32, copy=False)
