"""GPU/plumbing smoke for the HydraGNN overlay: random-weight PAINN, shim scatter on device, MPI init. NOT a physics check."""
import time, torch
t0 = time.time()
print("torch", torch.__version__, "hip", torch.version.hip, "cuda.is_available", torch.cuda.is_available())
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cuda":
    print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).gcnArchName)
    a = torch.randn(4096, 4096, device=dev); b = a @ a; torch.cuda.synchronize()
    print("matmul ok", float(b.float().abs().mean()))
import hydragnn
from mpi4py import MPI
print("hydragnn", hydragnn.__file__, "| MPI world", MPI.COMM_WORLD.Get_size())
import torch_scatter
x = torch.randn(1000, 8, device=dev); i = torch.randint(0, 50, (1000,), device=dev)
print("shim scatter on", dev, torch_scatter.scatter(x, i, dim=0, dim_size=50, reduce="mean").shape)
from hydragnn.models.create import create_model
from torch_geometric.data import Data, Batch
model = create_model(
    mpnn_type="PAINN", input_dim=1, hidden_dim=32, output_dim=[1, 3], pe_dim=1, global_attn_engine="", global_attn_type="",
    global_attn_heads=8, output_type=["graph", "node"],
    output_heads={"graph": [{"type": "branch-0", "architecture": {"num_sharedlayers": 1, "dim_sharedlayers": 16, "num_headlayers": 1, "dim_headlayers": [16]}}],
                  "node": [{"type": "branch-0", "architecture": {"num_headlayers": 1, "dim_headlayers": [16], "type": "mlp"}}]},
    activation_function="relu", loss_function_type="mse", task_weights=[1.0, 1.0], num_conv_layers=2,
    num_radial=6, radius=5.0, equivariance=True, max_neighbours=20, verbosity=0,
).to(dev)
print("PAINN params", sum(p.numel() for p in model.parameters()))
from ase.build import bulk
from hydragnn.preprocess.graph_samples_checks_and_updates import RadiusGraphPBC
at = bulk("W", "bcc", a=3.165, cubic=True).repeat((3, 3, 3))  # 54 atoms
n = len(at)
d = Data(x=torch.full((n, 1), 74.0), pos=torch.tensor(at.positions, dtype=torch.float32),
         cell=torch.tensor(at.cell.array, dtype=torch.float32), pbc=torch.tensor([True, True, True]))
d = RadiusGraphPBC(5.0, max_num_neighbors=80)(d)   # vesin neighbour list, as the engine's calculator does
print("edges", d.edge_index.shape[1], "per atom", d.edge_index.shape[1] / n)
d = Batch.from_data_list([d]).to(dev)
d.pos.requires_grad_(True)
model.eval()
out = model(d)
print("forward ok, heads:", [tuple(o.shape) for o in out])
if dev.type == "cuda":
    print("GPU mem alloc MB", torch.cuda.max_memory_allocated() / 2**20)
print("smoke done in %.1fs" % (time.time() - t0))
