"""Runs the UNCHANGED frozen fx_repo/src/blind2_gen.py; only adds garbage collection before each CUDA cache flush and
around each training run, because old models/optimizers stayed in GPU memory and spilled into system RAM."""
import gc, os, sys
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fx_repo", "src")
sys.path.insert(0, SRC)
import torch
_flush = torch.cuda.empty_cache
def flush():
    gc.collect(); _flush()
torch.cuda.empty_cache = flush
import blind2_gen as B
for mod, name in ((B.G, "train"), (B, "train_edit")):
    def wrap(f):
        def g(*a, **k):
            flush()
            r = f(*a, **k)
            flush()
            return r
        return g
    setattr(mod, name, wrap(getattr(mod, name)))
B.main()
