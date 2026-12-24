"""Mini-batch SDCA (Takac, Richtarik, Srebro, arXiv:1507.08322v1, Algorithm 1 with the ESO weights of page 5) at the
protocol's batch size: DEVELOPMENT EXPERIMENT of lineage base_published, NOT SUBMITTED (the ESO constant is computed
by an uncharged oracle; see _bp_msdca.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_msdca  # noqa: E402

SPEC = {
    "name": "bp_msdca_dev",
    "hypers": {},
    "fixed": {"note": "development only; oracle ESO constant, not charged"},
    "default": lambda prob: {},
    "source": "Takac, Richtarik, Srebro, Distributed mini-batch SDCA, arXiv:1507.08322v1, (2) p. 3, Algorithm 1 p. 4, "
              "ESO weights p. 5 (rendered pages read)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    if "b" in cfg:
        prob.b = int(cfg["b"])
    return _bp_msdca.msdca_loop(prob, rec, seed, beta=cfg.get("beta"), inner_eps=cfg.get("eps", 1e-8),
                                schedule=cfg.get("schedule", False),
                                perm=cfg.get("perm", False))
