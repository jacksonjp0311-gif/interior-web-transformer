"""Frozen role-conditioned addresses, packed ridge state and measured geometry."""
import torch

import paths25
from memory21 import RIDGE, apply_matrix, ridge_update


RANK = 62
ORDINALS = 4
SLICES = ((0, 16), (16, 32), (32, 47), (47, 62))
TRIANGLE = RANK * (RANK + 1) // 2
FAMILIES = ("shared", "partitioned")


def stats(u):
    """Offline only. An address per write, including any repeated bindings."""
    if u.ndim != 2 or u.shape[1] != RANK:
        raise ValueError("Expected a matrix with 62 address columns")
    n = len(u)
    result = dict(count=n, pairs=n * (n-1) // 2, rank=0, effective_rank=0.,
                  max_abs_cosine=0., collisions=0, exact_collisions=0)
    if n == 0:
        return result
    x = u.detach().double()
    norms = x.norm(dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Undefined address angle")
    x = x / norms
    gram = x @ x.T
    singular = torch.linalg.svdvals(x)
    # Numerical rank at source precision, and participation ratio of Gram eigenvalues.
    result.update(rank=int((singular > singular[0] * max(x.shape) * torch.finfo(torch.float32).eps).sum()),
                  effective_rank=float(gram.trace().square()/gram.square().sum()))
    if n > 1:
        i,j = torch.tril_indices(n,n,-1)
        pairs = gram[i,j].clamp(-1.,1.)
        result.update(max_abs_cosine=float(pairs.abs().max()),
                      collisions=int((pairs.abs() >= .9).sum()),
                      exact_collisions=int((pairs >= 1.-1e-6).sum()))
    return result


class Core:
    """A stateless CPU operator. A stream carries the returned packed fp32 tensor only."""

    def __init__(self, reader, family):
        if reader.arm != "B_gate" or reader.key_dim != RANK or family not in FAMILIES:
            raise ValueError("Expected a frozen B_gate source and a registered address family")
        self.reader = reader
        self.family = family
        self.width = reader.width
        self.s_size = (reader.width+1) * RANK
        self.bytes_per_stream = 4 * (self.s_size + TRIANGLE)
        if self.bytes_per_stream > 523280:
            raise ValueError("Stream exceeds the registered state ceiling")
        random = torch.Generator(device="cpu").manual_seed(250100 + reader.seed)
        self.projections = torch.randn(ORDINALS+1, self.width, RANK,
                                       dtype=torch.float32, generator=random)
        self.mask = torch.ones(ORDINALS,RANK,dtype=torch.bool)
        if family == "partitioned":
            self.mask.zero_()
            for p,(start,end) in enumerate(SLICES):
                self.mask[p,start:end] = True
        self.triangle = torch.tril_indices(RANK,RANK)
        self.shared_bytes = (self.projections.numel()*4 + self.mask.numel()
                             + self.triangle.numel()*self.triangle.element_size())

    @torch.no_grad()
    def address(self, key, relation, ordinal):
        """Bind two selected token embeddings to the ordinal of the current output."""
        if key.ndim != 2 or key.shape != relation.shape or key.shape[1] != self.width:
            raise ValueError("Expected matching key and relation embeddings [batch,width]")
        p = torch.as_tensor(ordinal)
        if p.ndim == 0:
            p = p.expand(len(key))
        if (p.shape != (len(key),) or p.is_floating_point() or p.is_complex() or p.dtype == torch.bool
                or (p < 0).any() or (p >= ORDINALS).any()):
            raise ValueError("Expected one integer ordinal in [0,3] per lane")
        p = p.long()
        k, rel = key.float(), relation.float()
        if not torch.isfinite(rel).all() or (rel.norm(dim=1) == 0).any():
            raise ValueError("Invalid relation feature")
        # A fixed reduction per input avoids a batch-dependent sign bit near a hyperplane.
        tags = (rel.unsqueeze(-1) * self.projections[-1]).sum(1)
        signs = torch.where(tags >= 0, 1., -1.)
        projected = (k.unsqueeze(-1) * self.projections[p]).sum(1)
        v = (projected * signs).masked_fill(~self.mask[p],0.)
        norm = v.norm(dim=1,keepdim=True)
        if not torch.isfinite(norm).all() or (norm == 0).any():
            raise ValueError("Invalid address feature")
        return v/norm

    def _pack(self, matrix, covariance):
        i,j = self.triangle
        return torch.cat((matrix.flatten(1),covariance[:,i,j]),dim=1)

    def _unpack(self, state):
        if state.ndim != 2 or state.dtype != torch.float32 or state.shape[1]*4 != self.bytes_per_stream:
            raise ValueError("Invalid packed ridge state")
        s = state[:,:self.s_size].reshape(len(state),self.width+1,RANK)
        p = state.new_empty((len(state),RANK,RANK))
        i,j = self.triangle
        p[:,i,j] = p[:,j,i] = state[:,self.s_size:]
        return s,p

    def initial(self, n):
        """All output rows start at zero. P starts at four times the identity."""
        s = torch.zeros(n, self.width+1, RANK, dtype=torch.float32)
        p = torch.eye(RANK,dtype=torch.float32).expand(n,-1,-1)/RIDGE
        return self._pack(s,p)

    @staticmethod
    def _validate(state,u):
        if u.shape != (len(state),RANK) or u.dtype != torch.float32:
            raise ValueError("Expected one fp32 address per stream")
        if not torch.isfinite(u).all() or ((u.norm(dim=1)-1.).abs()>1e-4).any():
            raise ValueError("Non-unit address")

    @torch.no_grad()
    def write(self, state, u, scaled_value, final):
        """Write an observed scaled output direction and a separate signed end target."""
        self._validate(state,u)
        if scaled_value.shape != (len(state),self.width) or scaled_value.dtype != torch.float32:
            raise ValueError("Expected compatible scaled row directions")
        final = torch.as_tensor(final)
        if final.ndim == 0:
            final = final.expand(len(state))
        if final.shape != (len(state),) or final.dtype != torch.bool:
            raise ValueError("End targets must be boolean")
        y = torch.cat((scaled_value, (2.*final.float()-1.)[:,None]),dim=1)
        matrix,p = self._unpack(state)
        updated = ridge_update(torch.cat((matrix,p),dim=1),u,y,u.new_ones(len(state)))
        return self._pack(updated[:,:self.width+1],updated[:,self.width+1:])

    @torch.no_grad()
    def read(self, state, u):
        """No target argument. Stop after emitting if stop>0. Presence proxy is confidence>0."""
        self._validate(state,u)
        matrix,p = self._unpack(state)
        y = apply_matrix(matrix,u)
        confidence = 1. - (u * apply_matrix(p,u)).sum(1)
        return y[:,:self.width], y[:,self.width], confidence

    stats = staticmethod(stats)
