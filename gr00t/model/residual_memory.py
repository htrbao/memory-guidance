"""Residual parameterization for memory-conditioned GR00T (port of Advantage Guidance's
residual flow, arXiv 2610.19783, agents/advantage_guidance.py + utils/networks.py:
ConditionalAndUncondFlowField with residual_parameterization=True).

    v(x_tau, tau, o_t, z) = stopgrad[v_ref(x_tau, tau, o_t)] + h(stopgrad[hidden_ref], tau, z)

* v_ref: a present-only GR00T N1.5 fine-tuned on the same data (current frame + current state),
  fully frozen here -- backbone, projectors and DiT. It plays the role of AG's unconditional BC
  flow, except that it is pre-trained and frozen instead of co-trained.
* z (mem_type="framepool", default here): FramePoolMemory -- one zero-init attention-pooled token
  per PAST frame (mean pool at init), frames concatenated in order, MLP -> z.
* z (mem_type="query", the original): memory vector from MemoryEncoder, a MemLearner-style read (learned queries cross-attending
  to the per-frame VL tokens of the 3 history frames + the current frame), mean-pooled.
  History frames go through the VLM backbone only, never through the action head.
* h: 2 AdaLN-Zero transformer blocks over v_ref's detached action-token hidden states; z and tau
  enter only through the adaptive norms. Output layer (and every AdaLN modulation) is
  zero-initialised, so at step 0 the policy is exactly v_ref.

Loss: standard GR00T flow matching on v (only h and the memory encoder receive gradients). Since
v_ref already explains what the present frame determines, h can only lower the loss by using the
past -- memory cannot be bypassed. Inference: Euler on v_ref + residual_scale * h.

Co-train mode (residual_memory_cfg["cotrain"]=True) -- AG's actual recipe: v_ref is not a frozen
stage-1 checkpoint but a BC flow v_bc trained jointly from the base GR00T N1.5, on the current
frame only, with the same trainable set as stage 1 (eagle_linear, vlln/vl_self_attention,
projectors, DiT; LLM + vision tower frozen). One step:
    L = L_cond(sg[v_bc] + h)  +  uncond_loss_weight * L_bc(v_bc)
with independent noise/time for the two terms (as in AG's actor_loss). The stop-gradient branch
runs the action head in eval mode (no DiT dropout), i.e. exactly the v_bc used at inference; the
memory encoder reads detached features, so v_bc only learns from L_bc and h/memory only from L_cond.
"""

from contextlib import contextmanager

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel
from transformers.feature_extraction_utils import BatchFeature

from .gr00t_n1 import GR00T_N1_5, GR00T_N1_5_Config

DEFAULT_RESIDUAL_MEMORY_CFG = dict(
    num_frames=4,  # 3 history + current, must equal len(video_observation_indices)
    mem_type="framepool",  # "framepool" (FramePoolMemory, past frames only) | "query" (MemoryEncoder)
    mem_dim=512,
    mem_num_queries=16,
    mem_layers=2,
    mem_heads=8,
    h_dim=512,
    h_layers=2,
    h_heads=8,
    h_mlp_ratio=4,
    residual_scale=1.0,  # inference-time weight on h (AG's guidance weight analogue)
    # Flow-time sampling for training h. "beta" = v_ref's own schedule. "uniform" = U(0, t_max):
    # memory matters most in the noisy early steps (t <= 0.25, where the lid/object choice is made),
    # while v_ref's schedule spends weight on t -> 1 whose loss is irreducible noise. Keep t_max
    # above the last inference step (0.75 with 4 steps).
    t_sampling="beta",
    t_max=0.8,
    cotrain=False,  # True: co-train v_bc from the base model (AG recipe), see module docstring
    uncond_loss_weight=0.1,  # AG default; weight of L_bc in co-train mode
    # Memory dropout (AG's condition dropout): with prob mem_dropout, z is replaced by a learned
    # z_null, so h(z_null) learns the non-memory correction and h(z) - h(z_null) the memory part.
    mem_dropout=0.0,
    # Contrastive memory guidance at inference (needs mem_dropout > 0 in training):
    #   v = v_ref + residual_scale * [h(z_null) + guidance_w * (h(z) - h(z_null))]
    # None = plain v_ref + residual_scale * h(z).
    guidance_w=None,
    # What h reads. "ref_hidden": v_ref's detached action-token hiddens (v1 port).
    # "raw": AG's recipe -- h is its own network on the raw inputs: noisy action a_tau, proprio
    # state and the current frame's VL tokens (detached), with tau and z through AdaLN.
    h_input="ref_hidden",
    # Action imagination / D_aug (AG Sec. 6.3, Alg. 1). aug_k > 0 turns it on (needs h_input="raw"):
    #   * memory (per-past-frame FramePool tokens) is part of the STATE -> tokens in h's input;
    #   * for each sample, K imagined chunks a_i ~ v_ref(. | o_t) (4 Euler steps) + the dataset chunk a_0;
    #   * each a_i gets a memory-consistency "advantage" A_i = -||a_i - a_0||^2 (the demo is what the
    #     true history led to), standardised per state over the K+1 chunks, label y_i ~ N(A~_i, sigma_y^2);
    #   * AdaLN condition = y only; loss sum_i ||sg[v_ref] + h(o_t, mem, a_tau, tau, y_i) - (a_i - eps)||^2.
    # Inference: v = v_ref + w * [h(y+) - h(y-)] (contrastive guidance); without w: v_ref + s * h(y+).
    aug_k=0,
    # Label of each chunk. "binary": dataset chunk y=+1 (good, it carries the true history), every
    # v_ref-imagined chunk y=-1 (bad: v_ref has no memory); y matches the inference query y+/y-.
    # "distance": A_i = -||a_i - a_0||^2, per-state standardised (AG Sec. 6.4 style).
    aug_label="binary",
    aug_sigma_y=0.01,
    # Key-frame filter for D_aug (frames where v_ref does worse than normal are the key points):
    #   score_s = "ref_loss": v_ref's flow-matching loss on the DATASET chunk, mean over tau in {0,.25,.5,.75}
    #             "imag":     mean distance of v_ref's K imagined chunks to the demo
    #   w_s = (score_s / batch mean)^aug_filter_power   (0 = off), then
    #   aug_keep_frac < 1 keeps only the top fraction of states by w_s (hard filter, rest weight 0).
    aug_filter_score="ref_loss",
    aug_filter_power=0.0,
    aug_keep_frac=1.0,  # AG Table 2 (OCBench, demonstration data)
    aug_norm_eps=1e-8,
    aug_y_pos=1.0,
    aug_y_neg=-1.0,
    # What tells h a chunk is good or bad. "label": y (+1 dataset / -1 imagined) through AdaLN, memory
    # as input tokens. "mem": memory IS the condition -- the dataset chunk gets the real z, every
    # v_ref-imagined chunk gets a learned z_null (no memory), no memory tokens:
    #   L = sum_i || sg[v_ref] + h(o_t, s_t, a_tau^i, tau | c_i) - (a_i - eps) ||^2,  c_0 = z, c_i>0 = z_null
    # Inference: v = v_ref + w * [h(z) - h(z_null)]; without w: v_ref + s * h(z).
    aug_cond="label",
)


@contextmanager
def _eval_mode(module: nn.Module):
    was = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of the discretised flow time (0..num_timestep_buckets)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class FramePoolMemory(nn.Module):
    """One token per history frame via zero-init attention pooling, then MLP over frames -> z.

    * The token score is a zero-initialised linear map, so at step 0 each frame is a plain mean pool
      over its VL tokens (no cold start from random queries). It only learns to focus on specific
      tokens (e.g. a small object) if that lowers the loss.
    * Frame tokens (+ frame-slot embedding) are concatenated, not averaged, so the order is kept.
    * Close to NativeMEM's one-token-per-frame compression; far fewer params than MemoryEncoder.
    Reads PAST frames only (the current frame is already in v_bc's input)."""

    def __init__(self, d_vl, d=512, n_frames=3):
        super().__init__()
        self.n_frames = n_frames
        self.norm = nn.LayerNorm(d_vl)
        self.proj = nn.Linear(d_vl, d)
        self.score = nn.Linear(d, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)  # uniform weights = mean pool at init
        self.slot = nn.Parameter(torch.zeros(n_frames, d))  # frame-slot embedding
        self.mix = nn.Sequential(
            nn.LayerNorm(n_frames * d), nn.Linear(n_frames * d, d), nn.GELU(), nn.Linear(d, d)
        )

    def forward(self, feats: torch.Tensor, mask: Optional[torch.Tensor] = None, return_tokens: bool = False) -> torch.Tensor:
        """feats [B,T,S,D_vl] (past frames only, T == n_frames), mask [B,T,S] (nonzero = valid)."""
        x = self.proj(self.norm(feats.to(self.proj.weight.dtype)))  # [B,T,S,d]
        logits = self.score(x).squeeze(-1).float()  # [B,T,S]
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), float("-inf"))
        w = logits.softmax(-1).unsqueeze(-1).to(x.dtype)
        tok = (w * x).sum(2) + self.slot  # [B,T,d], one token per frame
        if return_tokens:
            return tok
        return self.mix(tok.flatten(1))  # z [B,d]


class MemoryEncoder(nn.Module):
    """MemLearner-style memory read as a standalone module: learned queries cross-attend to the
    VL tokens of every frame in the window ([history | current], each tagged with a frame-slot
    embedding), then self-attend; mean-pooled to one vector z."""

    def __init__(self, in_dim, dim, num_queries, num_layers, heads, num_frames):
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.frame_emb = nn.Parameter(torch.randn(num_frames, dim) * 0.02)
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    dict(
                        ln_q=nn.LayerNorm(dim),
                        ln_kv=nn.LayerNorm(dim),
                        cross=nn.MultiheadAttention(dim, heads, batch_first=True),
                        ln_s=nn.LayerNorm(dim),
                        self_attn=nn.MultiheadAttention(dim, heads, batch_first=True),
                        ln_ff=nn.LayerNorm(dim),
                        ff=nn.Sequential(
                            nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim)
                        ),
                    )
                )
            )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, feats: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """feats [B, T, S, Din] (vlln + vl_self_attention output), mask [B, T, S] (1 = valid)."""
        B, T, S, _ = feats.shape
        ctx = self.in_proj(feats) + self.frame_emb[None, :T, None, :]
        ctx = ctx.reshape(B, T * S, -1)
        kpm = None if mask is None else ~mask.reshape(B, T * S).bool()
        q = self.queries.unsqueeze(0).expand(B, -1, -1)
        for blk in self.layers:
            kv = blk["ln_kv"](ctx)
            q = q + blk["cross"](blk["ln_q"](q), kv, kv, key_padding_mask=kpm, need_weights=False)[0]
            s = blk["ln_s"](q)
            q = q + blk["self_attn"](s, s, s, need_weights=False)[0]
            q = q + blk["ff"](blk["ln_ff"](q))
        return self.out_norm(q).mean(dim=1)


class AdaLNZeroBlock(nn.Module):
    """DiT block: self-attention + MLP, shift/scale/gate from the conditioning vector c,
    modulation zero-initialised (block is the identity at init)."""

    def __init__(self, dim, heads, mlp_ratio, gated=True):
        super().__init__()
        self.gated = gated  # False = AG's AdaLN: zero-init scale/shift only, no gates
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(approximate="tanh"), nn.Linear(mlp_ratio * dim, dim)
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, (6 if gated else 4) * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, c, key_padding_mask=None):
        if self.gated:
            shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c)[:, None].chunk(6, dim=-1)
        else:
            shift1, scale1, shift2, scale2 = self.ada(c)[:, None].chunk(4, dim=-1)
            gate1 = gate2 = 1.0
        h = modulate(self.norm1(x), shift1, scale1)
        x = x + gate1 * self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0]
        x = x + gate2 * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x


class ResidualHead(nn.Module):
    """Velocity residual [B, H, action_dim], tau and z through AdaLN.
    h_input="ref_hidden": h(stopgrad[hidden_ref], tau, z) -- tokens = v_ref's action-token hiddens.
    h_input="raw" (AG): h(o_t, a_tau, tau, z) -- tokens = [current-frame VL tokens | state | a_tau] + emb(tau),
    all from raw inputs through h's own projections; AdaLN (zero-init scale/shift, no gates) carries
    z only, as AG's conditional_mlp does with the advantage; the last H tokens give the residual."""

    def __init__(self, ref_hidden_dim, mem_dim, dim, layers, heads, mlp_ratio, action_horizon, action_dim,
                 h_input="ref_hidden", obs_dim=None, state_dim=None, cond_dim=None, mem_tokens=False):
        super().__init__()
        self.h_input = h_input
        if mem_tokens:  # D_aug mode: memory is part of the state -> tokens; AdaLN carries y (cond_dim=1)
            self.m_proj = nn.Sequential(nn.LayerNorm(mem_dim), nn.Linear(mem_dim, dim))
            self.m_type = nn.Parameter(torch.randn(1, dim) * 0.02)
        self.mem_tokens = mem_tokens
        if h_input == "raw":
            self.a_proj = nn.Sequential(nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.s_proj = nn.Sequential(nn.Linear(state_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.o_proj = nn.Sequential(nn.LayerNorm(obs_dim), nn.Linear(obs_dim, dim))
            self.type_emb = nn.Parameter(torch.randn(3, dim) * 0.02)  # obs / state / action
        else:
            self.in_proj = nn.Linear(ref_hidden_dim, dim)
        self.pos = nn.Parameter(torch.randn(action_horizon, dim) * 0.02)
        self.t_dim = 256
        self.t_mlp = nn.Sequential(nn.Linear(self.t_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.z_mlp = nn.Sequential(nn.Linear(cond_dim or mem_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        # raw (AG): AdaLN carries z only and tau enters with the inputs; ref_hidden: DiT-style c = tau + z.
        self.blocks = nn.ModuleList([AdaLNZeroBlock(dim, heads, mlp_ratio, gated=h_input != "raw") for _ in range(layers)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, action_dim)
        for m in (self.final_ada[-1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, t_disc, z, hidden_ref=None, noisy=None, state=None, obs=None, obs_mask=None, mem=None):
        t_emb = self.t_mlp(timestep_embedding(t_disc, self.t_dim).to(z.dtype))
        kpm = None
        if self.h_input == "raw":
            dt = self.a_proj[0].weight.dtype
            a = self.a_proj(noisy.to(dt)) + self.pos[None] + self.type_emb[2]
            st = self.s_proj(state.to(dt)) + self.type_emb[1]  # [B, 1, dim]
            o = self.o_proj(obs.to(dt)) + self.type_emb[0]  # [B, S, dim]
            parts = [o, st, a]
            if self.mem_tokens:
                parts.insert(1, self.m_proj(mem.to(dt)) + self.m_type)  # [B, T_past, dim]
            x = torch.cat(parts, dim=1) + t_emb[:, None]  # tau as an input, like AG's concat
            c = self.z_mlp(z)  # AdaLN condition = memory only
            if obs_mask is not None:
                valid = torch.cat([obs_mask.bool(), obs_mask.new_ones(x.shape[0], x.shape[1] - o.shape[1]).bool()], 1)
                kpm = ~valid
        else:
            x = self.in_proj(hidden_ref.to(self.in_proj.weight.dtype)) + self.pos[None]
            c = t_emb + self.z_mlp(z)
        for blk in self.blocks:
            x = blk(x, c, kpm)
        H = self.pos.shape[0]
        x = x[:, -H:]
        shift, scale = self.final_ada(c)[:, None].chunk(2, dim=-1)
        return self.out(modulate(self.final_norm(x), shift, scale))


class GR00TResidualMemoryConfig(GR00T_N1_5_Config):
    model_type = "gr00t_n1_5_residual_memory"


class GR00TResidualMemory(GR00T_N1_5):
    config_class = GR00TResidualMemoryConfig

    def __init__(self, config: GR00TResidualMemoryConfig, local_model_path: str):
        super().__init__(config, local_model_path)
        saved = dict(getattr(config, "residual_memory_cfg", None) or {})
        if saved and "mem_type" not in saved:
            saved["mem_type"] = "query"  # checkpoints from before FramePoolMemory
        rm = {**DEFAULT_RESIDUAL_MEMORY_CFG, **saved}
        config.residual_memory_cfg = rm
        self.rm_cfg = rm
        ah = self.action_head.config
        if rm.get("mem_type", "query") == "framepool":
            self.memory_encoder = FramePoolMemory(
                d_vl=ah.backbone_embedding_dim, d=rm["mem_dim"], n_frames=rm["num_frames"] - 1
            )
        else:
            self.memory_encoder = MemoryEncoder(
                in_dim=ah.backbone_embedding_dim,
                dim=rm["mem_dim"],
                num_queries=rm["mem_num_queries"],
                num_layers=rm["mem_layers"],
                heads=rm["mem_heads"],
                num_frames=rm["num_frames"],
            )
        self.residual_head = ResidualHead(
            ref_hidden_dim=ah.diffusion_model_cfg["output_dim"],
            mem_dim=rm["mem_dim"],
            dim=rm["h_dim"],
            layers=rm["h_layers"],
            heads=rm["h_heads"],
            mlp_ratio=rm["h_mlp_ratio"],
            action_horizon=ah.action_horizon,
            action_dim=ah.action_dim,
            h_input=rm.get("h_input", "ref_hidden"),
            obs_dim=ah.backbone_embedding_dim,
            state_dim=ah.max_state_dim,
            cond_dim=1 if self._aug_label_mode(rm) else None,
            mem_tokens=self._aug_label_mode(rm),
        )
        if rm.get("aug_k", 0) > 0:
            assert rm.get("h_input") == "raw" and rm.get("mem_type") == "framepool", "D_aug needs h_input=raw + framepool"
            assert rm.get("mem_dropout", 0.0) == 0.0, "D_aug uses y for contrast, not memory dropout"
        # Learned null memory, only for runs trained with memory dropout (keeps old checkpoints loadable).
        need_null = rm.get("mem_dropout", 0.0) > 0 or (rm.get("aug_k", 0) > 0 and rm.get("aug_cond", "label") == "mem")
        self.z_null = nn.Parameter(torch.zeros(rm["mem_dim"])) if need_null else None
        self.freeze_reference()

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _aug_label_mode(rm) -> bool:
        return rm.get("aug_k", 0) > 0 and rm.get("aug_cond", "label") == "label"

    @property
    def aug_mem_cond(self) -> bool:
        return self.aug_k > 0 and self.rm_cfg.get("aug_cond", "label") == "mem"

    @property
    def cotrain(self) -> bool:
        return bool(self.rm_cfg.get("cotrain", False))

    def freeze_reference(self):
        """Frozen mode: only the memory encoder and h train; v_ref (backbone + action head) is frozen.
        Co-train mode: v_bc also trains, with stage 1's trainable set (LLM + vision tower frozen)."""
        for p in self.parameters():
            p.requires_grad = False
        if self.cotrain:
            self.backbone.set_trainable_parameters(tune_llm=False, tune_visual=False)
            self.action_head.set_trainable_parameters(tune_projector=True, tune_diffusion_model=True)
        for m in (self.memory_encoder, self.residual_head):
            for p in m.parameters():
                p.requires_grad = True
        if self.z_null is not None:
            self.z_null.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.cotrain:
            # Frozen v_ref must stay deterministic (DiT dropout 0.2) in training too.
            self.backbone.eval()
            self.action_head.eval()
        return self

    @classmethod
    def from_reference(cls, vref_path: str, residual_memory_cfg: Optional[dict] = None):
        """Build from a present-only GR00T checkpoint (v_ref): copy its weights, add fresh
        memory encoder + zero-output h. In co-train mode vref_path is the base model
        (e.g. nvidia/GR00T-N1.5-3B) that v_bc starts from."""
        ref = GR00T_N1_5.from_pretrained(
            vref_path, tune_visual=False, tune_llm=False, tune_projector=False, tune_diffusion_model=False
        )
        cfg_dict = ref.config.to_dict()
        for k in ("model_type", "architectures", "transformers_version"):
            cfg_dict.pop(k, None)
        cfg_dict["residual_memory_cfg"] = {**DEFAULT_RESIDUAL_MEMORY_CFG, **(residual_memory_cfg or {})}
        config = GR00TResidualMemoryConfig(**cfg_dict)
        model = cls(config, local_model_path=ref.local_model_path)
        missing, unexpected = model.load_state_dict(ref.state_dict(), strict=False)
        new = ("memory_encoder.", "residual_head.", "z_null")
        bad = [k for k in missing if not k.startswith(new)]
        assert not bad and not unexpected, f"v_ref weight mismatch: missing={bad[:5]} unexpected={unexpected[:5]}"
        model.compute_dtype = ref.compute_dtype
        model.config.compute_dtype = ref.config.compute_dtype
        del ref
        model.freeze_reference()
        return model

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        for k in ("tune_visual", "tune_llm", "tune_projector", "tune_diffusion_model"):
            kwargs.pop(k, None)
        model = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        model.freeze_reference()
        return model

    # ------------------------------------------------------------------ shared pieces

    def _memory(self, feats, mask):
        """z from the window feats [B,T,S,D] ([history | current]). FramePoolMemory reads the past
        frames only; the query MemoryEncoder reads history + current."""
        if isinstance(self.memory_encoder, FramePoolMemory):
            feats = feats[:, :-1]
            mask = None if mask is None else mask[:, :-1]
        return self.memory_encoder(feats, mask)

    def _h(self, t_disc, z, hidden, noisy, state, cur, cur_mask, null=False):
        """Residual head on detached inputs; null=True evaluates [z ; z_null] in one batched pass."""
        ins = dict(hidden_ref=hidden.detach(), noisy=noisy.detach(), state=state.detach(),
                   obs=cur.detach(), obs_mask=cur_mask)
        if self.residual_head.h_input == "raw":
            ins.pop("hidden_ref")
        else:
            ins = {"hidden_ref": ins["hidden_ref"]}
        if not null:
            return self.residual_head(t_disc, z, **ins)
        zn = self.z_null.to(z.dtype)[None].expand_as(z)
        ins = {k: (None if v is None else torch.cat([v, v])) for k, v in ins.items()}
        hh = self.residual_head(torch.cat([t_disc, t_disc]), torch.cat([z, zn]), **ins)
        return hh.chunk(2, dim=0)  # h(z), h(z_null)

    def _encode(self, backbone_inputs):
        """Frozen VLM + vlln/vl_self_attention on every frame. Returns per-frame features
        [B, T, S, D] and mask [B, T, S]; the last frame is the current one."""
        T = self.rm_cfg["num_frames"]
        ah = self.action_head
        with torch.no_grad():
            bb = self.backbone(backbone_inputs)
            feats = ah.vl_self_attention(ah.vlln(bb["backbone_features"]))
            mask = bb.get("backbone_attention_mask")
        if feats.shape[0] % T != 0:
            raise RuntimeError(
                f"backbone batch {feats.shape[0]} is not a multiple of num_frames={T}; the data "
                "config must use per_frame_vlm=True with a window of num_frames frames."
            )
        B, S, D = feats.shape[0] // T, feats.shape[1], feats.shape[2]
        feats = feats.view(B, T, S, D)
        mask = None if mask is None else mask.view(B, T, S)
        return feats, mask

    @torch.no_grad()
    def _ref_velocity(self, vl_embs, vl_mask, state_features, noisy_actions, t_disc, embodiment_id):
        """One frozen v_ref DiT pass. Returns (v_ref [B,H,A], action-token hiddens [B,H,1024])."""
        return self._velocity(vl_embs, vl_mask, state_features, noisy_actions, t_disc, embodiment_id)

    def _velocity(self, vl_embs, vl_mask, state_features, noisy_actions, t_disc, embodiment_id):
        """One action-head DiT pass (with grad if enabled)."""
        ah = self.action_head
        action_features = ah.action_encoder(noisy_actions, t_disc, embodiment_id)
        if ah.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=vl_embs.device)
            action_features = action_features + ah.position_embedding(pos_ids).unsqueeze(0)
        future_tokens = ah.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
        model_output = ah.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=vl_mask,
            timestep=t_disc,
        )
        H = noisy_actions.shape[1]
        hidden = model_output[:, -H:]
        v_ref = ah.action_decoder(model_output, embodiment_id)[:, -H:]
        return v_ref, hidden

    # ------------------------------------------------------------------ training

    def _sample_time(self, B, device, dtype):
        ah = self.action_head
        if self.rm_cfg.get("t_sampling", "beta") == "uniform":
            t = torch.rand(B, device=device, dtype=torch.float32) * self.rm_cfg.get("t_max", 0.8)
        else:
            t = ah.sample_time(B, device=device, dtype=torch.float32)
        return t.to(dtype)[:, None, None]

    def _bc_loss(self, backbone_inputs, action_inputs):
        """Co-train mode: GR00T's own flow-matching loss for v_bc on the current frame only
        (= stage-1 present-only training), with its own noise/time sample. Returns the BC loss
        and the per-frame backbone output (with grad), for reuse by the residual branch."""
        T = self.rm_cfg["num_frames"]
        ah = self.action_head
        bb = self.backbone(backbone_inputs)  # LLM/vision frozen; eagle_linear trains
        raw, mask = bb["backbone_features"], bb.get("backbone_attention_mask")
        if raw.shape[0] % T != 0:
            raise RuntimeError(f"backbone batch {raw.shape[0]} is not a multiple of num_frames={T}")
        B = raw.shape[0] // T
        raw = raw.view(B, T, *raw.shape[1:])
        mask = None if mask is None else mask.view(B, T, -1)
        cur_mask = None if mask is None else mask[:, -1]
        vl = ah.vl_self_attention(ah.vlln(raw[:, -1]))
        emb_id = action_inputs.embodiment_id
        actions = action_inputs.action
        noise = torch.randn_like(actions)
        t = ah.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)[:, None, None]
        noisy = (1 - t) * noise + t * actions
        t_disc = (t[:, 0, 0] * ah.num_timestep_buckets).long()
        state_features = ah.state_encoder(action_inputs.state, emb_id)
        v_bc, _ = self._velocity(vl, cur_mask, state_features, noisy, t_disc, emb_id)
        m = action_inputs.action_mask
        bc_loss = ((v_bc.float() - (actions - noise).float()) ** 2 * m).sum() / m.sum()
        return bc_loss, raw, mask

    # ------------------------------------------------------------------ D_aug (action imagination)

    @property
    def aug_k(self) -> int:
        return int(self.rm_cfg.get("aug_k", 0))

    @torch.no_grad()
    def _imagine(self, cur, cur_mask, state_features, emb_id, K):
        """K chunks per sample from the frozen present-only v_ref (its own 4-step Euler sampler),
        clipped to the normalised action range. Returns [B, K, H, A]."""
        ah = self.action_head
        B = cur.shape[0]
        rep = lambda x: None if x is None else x.repeat_interleave(K, dim=0)
        c, cm, sf, eid = rep(cur), rep(cur_mask), rep(state_features), rep(emb_id)
        a = torch.randn((B * K, ah.config.action_horizon, ah.config.action_dim), dtype=cur.dtype, device=cur.device)
        n = ah.num_inference_timesteps
        for i in range(n):
            t_disc = torch.full((B * K,), int(i / n * ah.num_timestep_buckets), device=cur.device)
            v, _ = self._ref_velocity(c, cm, sf, a, t_disc, eid)
            a = a + v / n
        return a.clamp(-1, 1).view(B, K, *a.shape[1:])

    def _aug_labels(self, a_all, m):
        """Labels for the K+1 chunks of each state, plus N(0, sigma_y^2) label noise (see aug_label)."""
        d = ((a_all - a_all[:, :1]).float() ** 2 * m[:, None]).sum((2, 3)) / m[:, None].sum((2, 3)).clamp_min(1)
        if self.rm_cfg.get("aug_label", "binary") == "binary":
            A_n = torch.full_like(d, self.rm_cfg.get("aug_y_neg", -1.0))
            A_n[:, 0] = self.rm_cfg.get("aug_y_pos", 1.0)
        else:  # memory-consistency advantage, per-state standardised over the K+1 chunks (AG Sec. 6.4)
            A = -d  # [B, K+1], A_0 = 0 is the max
            mu = A.mean(1, keepdim=True)
            var = A.var(1, unbiased=False, keepdim=True)
            A_n = (A - mu) / torch.sqrt(var + self.rm_cfg.get("aug_norm_eps", 1e-8))
        y = A_n + self.rm_cfg.get("aug_sigma_y", 0.01) * torch.randn_like(A_n)
        return y, d

    @torch.no_grad()
    def _ref_loss_score(self, cur, cur_mask, state_features, emb_id, a0, m0):
        """v_ref's flow-matching loss on the dataset chunk per state, averaged over the 4 inference
        times (one noise draw each) -> [B]. High = v_ref does worse than normal at this frame."""
        ah = self.action_head
        a0 = a0.float()
        sc = torch.zeros(a0.shape[0], device=a0.device)
        for t in (0.0, 0.25, 0.5, 0.75):
            eps = torch.randn_like(a0)
            x = ((1 - t) * eps + t * a0).to(cur.dtype)
            td = torch.full((a0.shape[0],), int(t * ah.num_timestep_buckets), device=a0.device)
            v, _ = self._ref_velocity(cur, cur_mask, state_features, x, td, emb_id)
            sc += ((v.float() - (a0 - eps)) ** 2 * m0).sum((1, 2)) / m0.sum((1, 2)).clamp_min(1) / 4
        return sc

    def _state_weights(self, score, sample_weight):
        """Per-state weight [B] for the key-frame filter (see aug_filter_* / aug_keep_frac)."""
        w = torch.ones_like(score)
        if sample_weight is not None:
            w = w * sample_weight.to(score.device).float().view(-1)
        p = self.rm_cfg.get("aug_filter_power", 0.0)
        if p > 0:
            w = w * (score / score.mean().clamp_min(1e-12)).clamp(max=10.0) ** p
        keep = self.rm_cfg.get("aug_keep_frac", 1.0)
        if keep < 1.0:
            n = max(1, int(round(keep * w.numel())))
            thr = w.topk(n).values[-1]
            w = w * (w >= thr).float()
        return w

    def _forward_aug(self, backbone_inputs, action_inputs, sample_weight=None):
        ah = self.action_head
        K = self.aug_k
        feats, mask = self._encode(backbone_inputs)
        cur, cur_mask = feats[:, -1], (None if mask is None else mask[:, -1])
        emb_id = action_inputs.embodiment_id
        B = cur.shape[0]
        with torch.no_grad(), _eval_mode(ah):
            state_features = ah.state_encoder(action_inputs.state, emb_id)
            imagined = self._imagine(cur, cur_mask, state_features, emb_id, K)
        a0 = action_inputs.action
        m0 = action_inputs.action_mask.float()
        a_all = torch.cat([a0[:, None].to(imagined.dtype), imagined], 1)  # [B, K+1, H, A]
        y, dist = self._aug_labels(a_all, m0)
        filtering = self.rm_cfg.get("aug_filter_power", 0.0) > 0 or self.rm_cfg.get("aug_keep_frac", 1.0) < 1.0
        if filtering and self.rm_cfg.get("aug_filter_score", "ref_loss") == "ref_loss":
            with _eval_mode(ah):
                score = self._ref_loss_score(cur, cur_mask, state_features, emb_id, a0, m0)
        else:
            score = dist[:, 1:].mean(1)
        w_state = self._state_weights(score, sample_weight)  # [B]

        mc = self.aug_mem_cond
        if mc:  # memory vector z is the AdaLN condition; no memory tokens
            mem = self._memory(feats, mask)  # [B, mem_dim]
        else:
            mem = self.memory_encoder(feats[:, :-1], None if mask is None else mask[:, :-1], return_tokens=True)
        N = B * (K + 1)
        rep = lambda x: None if x is None else x.repeat_interleave(K + 1, dim=0)
        cur_r, cm_r, sf_r, st_r, eid_r, mem_r = rep(cur), rep(cur_mask), rep(state_features), rep(action_inputs.state), rep(emb_id), rep(mem)
        acts = a_all.flatten(0, 1)
        m = rep(m0)
        noise = torch.randn_like(acts)
        t = self._sample_time(N, acts.device, acts.dtype)
        noisy = (1 - t) * noise + t * acts
        target = (acts - noise).float()
        t_disc = (t[:, 0, 0] * ah.num_timestep_buckets).long()
        with torch.no_grad(), _eval_mode(ah):
            v_ref, _ = self._ref_velocity(cur_r, cm_r, sf_r, noisy, t_disc, eid_r)
        hargs = dict(noisy=noisy.detach(), state=st_r.detach(), obs=cur_r.detach(), obs_mask=cm_r)
        if mc:
            good = torch.zeros(B, K + 1, dtype=torch.bool, device=mem.device)
            good[:, 0] = True
            good = good.flatten()[:, None]
            znull = self.z_null.to(mem.dtype)[None].expand_as(mem_r)
            cond_of = lambda zz: torch.where(good, zz, znull)  # dataset chunk -> z, imagined -> z_null
            yf = cond_of(mem_r)
            hcall = lambda c, mm: self.residual_head(t_disc, c, **hargs)
        else:
            yf = y.flatten()[:, None].to(mem.dtype)
            hcall = lambda c, mm: self.residual_head(t_disc, c, mem=mm, **hargs)
        h = hcall(yf, mem_r).float()
        v = v_ref.float() + h
        denom = m.sum()
        ws = w_state.repeat_interleave(K + 1).view(-1, 1, 1)
        wden = (m * ws).sum().clamp_min(1e-8)
        loss = ((v - target) ** 2 * m * ws).sum() / wden
        loss_unw = ((v - target) ** 2 * m).sum() / denom

        with torch.no_grad():
            res_target = (target - v_ref.float()) * m
            ref_loss = (res_target**2).sum() / denom
            hm = h * m
            cos = F.cosine_similarity(hm.flatten(1), res_target.flatten(1), dim=-1, eps=1e-8)
            # memory effect: same samples, memory tokens rolled across states (wrong history)
            if mc:
                h_sh = hcall(cond_of(mem_r.roll(K + 1, dims=0)), None).float()
            else:
                h_sh = hcall(yf, mem_r.roll(K + 1, dims=0)).float()
            loss_sh = ((v_ref.float() + h_sh - target) ** 2 * m).sum() / denom
            loss_sh_w = ((v_ref.float() + h_sh - target) ** 2 * m * ws).sum() / wden
            ref_loss_w = ((res_target**2) * ws).sum() / wden
            # condition response: h(y+) - h(y-)
            if mc:  # h(z) - h(z_null)
                yp, yn = mem_r, self.z_null.to(mem.dtype)[None].expand_as(mem_r)
            else:
                yp = torch.full_like(yf, self.rm_cfg.get("aug_y_pos", 1.0))
                yn = torch.full_like(yf, self.rm_cfg.get("aug_y_neg", -1.0))
            hc = hcall(yp, mem_r).float() - hcall(yn, mem_r).float()
            l0 = (((v - target) ** 2 * m).view(B, K + 1, -1).sum(-1)[:, 0].sum() / m0.sum())
            metrics = {
                "ref_loss": ref_loss.item(),
                "loss_gain": (ref_loss - loss_unw).item(),
                "loss_gain_w": (ref_loss_w - loss).item(),  # on the filtered / weighted states
                "mem_gap_w": (loss_sh_w - loss).item(),  # memory effect on the filtered / weighted states
                "w_state_mean": w_state.mean().item(),
                "w_state_kept": (w_state > 0).float().mean().item(),
                "filter_score_mean": score.mean().item(),
                "filter_score_kept": (score * (w_state > 0)).sum().item() / max((w_state > 0).sum().item(), 1),
                "decision_frac": 0.0 if sample_weight is None else (sample_weight > 1).float().mean().item(),
                "loss_dataset_only": l0.item(),
                "h_rms": (hm.pow(2).sum() / denom).sqrt().item(),
                "res_target_rms": ref_loss.sqrt().item(),
                "h_cos_residual": cos.mean().item(),
                "mem_gap": (loss_sh - loss_unw).item(),  # > 0: real history beats a wrong one (all states)
                "h_contrast_rms": ((hc * m).pow(2).sum() / denom).sqrt().item(),  # response to y
                "aug_dist": dist[:, 1:].mean().item(),  # how far imagined chunks are from the demo
                "aug_dist_max": dist[:, 1:].max(1).values.mean().item(),
                "z_std": mem.float().std(dim=0).mean().item(),
            }
        return BatchFeature(data={"loss": loss, "metrics": metrics})

    @torch.no_grad()
    def _get_action_aug(self, inputs, residual_scale, guidance_w):
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        feats, mask = self._encode(backbone_inputs)
        cur, cur_mask = feats[:, -1], (None if mask is None else mask[:, -1])
        ah = self.action_head
        emb_id = action_inputs.embodiment_id
        state_features = ah.state_encoder(action_inputs.state, emb_id)
        if self.aug_mem_cond:
            mem = self._memory(feats, mask)
        else:
            mem = self.memory_encoder(feats[:, :-1], None if mask is None else mask[:, :-1], return_tokens=True)
        B, device = cur.shape[0], cur.device
        y_pos, y_neg = self.rm_cfg.get("aug_y_pos", 1.0), self.rm_cfg.get("aug_y_neg", -1.0)
        actions = torch.randn((B, ah.config.action_horizon, ah.config.action_dim), dtype=cur.dtype, device=device)
        n = ah.num_inference_timesteps
        two = lambda x: None if x is None else torch.cat([x, x])
        for i in range(n):
            t_disc = torch.full((B,), int(i / n * ah.num_timestep_buckets), device=device)
            v_ref, _ = self._ref_velocity(cur, cur_mask, state_features, actions, t_disc, emb_id)
            if self.aug_mem_cond:  # [z ; z_null]
                ys = torch.cat([mem, self.z_null.to(mem.dtype)[None].expand_as(mem)])
                mm = None
            else:
                ys = torch.cat([torch.full((B, 1), y_pos), torch.full((B, 1), y_neg)]).to(device=device, dtype=mem.dtype)
                mm = two(mem)
            hh = self.residual_head(two(t_disc), ys, mem=mm, noisy=two(actions), state=two(action_inputs.state),
                                    obs=two(cur), obs_mask=two(cur_mask))
            h_pos, h_neg = hh[:B], hh[B:]
            if guidance_w is None:  # pure conditional query at y+
                v = v_ref + residual_scale * h_pos.to(v_ref.dtype)
            else:  # AG contrastive guidance
                v = v_ref + guidance_w * (h_pos - h_neg).to(v_ref.dtype)
            actions = actions + v / n
        out = BatchFeature(data={"action_pred": actions})
        self.validate_data(out, BatchFeature(data={"backbone_features": cur}), is_training=False)
        return out

    def forward(self, inputs: dict) -> BatchFeature:
        # Optional per-sample loss weight (decision frames up-weighted, see dataset_builder.py).
        sample_weight = inputs.pop("sample_weight", None) if isinstance(inputs, dict) else None
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        if self.aug_k > 0:
            return self._forward_aug(backbone_inputs, action_inputs, sample_weight)
        ah = self.action_head
        bc_loss = None
        if self.cotrain:
            bc_loss, raw, mask = self._bc_loss(backbone_inputs, action_inputs)
            # sg branch: current v_bc in eval mode (as at inference), features detached.
            B, T = raw.shape[:2]
            with torch.no_grad(), _eval_mode(ah):
                feats = ah.vl_self_attention(ah.vlln(raw.detach().flatten(0, 1)))
            feats = feats.view(B, T, *feats.shape[1:])
        else:
            feats, mask = self._encode(backbone_inputs)
        cur, cur_mask = feats[:, -1], (None if mask is None else mask[:, -1])
        emb_id = action_inputs.embodiment_id

        actions = action_inputs.action
        noise = torch.randn_like(actions)
        t = self._sample_time(actions.shape[0], actions.device, actions.dtype)
        noisy = (1 - t) * noise + t * actions
        target = (actions - noise).float()
        t_disc = (t[:, 0, 0] * ah.num_timestep_buckets).long()

        with torch.no_grad(), _eval_mode(ah):
            state_features = ah.state_encoder(action_inputs.state, emb_id)
            v_ref, hidden = self._ref_velocity(cur, cur_mask, state_features, noisy, t_disc, emb_id)
        z = self._memory(feats, mask)
        p_drop = self.rm_cfg.get("mem_dropout", 0.0)
        drop = None
        if self.z_null is not None and p_drop > 0 and self.training:
            drop = torch.rand(z.shape[0], device=z.device) < p_drop
            z = torch.where(drop[:, None], self.z_null.to(z.dtype)[None].expand_as(z), z)
        hargs = (hidden, noisy, action_inputs.state, cur, cur_mask)
        h = self._h(t_disc, z, *hargs).float()
        v = v_ref.detach().float() + h

        m = action_inputs.action_mask.float()
        denom = m.sum()
        if sample_weight is not None:
            w = sample_weight.to(m.device).float().view(-1, 1, 1)
            loss = ((v - target) ** 2 * m * w).sum() / (m * w).sum()
        else:
            loss = ((v - target) ** 2 * m).sum() / denom
        cond_loss = loss
        if bc_loss is not None:
            loss = cond_loss + self.rm_cfg.get("uncond_loss_weight", 0.1) * bc_loss

        with torch.no_grad():
            res_target = (target - v_ref.float()) * m
            hm = h * m
            ref_loss = (res_target**2).sum() / denom
            # loss_gain compares like with like: unweighted loss of v vs of v_ref
            loss_unw = ((v - target) ** 2 * m).sum() / denom
            cos = F.cosine_similarity(hm.flatten(1), res_target.flatten(1), dim=-1, eps=1e-8)
            metrics = {
                "ref_loss": ref_loss.item(),
                "loss_gain": (ref_loss - loss_unw).item(),
                "h_rms": (hm.pow(2).sum() / denom).sqrt().item(),
                "res_target_rms": ref_loss.sqrt().item(),
                "h_cos_residual": cos.mean().item(),
                "z_std": z.float().std(dim=0).mean().item(),  # does z vary across samples?
                "decision_frac": 0.0 if sample_weight is None else (sample_weight > 1).float().mean().item(),
            }
            if self.z_null is not None:
                # Size of the memory part of h: ||h(z) - h(z_null)|| on the kept samples.
                h_null = self._h(t_disc, self.z_null.to(z.dtype)[None].expand_as(z), *hargs).float()
                keep = (~drop).float().view(-1, 1, 1) * m if drop is not None else m
                kd = keep.sum().clamp_min(1)
                metrics["h_mem_rms"] = (((h - h_null) * keep).pow(2).sum() / kd).sqrt().item()
                metrics["h_null_rms"] = ((h_null * m).pow(2).sum() / denom).sqrt().item()
                metrics["mem_drop_frac"] = 0.0 if drop is None else drop.float().mean().item()
            if bc_loss is not None:
                metrics["cond_loss"] = cond_loss.item()
                metrics["bc_loss"] = bc_loss.item()
        return BatchFeature(data={"loss": loss, "metrics": metrics})

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def get_action(
        self, inputs: dict, residual_scale: Optional[float] = None, guidance_w: Optional[float] = None
    ) -> BatchFeature:
        w = self.rm_cfg["residual_scale"] if residual_scale is None else residual_scale
        gw = self.rm_cfg.get("guidance_w") if guidance_w is None else guidance_w
        if self.aug_k > 0:
            return self._get_action_aug(inputs, w, gw)
        if gw is not None and self.z_null is None:
            raise ValueError("guidance_w needs a checkpoint trained with mem_dropout > 0 (no z_null)")
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        feats, mask = self._encode(backbone_inputs)
        cur, cur_mask = feats[:, -1], (None if mask is None else mask[:, -1])
        ah = self.action_head
        emb_id = action_inputs.embodiment_id
        state_features = ah.state_encoder(action_inputs.state, emb_id)
        z = self._memory(feats, mask)

        B, device = cur.shape[0], cur.device
        actions = torch.randn(
            (B, ah.config.action_horizon, ah.config.action_dim), dtype=cur.dtype, device=device
        )
        n = ah.num_inference_timesteps
        dt = 1.0 / n
        for i in range(n):
            t_disc = torch.full((B,), int(i / n * ah.num_timestep_buckets), device=device)
            v_ref, hidden = self._ref_velocity(cur, cur_mask, state_features, actions, t_disc, emb_id)
            hargs = (hidden, actions, action_inputs.state, cur, cur_mask)
            if gw is None:
                h = self._h(t_disc, z, *hargs)
            else:
                h_z, h_null = self._h(t_disc, z, *hargs, null=True)
                h = h_null + gw * (h_z - h_null)
            v = v_ref + w * h.to(v_ref.dtype)
            actions = actions + dt * v
        out = BatchFeature(data={"action_pred": actions})
        self.validate_data(out, BatchFeature(data={"backbone_features": cur}), is_training=False)
        return out


AutoConfig.register("gr00t_n1_5_residual_memory", GR00TResidualMemoryConfig)
AutoModel.register(GR00TResidualMemoryConfig, GR00TResidualMemory)
