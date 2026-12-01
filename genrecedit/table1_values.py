"""Batched FFN value optimization for the Table 1 reproduction runs."""

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

from util import nethook


def optimize_values(editor, bundle, requests, layer, position, batch_size=2048):
    model = bundle.model
    params = editor.hparams
    module = f"decoder.block.{layer}.layer.2.DenseReluDense.wo"
    all_z, all_deltas = [], []
    for start in range(0, len(requests), batch_size):
        batch = requests[start:start + batch_size]
        delta = torch.zeros(len(batch), model.t5.model_dim, requires_grad=True, device=model.device)
        optimizer = torch.optim.Adam([delta], lr=params.v_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=params.v_num_grad_steps, eta_min=0.01,
        )
        encoder = editor.genrecedit_build_encoder_batch(bundle, batch)
        decoder = editor.genrecedit_build_decoder_batch(bundle, batch, position)
        labels = editor.genrecedit_target_token_ids(bundle, batch, position)
        with torch.no_grad():
            hidden = model.t5.encoder(**encoder).last_hidden_state
        encoded = BaseModelOutput(last_hidden_state=hidden)
        active = torch.ones(len(batch), dtype=torch.bool, device=model.device)
        final_delta = torch.zeros_like(delta)
        initial = None
        for step in range(params.v_num_grad_steps):
            # T5 mutates its cache on each forward pass.
            past = editor.genrecedit_build_past_prefix(
                model, encoded, encoder["attention_mask"], decoder[:, :-1],
            )

            def replace_value(output):
                nonlocal initial
                if initial is None:
                    initial = output[:, -1].detach().clone()
                modified = output.clone()
                modified[:, -1] = torch.where(active[:, None], initial + delta, output[:, -1])
                return modified

            with nethook.TraceDict(model.t5, [module], edit_output=replace_value):
                logits = model.t5(
                    encoder_outputs=encoded, attention_mask=encoder["attention_mask"],
                    decoder_input_ids=decoder[:, -1:], use_cache=True, past_key_values=past,
                ).logits[:, -1]
            probabilities = F.softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
            losses = -probabilities.clamp_min(1e-12).log()
            norm = torch.linalg.vector_norm(delta, dim=1)
            initial_norm = torch.linalg.vector_norm(initial, dim=1)
            losses += params.v_weight_decay * norm / (initial_norm + 1e-8)
            total_loss = (losses * active).sum()
            optimizer.zero_grad()
            if total_loss.item() > 0:
                total_loss.backward()
                optimizer.step()
                scheduler.step()
            with torch.no_grad():
                scale = (params.z_vector_max / torch.linalg.vector_norm(delta, dim=1).clamp_min(1e-12)).clamp_max(1)
                delta.mul_(torch.where(active, scale, 1)[:, None])
                if step > 0 and (step % 10 == 0 or step > params.v_num_grad_steps - 10):
                    hit = active & logits.argmax(-1).eq(labels)
                    final_delta[hit] = delta[hit]
                    active = active & ~hit
                    if not active.any().item():
                        break
        valid = (~active).tolist()
        z = (initial + final_delta).cpu()
        final_delta = final_delta.cpu()
        all_z.extend(value if ok else None for value, ok in zip(z.unbind(), valid))
        all_deltas.extend(value if ok else None for value, ok in zip(final_delta.unbind(), valid))
        print(f"SID position {position}: processed {start + len(batch)}/{len(requests)} requests", flush=True)
    return all_z, all_deltas
